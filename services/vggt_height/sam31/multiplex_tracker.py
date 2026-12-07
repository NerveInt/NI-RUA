"""SAM 3.1 原生 Multiplex 20FPS 视频追踪核心引擎、显存治理池与三级优先级调度队列。

核心设计要点：
1. 完整加载 `sam3.1_multiplex.pt` 原生检测器 (`Sam3MultiplexDetector`) 与视频追踪器 (`Sam3VideoTrackingMultiplexDemo`)，
   绕过离线高层封装 `Sam3MultiplexVideoPredictor`（无 `hotstart_delay=15` 延迟陷阱与上游 bug），
   直调底层 TriHead `forward_image` + `VideoTrackingDynamicMultiplex.track_step`。
2. 启动健康硬门禁：严格校验非 RoPE 缺失键 `== 0`，失败时显式抛出 `MultiplexWeightError`，严禁静默降级单图模型。
3. 恒定 ~106.37 MB 显存治理：每帧写入记忆库前立即裁剪历史帧 `pred_masks_high_res` / `multistep_*`，
   仅保留记忆注意力必需张量（`maskmem_features`、`maskmem_pos_enc`、`obj_ptr`、`image_features`、`image_pos_enc`、
   `object_score_logits`、`conditioning_objects`），并按有界滑窗（最多 4 条件帧 + 6 非条件帧）管理；
   通过 GPU 热会话池 + CPU RAM 冷会话 LRU 换入换出支撑 60–120 并发。
4. 混合检测边界：仅在 Turn-0 首帧、`object_labels` 变更、`reanchor`、终态出现未覆盖桌面凸起 4 类事件触发文本检测，
   其余帧纯走 `forward_image(propagation) + track_step`（1–16 目标 O(1)）。

导入本模块不强依赖 PyTorch 或 `sam3`，方便在纯 CPU 测试环境中进行契约与池治理单元测试。
"""
from __future__ import annotations

import collections
import contextlib
import heapq
import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # 允许纯 CPU 无 PyTorch 环境导入
    torch = None
    F = None

try:
    from .video_session_manager import format_track_id, mask_geometry, mask_iou, parse_track_num
except ImportError:
    from video_session_manager import format_track_id, mask_geometry, mask_iou, parse_track_num  # type: ignore[no-redef]


# -------------------- 容量与调度常量 --------------------
MULTIPLEX_BUCKET_CAPACITY = 16
MAX_NON_COND_MEMORY_FRAMES = 6  # num_maskmem (7) - 1 个条件帧
MAX_COND_MEMORY_FRAMES = 4      # 对应模型 max_cond_frames_in_attn = 4
MULTIPLEX_DEFAULT_MAX_SESSIONS = 128
MULTIPLEX_DEFAULT_GPU_HOT_SESSIONS = 128
MULTIPLEX_DEFAULT_SESSION_TTL_S = 900.0

# 三级推理优先级：终态帧 > 初始化/重锚帧 > 中间过程帧
PRIORITY_TERMINAL = 0
PRIORITY_INIT = 1
PRIORITY_PROGRESS = 2

PRIORITY_NAME_TO_RANK = {
    "terminal": PRIORITY_TERMINAL,
    "init": PRIORITY_INIT,
    "reanchor": PRIORITY_INIT,
    "normal": PRIORITY_INIT,
    "progress": PRIORITY_PROGRESS,
}

# 历史记忆帧仅保留记忆交叉注意力必需字段（剔除 pred_masks_high_res 等大张量以锁定 106.37 MB）
_MEMORY_ESSENTIAL_KEYS = (
    "maskmem_features",
    "maskmem_pos_enc",
    "obj_ptr",
    "image_features",
    "image_pos_enc",
    "object_score_logits",
    "conditioning_objects",
)


class MultiplexWeightError(RuntimeError):
    """SAM 3.1 原生 Multiplex 权重装载不完整或缺失非 RoPE 关键参数时抛出的硬门禁异常。"""


def resolve_priority_rank(priority: str | int | None, *, default: int = PRIORITY_INIT) -> int:
    """将字符串或整数优先级映射为内部排序秩（数值越小优先级越高）。"""
    if isinstance(priority, int) and not isinstance(priority, bool):
        return max(PRIORITY_TERMINAL, min(PRIORITY_PROGRESS, priority))
    if isinstance(priority, str):
        key = priority.strip().lower()
        if key in PRIORITY_NAME_TO_RANK:
            return PRIORITY_NAME_TO_RANK[key]
    return int(default)


def resolve_pool_limit(env_name: str, default: int) -> int:
    """读取正整数环境变量配置，空缺时返回默认值，非法值显式报错。"""
    raw = os.environ.get(env_name)
    if raw is None or not raw.strip():
        return int(default)
    val = int(raw.strip())
    if val < 0:
        raise ValueError(f"invalid_{env_name}")
    return val


def verify_multiplex_load_stats(load_stats: dict[str, Any]) -> dict[str, Any]:
    """启动健康硬门禁：严格校验非 RoPE 缺失键为 0，严禁静默降级为单图模型。"""
    missing_non_rope = int(load_stats.get("missing_non_rope", -1))
    n_loaded = int(load_stats.get("n_loaded_keys", 0))
    if missing_non_rope != 0 or n_loaded <= 0:
        sample = load_stats.get("missing_sample") or []
        raise MultiplexWeightError(
            f"sam31_multiplex_incomplete_weights: missing_non_rope={missing_non_rope}, "
            f"n_loaded_keys={n_loaded}, sample={sample[:8]}"
        )
    return load_stats


def _is_tensor(obj: Any) -> bool:
    return bool(hasattr(obj, "detach") and hasattr(obj, "to") and hasattr(obj, "element_size"))


def _is_cuda_tensor(obj: Any) -> bool:
    dev = getattr(obj, "device", None)
    return getattr(dev, "type", None) == "cuda"


def estimate_tensor_bytes(obj: Any, *, cuda_only: bool = False, _seen: set[int] | None = None) -> int:
    """递归统计嵌套结构中所有张量占用的唯一存储字节数（共享张量不重复计数）。"""
    if _seen is None:
        _seen = set()
    if _is_tensor(obj):
        if cuda_only and not _is_cuda_tensor(obj):
            return 0
        key = id(obj)
        if key in _seen:
            return 0
        _seen.add(key)
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, dict):
        return sum(estimate_tensor_bytes(v, cuda_only=cuda_only, _seen=_seen) for v in list(obj.values()))
    if isinstance(obj, (list, tuple, collections.deque)):
        return sum(estimate_tensor_bytes(v, cuda_only=cuda_only, _seen=_seen) for v in list(obj))
    # 兼容 MultiplexState 中的 mux_matrix / demux_matrix
    total = 0
    for attr in ("mux_matrix", "demux_matrix"):
        if hasattr(obj, attr):
            total += estimate_tensor_bytes(getattr(obj, attr), cuda_only=cuda_only, _seen=_seen)
    return total


def move_nested_tensors(obj: Any, device: Any) -> Any:
    """递归将嵌套字典/列表/元组中的所有张量迁移至指定设备（GPU 热池 <-> CPU RAM 冷池）。"""
    if _is_tensor(obj):
        return obj.detach().to(device=device, non_blocking=(str(device).startswith("cuda")))
    if isinstance(obj, dict):
        return {k: move_nested_tensors(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_nested_tensors(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(move_nested_tensors(v, device) for v in obj)
    return obj


def _cast_memory_tensor(val: Any) -> Any:
    """脱离计算图并将浮点特征张量压为 bfloat16（PyTorch 存在时），确保恒定 106.37 MB 显存上限。"""
    if not _is_tensor(val):
        return val
    t = val.detach()
    if torch is not None and isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype == torch.float32:
        t = t.to(dtype=torch.bfloat16)
    return t


def prune_stage_output_for_memory(
    stage_out: dict[str, Any],
    *,
    maskmem_pos_enc_cache: list[Any] | None = None,
) -> tuple[dict[str, Any], list[Any] | None]:
    """裁剪历史帧 `StageOutput`：彻底丢弃 `pred_masks_high_res` / `multistep_*`，仅保留记忆注意力必需张量。

    返回 `(pruned_out, updated_maskmem_pos_enc_cache)`。
    """
    pruned: dict[str, Any] = {}
    for key in _MEMORY_ESSENTIAL_KEYS:
        if key not in stage_out:
            continue
        val = stage_out[key]
        if key == "conditioning_objects":
            pruned[key] = set(val) if val is not None else set()
        elif key == "maskmem_pos_enc":
            if val is None:
                pruned[key] = None
            elif isinstance(val, (list, tuple)) and len(val) > 0:
                if maskmem_pos_enc_cache is None:
                    # 位置编码跨帧恒定，每会话仅存 1 份副本并按 bucket 维广播复用
                    maskmem_pos_enc_cache = [
                        _cast_memory_tensor(x[0:1].clone()) if (_is_tensor(x) and getattr(x, "ndim", 0) >= 1) else x
                        for x in val
                    ]
                batch_sz = int(val[0].shape[0]) if (_is_tensor(val[0]) and getattr(val[0], "ndim", 0) >= 1) else 1
                pruned[key] = [
                    x.expand(batch_sz, *([-1] * (x.ndim - 1))) if (_is_tensor(x) and x.ndim >= 2) else x
                    for x in maskmem_pos_enc_cache
                ]
            else:
                pruned[key] = val
        elif key in ("maskmem_features", "image_features", "image_pos_enc"):
            pruned[key] = _cast_memory_tensor(val)
        elif _is_tensor(val):
            pruned[key] = val.detach()
        else:
            pruned[key] = val
    return pruned, maskmem_pos_enc_cache


def trim_output_dict_window(
    output_dict: dict[str, dict[int, dict[str, Any]]],
    *,
    max_cond_frames: int = MAX_COND_MEMORY_FRAMES,
    max_non_cond_frames: int = MAX_NON_COND_MEMORY_FRAMES,
) -> None:
    """原地维护有界记忆滑窗：保留首帧条件记忆 + 最近条件帧，以及最近 `max_non_cond_frames` 非条件帧。"""
    non_cond = output_dict.get("non_cond_frame_outputs")
    if isinstance(non_cond, dict) and len(non_cond) > max_non_cond_frames:
        for old_idx in sorted(non_cond.keys())[: len(non_cond) - max_non_cond_frames]:
            non_cond.pop(old_idx, None)

    cond = output_dict.get("cond_frame_outputs")
    if isinstance(cond, dict) and len(cond) > max_cond_frames:
        sorted_cond = sorted(cond.keys())
        # 始终保留最早的锚定条件帧（Turn-0），淘汰中间最陈旧的条件帧
        keep = {sorted_cond[0]}
        keep.update(sorted_cond[-(max_cond_frames - 1) :])
        for old_idx in sorted_cond:
            if old_idx not in keep:
                cond.pop(old_idx, None)


def should_run_detection(
    session: MultiplexSession | None,
    *,
    phrases: list[str] | None = None,
    generic_phrases: set[str] | None = None,
    reanchor: dict[str, Any] | None = None,
    uncovered_regions: list[Any] | None = None,
    force_detect: bool = False,
) -> tuple[bool, str]:
    """混合检测边界判定：仅 4 类事件触发文本检测，其余帧纯走 `track_step`。

    4 类触发事件：
    1. Turn-0 首帧或当前会话无活跃追踪目标 (`turn0_init`)
    2. 显式 `reanchor` 请求 (`reanchor`)
    3. `object_labels` / 非通用短语集合出现新增项 (`labels_changed`)
    4. 终态存在未覆盖桌面凸起区域或显式强制检测 (`uncovered_relief`)
    """
    if session is None or not session.initialized or not session.track_num_to_idx:
        return True, "turn0_init"
    if isinstance(reanchor, dict) and any(
        reanchor.get(k) for k in ("reset", "target_track_id", "pos_pixels", "phrases")
    ):
        return True, "reanchor"
    generic = generic_phrases if generic_phrases is not None else {"object"}
    explicit_phrases = {
        str(p).strip() for p in (phrases or []) if str(p).strip() and str(p).strip() not in generic
    }
    if explicit_phrases and not explicit_phrases.issubset(session.known_phrases):
        return True, "labels_changed"
    if force_detect or (isinstance(uncovered_regions, (list, tuple)) and len(uncovered_regions) > 0):
        return True, "uncovered_relief"
    return False, "pure_track_step"


@dataclass
class MultiplexSession:
    """单个 `(session_id, camera_id)` 的原生 SAM 3.1 Multiplex 记忆会话状态。"""

    session_key: str
    base_session_id: str
    camera_id: str
    created_at: float
    last_access: float
    frame_idx: int = -1
    next_track_num: int = 1
    initialized: bool = False
    is_on_gpu: bool = False
    device: str = "cpu"
    image_hw: tuple[int, int] = (0, 0)
    last_image_sha256: str = ""
    known_phrases: set[str] = field(default_factory=set)
    # 持久外部 track_num (1..K, 对应 'o1'..'oK') <-> Multiplex 内部槽位索引 obj_idx (0..N-1)
    track_num_to_idx: dict[int, int] = field(default_factory=dict)
    idx_to_track_num: dict[int, int] = field(default_factory=dict)
    track_labels: dict[int, list[list[Any]]] = field(default_factory=dict)
    track_scores: dict[int, float] = field(default_factory=dict)
    track_last_geom: dict[int, dict[str, Any]] = field(default_factory=dict)
    # 原生 VideoTrackingDynamicMultiplex 状态（历史帧已裁剪高分掩码，恒定 ~106.37 MB）
    output_dict: dict[str, dict[int, dict[str, Any]]] = field(
        default_factory=lambda: {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
    )
    multiplex_state: Any = None
    maskmem_pos_enc_cache: list[Any] | None = None
    last_instances: list[dict[str, Any]] = field(default_factory=list)
    closed: bool = False
    _active_ops: int = 0

    def allocate_track_num(self) -> int:
        tid = self.next_track_num
        self.next_track_num += 1
        return tid

    def reserve_track_num(self, track_num: int) -> None:
        if int(track_num) >= self.next_track_num:
            self.next_track_num = int(track_num) + 1

    def move_to_device(self, target_device: str) -> None:
        """在 GPU 热池与 CPU RAM 冷池间完整迁移会话记忆张量与 Multiplex 转移矩阵。"""
        dev_str = str(target_device)
        dev_obj = torch.device(dev_str) if torch is not None else dev_str
        self.output_dict = move_nested_tensors(self.output_dict, dev_obj)
        if self.maskmem_pos_enc_cache is not None:
            self.maskmem_pos_enc_cache = move_nested_tensors(self.maskmem_pos_enc_cache, dev_obj)
        if self.multiplex_state is not None:
            if hasattr(self.multiplex_state, "mux_matrix") and _is_tensor(self.multiplex_state.mux_matrix):
                self.multiplex_state.mux_matrix = self.multiplex_state.mux_matrix.detach().to(dev_obj)
            if hasattr(self.multiplex_state, "demux_matrix") and _is_tensor(self.multiplex_state.demux_matrix):
                self.multiplex_state.demux_matrix = self.multiplex_state.demux_matrix.detach().to(dev_obj)
            if hasattr(self.multiplex_state, "device"):
                self.multiplex_state.device = dev_obj
        self.device = dev_str
        self.is_on_gpu = dev_str.startswith("cuda")

    def memory_bytes(self, *, cuda_only: bool = False) -> int:
        """统计当前会话占用的张量字节数（`cuda_only=True` 仅统计驻留显存）。"""
        return (
            estimate_tensor_bytes(self.output_dict, cuda_only=cuda_only)
            + estimate_tensor_bytes(self.multiplex_state, cuda_only=cuda_only)
        )

    def reset_tracking_state(self, *, reset_track_counter: bool = False) -> None:
        """清空当前记忆库与轨迹映射；`reset_track_counter=True` 时重置 `o{k}` 计数器。"""
        self.output_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.multiplex_state = None
        self.maskmem_pos_enc_cache = None
        self.track_num_to_idx.clear()
        self.idx_to_track_num.clear()
        self.track_labels.clear()
        self.track_scores.clear()
        self.track_last_geom.clear()
        # 重新绑定新列表，避免延迟清理时原地清空已返回给调用方的 instances 引用
        self.last_instances = []
        self.known_phrases.clear()
        self.frame_idx = -1
        self.initialized = False
        self.last_image_sha256 = ""
        if reset_track_counter:
            self.next_track_num = 1


class MultiplexSessionPool:
    """支持 60–120 并发的 GPU 热池 + CPU RAM 冷池 LRU 会话管理器。"""

    def __init__(
        self,
        *,
        max_sessions: int | None = None,
        max_gpu_hot_sessions: int | None = None,
        session_ttl_s: float = MULTIPLEX_DEFAULT_SESSION_TTL_S,
        gpu_device: str = "cuda",
    ) -> None:
        self.max_sessions = (
            resolve_pool_limit("NI_RUA_SAM31_MAX_SESSIONS", MULTIPLEX_DEFAULT_MAX_SESSIONS)
            if max_sessions is None
            else int(max_sessions)
        )
        self.max_gpu_hot_sessions = (
            resolve_pool_limit("NI_RUA_SAM31_MAX_HOT_SESSIONS", MULTIPLEX_DEFAULT_GPU_HOT_SESSIONS)
            if max_gpu_hot_sessions is None
            else int(max_gpu_hot_sessions)
        )
        self.session_ttl_s = float(session_ttl_s)
        self.gpu_device = str(gpu_device)
        self._lock = threading.RLock()
        self._sessions: collections.OrderedDict[str, MultiplexSession] = collections.OrderedDict()
        self._gpu_hot_lru: collections.OrderedDict[str, None] = collections.OrderedDict()
        self.swap_in_count = 0
        self.swap_out_count = 0

    @staticmethod
    def make_key(session_id: str, camera_id: str | None = None) -> str:
        sid = str(session_id).strip()
        cam = str(camera_id or "").strip()
        return f"{sid}::{cam}" if cam else sid

    def purge_expired(self, now: float | None = None) -> int:
        ts = time.time() if now is None else float(now)
        with self._lock:
            expired = [
                k
                for k, st in self._sessions.items()
                if st._active_ops == 0 and (ts - st.last_access > self.session_ttl_s)
            ]
            for k in expired:
                self._evict_unlocked(k)
            return len(expired)

    def _evict_unlocked(self, key: str) -> bool:
        self._gpu_hot_lru.pop(key, None)
        st = self._sessions.pop(key, None)
        if st is None:
            return False
        st.closed = True
        # 若仍有在途推理租约持有该会话，延迟至租约释放时清空张量，杜绝并发置空 multiplex_state
        if st._active_ops == 0:
            st.reset_tracking_state(reset_track_counter=False)
        return True

    def get(self, session_id: str, camera_id: str | None = None, *, now: float | None = None) -> MultiplexSession | None:
        """只读查询现有未过期会话（绝不分配、不插入、不触发驱逐或 LRU 变更）。"""
        ts = time.time() if now is None else float(now)
        key = self.make_key(session_id, camera_id)
        with self._lock:
            st = self._sessions.get(key)
            if st is None or st.closed or (ts - st.last_access > self.session_ttl_s):
                return None
            return st

    def _promote_or_demote_unlocked(self, key: str, st: MultiplexSession, *, promote_to_gpu: bool) -> None:
        if promote_to_gpu and self.max_gpu_hot_sessions > 0:
            if not st.is_on_gpu:
                if st.initialized:
                    self.swap_in_count += 1
                st.move_to_device(self.gpu_device)
            self._gpu_hot_lru.pop(key, None)
            self._gpu_hot_lru[key] = None
            if len(self._gpu_hot_lru) > self.max_gpu_hot_sessions:
                for cold_key in list(self._gpu_hot_lru.keys()):
                    if len(self._gpu_hot_lru) <= self.max_gpu_hot_sessions:
                        break
                    if cold_key == key:
                        continue
                    cold_st = self._sessions.get(cold_key)
                    if cold_st is None:
                        self._gpu_hot_lru.pop(cold_key, None)
                        continue
                    # 严禁将正在执行 GPU 推理的活跃会话换出至 CPU
                    if cold_st._active_ops > 0:
                        continue
                    self._gpu_hot_lru.pop(cold_key, None)
                    if cold_st.is_on_gpu:
                        cold_st.move_to_device("cpu")
                        self.swap_out_count += 1
        elif not promote_to_gpu or self.max_gpu_hot_sessions == 0:
            if st.is_on_gpu and st._active_ops == 0:
                st.move_to_device("cpu")
                self.swap_out_count += 1
            self._gpu_hot_lru.pop(key, None)

    def _acquire_existing_hot_unlocked(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        now: float | None = None,
        promote_to_gpu: bool = True,
        require_initialized: bool = False,
    ) -> MultiplexSession | None:
        ts = time.time() if now is None else float(now)
        key = self.make_key(session_id, camera_id)
        self.purge_expired(ts)
        st = self._sessions.get(key)
        if st is None or st.closed:
            return None
        if require_initialized and (not st.initialized or not st.track_num_to_idx):
            return None
        self._sessions.move_to_end(key)
        st.last_access = ts
        self._promote_or_demote_unlocked(key, st, promote_to_gpu=promote_to_gpu)
        return st

    def acquire_existing_hot(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        now: float | None = None,
        promote_to_gpu: bool = True,
        require_initialized: bool = False,
    ) -> MultiplexSession | None:
        """仅查询并热激活已存在的会话；不存在、已过期或未初始化时返回 `None`（零分配、零插入、零驱逐）。"""
        with self._lock:
            return self._acquire_existing_hot_unlocked(
                session_id,
                camera_id,
                now=now,
                promote_to_gpu=promote_to_gpu,
                require_initialized=require_initialized,
            )

    def _acquire_hot_unlocked(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        now: float | None = None,
        promote_to_gpu: bool = True,
    ) -> MultiplexSession:
        ts = time.time() if now is None else float(now)
        key = self.make_key(session_id, camera_id)
        self.purge_expired(ts)
        if key in self._sessions and not self._sessions[key].closed:
            self._sessions.move_to_end(key)
            st = self._sessions[key]
            st.last_access = ts
        else:
            if key in self._sessions:
                self._evict_unlocked(key)
            while len(self._sessions) >= self.max_sessions:
                victim = next((k for k, v in self._sessions.items() if v._active_ops == 0), None)
                if victim is None:
                    victim = next(iter(self._sessions))
                self._evict_unlocked(victim)
            st = MultiplexSession(
                session_key=key,
                base_session_id=str(session_id).strip(),
                camera_id=str(camera_id or "").strip(),
                created_at=ts,
                last_access=ts,
            )
            self._sessions[key] = st
        self._promote_or_demote_unlocked(key, st, promote_to_gpu=promote_to_gpu)
        return st

    def acquire_hot(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        now: float | None = None,
        promote_to_gpu: bool = True,
    ) -> MultiplexSession:
        """获取或创建会话，并在需要时从 CPU 冷池换入 GPU 热池（超限时按 LRU 换出冷会话）。"""
        with self._lock:
            return self._acquire_hot_unlocked(session_id, camera_id, now=now, promote_to_gpu=promote_to_gpu)

    @contextlib.contextmanager
    def use_existing_hot(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        now: float | None = None,
        promote_to_gpu: bool = True,
        require_initialized: bool = False,
    ):
        """在活跃推理期间持有会话租约，防止并发 `/session_close` 或 `/health` 过期清理中途置空 `multiplex_state`。"""
        with self._lock:
            st = self._acquire_existing_hot_unlocked(
                session_id,
                camera_id,
                now=now,
                promote_to_gpu=promote_to_gpu,
                require_initialized=require_initialized,
            )
            if st is not None:
                st._active_ops += 1
        if st is None:
            yield None
            return
        try:
            yield st
        finally:
            with self._lock:
                st._active_ops = max(0, st._active_ops - 1)
                if st.closed and st._active_ops == 0:
                    st.reset_tracking_state(reset_track_counter=False)

    @contextlib.contextmanager
    def use_hot(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        now: float | None = None,
        promote_to_gpu: bool = True,
    ):
        """获取/创建会话并持有活跃租约，确保初始化期间不被并发关闭或换出破坏状态一致性。"""
        with self._lock:
            st = self._acquire_hot_unlocked(session_id, camera_id, now=now, promote_to_gpu=promote_to_gpu)
            st._active_ops += 1
        try:
            yield st
        finally:
            with self._lock:
                st._active_ops = max(0, st._active_ops - 1)
                if st.closed and st._active_ops == 0:
                    st.reset_tracking_state(reset_track_counter=False)

    def evict_if_uninitialized(self, session: MultiplexSession) -> bool:
        """初始化中途失败时从池中摘除未完成初始化的残缺会话，避免污染后续请求。"""
        with self._lock:
            if not session.initialized and self._sessions.get(session.session_key) is session:
                return self._evict_unlocked(session.session_key)
            return False

    def reset_existing(
        self,
        session_id: str,
        camera_id: str | None = None,
        *,
        min_next_track_num: int | None = None,
        known_phrases: set[str] | None = None,
        last_image_sha256: str = "",
    ) -> int | None:
        """在池锁保护下安全重置已有会话；若存在在途租约则走延迟回收，绝不与并发 `/health` 或 `/session_close` 竞态。"""
        key = self.make_key(session_id, camera_id)
        with self._lock:
            st = self._sessions.get(key)
            if st is None or st.closed:
                return None
            if min_next_track_num is not None and int(min_next_track_num) > 1:
                st.reserve_track_num(int(min_next_track_num) - 1)
            next_num = st.next_track_num
            if st._active_ops > 0:
                self._evict_unlocked(key)
                return next_num
            self._gpu_hot_lru.pop(key, None)
            st.is_on_gpu = False
            st.device = "cpu"
            st.reset_tracking_state(reset_track_counter=False)
            if known_phrases is not None:
                st.known_phrases = set(known_phrases)
            st.last_image_sha256 = last_image_sha256
            return st.next_track_num

    def close_session(self, session_id: str, camera_id: str | None = None) -> bool:
        """关闭指定会话；未传 `camera_id` 时同步关闭该 `session_id` 下全部相机子会话。"""
        sid = str(session_id or "").strip()
        if not sid:
            return False
        with self._lock:
            if camera_id:
                return self._evict_unlocked(self.make_key(sid, camera_id))
            prefix = f"{sid}::"
            keys = [k for k in list(self._sessions.keys()) if k == sid or k.startswith(prefix)]
            for k in keys:
                self._evict_unlocked(k)
            return bool(keys)

    def offload_all_gpu_sessions(self) -> int:
        """紧急显存回收：将所有空闲 GPU 热会话统一换出至 CPU RAM。"""
        with self._lock:
            count = 0
            for key, st in list(self._sessions.items()):
                if st.is_on_gpu and st._active_ops == 0:
                    st.move_to_device("cpu")
                    self._gpu_hot_lru.pop(key, None)
                    self.swap_out_count += 1
                    count += 1
            return count

    def stats(self, now: float | None = None) -> dict[str, Any]:
        """返回池容量与显存监控指标（供 `/health` 暴露）。"""
        with self._lock:
            self.purge_expired(now)
            hot = sum(1 for st in self._sessions.values() if st.is_on_gpu)
            cold = len(self._sessions) - hot
            gpu_mb = sum(st.memory_bytes(cuda_only=True) for st in self._sessions.values()) / float(2**20)
            total_mb = sum(st.memory_bytes(cuda_only=False) for st in self._sessions.values()) / float(2**20)
            return dict(
                active_sessions=len(self._sessions),
                gpu_hot_sessions=hot,
                cpu_cold_sessions=cold,
                max_sessions=self.max_sessions,
                max_gpu_hot_sessions=self.max_gpu_hot_sessions,
                session_ttl_s=self.session_ttl_s,
                sessions_gpu_mb=round(gpu_mb, 2),
                sessions_total_mb=round(total_mb, 2),
                swap_in_count=self.swap_in_count,
                swap_out_count=self.swap_out_count,
            )


class PriorityWorkQueue:
    """单 GPU 工作线程三级优先级调度队列（终态帧 > 初始化帧 > 中间过程帧），中间帧支持 Latest-Frame-Wins 合并。"""

    def __init__(self, *, max_pending: int = 256, worker_lock: threading.Lock | None = None) -> None:
        self._max_pending = int(max_pending)
        self._worker_lock = worker_lock
        self._cond = threading.Condition()
        self._heap: list[tuple[int, int, dict[str, Any]]] = []
        self._seq = 0
        self._closed = False
        self._pending_progress_by_key: dict[str, dict[str, Any]] = {}
        self._worker: threading.Thread | None = None

    def ensure_started(self) -> None:
        with self._cond:
            if self._worker is None or not self._worker.is_alive():
                self._closed = False
                self._worker = threading.Thread(target=self._run_loop, name="sam31-priority-gpu", daemon=True)
                self._worker.start()

    def depth(self) -> int:
        with self._cond:
            return sum(1 for _, _, job in self._heap if not job["superseded"])

    def submit(
        self,
        fn: Callable[[], Any],
        *,
        priority: int = PRIORITY_INIT,
        coalesce_key: str | None = None,
        timeout_s: float = 60.0,
    ) -> Any:
        """提交推理作业并阻塞等待当前请求完成；中间帧同 `coalesce_key` 自动丢旧保新。"""
        self.ensure_started()
        done = threading.Event()
        job: dict[str, Any] = {
            "fn": fn,
            "priority": int(priority),
            "coalesce_key": coalesce_key,
            "done": done,
            "superseded": False,
            "result": None,
            "error": None,
        }
        with self._cond:
            if self._closed:
                raise RuntimeError("priority_queue_closed")
            if priority == PRIORITY_PROGRESS and coalesce_key:
                prev = self._pending_progress_by_key.get(coalesce_key)
                if prev is not None and not prev["superseded"]:
                    prev["superseded"] = True
                    prev["result"] = {"status": "ok", "skipped": True, "reason": "superseded_by_newer_frame"}
                    prev["done"].set()
                self._pending_progress_by_key[coalesce_key] = job
            active_depth = sum(1 for _, _, item in self._heap if not item["superseded"])
            if active_depth >= self._max_pending:
                raise TimeoutError("sam31_priority_queue_full")
            self._seq += 1
            heapq.heappush(self._heap, (int(priority), self._seq, job))
            self._cond.notify()

        if not done.wait(timeout=max(0.05, float(timeout_s))):
            with self._cond:
                job["superseded"] = True
                if priority == PRIORITY_PROGRESS and coalesce_key and self._pending_progress_by_key.get(coalesce_key) is job:
                    self._pending_progress_by_key.pop(coalesce_key, None)
            raise TimeoutError("sam31_priority_queue_timeout")
        if job["error"] is not None:
            raise job["error"]
        return job["result"]

    def _run_loop(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait(timeout=0.05)
                if self._closed and not self._heap:
                    return
                _, _, job = heapq.heappop(self._heap)
                if job["superseded"]:
                    continue
                ckey = job["coalesce_key"]
                if job["priority"] == PRIORITY_PROGRESS and ckey and self._pending_progress_by_key.get(ckey) is job:
                    self._pending_progress_by_key.pop(ckey, None)

            try:
                if self._worker_lock is not None:
                    with self._worker_lock:
                        job["result"] = job["fn"]()
                else:
                    job["result"] = job["fn"]()
            except BaseException as exc:
                job["error"] = exc
            finally:
                job["done"].set()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.0)


# -------------------- 原生 PyTorch Multiplex 模型装载与执行封装 --------------------


def load_multiplex_bundle(
    ckpt_path: str,
    *,
    device: str = "cuda",
    use_fa3: bool = False,
    use_rope_real: bool = False,
    compile_model: bool = False,
) -> dict[str, Any]:
    """完整加载 `sam3.1_multiplex.pt` 原生检测器与 Multiplex 视频追踪器，并执行非 RoPE 缺失键 == 0 硬门禁。"""
    if torch is None:
        raise MultiplexWeightError("torch_unavailable_for_sam31_multiplex")
    import sam3
    from sam3.model.sam3_multiplex_detector import Sam3MultiplexDetector
    from sam3.model.vl_combiner import SAM3VLBackboneTri
    from sam3.model_builder import (
        _create_dot_product_scoring,
        _create_geometry_encoder,
        _create_multiplex_tri_backbone,
        _create_sam3_transformer,
        _create_segmentation_head,
        _create_text_encoder,
        build_sam3_multiplex_video_model,
    )

    bpe_path = os.path.join(os.path.dirname(sam3.__file__), "assets", "bpe_simple_vocab_16e6.txt.gz")

    # 1. 构建原生 Multiplex 视频追踪器（剔除多余的视觉骨干副本，共享 detector.backbone）
    tracker_model = build_sam3_multiplex_video_model(
        checkpoint_path=None,
        load_from_HF=False,
        multiplex_count=MULTIPLEX_BUCKET_CAPACITY,
        use_fa3=use_fa3,
        use_rope_real=use_rope_real,
        strict_state_dict_loading=False,
        device="cpu",
        compile=False,
    )
    del tracker_model.backbone
    tracker_model.backbone = None

    # 2. 构建共享 TriHead 骨干与文本接地检测器
    tri_neck = _create_multiplex_tri_backbone(compile_mode=None, use_fa3=use_fa3, use_rope_real=use_rope_real)
    text_encoder = _create_text_encoder(bpe_path)
    vl_backbone = SAM3VLBackboneTri(scalp=0, visual=tri_neck, text=text_encoder)
    detector = Sam3MultiplexDetector(
        num_feature_levels=1,
        backbone=vl_backbone,
        transformer=_create_sam3_transformer(use_fa3=use_fa3),
        segmentation_head=_create_segmentation_head(use_fa3=use_fa3),
        semantic_segmentation_head=None,
        input_geometry_encoder=_create_geometry_encoder(),
        use_early_fusion=True,
        use_dot_prod_scoring=True,
        dot_prod_scoring=_create_dot_product_scoring(),
        supervise_joint_box_scores=True,
        is_multiplex=True,
    )

    # 3. 通过轻容器原样对齐官方 checkpoint 命名空间 (`detector.*` 与 `tracker.model.*`)
    class _Holder(torch.nn.Module):
        def __init__(self, det, trk):
            super().__init__()
            self.detector = det
            self.tracker = torch.nn.Module()
            self.tracker.model = trk

    holder = _Holder(detector, tracker_model)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "model" in ck and isinstance(ck["model"], dict):
        ck = ck["model"]
    if any(k.startswith("sam3_model.") or k.startswith("sam2_predictor.") for k in ck):
        remapped = {}
        for k, v in ck.items():
            if k.startswith("sam3_model."):
                remapped["detector." + k[len("sam3_model.") :]] = v
            elif k.startswith("sam2_predictor."):
                remapped["tracker." + k[len("sam2_predictor.") :]] = v
            else:
                remapped[k] = v
        ck = remapped

    res = holder.load_state_dict(ck, strict=False)
    missing_non_rope = [k for k in res.missing_keys if "freqs_cis" not in k]
    load_stats = dict(
        ckpt=os.path.basename(ckpt_path),
        multiplex_enabled=True,
        n_ckpt_keys=len(ck),
        n_loaded_keys=len(ck) - len(res.unexpected_keys),
        missing=len(res.missing_keys),
        unexpected=len(res.unexpected_keys),
        missing_non_rope=len(missing_non_rope),
        missing_sample=missing_non_rope[:8],
        unexpected_sample=list(res.unexpected_keys)[:8],
    )
    del ck
    # 硬门禁：非 RoPE 缺失键必须严格为 0，否则立即报错
    verify_multiplex_load_stats(load_stats)

    detector.to(device=device).eval()
    tracker_model.to(device=device).eval()
    if compile_model and hasattr(tracker_model, "_compile_all_components"):
        tracker_model._compile_all_components()

    return dict(
        detector=detector,
        tracker=tracker_model,
        load_stats=load_stats,
        device=device,
    )


class NativeMultiplexEngine:
    """原生 SAM 3.1 Multiplex 单帧流式引擎（直调 TriHead `forward_image` + `track_step`）。"""

    def __init__(self, *, detector: Any, tracker: Any, device: str = "cuda", resolution: int = 1008) -> None:
        self.detector = detector
        self.tracker = tracker
        self.device = str(device)
        self.resolution = int(resolution)
        self._text_cache: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self._text_cache_cap = 256
        self._active_feat_hw: tuple[int, int] | None = None
        self._find_stage_cache: dict[int, Any] = {}

        if torch is not None:
            from torchvision.transforms import v2

            self._transform = v2.Compose(
                [
                    v2.ToDtype(torch.uint8, scale=True),
                    v2.Resize(size=(self.resolution, self.resolution)),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )
            self._find_stage = self._get_find_stage(1)
            self._install_zero_sync_rpb_wrapper()
        else:
            self._transform = None
            self._find_stage = None

    def _get_find_stage(self, num_prompts: int) -> Any:
        """按短语批大小缓存 `FindStage` 索引张量，避免每帧重复构造小型 GPU 张量。"""
        n = int(num_prompts)
        cached = self._find_stage_cache.get(n)
        if cached is not None:
            return cached
        from sam3.model.data_misc import FindStage

        fs = FindStage(
            img_ids=torch.zeros(n, device=self.device, dtype=torch.long),
            text_ids=torch.arange(n, device=self.device, dtype=torch.long),
            input_boxes=None,
            input_boxes_mask=None,
            input_boxes_label=None,
            input_points=None,
            input_points_mask=None,
        )
        self._find_stage_cache[n] = fs
        return fs

    def _install_zero_sync_rpb_wrapper(self) -> None:
        """包装解码器 `_get_rpb_matrix`：传入精确 Python 整型 `(H, W)`，消除 6 层共 42 次隐式 CUDA→CPU 同步停顿。"""
        dec = getattr(getattr(self.detector, "transformer", None), "decoder", None)
        orig_rpb = getattr(dec, "_get_rpb_matrix", None)
        if dec is None or orig_rpb is None or getattr(orig_rpb, "_ni_rua_zero_sync", False):
            return
        engine = self

        def _zero_sync_rpb(reference_boxes: Any, feat_size: Any) -> Any:
            if (
                torch is not None
                and isinstance(feat_size, tuple)
                and len(feat_size) == 2
                and isinstance(feat_size[0], torch.Tensor)
            ):
                active_hw = engine._active_feat_hw
                if active_hw is not None:
                    return orig_rpb(reference_boxes, active_hw)
                return orig_rpb(reference_boxes, (int(feat_size[0].item()), int(feat_size[1].item())))
            return orig_rpb(reference_boxes, feat_size)

        _zero_sync_rpb._ni_rua_zero_sync = True  # type: ignore[attr-defined]
        dec._get_rpb_matrix = _zero_sync_rpb

    def _preprocess_image(self, img_pil: Any) -> Any:
        from torchvision.transforms import v2

        tensor = v2.functional.to_image(img_pil).to(self.device)
        return self._transform(tensor).unsqueeze(0)

    def extract_trihead(
        self,
        img_pil: Any,
        *,
        need_sam3: bool = True,
        need_interactive: bool = True,
        need_propagation: bool = True,
    ) -> dict[str, Any]:
        """单次 TriHead 视觉骨干前向，按需产出检测、交互与传播三路特征并投影 `conv_s0/conv_s1`。"""
        from sam3.model.data_misc import NestedTensor

        img_tensor = self._preprocess_image(img_pil)
        raw = self.detector.backbone.forward_image(
            img_tensor,
            need_sam3_out=need_sam3,
            need_interactive_out=need_interactive,
            need_propagation_out=need_propagation,
        )

        # 投影交互与传播两路高分辨率 FPN（0.09 ms）
        prep_input: dict[str, Any] = {}
        if need_interactive and "interactive" in raw:
            inte = raw["interactive"]
            fpn_i = list(inte["backbone_fpn"])
            dec_i = self.tracker.interactive_sam_mask_decoder
            t0 = dec_i.conv_s0(fpn_i[0].tensors if hasattr(fpn_i[0], "tensors") else fpn_i[0])
            t1 = dec_i.conv_s1(fpn_i[1].tensors if hasattr(fpn_i[1], "tensors") else fpn_i[1])
            t2 = fpn_i[2].tensors if hasattr(fpn_i[2], "tensors") else fpn_i[2]
            prep_input["interactive"] = {
                "vision_features": t2,
                "vision_mask": None,
                "vision_pos_enc": inte["vision_pos_enc"],
                "backbone_fpn": [NestedTensor(t0, None), NestedTensor(t1, None), NestedTensor(t2, None)],
            }

        if need_propagation and "sam2_backbone_out" in raw:
            prop = raw["sam2_backbone_out"]
            fpn_p = list(prop["backbone_fpn"])
            dec_p = self.tracker.sam_mask_decoder
            p0 = dec_p.conv_s0(fpn_p[0].tensors if hasattr(fpn_p[0], "tensors") else fpn_p[0])
            p1 = dec_p.conv_s1(fpn_p[1].tensors if hasattr(fpn_p[1], "tensors") else fpn_p[1])
            p2 = fpn_p[2].tensors if hasattr(fpn_p[2], "tensors") else fpn_p[2]
            prep_input["sam2_backbone_out"] = {
                "vision_features": p2,
                "vision_mask": None,
                "vision_pos_enc": prop["vision_pos_enc"],
                "backbone_fpn": [NestedTensor(p0, None), NestedTensor(p1, None), NestedTensor(p2, None)],
            }

        tracker_feats = self.tracker._prepare_backbone_features(prep_input) if prep_input else {}
        sam3_out = None
        if need_sam3 and "backbone_fpn" in raw:
            # 统一解包 NestedTensor -> Tensor，兼容 Sam3Image.forward_grounding
            fpn_s = [x.tensors if hasattr(x, "tensors") else x for x in raw["backbone_fpn"]]
            sam3_out = {
                "vision_features": raw["vision_features"],
                "vision_mask": raw.get("vision_mask"),
                "vision_pos_enc": list(raw["vision_pos_enc"]),
                "backbone_fpn": fpn_s,
            }

        return {
            "image_tensor": img_tensor,
            "sam3": sam3_out,
            "interactive": tracker_feats.get("interactive"),
            "propagation": tracker_feats.get("sam2_backbone_out"),
        }

    def _encode_text_cached(self, phrase: str) -> dict[str, Any]:
        if phrase in self._text_cache:
            self._text_cache.move_to_end(phrase)
            return self._text_cache[phrase]
        out = self.detector.backbone.forward_text([phrase], device=self.device)
        self._text_cache[phrase] = out
        while len(self._text_cache) > self._text_cache_cap:
            self._text_cache.popitem(last=False)
        return out

    @staticmethod
    def _sam3_active_feat_hw(sam3_out: dict[str, Any]) -> tuple[int, int] | None:
        fpn = sam3_out.get("backbone_fpn")
        if isinstance(fpn, (list, tuple)) and fpn:
            last = fpn[-1]
            shape = getattr(last, "shape", None)
            if shape is not None and len(shape) >= 2:
                return (int(shape[-2]), int(shape[-1]))
        vf = sam3_out.get("vision_features")
        shape = getattr(vf, "shape", None)
        if shape is not None and len(shape) >= 2:
            return (int(shape[-2]), int(shape[-1]))
        return None

    def _run_grounding_chunk(
        self,
        sam3_out: dict[str, Any],
        phrases: list[str],
    ) -> dict[str, Any]:
        """在共享 TriHead `sam3` 视觉特征上对 1..C 个短语执行单次批处理文本接地。"""
        n_p = len(phrases)
        bb = {
            **sam3_out,
            "vision_pos_enc": list(sam3_out["vision_pos_enc"]),
            "backbone_fpn": list(sam3_out["backbone_fpn"]),
        }
        if n_p == 1:
            bb.update(self._encode_text_cached(phrases[0]))
            find_stage = self._find_stage if self._find_stage is not None else self._get_find_stage(1)
            geo_prompt = self.detector._get_dummy_prompt()
        else:
            txt_list = [self._encode_text_cached(p) for p in phrases]
            bat_txt: dict[str, Any] = {}
            for k, v0 in txt_list[0].items():
                if torch is not None and torch.is_tensor(v0):
                    # language_mask 为 [B, L]（沿 dim=0 拼接），其余特征为 [L, B, D]（沿 dim=1 拼接）
                    cat_dim = 0 if k == "language_mask" else 1
                    bat_txt[k] = torch.cat([t[k] for t in txt_list], dim=cat_dim)
                else:
                    bat_txt[k] = v0
            bb.update(bat_txt)
            find_stage = self._get_find_stage(n_p)
            geo_prompt = self.detector._get_dummy_prompt(num_prompts=n_p)

        self._active_feat_hw = self._sam3_active_feat_hw(sam3_out)
        try:
            return self.detector.forward_grounding(
                backbone_out=bb,
                find_input=find_stage,
                geometric_prompt=geo_prompt,
                find_target=None,
            )
        finally:
            self._active_feat_hw = None

    @staticmethod
    def _postprocess_filtered_chunk(
        outputs: dict[str, Any],
        *,
        n_prompts: int,
        H: int,
        W: int,
        threshold: float | None,
        max_instances: int | None,
    ) -> list[dict[str, Any]]:
        """先按阈值与上限筛选保留索引，再在 GPU 上仅对保留掩码执行双线性上采样与 `> 0.0` 二值化回传 CPU。"""
        from sam3.model import box_ops
        from sam3.model.data_misc import interpolate

        out_probs = (outputs["pred_logits"].sigmoid() * outputs["presence_logit_dec"].sigmoid().unsqueeze(1)).squeeze(-1)
        probs_2d = out_probs.detach().float().reshape(n_prompts, -1)
        scores_all_np = probs_2d.cpu().numpy()  # 仅 n_prompts * Q * 4B（典型 <10 KB）

        pred_boxes = outputs["pred_boxes"].detach().float().reshape(n_prompts, -1, 4)
        pred_masks = outputs["pred_masks"]  # [B, Q, h, w] 或单短语 [Q, 1, h, w]
        if pred_masks.ndim == 4 and n_prompts == 1 and pred_masks.shape[1] == 1 and pred_masks.shape[0] == scores_all_np.shape[1]:
            pred_masks = pred_masks.squeeze(1).unsqueeze(0)  # -> [1, Q, h, w]

        cap = None if max_instances is None else max(0, int(max_instances))
        per_prompt_keep: list[np.ndarray] = []
        gather_p: list[int] = []
        gather_q: list[int] = []
        for pi in range(n_prompts):
            sc = scores_all_np[pi]
            if threshold is None and cap is None:
                keep_idx = np.arange(len(sc), dtype=np.int64)
            else:
                order = np.argsort(-sc, kind="stable")
                if threshold is not None:
                    thr_f = float(threshold)
                    order = order[sc[order] >= thr_f]
                if cap is not None:
                    order = order[:cap]
                keep_idx = order.astype(np.int64, copy=False)
            per_prompt_keep.append(keep_idx)
            if len(keep_idx):
                gather_p.extend([pi] * len(keep_idx))
                gather_q.extend(keep_idx.tolist())

        if gather_p:
            dev = pred_masks.device
            p_idx_t = torch.tensor(gather_p, device=dev, dtype=torch.long)
            q_idx_t = torch.tensor(gather_q, device=dev, dtype=torch.long)
            sel_masks = pred_masks[p_idx_t, q_idx_t].unsqueeze(1).float()  # [K_total, 1, h, w]
            masks_up = interpolate(sel_masks, (H, W), mode="bilinear", align_corners=False)
            # GPU 侧直接按 logit > 0.0 二值化为 bool（等价 sigmoid > 0.5），单次紧凑 D2H 回传且免冗余 astype 拷贝
            all_masks_bool = (masks_up.squeeze(1) > 0.0).cpu().numpy()

            sel_boxes_cxcywh = pred_boxes[p_idx_t, q_idx_t]
            sel_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(sel_boxes_cxcywh)
            scale = torch.tensor([W, H, W, H], dtype=sel_boxes_xyxy.dtype, device=sel_boxes_xyxy.device)
            all_boxes_np = (sel_boxes_xyxy * scale).cpu().numpy()
        else:
            all_masks_bool = np.zeros((0, H, W), dtype=bool)
            all_boxes_np = np.zeros((0, 4), dtype=np.float32)

        results: list[dict[str, Any]] = []
        offset = 0
        for pi in range(n_prompts):
            sc_full = scores_all_np[pi]
            keep_idx = per_prompt_keep[pi]
            k = len(keep_idx)
            n_scored = int(len(sc_full))
            n_above_0_3 = int((sc_full >= 0.3).sum()) if n_scored else 0
            max_sc = round(float(np.max(sc_full)), 4) if n_scored else None
            results.append(
                dict(
                    scores=sc_full[keep_idx] if k else np.zeros((0,), dtype=np.float32),
                    boxes_xyxy=all_boxes_np[offset : offset + k] if k else np.zeros((0, 4), dtype=np.float32),
                    masks_bool=all_masks_bool[offset : offset + k] if k else np.zeros((0, H, W), dtype=bool),
                    n_scored=n_scored,
                    n_above_0_3=n_above_0_3,
                    max_score=max_sc,
                )
            )
            offset += k
        return results

    def detect_phrase(
        self,
        trihead: dict[str, Any],
        phrase: str,
        *,
        H: int,
        W: int,
        threshold: float | None = None,
        max_instances: int | None = None,
    ) -> dict[str, Any]:
        """在共享 TriHead `sam3` 特征上执行单短语文本接地；传入 `threshold`/`max_instances` 时在 GPU 侧先过滤再上采样回传。"""
        sam3_out = trihead.get("sam3")
        if sam3_out is None:
            raise RuntimeError("trihead_missing_sam3_features")
        outputs = self._run_grounding_chunk(sam3_out, [phrase])
        return self._postprocess_filtered_chunk(
            outputs,
            n_prompts=1,
            H=H,
            W=W,
            threshold=threshold,
            max_instances=max_instances,
        )[0]

    def detect_phrases_batch(
        self,
        trihead: dict[str, Any],
        phrases: list[str],
        *,
        H: int,
        W: int,
        threshold: float | None = None,
        max_instances: int | None = None,
        chunk_size: int = 8,
    ) -> list[dict[str, Any]]:
        """在共享 TriHead `sam3` 特征上分块批处理多个短语文本接地，分摊主机调度开销并在 GPU 侧先过滤再上采样回传。"""
        if not phrases:
            return []
        sam3_out = trihead.get("sam3")
        if sam3_out is None:
            raise RuntimeError("trihead_missing_sam3_features")
        if len(phrases) == 1:
            return [
                self.detect_phrase(
                    trihead,
                    phrases[0],
                    H=H,
                    W=W,
                    threshold=threshold,
                    max_instances=max_instances,
                )
            ]
        c_size = max(1, int(chunk_size))
        out: list[dict[str, Any]] = []
        for st in range(0, len(phrases), c_size):
            chunk = phrases[st : st + c_size]
            outputs = self._run_grounding_chunk(sam3_out, chunk)
            out.extend(
                self._postprocess_filtered_chunk(
                    outputs,
                    n_prompts=len(chunk),
                    H=H,
                    W=W,
                    threshold=threshold,
                    max_instances=max_instances,
                )
            )
        return out

    def predict_points_interactive(
        self,
        trihead: dict[str, Any],
        points_xy: np.ndarray,
        point_labels: np.ndarray,
        *,
        H: int,
        W: int,
        multimask_output: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """复用原生追踪器的交互头 (`interactive_sam_prompt_encoder/mask_decoder`) 执行点提示分割。"""
        inte = trihead.get("interactive")
        if inte is None:
            raise RuntimeError("trihead_missing_interactive_features")
        pix_feat = self.tracker._get_interactive_pix_mem(inte["vision_feats"], inte["feat_sizes"])
        high_res = [
            x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
            for x, s in zip(inte["vision_feats"][:-1], inte["feat_sizes"][:-1])
        ]
        # 坐标缩放到模型内部 1008×1008 分辨率
        pts = np.asarray(points_xy, dtype=np.float32).reshape(1, -1, 2).copy()
        pts[..., 0] = pts[..., 0] * (float(self.resolution) / max(float(W), 1.0))
        pts[..., 1] = pts[..., 1] * (float(self.resolution) / max(float(H), 1.0))
        lbls = np.asarray(point_labels, dtype=np.int32).reshape(1, -1)

        coords_t = torch.as_tensor(pts, device=self.device, dtype=torch.float32)
        labels_t = torch.as_tensor(lbls, device=self.device, dtype=torch.int32)
        sparse_emb, dense_emb = self.tracker.interactive_sam_prompt_encoder(
            points=(coords_t, labels_t), boxes=None, masks=None
        )
        image_pe = self.tracker.interactive_sam_prompt_encoder.get_dense_pe()
        low_res_multi, ious, _, _ = self.tracker.interactive_sam_mask_decoder(
            image_embeddings=pix_feat,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=dense_emb,
            multimask_output=multimask_output,
            repeat_image=True,
            high_res_features=high_res,
        )
        up = F.interpolate(low_res_multi.float(), size=(H, W), mode="bilinear", align_corners=False)
        masks_bool = (up[0] > 0.0).detach().cpu().numpy().astype(bool)
        ious_np = ious[0].detach().float().cpu().numpy().astype(np.float64)
        return masks_bool, ious_np

    def _masks_to_input_tensor(self, masks_bool: list[np.ndarray]) -> Any:
        """将原始分辨率 bool 掩码列表缩放至模型 `input_mask_size` (`[N, 1, S, S]` float32)。"""
        size = int(getattr(self.tracker, "input_mask_size", self.resolution))
        arr = np.stack([np.asarray(m, dtype=np.float32) for m in masks_bool], axis=0)
        t = torch.from_numpy(arr).unsqueeze(1).to(device=self.device, dtype=torch.float32)
        if t.shape[-2:] != (size, size):
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
            t = (t > 0.5).float()
        return t

    def _extract_frame_masks_and_logits(
        self,
        stage_out: dict[str, Any],
        *,
        H: int,
        W: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """从 `StageOutput` 提取原始图像分辨率布尔掩码 `[N, H, W]` 与原生 `object_score_logits` `[N]`。"""
        masks_src = stage_out.get("pred_masks_high_res")
        if masks_src is None:
            masks_src = stage_out["pred_masks"]
        masks_up = F.interpolate(masks_src.detach().float(), size=(H, W), mode="bilinear", align_corners=False)
        masks_bool = (masks_up.squeeze(1) > 0.0).cpu().numpy().astype(bool)
        logits = stage_out["object_score_logits"].detach().float().cpu().numpy().reshape(-1)
        return masks_bool, logits

    def init_session_masks(
        self,
        session: MultiplexSession,
        trihead: dict[str, Any],
        masks_bool: list[np.ndarray],
        track_nums: list[int],
        *,
        H: int,
        W: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Turn-0 首帧 `mask_as_output` 初始化，写入条件帧记忆库并立即裁剪高分掩码。"""
        n_obj = len(masks_bool)
        mask_tensor = self._masks_to_input_tensor(masks_bool)
        m_state = self.tracker.multiplex_controller.get_state(
            num_valid_entries=n_obj,
            device=(torch.device(self.device) if torch is not None else self.device),
            dtype=(torch.float32 if torch is not None else np.float32),
            random=False,
            object_ids=list(track_nums),
        )
        session.reset_tracking_state(reset_track_counter=False)
        session.frame_idx = 0
        session.image_hw = (H, W)
        session.multiplex_state = m_state
        session.device = self.device
        session.is_on_gpu = self.device.startswith("cuda")
        for idx, tid in enumerate(track_nums):
            session.reserve_track_num(tid)
            session.track_num_to_idx[tid] = idx
            session.idx_to_track_num[idx] = tid

        try:
            current_out = self.tracker.track_step(
                frame_idx=0,
                is_init_cond_frame=True,
                backbone_features_interactive=trihead["interactive"],
                backbone_features_propagation=trihead["propagation"],
                image=trihead["image_tensor"],
                point_inputs=None,
                mask_inputs=mask_tensor,
                gt_masks=None,
                frames_to_add_correction_pt=[],
                output_dict=session.output_dict,
                num_frames=1,
                track_in_reverse=False,
                run_mem_encoder=True,
                multiplex_state=m_state,
            )
            out_masks, out_logits = self._extract_frame_masks_and_logits(current_out, H=H, W=W)
            pruned, session.maskmem_pos_enc_cache = prune_stage_output_for_memory(
                current_out, maskmem_pos_enc_cache=session.maskmem_pos_enc_cache
            )
            session.output_dict["cond_frame_outputs"][0] = pruned
            trim_output_dict_window(session.output_dict)
            session.initialized = True
            return out_masks, out_logits
        except BaseException:
            # 首帧初始化失败必须原子回滚，杜绝半初始化状态残留在会话池中
            session.reset_tracking_state(reset_track_counter=False)
            raise

    def propagate_step(
        self,
        session: MultiplexSession,
        trihead: dict[str, Any],
        *,
        H: int,
        W: int,
        new_masks: list[np.ndarray] | None = None,
        new_track_nums: list[int] | None = None,
        recondition_masks: list[np.ndarray] | None = None,
        recondition_track_nums: list[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """执行单帧 `track_step` 传播，按需同帧动态新增目标或重锚定条件掩码，并强制裁剪历史高分掩码。"""
        m_state = session.multiplex_state
        if session.closed or not session.initialized or m_state is None or not session.track_num_to_idx:
            raise ValueError("session_not_initialized")
        next_idx = session.frame_idx + 1
        has_new = bool(new_masks and new_track_nums)
        has_recond = bool(recondition_masks and recondition_track_nums)
        need_modify = has_new or has_recond

        # 先对已有目标执行 O(1) Multiplex 传播
        current_out, aux_out = self.tracker._track_step_aux(
            frame_idx=next_idx,
            is_init_cond_frame=False,
            backbone_features_interactive=trihead.get("interactive"),
            backbone_features_propagation=trihead["propagation"],
            image=trihead["image_tensor"],
            point_inputs=None,
            mask_inputs=None,
            gt_masks=None,
            frames_to_add_correction_pt=[],
            output_dict=session.output_dict,
            num_frames=next_idx + 1,
            track_in_reverse=False,
            run_mem_encoder=not need_modify,
            multiplex_state=m_state,
            need_aux_output=need_modify,
        )

        # 可选：同帧覆写已有目标条件掩码（reanchor）
        if has_recond:
            assert recondition_masks is not None and recondition_track_nums is not None
            recond_idxs = [session.track_num_to_idx[t] for t in recondition_track_nums if t in session.track_num_to_idx]
            recond_ids = [t for t in recondition_track_nums if t in session.track_num_to_idx]
            recond_ms = [m for m, t in zip(recondition_masks, recondition_track_nums) if t in session.track_num_to_idx]
            if recond_idxs:
                self.tracker.recondition_masks_in_existing_state(
                    interactive_pix_feat=aux_out["interactive_pix_feat"],
                    interactive_high_res_features=aux_out["interactive_high_res_features"],
                    propagation_vision_feats=aux_out["propagation_vision_feats"],
                    propagation_feat_sizes=aux_out["propagation_feat_sizes"],
                    new_masks=self._masks_to_input_tensor(recond_ms),
                    obj_idxs_in_mask=recond_idxs,
                    obj_ids_in_mask=recond_ids,
                    prev_output=current_out,
                    multiplex_state=m_state,
                    add_mask_to_memory=not has_new,
                )

        # 可选：同帧动态追加新目标（不重置既有 ID，自动按需扩桶）
        if has_new:
            assert new_masks is not None and new_track_nums is not None
            start_obj_idx = int(m_state.total_valid_entries)
            new_idxs = list(range(start_obj_idx, start_obj_idx + len(new_masks)))
            allow_buckets = int(m_state.available_slots) < len(new_masks)
            self.tracker.add_new_masks_to_existing_state(
                interactive_pix_feat=aux_out["interactive_pix_feat"],
                interactive_high_res_features=aux_out["interactive_high_res_features"],
                propagation_vision_feats=aux_out["propagation_vision_feats"],
                propagation_feat_sizes=aux_out["propagation_feat_sizes"],
                new_masks=self._masks_to_input_tensor(new_masks),
                obj_idxs_in_mask=new_idxs,
                obj_ids_in_mask=list(new_track_nums),
                prev_output=current_out,
                multiplex_state=m_state,
                add_mask_to_memory=True,
                allow_new_buckets=allow_buckets,
            )
            for idx, tid in zip(new_idxs, new_track_nums):
                session.reserve_track_num(tid)
                session.track_num_to_idx[tid] = idx
                session.idx_to_track_num[idx] = tid
        elif has_recond and current_out.get("maskmem_features") is None:
            # 重锚列表全部未命中现有目标时补跑记忆编码
            mm_f, mm_p = self.tracker._encode_new_memory(
                image=trihead["image_tensor"],
                current_vision_feats=aux_out["propagation_vision_feats"],
                feat_sizes=aux_out["propagation_feat_sizes"],
                pred_masks_high_res=current_out["pred_masks_high_res"],
                object_score_logits=current_out["object_score_logits"],
                is_mask_from_pts=False,
                conditioning_objects=current_out["conditioning_objects"],
                multiplex_state=m_state,
            )
            current_out["maskmem_features"] = mm_f
            current_out["maskmem_pos_enc"] = mm_p

        out_masks, out_logits = self._extract_frame_masks_and_logits(current_out, H=H, W=W)
        pruned, session.maskmem_pos_enc_cache = prune_stage_output_for_memory(
            current_out, maskmem_pos_enc_cache=session.maskmem_pos_enc_cache
        )
        storage_key = "cond_frame_outputs" if need_modify else "non_cond_frame_outputs"
        session.output_dict[storage_key][next_idx] = pruned
        trim_output_dict_window(session.output_dict)
        session.frame_idx = next_idx
        session.image_hw = (H, W)
        return out_masks, out_logits


# -------------------- 高层流式会话协调器（可直接对接 HTTP 服务与单测桩） --------------------


def _sigmoid_scalar(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-min(logit, 40.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -40.0))
    return z / (1.0 + z)


def _mask_bbox_and_area(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    """快速提取掩码面积与像素包围盒 `(area, x0, y0, x1, y1)`，用于 IoU 零交集快速剪枝。"""
    m = np.asarray(mask, dtype=bool)
    cols = np.flatnonzero(m.any(axis=0))
    if cols.size == 0:
        return 0, 0, 0, -1, -1
    rows = np.flatnonzero(m.any(axis=1))
    return int(m.sum()), int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])


def _dedup_detections(
    raw_dets: list[dict[str, Any]],
    *,
    dedup_iou: float = 0.5,
) -> list[dict[str, Any]]:
    """合并同帧跨短语重复检测（具名短语优先，保留全部匹配标签）。"""
    ordered = sorted(raw_dets, key=lambda d: (bool(d.get("is_generic")), -float(d.get("score", 0.0))))
    merged: list[dict[str, Any]] = []
    merged_geom: list[tuple[int, int, int, int, int]] = []
    for d in ordered:
        d_mask = np.asarray(d["mask"], dtype=bool)
        d_geom = _mask_bbox_and_area(d_mask)
        d_area, dx0, dy0, dx1, dy1 = d_geom
        dup_idx, best_j = None, 0.0
        for idx_m, mc in enumerate(merged):
            m_area, mx0, my0, mx1, my1 = merged_geom[idx_m]
            if d_area == 0 or m_area == 0 or dx1 < mx0 or mx1 < dx0 or dy1 < my0 or my1 < dy0:
                continue
            # 仅对两掩码交集包围盒切片做与运算，利用 |A|+|B|-|A∩B| 免去全图并集分配
            ix0, iy0 = max(dx0, mx0), max(dy0, my0)
            ix1, iy1 = min(dx1, mx1) + 1, min(dy1, my1) + 1
            inter = int(np.count_nonzero(d_mask[iy0:iy1, ix0:ix1] & mc["mask"][iy0:iy1, ix0:ix1]))
            if inter == 0:
                continue
            j = float(inter) / float(d_area + m_area - inter)
            if j >= dedup_iou and j > best_j:
                dup_idx, best_j = idx_m, j
        if dup_idx is not None:
            if not d.get("is_generic"):
                names = [x[0] for x in merged[dup_idx]["labels"]]
                if d["phrase"] not in names:
                    merged[dup_idx]["labels"].append([d["phrase"], round(float(d["score"]), 3)])
            if d.get("is_reanchor"):
                merged[dup_idx]["reanchor_match"] = True
            if float(d["score"]) > merged[dup_idx]["score"] and (not d.get("is_generic") or not merged[dup_idx]["labels"]):
                merged[dup_idx]["score"] = float(d["score"])
            continue
        merged.append(
            dict(
                mask=d_mask,
                score=float(d["score"]),
                labels=[] if d.get("is_generic") else [[d["phrase"], round(float(d["score"]), 3)]],
                reanchor_match=bool(d.get("is_reanchor", False)),
            )
        )
        merged_geom.append(d_geom)
    return merged


def _fast_mask_bbox_centroid(mask: np.ndarray) -> tuple[int, list[float], list[float]]:
    """O(HW) 极速提取掩码面积、包围盒与质心（跳过高开销距离变换，专供 20FPS 流式帧使用）。"""
    ys, xs = np.nonzero(mask)
    area = int(xs.size)
    if area == 0:
        return 0, [0.0, 0.0, 0.0, 0.0], [0.0, 0.0]
    bbox = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
    cent = [round(float(xs.mean()), 2), round(float(ys.mean()), 2)]
    return area, bbox, cent


class MultiplexTrackerManager:
    """将原生 `NativeMultiplexEngine` 与 `MultiplexSessionPool` 组合为完整流式追踪业务层。"""

    def __init__(self, engine: Any, pool: MultiplexSessionPool | None = None) -> None:
        self.engine = engine
        self.pool = pool if pool is not None else MultiplexSessionPool(gpu_device=getattr(engine, "device", "cuda"))

    def _run_text_detection(
        self,
        trihead: dict[str, Any],
        *,
        phrases: list[str],
        all_phrases: list[str],
        generic_set: set[str],
        reanchor_phrases: list[str],
        H: int,
        W: int,
        threshold: float,
        max_per_phrase: int,
        dedup_iou: float,
        min_area: int,
        max_area_frac: float,
        ignore_mask: np.ndarray | None,
        ignore_frac: float,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        phrase_summaries: list[dict[str, Any]] = []
        raw_dets: list[dict[str, Any]] = []
        max_area = int(max_area_frac * H * W)
        if hasattr(self.engine, "detect_phrases_batch"):
            dets = self.engine.detect_phrases_batch(
                trihead,
                all_phrases,
                H=H,
                W=W,
                threshold=threshold,
                max_instances=max_per_phrase,
            )
        else:
            dets = [self.engine.detect_phrase(trihead, p, H=H, W=W) for p in all_phrases]

        for p, det in zip(all_phrases, dets):
            sc = np.asarray(det["scores"], dtype=np.float32).reshape(-1)
            masks = np.asarray(det["masks_bool"], dtype=bool)
            order = [int(i) for i in np.argsort(-sc, kind="stable") if sc[i] >= threshold][:max_per_phrase]
            n_scored = int(det.get("n_scored", len(sc)))
            max_sc = det["max_score"] if "max_score" in det else (round(float(np.max(sc)), 4) if len(sc) else None)
            if p in phrases:
                phrase_summaries.append(
                    dict(
                        phrase=p,
                        n_instances=len(order),
                        n_scored=n_scored,
                        max_score=max_sc,
                    )
                )
            is_generic = (p in generic_set) and (p not in reanchor_phrases)
            for i in order:
                m = masks[i]
                area = int(m.sum())
                if area < min_area or area > max_area:
                    continue
                if ignore_mask is not None and float(ignore_mask[m].mean()) >= ignore_frac:
                    continue
                raw_dets.append(
                    dict(
                        mask=m,
                        score=float(sc[i]),
                        phrase=p,
                        is_generic=is_generic,
                        is_reanchor=(p in reanchor_phrases),
                    )
                )
        return _dedup_detections(raw_dets, dedup_iou=dedup_iou), phrase_summaries

    def _pack_instances(
        self,
        session: MultiplexSession,
        masks_bool: np.ndarray,
        logits: np.ndarray,
        *,
        status_by_tid: dict[int, str],
        min_area: int = 1,
        include_occluded: bool = False,
    ) -> list[dict[str, Any]]:
        instances: list[dict[str, Any]] = []
        n = int(masks_bool.shape[0]) if masks_bool.ndim == 3 else 0
        for obj_idx in range(n):
            tid = session.idx_to_track_num.get(obj_idx)
            if tid is None:
                continue
            m = masks_bool[obj_idx]
            logit = float(logits[obj_idx]) if obj_idx < len(logits) else 0.0
            conf = _sigmoid_scalar(logit)
            area, bbox, cent = _fast_mask_bbox_centroid(m)
            if area < min_area and not include_occluded:
                continue
            session.track_last_geom[tid] = dict(area=area, bbox_xyxy=bbox, centroid_uv=cent)
            instances.append(
                dict(
                    track_num=tid,
                    track_id=format_track_id(tid),
                    track_conf=round(float(conf), 4),
                    object_score_logit=round(logit, 4),
                    track_status=status_by_tid.get(tid, "tracked"),
                    score=round(float(session.track_scores.get(tid, conf)), 4),
                    box_xyxy=bbox,
                    centroid_uv=cent,
                    area=int(area),
                    labels=[list(item) for item in session.track_labels.get(tid, [])],
                    mask=m,
                )
            )
        instances.sort(key=lambda x: x["track_num"])
        return instances

    def stream_init(
        self,
        *,
        session_id: str,
        camera_id: str | None,
        img_pil: Any,
        image_sha256: str,
        phrases: list[str],
        generic_phrases: set[str],
        init_masks: list[dict[str, Any]] | None = None,
        threshold: float = 0.4,
        max_per_phrase: int = 20,
        dedup_iou: float = 0.5,
        min_area: int = 12,
        max_area_frac: float = 0.55,
        ignore_mask: np.ndarray | None = None,
        ignore_frac: float = 0.5,
        min_next_track_num: int | None = None,
    ) -> dict[str, Any]:
        """Turn-0 首帧初始化：先提取特征与候选，确认有有效目标后再占位入池，避免空桌面或异常污染会话池。"""
        W, H = img_pil.size
        need_sam3 = not bool(init_masks)
        t0 = time.time()
        trihead = self.engine.extract_trihead(img_pil, need_sam3=need_sam3, need_interactive=True, need_propagation=True)
        t_img = time.time() - t0

        t1 = time.time()
        phrase_summaries: list[dict[str, Any]] = []
        cands: list[dict[str, Any]] = []
        if init_masks:
            for item in init_masks:
                m = np.asarray(item["mask"], dtype=bool)
                if m.shape == (H, W) and int(m.sum()) >= min_area:
                    cands.append(
                        dict(
                            mask=m,
                            score=float(item.get("score", 1.0)),
                            labels=list(item.get("labels") or []),
                            track_num=parse_track_num(item.get("track_id")),
                        )
                    )
        else:
            cands, phrase_summaries = self._run_text_detection(
                trihead,
                phrases=phrases,
                all_phrases=phrases,
                generic_set=generic_phrases,
                reanchor_phrases=[],
                H=H,
                W=W,
                threshold=threshold,
                max_per_phrase=max_per_phrase,
                dedup_iou=dedup_iou,
                min_area=min_area,
                max_area_frac=max_area_frac,
                ignore_mask=ignore_mask,
                ignore_frac=ignore_frac,
            )
            cands.sort(key=lambda d: (not bool(d["labels"]), -d["score"]))
        t_det = time.time() - t1

        t2 = time.time()
        explicit_phrases = {p for p in phrases if p not in generic_phrases}
        if not cands:
            # 无任何有效目标时不新建空占位会话，在池锁与租约守卫下安全重置已存在的旧会话状态
            reset_next = self.pool.reset_existing(
                session_id,
                camera_id,
                min_next_track_num=min_next_track_num,
                known_phrases=set(explicit_phrases),
                last_image_sha256=image_sha256,
            )
            next_num = (
                reset_next
                if reset_next is not None
                else (max(1, int(min_next_track_num)) if min_next_track_num is not None else 1)
            )
            return dict(
                instances=[],
                phrases=phrase_summaries,
                detect_reason="turn0_init",
                ran_detection=not bool(init_masks),
                frame_idx=-1,
                next_track_num=next_num,
                active_tracks=0,
                timing=dict(image_s=t_img, detect_s=t_det, track_s=time.time() - t2),
            )

        with self.pool.use_hot(session_id, camera_id, promote_to_gpu=True) as session:
            if min_next_track_num is not None and int(min_next_track_num) > 1:
                session.reserve_track_num(int(min_next_track_num) - 1)

            track_nums: list[int] = []
            masks_list: list[np.ndarray] = []
            for c in cands:
                tid = c.get("track_num") or session.allocate_track_num()
                session.reserve_track_num(tid)
                track_nums.append(tid)
                masks_list.append(c["mask"])

            try:
                out_masks, out_logits = self.engine.init_session_masks(
                    session, trihead, masks_list, track_nums, H=H, W=W
                )
            except BaseException:
                self.pool.evict_if_uninitialized(session)
                raise
            for tid, c in zip(track_nums, cands):
                session.track_labels[tid] = list(c.get("labels") or [])
                session.track_scores[tid] = float(c.get("score", 0.9))
            session.known_phrases = set(explicit_phrases)
            session.last_image_sha256 = image_sha256

            instances = self._pack_instances(
                session, out_masks, out_logits, status_by_tid={tid: "new" for tid in track_nums}, min_area=min_area
            )
            session.last_instances = list(instances)
            return dict(
                instances=instances,
                phrases=phrase_summaries,
                detect_reason="turn0_init",
                ran_detection=not bool(init_masks),
                frame_idx=session.frame_idx,
                next_track_num=session.next_track_num,
                active_tracks=len(session.track_num_to_idx),
                timing=dict(image_s=t_img, detect_s=t_det, track_s=time.time() - t2),
            )

    def stream_step(
        self,
        *,
        session_id: str,
        camera_id: str | None,
        img_pil: Any,
        image_sha256: str,
        min_area: int = 1,
        include_occluded: bool = True,
    ) -> dict[str, Any]:
        """纯视频传播步骤（零文本检测！仅 TriHead propagation + `track_step`，单帧 ~49 ms，1–16 目标 O(1)）。"""
        W, H = img_pil.size
        # 持有活跃推理租约：防止并发 /session_close 或过期驱逐在推理中途置空 multiplex_state
        with self.pool.use_existing_hot(
            session_id, camera_id, promote_to_gpu=True, require_initialized=True
        ) as session:
            if session is None:
                raise ValueError("session_not_initialized")

            if session.last_image_sha256 == image_sha256 and session.last_instances:
                return dict(
                    instances=list(session.last_instances),
                    detect_reason="same_frame_cache",
                    ran_detection=False,
                    frame_idx=session.frame_idx,
                    next_track_num=session.next_track_num,
                    active_tracks=len(session.track_num_to_idx),
                    timing=dict(image_s=0.0, detect_s=0.0, track_s=0.0),
                )

            t0 = time.time()
            trihead = self.engine.extract_trihead(img_pil, need_sam3=False, need_interactive=False, need_propagation=True)
            t_img = time.time() - t0

            if session.closed:
                raise ValueError("session_not_initialized")

            t1 = time.time()
            out_masks, out_logits = self.engine.propagate_step(session, trihead, H=H, W=W)
            t_trk = time.time() - t1

            session.last_image_sha256 = image_sha256
            instances = self._pack_instances(
                session,
                out_masks,
                out_logits,
                status_by_tid={},
                min_area=min_area,
                include_occluded=include_occluded,
            )
            session.last_instances = list(instances)
            return dict(
                instances=instances,
                detect_reason="pure_track_step",
                ran_detection=False,
                frame_idx=session.frame_idx,
                next_track_num=session.next_track_num,
                active_tracks=len(session.track_num_to_idx),
                timing=dict(image_s=t_img, detect_s=0.0, track_s=t_trk),
            )

    def track_hybrid(
        self,
        *,
        session_id: str,
        camera_id: str | None,
        img_pil: Any,
        image_sha256: str,
        phrases: list[str],
        generic_phrases: set[str],
        reanchor: dict[str, Any] | None = None,
        uncovered_regions: list[Any] | None = None,
        force_detect: bool = False,
        threshold: float = 0.4,
        max_per_phrase: int = 20,
        dedup_iou: float = 0.5,
        min_area: int = 12,
        max_area_frac: float = 0.55,
        ignore_mask: np.ndarray | None = None,
        ignore_frac: float = 0.5,
        min_next_track_num: int | None = None,
    ) -> dict[str, Any]:
        """混合检测/传播统一入口（兼容 `/track` 与 `/stream_add_or_reanchor`）。

        严格遵守 4 类检测触发边界：未命中 4 类事件时跳过全部文本检测直接走 `track_step`。
        """
        W, H = img_pil.size
        existing = self.pool.get(session_id, camera_id)
        reset_full = bool(isinstance(reanchor, dict) and reanchor.get("reset") and not reanchor.get("target_track_id"))
        if reset_full and existing is not None:
            self.pool.close_session(session_id, camera_id=camera_id)
            existing = None

        need_det, det_reason = should_run_detection(
            existing,
            phrases=phrases,
            generic_phrases=generic_phrases,
            reanchor=reanchor,
            uncovered_regions=uncovered_regions,
            force_detect=force_detect,
        )

        # 事件 1：Turn-0 首帧或完全重置
        if det_reason == "turn0_init":
            return self.stream_init(
                session_id=session_id,
                camera_id=camera_id,
                img_pil=img_pil,
                image_sha256=image_sha256,
                phrases=phrases,
                generic_phrases=generic_phrases,
                threshold=threshold,
                max_per_phrase=max_per_phrase,
                dedup_iou=dedup_iou,
                min_area=min_area,
                max_area_frac=max_area_frac,
                ignore_mask=ignore_mask,
                ignore_frac=ignore_frac,
                min_next_track_num=min_next_track_num,
            )

        # 纯传播分支（95% 在线帧零文本检测）
        if not need_det:
            res = self.stream_step(
                session_id=session_id,
                camera_id=camera_id,
                img_pil=img_pil,
                image_sha256=image_sha256,
                min_area=min_area,
                include_occluded=False,
            )
            res["phrases"] = [dict(phrase=p, n_instances=0, n_scored=0, max_score=None) for p in phrases]
            return res

        # 事件 2/3/4：增量检测 + 同帧重锚/新增（持有活跃租约，若会话已失效则回落 Turn-0 初始化）
        with self.pool.use_existing_hot(
            session_id, camera_id, promote_to_gpu=True, require_initialized=True
        ) as session:
            if session is None:
                return self.stream_init(
                    session_id=session_id,
                    camera_id=camera_id,
                    img_pil=img_pil,
                    image_sha256=image_sha256,
                    phrases=phrases,
                    generic_phrases=generic_phrases,
                    threshold=threshold,
                    max_per_phrase=max_per_phrase,
                    dedup_iou=dedup_iou,
                    min_area=min_area,
                    max_area_frac=max_area_frac,
                    ignore_mask=ignore_mask,
                    ignore_frac=ignore_frac,
                    min_next_track_num=min_next_track_num,
                )
            if min_next_track_num is not None and int(min_next_track_num) > 1:
                session.reserve_track_num(int(min_next_track_num) - 1)

            reanchor_dict = reanchor if isinstance(reanchor, dict) else {}
            reanchor_phrases = [str(p).strip()[:120] for p in (reanchor_dict.get("phrases") or []) if str(p).strip()][:16]
            all_phrases = list(phrases)
            for rp in reanchor_phrases:
                if rp not in all_phrases:
                    all_phrases.append(rp)

            t0 = time.time()
            trihead = self.engine.extract_trihead(img_pil, need_sam3=True, need_interactive=True, need_propagation=True)
            t_img = time.time() - t0

            t1 = time.time()
            cands, phrase_summaries = self._run_text_detection(
                trihead,
                phrases=phrases,
                all_phrases=all_phrases,
                generic_set=generic_phrases,
                reanchor_phrases=reanchor_phrases,
                H=H,
                W=W,
                threshold=threshold,
                max_per_phrase=max_per_phrase,
                dedup_iou=dedup_iou,
                min_area=min_area,
                max_area_frac=max_area_frac,
                ignore_mask=ignore_mask,
                ignore_frac=ignore_frac,
            )

            # 显式点击重锚定或未覆盖区域点提示
            recond_masks: list[np.ndarray] = []
            recond_tids: list[int] = []
            new_masks: list[np.ndarray] = []
            new_tids: list[int] = []
            new_meta: dict[int, dict[str, Any]] = {}
            status_by_tid: dict[int, str] = {}

            target_tid = parse_track_num(reanchor_dict.get("target_track_id"))
            pos_pts = [
                [float(u), float(v)]
                for u, v in np.asarray(reanchor_dict.get("pos_pixels") or [], dtype=np.float64).reshape(-1, 2)
                if 0 <= u < W and 0 <= v < H
            ]
            neg_pts = [
                [float(u), float(v)]
                for u, v in np.asarray(reanchor_dict.get("neg_pixels") or [], dtype=np.float64).reshape(-1, 2)
                if 0 <= u < W and 0 <= v < H
            ]
            if pos_pts:
                pts_np = np.asarray(pos_pts + neg_pts, dtype=np.float32)
                lbl_np = np.asarray([1] * len(pos_pts) + [0] * len(neg_pts), dtype=np.int32)
                pmasks, pious = self.engine.predict_points_interactive(trihead, pts_np, lbl_np, H=H, W=W)
                if len(pmasks) > 0:
                    best_k = int(np.argmax(pious))
                    rmask = pmasks[best_k]
                    if int(rmask.sum()) >= min_area:
                        if target_tid is not None and target_tid in session.track_num_to_idx:
                            recond_masks.append(rmask)
                            recond_tids.append(target_tid)
                            status_by_tid[target_tid] = "reanchored"
                        else:
                            tid_new = target_tid if target_tid is not None else session.allocate_track_num()
                            new_masks.append(rmask)
                            new_tids.append(tid_new)
                            new_meta[tid_new] = dict(
                                score=float(pious[best_k]),
                                labels=[[p, round(float(pious[best_k]), 3)] for p in reanchor_phrases],
                            )
                            status_by_tid[tid_new] = "reanchored"

            # 未覆盖桌面凸起区域点提示增量增物
            for region in uncovered_regions or []:
                pt = region.get("point_uv") if isinstance(region, dict) else region
                if isinstance(pt, (list, tuple)) and len(pt) == 2:
                    u, v = float(pt[0]), float(pt[1])
                    if 0 <= u < W and 0 <= v < H:
                        pmasks, pious = self.engine.predict_points_interactive(
                            trihead, np.array([[u, v]], dtype=np.float32), np.array([1], dtype=np.int32), H=H, W=W
                        )
                        if len(pmasks) > 0:
                            best_k = int(np.argmax(pious))
                            rmask = pmasks[best_k]
                            if int(rmask.sum()) >= min_area:
                                cands.append(dict(mask=rmask, score=float(pious[best_k]), labels=[], reanchor_match=False))
            t_det = time.time() - t1

            if session.closed:
                raise ValueError("session_not_initialized")

            # 用已有上一帧掩码快速比对增量候选：高度重合的更新标签/重锚，未覆盖的新目标走 add_new_masks_to_existing_state
            prev_masks_by_tid = {inst["track_num"]: inst["mask"] for inst in session.last_instances if "mask" in inst}
            for c in cands:
                best_tid, best_j = None, 0.0
                for tid, pm in prev_masks_by_tid.items():
                    j = mask_iou(c["mask"], pm)
                    if j > best_j:
                        best_tid, best_j = tid, j
                if target_tid is not None and c.get("reanchor_match") and target_tid in session.track_num_to_idx:
                    if target_tid not in recond_tids:
                        recond_masks.append(c["mask"])
                        recond_tids.append(target_tid)
                        status_by_tid[target_tid] = "reanchored"
                        if c["labels"]:
                            session.track_labels[target_tid] = list(c["labels"])
                    continue
                if best_tid is not None and best_j >= 0.35:
                    # 已追踪目标：补充新短语标签，若为显式重锚短语则刷新条件掩码
                    if c["labels"]:
                        existing_names = {x[0] for x in session.track_labels.get(best_tid, [])}
                        for lab in c["labels"]:
                            if lab[0] not in existing_names:
                                session.track_labels.setdefault(best_tid, []).append(lab)
                    if c.get("reanchor_match") and best_tid not in recond_tids:
                        recond_masks.append(c["mask"])
                        recond_tids.append(best_tid)
                        status_by_tid[best_tid] = "reanchored"
                else:
                    # 全新目标：跳过与本帧已排队新增掩码重复的候选
                    if any(mask_iou(c["mask"], nm) >= dedup_iou for nm in new_masks):
                        continue
                    tid_new = session.allocate_track_num()
                    new_masks.append(c["mask"])
                    new_tids.append(tid_new)
                    new_meta[tid_new] = dict(score=float(c["score"]), labels=list(c.get("labels") or []))
                    status_by_tid[tid_new] = "reanchored" if c.get("reanchor_match") else "new"

            t2 = time.time()
            out_masks, out_logits = self.engine.propagate_step(
                session,
                trihead,
                H=H,
                W=W,
                new_masks=new_masks or None,
                new_track_nums=new_tids or None,
                recondition_masks=recond_masks or None,
                recondition_track_nums=recond_tids or None,
            )
            t_trk = time.time() - t2

            for tid, meta in new_meta.items():
                session.track_labels[tid] = meta["labels"]
                session.track_scores[tid] = meta["score"]
            session.known_phrases.update(p for p in phrases if p not in generic_phrases)
            session.last_image_sha256 = image_sha256

            instances = self._pack_instances(
                session, out_masks, out_logits, status_by_tid=status_by_tid, min_area=min_area, include_occluded=False
            )
            session.last_instances = list(instances)
            return dict(
                instances=instances,
                phrases=phrase_summaries,
                detect_reason=det_reason,
                ran_detection=True,
                frame_idx=session.frame_idx,
                next_track_num=session.next_track_num,
                active_tracks=len(session.track_num_to_idx),
                timing=dict(image_s=t_img, detect_s=t_det, track_s=t_trk),
            )
