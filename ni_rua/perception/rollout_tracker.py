"""5 Hz 视觉旁路流与 L0 → L1 → L2 客观物理轨迹抽象层 (`visual_tracks`)。

严格遵循 `AGENTS.md` 具身控制第一性原理与信息边界：
- **L0（连续旁路流层，模型不可见）**：
  - 接收 5–10 Hz 主视角 RGB 旁路帧（有界队列 `Latest-Frame-Wins, maxsize=2`，永不阻塞物理步进；起止帧支持 `must_deliver=True` 必达）。
  - 与 25 Hz 本体 FK/夹爪开度执行严格单调时钟与步号配对；任何缺失、逆跳或超容差帧标 `clock_sync = "unknown"`，
    绝不计入共动残差统计，亦绝不触发 `visual_guard`。
- **L1（无状态客观物理测量层，严禁任何“滑脱/失败”启发式裁判）**：
  1. 视觉-运动学共动残差：`peak_ee_drift_px`（px）、`peak_ee_drift_approx_m`（m）、`vel_cosine_mean`（无量纲）。
  2. 原生 `object_score_logits` + FK 机械臂投影重叠率 `arm_overlap_frac` 三态遮挡归因：
     `visible` / `occluded_by_arm` / `out_of_view_or_missing`。
  3. 全桌面非目标扰动：静止物体压缩为 `stationary_other_count`，仅变动目标输出紧凑 `collateral_motion`。
  4. 事件关键帧句柄：上限 `<= 4` 个轻量索引，默认 0 张中间图进入上下文。
- **L2（紧凑上下文层 `<300 tokens` + 只读 `evaluate_visual_guard` 接口）**：
  - 输出紧凑 `visual_tracks` 字典供 `process_trajectory` 挂载。
  - 提供无副作用只读 `evaluate_visual_guard(guard_spec)` 查询接口供 D1-A 显式 `visual_guard` 消费。
"""
from __future__ import annotations

import base64
import collections
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from ..core.pose_math import quat_wxyz_to_matrix
from ..robot.model.embodiments import ARX_X5_PROFILE
from .external._service_http import post_json_endpoint, route_endpoint


DEFAULT_QUEUE_MAXSIZE = 2
DEFAULT_MAX_STEP_DELTA = 2
DEFAULT_MAX_CLOCK_SKEW_S = 0.15
DEFAULT_ARM_OCCLUSION_THRESH = 0.75
DEFAULT_CO_MOTION_OCCLUSION_THRESH = 0.85
DEFAULT_COLLATERAL_DISP_PX = 8.0
DEFAULT_COLLATERAL_ASPECT_DELTA = 0.35
DEFAULT_MAX_KEYFRAMES = 4
DEFAULT_MAX_SUMMARY_TOKENS = 280  # 严格留余量确保 < 300 tokens
DEFAULT_VISUAL_LEDGER_MAX_TOKENS = 240  # 严格留余量确保 < 250 tokens
# 建议真机 20–30 FPS 相机配置 stream_max_hz 在 5.0–10.0 Hz 区间，避免中间过程帧打满 SAM 3.1 与网络队列；
# 默认 None（不额外限频），保持单测与既有 5 Hz 仿真行为零变更。
RECOMMENDED_STREAM_MAX_HZ_RANGE = (5.0, 10.0)
STREAM_MAX_HZ_ENV = "NI_RUA_SAM31_STREAM_MAX_HZ"
TIGHT_CLOSE_MAX_GOAL = 0.15
_STDLIB_URLOPEN = urllib.request.urlopen
_AABB_GEOM_KEYS = frozenset({"center_m", "half_extents_m", "size_m", "min_m", "max_m", "extents_m"})
_GRASP_STAGE_KINDS = frozenset({"grasp", "grasp_at", "pick", "pickup", "pick_up"})


# -------------------- L0 数据结构与 Latest-Frame-Wins 旁路队列 --------------------


@dataclass
class VisualFramePacket:
    """L0 主视角旁路输入帧载荷（仅在内存/异步线程中流转，模型不可见）。"""

    camera_id: str
    monotonic_s: float
    executed_step: int | None = None
    sim_step: int | None = None
    stage_id: str | None = None
    observation_id: str | None = None
    image_bytes: bytes | None = None
    image_size_wh: tuple[int, int] | None = None
    K: np.ndarray | None = None
    T_world_camera: np.ndarray | None = None
    must_deliver: bool = False
    # 显式阶段边界/初始化校验帧旁路限频标志（与 must_deliver 同等免限频立即执行）
    bypass_rate_limit: bool = False
    # 允许单测或上游直接注入已追踪实例列表（跳过 HTTP 调用）
    precomputed_tracks: list[dict[str, Any]] | None = None


def resolve_stream_max_hz(raw_value: Any = None) -> float | None:
    """解析 SAM 3.1 中间过程帧显式限频配置 `stream_max_hz`（建议 5.0–10.0 Hz；`None` 或 `<=0` 表示不额外限频）。"""
    val = raw_value
    if val is None:
        env_raw = os.environ.get(STREAM_MAX_HZ_ENV)
        if env_raw is not None and env_raw.strip():
            val = env_raw.strip()
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        raise ValueError("invalid_stream_max_hz")
    parsed = float(val)
    if not math.isfinite(parsed):
        raise ValueError("invalid_stream_max_hz")
    return parsed if parsed > 0.0 else None


@dataclass
class ProprioSample:
    """L0 本体 FK 与夹爪开度采样点。"""

    monotonic_s: float | None = None
    executed_step: int | None = None
    sim_step: int | None = None
    stage_id: str | None = None
    # arm_name -> {grasp_center_m, tcp_position_m, aperture_m, jaw_goal_normalized?, link_segments_m?}
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)
    # 可选顶层机械臂胶囊线段表（跨臂汇总格式 [[ax,ay,az],[bx,by,bz]]）
    link_segments_m: list[Any] | None = None


@dataclass
class TrackObservation:
    """单帧单个目标的客观 SAM 3.1 追踪观测。"""

    track_id: str
    centroid_uv: tuple[float, float]
    box_xyxy: tuple[float, float, float, float]
    area_px: int
    object_score_logit: float
    arm_overlap_frac: float | None = None


@dataclass
class AlignedVisualSample:
    """L0 经时钟/步号配对后的单帧对齐记录，供 L1 无状态物理计算消费。"""

    frame_index: int
    camera_id: str
    monotonic_s: float
    executed_step: int | None
    sim_step: int | None
    stage_id: str | None
    observation_id: str | None
    clock_sync: str  # "matched" | "unknown"
    clock_skew_s: float | None
    tracks: dict[str, TrackObservation]
    proprio: ProprioSample | None
    K: np.ndarray | None = None
    T_world_camera: np.ndarray | None = None
    image_size_wh: tuple[int, int] | None = None


def _packet_is_not_newer_than(candidate: VisualFramePacket, ref: VisualFramePacket) -> bool:
    """判定候选中间帧是否早于或等于参考优先帧（避免终态/边界帧抢占后倒序派发过时中间帧）。"""
    if candidate.sim_step is not None and ref.sim_step is not None:
        return int(candidate.sim_step) <= int(ref.sim_step)
    if candidate.executed_step is not None and ref.executed_step is not None:
        return int(candidate.executed_step) <= int(ref.executed_step)
    return float(candidate.monotonic_s) <= float(ref.monotonic_s)


class LatestFrameQueue:
    """有界非阻塞 `Latest-Frame-Wins` 队列（默认 `maxsize=2`）。

    - 普通中间帧（`must_deliver=False` 且 `bypass_rate_limit=False`）入队时若队列已满，立即丢弃最旧的普通中间帧并记录 `frames_dropped`。
    - 必达/免限频帧（`must_deliver=True` 或 `bypass_rate_limit=True`）绝不丢弃，保证关键边界完整送达。
    """

    def __init__(self, maxsize: int = DEFAULT_QUEUE_MAXSIZE) -> None:
        if int(maxsize) < 1:
            raise ValueError("maxsize must be >= 1")
        self.maxsize = int(maxsize)
        self._cond = threading.Condition()
        self._buf: collections.deque[VisualFramePacket] = collections.deque()
        self._closed = False
        self.frames_enqueued = 0
        self.frames_dropped = 0
        self._inflight_total = 0
        self._inflight_priority = 0

    @staticmethod
    def _is_priority(packet: VisualFramePacket) -> bool:
        return bool(packet.must_deliver or packet.bypass_rate_limit)

    def push(self, packet: VisualFramePacket) -> bool:
        """非阻塞压入一帧；返回是否成功入队（队列已关闭时返回 False）。"""
        with self._cond:
            if self._closed:
                return False
            if (not self._is_priority(packet)) and len(self._buf) >= self.maxsize:
                # 丢弃最旧的普通中间帧，保留必达/显式边界帧与最新帧
                dropped = False
                for idx, existing in enumerate(self._buf):
                    if not self._is_priority(existing):
                        del self._buf[idx]
                        self.frames_dropped += 1
                        dropped = True
                        break
                if not dropped:
                    # 队列中全是优先帧时，丢弃当前普通中间帧避免无限膨胀
                    self.frames_dropped += 1
                    return False
            self._buf.append(packet)
            self.frames_enqueued += 1
            self._cond.notify()
            return True

    def pop(self, timeout_s: float = 0.05) -> VisualFramePacket | None:
        with self._cond:
            if not self._buf and not self._closed:
                self._cond.wait(timeout=max(0.005, float(timeout_s)))
            if not self._buf:
                return None
            item = self._buf.popleft()
            self._inflight_total += 1
            if self._is_priority(item):
                self._inflight_priority += 1
            return item

    def wait_for_priority_or_deadline(
        self,
        deadline_s: float,
        clock_fn: Callable[[], float],
    ) -> VisualFramePacket | None:
        """在限频冷却窗口内等待直到窗口打开、队列关闭或有必达/免限频帧到达（到达即抢占返回）。"""
        with self._cond:
            while True:
                for idx, item in enumerate(self._buf):
                    if self._is_priority(item):
                        del self._buf[idx]
                        self._inflight_total += 1
                        self._inflight_priority += 1
                        return item
                if self._closed:
                    return None
                rem = float(deadline_s) - float(clock_fn())
                if rem <= 0.0:
                    return None
                self._cond.wait(timeout=min(rem, 0.02))

    def supersede_progress_with_latest(self, current: VisualFramePacket) -> tuple[VisualFramePacket, int]:
        """将当前等待中的中间过程帧替换为队列中最新的普通中间帧（Latest-Frame-Wins），返回 `(最新帧, 被替换旧帧数)`。"""
        dropped = 0
        chosen = current
        with self._cond:
            kept: collections.deque[VisualFramePacket] = collections.deque()
            for item in self._buf:
                if self._is_priority(item):
                    kept.append(item)
                else:
                    chosen = item
                    dropped += 1
            self._buf = kept
            if dropped > 0:
                self.frames_dropped += dropped
        return chosen, dropped

    def drop_stale_progress_up_to(self, ref: VisualFramePacket) -> int:
        """丢弃队列中所有早于或等于已执行优先帧 `ref` 的普通中间帧，杜绝倒序派发。"""
        dropped = 0
        with self._cond:
            kept: collections.deque[VisualFramePacket] = collections.deque()
            for item in self._buf:
                if (not self._is_priority(item)) and _packet_is_not_newer_than(item, ref):
                    dropped += 1
                else:
                    kept.append(item)
            self._buf = kept
            if dropped > 0:
                self.frames_dropped += dropped
        return dropped

    def mark_done(self, *, is_priority: bool) -> None:
        with self._cond:
            self._inflight_total = max(0, self._inflight_total - 1)
            if is_priority:
                self._inflight_priority = max(0, self._inflight_priority - 1)
            self._cond.notify_all()

    def has_work(self, *, priority_only: bool = False) -> bool:
        with self._cond:
            if priority_only:
                return self._inflight_priority > 0 or any(self._is_priority(item) for item in self._buf)
            return self._inflight_total > 0 or len(self._buf) > 0

    def is_empty(self) -> bool:
        with self._cond:
            return len(self._buf) == 0

    def is_closed(self) -> bool:
        with self._cond:
            return self._closed

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


# -------------------- L0 时钟/步号严格配对 --------------------


def pair_frame_with_proprio(
    frame: VisualFramePacket,
    proprio_samples: list[ProprioSample],
    *,
    prev_monotonic_s: float | None = None,
    prev_step: int | None = None,
    max_step_delta: int = DEFAULT_MAX_STEP_DELTA,
    max_clock_skew_s: float = DEFAULT_MAX_CLOCK_SKEW_S,
) -> tuple[ProprioSample | None, str, float | None]:
    """严格单调时钟与步号配对：不满足单调性或超出容差一律返回 `(None, "unknown", None)`。"""
    if not math.isfinite(float(frame.monotonic_s)):
        return None, "unknown", None
    if prev_monotonic_s is not None and float(frame.monotonic_s) < float(prev_monotonic_s):
        return None, "unknown", None
    cur_step = frame.sim_step if frame.sim_step is not None else frame.executed_step
    if prev_step is not None and cur_step is not None and int(cur_step) < int(prev_step):
        return None, "unknown", None
    if not proprio_samples:
        return None, "unknown", None

    # 1. 优先按 sim_step 精确/近邻配对
    if frame.sim_step is not None:
        cands = [s for s in proprio_samples if s.sim_step is not None]
        if cands:
            best = min(cands, key=lambda s: abs(int(s.sim_step) - int(frame.sim_step)))
            delta = abs(int(best.sim_step) - int(frame.sim_step))
            if delta <= max_step_delta:
                skew = (
                    abs(float(frame.monotonic_s) - float(best.monotonic_s))
                    if best.monotonic_s is not None and math.isfinite(float(best.monotonic_s))
                    else 0.0
                )
                return best, "matched", skew
            return None, "unknown", None

    # 2. 其次按 executed_step 配对
    if frame.executed_step is not None:
        cands = [s for s in proprio_samples if s.executed_step is not None]
        if cands:
            best = min(cands, key=lambda s: abs(int(s.executed_step) - int(frame.executed_step)))
            delta = abs(int(best.executed_step) - int(frame.executed_step))
            if delta <= max_step_delta:
                skew = (
                    abs(float(frame.monotonic_s) - float(best.monotonic_s))
                    if best.monotonic_s is not None and math.isfinite(float(best.monotonic_s))
                    else 0.0
                )
                return best, "matched", skew
            return None, "unknown", None

    # 3. 退回单调墙钟时间戳配对（真机 SO-101 场景）
    cands = [s for s in proprio_samples if s.monotonic_s is not None and math.isfinite(float(s.monotonic_s))]
    if cands:
        best = min(cands, key=lambda s: abs(float(s.monotonic_s) - float(frame.monotonic_s)))
        skew = abs(float(best.monotonic_s) - float(frame.monotonic_s))
        if skew <= max_clock_skew_s:
            return best, "matched", skew
    return None, "unknown", None


# -------------------- L1 纯客观无状态几何与遮挡物理计算 --------------------


def project_world_point(
    point_world_m: Any,
    K: np.ndarray | None,
    T_world_camera: np.ndarray | None,
) -> tuple[float, float, float] | None:
    """将世界系三维点 `(x, y, z)` [m] 经公开相机标定 `(K, T_world_camera)` 投影至像素 `(u, v, z_cam_m)`。"""
    if point_world_m is None or K is None or T_world_camera is None:
        return None
    p = np.asarray(point_world_m, dtype=np.float64).reshape(-1)
    if p.size != 3 or not np.isfinite(p).all():
        return None
    K_arr = np.asarray(K, dtype=np.float64)
    T_arr = np.asarray(T_world_camera, dtype=np.float64)
    if K_arr.shape != (3, 3) or T_arr.shape != (4, 4):
        return None
    R = T_arr[:3, :3]
    t = T_arr[:3, 3]
    p_cam = R.T @ (p - t)
    z_cam = float(p_cam[2])
    if z_cam <= 0.05 or not math.isfinite(z_cam):
        return None
    u = float(K_arr[0, 0] * p_cam[0] / z_cam + K_arr[0, 2])
    v = float(K_arr[1, 1] * p_cam[1] / z_cam + K_arr[1, 2])
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (u, v, z_cam)


def _normalize_link_segment(seg: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """兼容 `[[ax,ay,az],[bx,by,bz]]`、扁平 `[ax,ay,az,bx,by,bz]` 与 `{start_m,end_m}` 连杆胶囊格式。"""
    if isinstance(seg, dict):
        a_raw = seg.get("start_m", seg.get("a"))
        b_raw = seg.get("end_m", seg.get("b"))
        if a_raw is None or b_raw is None:
            return None
        arr = np.concatenate([np.asarray(a_raw, dtype=np.float64).reshape(-1), np.asarray(b_raw, dtype=np.float64).reshape(-1)])
    else:
        arr = np.asarray(seg, dtype=np.float64).reshape(-1)
    if arr.size != 6 or not np.isfinite(arr).all():
        return None
    return arr[:3], arr[3:]


def compute_arm_overlap_frac(
    box_xyxy: tuple[float, float, float, float],
    link_segments_m: list[Any] | None,
    K: np.ndarray | None,
    T_world_camera: np.ndarray | None,
    *,
    image_size_wh: tuple[int, int] | None = None,
    robot_radius_m: float = 0.055,
) -> float | None:
    """通过 FK 机械臂连杆胶囊投影计算与目标包围盒的重叠比例 `arm_overlap_frac` ∈ [0, 1]。

    缺少机械臂连杆几何、相机标定或有效包围盒时诚实返回 `None`（绝不伪造 `0.0`）。
    """
    if not link_segments_m or K is None or T_world_camera is None:
        return None
    valid_segs = [pair for seg in link_segments_m if (pair := _normalize_link_segment(seg)) is not None]
    if not valid_segs:
        return None
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
        return None
    if x1 <= x0 or y1 <= y0:
        return None
    ix0, iy0 = int(math.floor(x0)), int(math.floor(y0))
    ix1, iy1 = int(math.ceil(x1)), int(math.ceil(y1))
    if image_size_wh is not None:
        W, H = int(image_size_wh[0]), int(image_size_wh[1])
        ix0, iy0 = max(0, ix0), max(0, iy0)
        ix1, iy1 = min(W, ix1), min(H, iy1)
    bw, bh = ix1 - ix0, iy1 - iy0
    if bw <= 0 or bh <= 0:
        return None

    roi = np.zeros((bh, bw), dtype=np.uint8)
    fx = float(np.asarray(K, dtype=np.float64)[0, 0])
    for a, b in valid_segs:
        for q in np.linspace(0.0, 1.0, 10):
            proj = project_world_point(a + q * (b - a), K, T_world_camera)
            if proj is None:
                continue
            u, v, z_cam = proj
            rad = max(1, int(math.ceil(abs(fx) * float(robot_radius_m) / z_cam)))
            ru, rv = int(round(u)) - ix0, int(round(v)) - iy0
            if -rad <= ru < bw + rad and -rad <= rv < bh + rad:
                cv2.circle(roi, (ru, rv), rad, 1, -1)
    return float(np.count_nonzero(roi)) / float(bw * bh)


def classify_visibility(
    object_score_logit: float,
    area_px: int,
    *,
    area_ratio: float | None = None,
    arm_overlap_frac: float | None = None,
    arm_occlusion_thresh: float = DEFAULT_ARM_OCCLUSION_THRESH,
) -> str:
    """基于原生 `object_score_logits` 与 FK 机械臂投影重叠率的客观遮挡归因。

    返回值属于 `{"visible", "occluded_by_arm", "out_of_view_or_missing", "unknown"}`；
    当目标不可见且缺少 `arm_overlap_frac`（无连杆或无标定）时诚实回报 `"unknown"`。
    """
    logit = float(object_score_logit)
    overlap = float(arm_overlap_frac) if arm_overlap_frac is not None else None
    if overlap is not None and overlap >= float(arm_occlusion_thresh) and (
        logit <= 0.0 or int(area_px) <= 0 or (area_ratio is not None and float(area_ratio) <= 0.35)
    ):
        return "occluded_by_arm"
    if logit > 0.0 and int(area_px) > 0:
        return "visible"
    if overlap is None:
        return "unknown"
    return "out_of_view_or_missing"


def _collect_all_link_segments(proprio: ProprioSample | None) -> list[Any]:
    if proprio is None:
        return []
    segs: list[Any] = []
    if proprio.link_segments_m:
        segs.extend(proprio.link_segments_m)
    if isinstance(proprio.arms, dict):
        for arm_data in proprio.arms.values():
            if isinstance(arm_data, dict) and arm_data.get("link_segments_m"):
                segs.extend(arm_data["link_segments_m"])
    return segs


def _same_stage_id(first: str | None, second: str | None) -> bool:
    if not (isinstance(first, str) and first and isinstance(second, str) and second):
        return False
    return first == second or first.startswith(second + "/") or second.startswith(first + "/")


def _stage_jaw_goals_from_spec(stage_spec: dict[str, Any] | None) -> list[float]:
    """与 `runtime/actions/rollout_tracker.py` 同源提取阶段夹爪目标开度列表。"""
    if not isinstance(stage_spec, dict):
        return []
    goals: list[float] = []
    for key in ("goal_normalized", "gripper_goal_normalized"):
        val = stage_spec.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            goals.append(float(val))
    own_action = stage_spec.get("action")
    if isinstance(own_action, dict):
        for key in ("goal_normalized", "gripper_goal_normalized"):
            val = own_action.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                goals.append(float(val))
        for ev in own_action.get("gripper_events") or []:
            if isinstance(ev, dict):
                val = ev.get("goal_normalized")
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    goals.append(float(val))
    return goals


def _is_tight_closing_stage(stage_spec: dict[str, Any] | None) -> bool:
    goals = _stage_jaw_goals_from_spec(stage_spec)
    return bool(goals) and goals[-1] <= TIGHT_CLOSE_MAX_GOAL


def _is_opening_stage(stage_spec: dict[str, Any] | None) -> bool:
    goals = _stage_jaw_goals_from_spec(stage_spec)
    return bool(goals) and goals[-1] >= 0.5


def _resolve_holding_window(
    samples: list[AlignedVisualSample],
    arm: str,
    *,
    action: dict[str, Any] | None = None,
    profile: Any = None,
) -> tuple[int | None, int | None]:
    """计算 `arm` 在当前批次内的有效持物共动窗口 `[grasp_settled_idx, release_idx)`。

    - 若动作包含紧闭抓取阶段（`goal_normalized <= 0.15`），则门控在首个紧闭抓取阶段结束处锁存 `anchor_du`
      （彻底消除 `approach`/`descend` 预抓阶段的假漂移），并在其后首个开爪释放阶段立即终止窗口。
    - 若动作未声明紧闭抓取阶段但本体显示由开爪到闭爪的过程，同样按实测孔径与指令门控。
    - 若起始即已闭爪持物（或无孔径/无阶段声明的纯搬运输入），从第 0 帧激活直至释放。
    """
    if not samples:
        return None, None
    prof = profile if profile is not None else ARX_X5_PROFILE
    grip_spec = getattr(prof, "gripper", None) or ARX_X5_PROFILE.gripper
    empty_close_m = float(getattr(grip_spec, "empty_close_aperture_m", 0.0) or 0.0)
    full_open_m = float(getattr(grip_spec, "full_open_aperture_m", 0.088) or 0.088)
    engaged_max_ap_m = max(empty_close_m + 0.01, full_open_m - 0.013)

    stages = action.get("stages") if isinstance(action, dict) and isinstance(action.get("stages"), list) else []
    arm_stages = [s for s in stages if isinstance(s, dict) and str(s.get("arm") or "") == arm]
    stage_order = [str(s["id"]) for s in arm_stages if isinstance(s.get("id"), str) and s["id"]]
    tight_close_ids = [str(s["id"]) for s in arm_stages if isinstance(s.get("id"), str) and _is_tight_closing_stage(s)]

    ap_list: list[float | None] = []
    goal_list: list[float | None] = []
    sid_list: list[str | None] = []
    for s in samples:
        arm_st = (s.proprio.arms.get(arm) if (s.proprio and isinstance(s.proprio.arms, dict)) else None) or {}
        ap_val = arm_st.get("aperture_m")
        ap_list.append(float(ap_val) if isinstance(ap_val, (int, float)) and not isinstance(ap_val, bool) and math.isfinite(float(ap_val)) else None)
        g_val = arm_st.get("jaw_goal_normalized")
        goal_list.append(float(g_val) if isinstance(g_val, (int, float)) and not isinstance(g_val, bool) and math.isfinite(float(g_val)) else None)
        sid_list.append(s.stage_id or (s.proprio.stage_id if s.proprio is not None else None))

    settled_idx: int | None = None
    first_close_pos: int | None = None
    if tight_close_ids:
        first_close_sid = tight_close_ids[0]
        first_close_pos = stage_order.index(first_close_sid) if first_close_sid in stage_order else None
        close_matches = [i for i, sid in enumerate(sid_list) if _same_stage_id(sid, first_close_sid)]
        if close_matches:
            settled_idx = close_matches[-1]
        elif first_close_pos is not None:
            later_stage_ids = stage_order[first_close_pos + 1 :]
            for i, sid in enumerate(sid_list):
                if any(_same_stage_id(sid, later_id) for later_id in later_stage_ids):
                    settled_idx = i
                    break
        # 若采样点缺失 stage_id（如离线合成流），按孔径闭合稳态回退定位
        if settled_idx is None and all(sid is None for sid in sid_list):
            for i, ap in enumerate(ap_list):
                g = goal_list[i]
                if (ap is not None and ap < engaged_max_ap_m) and (g is None or g <= TIGHT_CLOSE_MAX_GOAL):
                    settled_idx = i
                    break
    else:
        # 无紧闭抓取阶段声明：判断起始是否已闭爪持物，或本体是否存在开->闭过程
        first_ap = next((a for a in ap_list if a is not None), None)
        first_goal = next((g for g in goal_list if g is not None), None)
        started_open = (
            (ap_list[0] is not None and ap_list[0] >= engaged_max_ap_m)
            or (goal_list[0] is not None and goal_list[0] >= 0.5)
            or (ap_list[0] is None and first_ap is not None and first_ap >= engaged_max_ap_m and goal_list[0] is None)
        )
        if not started_open:
            settled_idx = 0
        else:
            for i in range(1, len(samples)):
                ap_i, g_i = ap_list[i], goal_list[i]
                is_closed = (ap_i is not None and ap_i < engaged_max_ap_m) and (g_i is None or g_i <= TIGHT_CLOSE_MAX_GOAL)
                if not is_closed:
                    continue
                prev_ap = ap_list[i - 1]
                if prev_ap is not None and (prev_ap - ap_i) > 0.002 and i + 1 < len(samples):
                    next_ap = ap_list[i + 1]
                    if next_ap is not None and abs(next_ap - ap_i) > 0.001:
                        continue
                settled_idx = i
                break

    if settled_idx is None:
        return None, None

    # 识别紧闭抓取之后的开爪释放阶段（排除抓前张爪预备阶段）
    if first_close_pos is not None:
        release_stage_ids = [
            str(s["id"])
            for s in arm_stages[first_close_pos + 1 :]
            if isinstance(s.get("id"), str) and _is_opening_stage(s)
        ]
    else:
        release_stage_ids = [
            str(s["id"])
            for s in arm_stages
            if isinstance(s.get("id"), str) and _is_opening_stage(s)
        ]

    release_idx: int | None = None
    for j in range(settled_idx + 1, len(samples)):
        sid_j = sid_list[j]
        if any(_same_stage_id(sid_j, rid) for rid in release_stage_ids):
            release_idx = j
            break
        g_j = goal_list[j]
        if g_j is not None and g_j >= 0.5:
            release_idx = j
            break
        ap_j, ap_prev = ap_list[j], ap_list[j - 1]
        if (
            g_j is None
            and ap_j is not None
            and ap_prev is not None
            and ap_prev < engaged_max_ap_m
            and (ap_j >= engaged_max_ap_m or (ap_j - ap_prev) > 0.006)
        ):
            release_idx = j
            break

    return settled_idx, release_idx


def _box_aspect_ratio(box_xyxy: tuple[float, float, float, float]) -> float | None:
    w = max(0.0, float(box_xyxy[2]) - float(box_xyxy[0]))
    h = max(0.0, float(box_xyxy[3]) - float(box_xyxy[1]))
    if w <= 1e-6 or h <= 1e-6:
        return None
    return float(w / h)


def compute_l1_measurements(
    samples: list[AlignedVisualSample],
    *,
    held_track_by_arm: dict[str, str] | None = None,
    action: dict[str, Any] | None = None,
    profile: Any = None,
    arm_occlusion_thresh: float = DEFAULT_ARM_OCCLUSION_THRESH,
    co_motion_occlusion_thresh: float = DEFAULT_CO_MOTION_OCCLUSION_THRESH,
    collateral_disp_px: float = DEFAULT_COLLATERAL_DISP_PX,
    collateral_aspect_delta: float = DEFAULT_COLLATERAL_ASPECT_DELTA,
) -> dict[str, Any]:
    """L1 无状态纯客观物理抽象：计算阶段门控共动残差、遮挡归因、非目标扰动与事件关键帧候选。"""
    held_map = {str(arm): str(tid) for arm, tid in (held_track_by_arm or {}).items() if arm and tid}
    held_tids = set(held_map.values())

    # 1. 为每帧每个目标解析客观可见度、FK 重叠率与面积比（缺连杆/标定诚实回报 None/"unknown"）
    baseline_area: dict[str, int] = {}
    baseline_centroid: dict[str, tuple[float, float]] = {}
    baseline_aspect: dict[str, float | None] = {}
    per_track_timeline: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

    for s in samples:
        all_segs = _collect_all_link_segments(s.proprio)
        for tid, obs in s.tracks.items():
            if tid not in baseline_area and obs.area_px > 0 and obs.object_score_logit > 0.0:
                baseline_area[tid] = int(obs.area_px)
                baseline_centroid[tid] = obs.centroid_uv
                baseline_aspect[tid] = _box_aspect_ratio(obs.box_xyxy)
            b_area = baseline_area.get(tid)
            area_ratio = (float(obs.area_px) / float(b_area)) if (b_area and b_area > 0) else None
            if obs.arm_overlap_frac is not None:
                overlap: float | None = float(np.clip(obs.arm_overlap_frac, 0.0, 1.0))
            else:
                overlap = compute_arm_overlap_frac(
                    obs.box_xyxy,
                    all_segs,
                    s.K,
                    s.T_world_camera,
                    image_size_wh=s.image_size_wh,
                )
            vis = classify_visibility(
                obs.object_score_logit,
                obs.area_px,
                area_ratio=area_ratio,
                arm_overlap_frac=overlap,
                arm_occlusion_thresh=arm_occlusion_thresh,
            )
            per_track_timeline[tid].append(
                dict(
                    frame_index=s.frame_index,
                    executed_step=s.executed_step,
                    stage_id=s.stage_id,
                    observation_id=s.observation_id,
                    monotonic_s=s.monotonic_s,
                    clock_sync=s.clock_sync,
                    centroid_uv=obs.centroid_uv,
                    box_xyxy=obs.box_xyxy,
                    area_px=int(obs.area_px),
                    area_ratio=area_ratio,
                    aspect_ratio=_box_aspect_ratio(obs.box_xyxy),
                    object_score_logit=float(obs.object_score_logit),
                    arm_overlap_frac=round(overlap, 3) if overlap is not None else None,
                    visibility=vis,
                )
            )

    # 2. 视觉-运动学共动残差（严格按 grasp_settled -> release 阶段门控，消除 approach/释放后假漂移）
    held_co_motion: dict[str, dict[str, Any]] = {}
    co_motion_traces: dict[str, list[dict[str, Any]]] = {}

    for arm, tid in held_map.items():
        settled_idx, release_idx = _resolve_holding_window(samples, arm, action=action, profile=profile)
        anchor_du: np.ndarray | None = None
        anchor_step: int | None = None
        anchor_stage: str | None = None
        release_step: int | None = (
            samples[release_idx].executed_step
            if (release_idx is not None and 0 <= release_idx < len(samples))
            else None
        )
        prev_obj_uv: np.ndarray | None = None
        prev_ee_uv: np.ndarray | None = None
        tracked_frames = 0
        window_frames = 0
        occluded_frames = 0
        peak_drift_px: float | None = None
        peak_drift_m: float | None = None
        peak_drift_step: int | None = None
        peak_drift_stage: str | None = None
        peak_drift_obs_id: str | None = None
        vel_cosines: list[float] = []
        terminal_logit: float | None = None
        terminal_vis: str = "unknown"
        trace_rows: list[dict[str, Any]] = []

        t_rows = {row["frame_index"]: row for row in per_track_timeline.get(tid, [])}
        for s_idx, s in enumerate(samples):
            row = t_rows.get(s.frame_index)
            if row is None:
                continue
            terminal_logit = float(row["object_score_logit"])
            terminal_vis = str(row["visibility"])
            overlap = row["arm_overlap_frac"]
            in_holding_window = settled_idx is not None and s_idx >= settled_idx and (
                release_idx is None or s_idx < release_idx
            )

            # 非持物阶段（approach 抓前或 release 释放后）不锁存 anchor_du、不计入共动漂移
            if not in_holding_window:
                prev_obj_uv = None
                prev_ee_uv = None
                trace_rows.append(
                    dict(
                        frame_index=s.frame_index,
                        executed_step=s.executed_step,
                        stage_id=s.stage_id,
                        observation_id=s.observation_id,
                        clock_sync=s.clock_sync,
                        visibility=row["visibility"],
                        arm_overlap_frac=overlap,
                        object_score_logit=terminal_logit,
                        ee_drift_px=None,
                        ee_drift_approx_m=None,
                        holding_phase="pre_grasp" if (settled_idx is None or s_idx < settled_idx) else "post_release",
                    )
                )
                continue

            window_frames += 1
            # 优先投影 +15cm 指垫夹持中心 grasp_center_m，兼容旧样本 tcp_position_m
            arm_state = (s.proprio.arms.get(arm) if (s.proprio and isinstance(s.proprio.arms, dict)) else None) or {}
            ee_world = arm_state.get("grasp_center_m")
            if ee_world is None:
                ee_world = arm_state.get("tcp_position_m")
            ee_proj = project_world_point(ee_world, s.K, s.T_world_camera)
            ee_uv = np.array([ee_proj[0], ee_proj[1]], dtype=np.float64) if ee_proj is not None else None
            z_cam = ee_proj[2] if ee_proj is not None else None

            if row["visibility"] == "occluded_by_arm" or (
                overlap is not None and float(overlap) >= co_motion_occlusion_thresh
            ):
                occluded_frames += 1
                trace_rows.append(
                    dict(
                        frame_index=s.frame_index,
                        executed_step=s.executed_step,
                        stage_id=s.stage_id,
                        observation_id=s.observation_id,
                        clock_sync=s.clock_sync,
                        visibility=row["visibility"],
                        arm_overlap_frac=overlap,
                        object_score_logit=terminal_logit,
                        ee_drift_px=None,
                        ee_drift_approx_m=None,
                        holding_phase="holding",
                    )
                )
                prev_obj_uv = None
                prev_ee_uv = None
                continue

            if s.clock_sync != "matched" or ee_uv is None:
                trace_rows.append(
                    dict(
                        frame_index=s.frame_index,
                        executed_step=s.executed_step,
                        stage_id=s.stage_id,
                        observation_id=s.observation_id,
                        clock_sync=s.clock_sync,
                        visibility=row["visibility"],
                        arm_overlap_frac=overlap,
                        object_score_logit=terminal_logit,
                        ee_drift_px=None,
                        ee_drift_approx_m=None,
                        holding_phase="holding",
                    )
                )
                continue

            obj_uv = np.array(row["centroid_uv"], dtype=np.float64)
            drift_px: float | None = None
            drift_m: float | None = None
            if row["visibility"] == "visible":
                tracked_frames += 1
                if anchor_du is None:
                    anchor_du = obj_uv - ee_uv
                    anchor_step = s.executed_step if s.executed_step is not None else s.frame_index
                    anchor_stage = s.stage_id
                drift_px = float(np.linalg.norm((obj_uv - ee_uv) - anchor_du))
                fx = float(np.asarray(s.K, dtype=np.float64)[0, 0]) if s.K is not None else 0.0
                if z_cam is not None and abs(fx) > 1e-6:
                    drift_m = float(drift_px * z_cam / abs(fx))
                if peak_drift_px is None or drift_px > peak_drift_px:
                    peak_drift_px = drift_px
                    peak_drift_m = drift_m
                    peak_drift_step = s.executed_step
                    peak_drift_stage = s.stage_id
                    peak_drift_obs_id = s.observation_id
                if prev_obj_uv is not None and prev_ee_uv is not None:
                    v_obj = obj_uv - prev_obj_uv
                    v_ee = ee_uv - prev_ee_uv
                    n_obj = float(np.linalg.norm(v_obj))
                    n_ee = float(np.linalg.norm(v_ee))
                    if n_obj >= 1.0 and n_ee >= 1.0:
                        vel_cosines.append(float(np.clip(np.dot(v_obj, v_ee) / (n_obj * n_ee), -1.0, 1.0)))
                prev_obj_uv = obj_uv
                prev_ee_uv = ee_uv

            trace_rows.append(
                dict(
                    frame_index=s.frame_index,
                    executed_step=s.executed_step,
                    stage_id=s.stage_id,
                    observation_id=s.observation_id,
                    clock_sync=s.clock_sync,
                    visibility=row["visibility"],
                    arm_overlap_frac=overlap,
                    object_score_logit=terminal_logit,
                    ee_drift_px=round(drift_px, 2) if drift_px is not None else None,
                    ee_drift_approx_m=round(drift_m, 4) if drift_m is not None else None,
                    holding_phase="holding",
                )
            )

        co_motion_traces[tid] = trace_rows
        co_moved_frac = round(float(tracked_frames) / float(window_frames), 3) if window_frames > 0 else None
        held_co_motion[arm] = dict(
            track_id=tid,
            tracked_frames=int(tracked_frames),
            holding_window_frames=int(window_frames),
            co_moved_frac=co_moved_frac,
            anchor_step=anchor_step,
            anchor_stage=anchor_stage,
            release_step=release_step,
            occluded_frames=int(occluded_frames),
            peak_ee_drift_px=round(peak_drift_px, 2) if peak_drift_px is not None else None,
            peak_ee_drift_approx_m=round(peak_drift_m, 4) if peak_drift_m is not None else None,
            vel_cosine_mean=round(float(np.mean(vel_cosines)), 3) if vel_cosines else None,
            terminal_obj_logit=round(terminal_logit, 2) if terminal_logit is not None else None,
            terminal_visibility=terminal_vis,
            _peak_meta=dict(step=peak_drift_step, stage_id=peak_drift_stage, obs_id=peak_drift_obs_id),
        )

    # 3. 遮挡/可见度状态跃迁区间（合并连续同态区段；缺失 arm_overlap_frac 保持 None）
    visibility_transitions: list[dict[str, Any]] = []
    for tid in sorted(per_track_timeline.keys()):
        rows = per_track_timeline[tid]
        idx = 0
        while idx < len(rows):
            vis = rows[idx]["visibility"]
            if vis != "visible":
                j = idx
                ov_vals = [float(rows[idx]["arm_overlap_frac"])] if rows[idx]["arm_overlap_frac"] is not None else []
                while j + 1 < len(rows) and rows[j + 1]["visibility"] == vis:
                    j += 1
                    if rows[j]["arm_overlap_frac"] is not None:
                        ov_vals.append(float(rows[j]["arm_overlap_frac"]))
                st0 = rows[idx]["executed_step"] if rows[idx]["executed_step"] is not None else rows[idx]["frame_index"]
                st1 = rows[j]["executed_step"] if rows[j]["executed_step"] is not None else rows[j]["frame_index"]
                visibility_transitions.append(
                    dict(
                        track_id=tid,
                        event=vis,
                        step_range=[int(st0), int(st1)],
                        arm_overlap_frac=round(max(ov_vals), 3) if ov_vals else None,
                        _obs_id=rows[idx]["observation_id"],
                        _stage_id=rows[idx]["stage_id"],
                    )
                )
                idx = j + 1
            else:
                idx += 1

    # 4. 全桌面非目标扰动（静止压缩为计数，仅变动目标输出客观位移/面积比/长宽比）
    stationary_other_count = 0
    collateral_motion: list[dict[str, Any]] = []
    for tid in sorted(per_track_timeline.keys()):
        if tid in held_tids:
            continue
        rows = [r for r in per_track_timeline[tid] if r["clock_sync"] == "matched" and r["visibility"] == "visible"]
        if len(rows) < 2 or tid not in baseline_centroid:
            stationary_other_count += 1
            continue
        base_c = np.array(baseline_centroid[tid], dtype=np.float64)
        base_ar = baseline_aspect.get(tid)
        max_disp = 0.0
        onset_row: dict[str, Any] | None = None
        last_row = rows[-1]
        for r in rows[1:]:
            disp = float(np.linalg.norm(np.array(r["centroid_uv"], dtype=np.float64) - base_c))
            ar_diff = (
                abs(float(r["aspect_ratio"]) - float(base_ar))
                if (base_ar is not None and r["aspect_ratio"] is not None)
                else 0.0
            )
            if disp > max_disp:
                max_disp = disp
            if onset_row is None and (disp >= collateral_disp_px or ar_diff >= collateral_aspect_delta):
                onset_row = r
        final_ar = last_row["aspect_ratio"]
        ar_shift = abs(float(final_ar) - float(base_ar)) if (base_ar is not None and final_ar is not None) else 0.0
        if onset_row is None and max_disp < collateral_disp_px and ar_shift < collateral_aspect_delta:
            stationary_other_count += 1
            continue
        trigger = onset_row or last_row
        collateral_motion.append(
            dict(
                track_id=tid,
                onset_stage_id=trigger["stage_id"],
                onset_step=trigger["executed_step"] if trigger["executed_step"] is not None else trigger["frame_index"],
                displacement_px=round(max_disp, 2),
                area_ratio=round(float(last_row["area_ratio"]), 3) if last_row["area_ratio"] is not None else None,
                aspect_ratio_before_after=(
                    [round(float(base_ar), 2), round(float(final_ar), 2)]
                    if (base_ar is not None and final_ar is not None)
                    else None
                ),
                keyframe_obs_id=trigger["observation_id"],
            )
        )
    collateral_motion.sort(key=lambda item: -float(item["displacement_px"]))

    return dict(
        per_track_timeline=dict(per_track_timeline),
        held_co_motion=held_co_motion,
        co_motion_traces=co_motion_traces,
        visibility_transitions=visibility_transitions,
        stationary_other_count=int(stationary_other_count),
        collateral_motion=collateral_motion,
    )


def select_visual_keyframes(
    samples: list[AlignedVisualSample],
    l1: dict[str, Any],
    *,
    max_keyframes: int = DEFAULT_MAX_KEYFRAMES,
) -> list[dict[str, Any]]:
    """选择最多 4 个轻量事件关键帧句柄（默认 0 中间图入上下文）。"""
    keyframes: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, Any, Any]] = set()

    def _add(event: str, stage_id: str | None, step: int | None, obs_id: str | None, track_id: str | None, val: Any) -> None:
        if len(keyframes) >= max_keyframes:
            return
        dedup_k = (event, step, track_id)
        if dedup_k in seen_keys:
            return
        seen_keys.add(dedup_k)
        keyframes.append(
            dict(
                event=event,
                stage_id=stage_id,
                executed_step=step,
                observation_id=obs_id,
                track_id=track_id,
                metric_value=val,
            )
        )

    # 1. 最大共动漂移帧
    for arm_row in (l1.get("held_co_motion") or {}).values():
        meta = arm_row.get("_peak_meta") or {}
        if arm_row.get("peak_ee_drift_px") is not None and arm_row["peak_ee_drift_px"] > 0.0:
            _add(
                "peak_ee_drift",
                meta.get("stage_id"),
                meta.get("step"),
                meta.get("obs_id"),
                arm_row.get("track_id"),
                arm_row.get("peak_ee_drift_px"),
            )

    # 2. 遮挡/消失跃迁首帧
    for tr in l1.get("visibility_transitions") or []:
        _add(
            str(tr["event"]),
            tr.get("_stage_id"),
            tr["step_range"][0] if tr.get("step_range") else None,
            tr.get("_obs_id"),
            tr.get("track_id"),
            tr.get("arm_overlap_frac"),
        )

    # 3. 显著非目标扰动起始帧
    for col in l1.get("collateral_motion") or []:
        _add(
            "collateral_motion",
            col.get("onset_stage_id"),
            col.get("onset_step"),
            col.get("keyframe_obs_id"),
            col.get("track_id"),
            col.get("displacement_px"),
        )

    # 4. 终态帧句柄
    if samples and len(keyframes) < max_keyframes:
        last = samples[-1]
        _add("terminal", last.stage_id, last.executed_step, last.observation_id, None, None)

    return keyframes[:max_keyframes]


# -------------------- L2 紧凑上下文生成（严格 <300 tokens）与只读 visual_guard 求值 --------------------


def estimate_json_tokens(obj: Any) -> int:
    """保守估算紧凑 JSON 载荷的 Token 数（按 3.5 字符/token 估算）。"""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return int(math.ceil(len(text) / 3.5))


def has_visual_tracks_content(vt: dict[str, Any] | None) -> bool:
    """判断 `visual_tracks` 是否包含真实追踪目标数据；无任何有效目标时抑制空块输出以节省上下文。"""
    if not isinstance(vt, dict) or int(vt.get("frames_evaluated") or 0) <= 0:
        return False
    return bool(
        vt.get("held_co_motion")
        or int(vt.get("stationary_other_count") or 0) > 0
        or vt.get("collateral_motion")
    )


def build_visual_tracks_summary(
    *,
    camera_id: str,
    samples: list[AlignedVisualSample],
    frames_dropped: int,
    l1: dict[str, Any],
    max_tokens: int = DEFAULT_MAX_SUMMARY_TOKENS,
) -> dict[str, Any]:
    """L2 层：构造严格 `<300 tokens` 的紧凑客观 `visual_tracks` 字典（零裁判说教、零图像字节）。"""
    frames_eval = len(samples)
    if frames_eval >= 2:
        dt = max(0.0, float(samples[-1].monotonic_s) - float(samples[0].monotonic_s))
        eff_hz = round(float(frames_eval - 1) / dt, 2) if dt > 1e-4 else 0.0
    elif frames_eval == 1:
        eff_hz = 0.0
    else:
        eff_hz = 0.0

    matched_cnt = sum(1 for s in samples if s.clock_sync == "matched")
    if frames_eval == 0 or matched_cnt == 0:
        clock_sync_status = "unknown"
    elif matched_cnt == frames_eval:
        clock_sync_status = "matched"
    else:
        clock_sync_status = "partial"

    held_clean: dict[str, dict[str, Any]] = {}
    for arm, row in (l1.get("held_co_motion") or {}).items():
        held_clean[arm] = {k: v for k, v in row.items() if not k.startswith("_")}

    vis_clean = [
        {k: v for k, v in tr.items() if not k.startswith("_")}
        for tr in (l1.get("visibility_transitions") or [])
    ]
    col_clean = list(l1.get("collateral_motion") or [])
    keyframes = select_visual_keyframes(samples, l1, max_keyframes=DEFAULT_MAX_KEYFRAMES)

    summary: dict[str, Any] = dict(
        camera_id=str(camera_id),
        frames_evaluated=int(frames_eval),
        frames_dropped=int(frames_dropped),
        effective_hz=float(eff_hz),
        clock_sync_status=clock_sync_status,
        held_co_motion=held_clean,
        stationary_other_count=int(l1.get("stationary_other_count", 0)),
        collateral_motion=col_clean,
    )
    if vis_clean:
        summary["visibility_transitions"] = vis_clean
    if keyframes:
        summary["event_keyframes"] = keyframes

    # 严格执行 <300 tokens 硬预算：极端多目标扰动场景按幅值截断列表，绝不膨胀上下文
    while estimate_json_tokens(summary) > max_tokens:
        if summary.get("event_keyframes") and len(summary["event_keyframes"]) > 1:
            summary["event_keyframes"] = summary["event_keyframes"][:-1]
        elif summary.get("visibility_transitions") and len(summary["visibility_transitions"]) > 1:
            summary["visibility_transitions"] = summary["visibility_transitions"][:-1]
        elif summary.get("collateral_motion") and len(summary["collateral_motion"]) > 1:
            summary["collateral_motion"] = summary["collateral_motion"][:-1]
        elif summary.get("event_keyframes"):
            summary.pop("event_keyframes", None)
        elif summary.get("visibility_transitions"):
            summary.pop("visibility_transitions", None)
        elif summary.get("collateral_motion"):
            summary["collateral_motion"] = []
            break
        else:
            break
    return summary


def _visual_ledger_token_cost(obj: Any) -> int:
    """双重保守估算 `visual_ledger` Token 成本（取 `chars/3.5` 与宿主 `ceil(utf8_bytes/4)` 之大者）。"""
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return max(int(math.ceil(len(text) / 3.5)), -(-len(text.encode("utf-8")) // 4))


def _compute_unsampled_step_ranges(
    samples: list[AlignedVisualSample],
    total_native_steps: int | None,
    *,
    frames_dropped: int = 0,
) -> tuple[str, list[list[int]]]:
    """根据实际视觉采样步序列与动作总步数客观计算采样覆盖状态与未采样缺测区间 `[start, end]`。"""
    sampled_steps = sorted(
        {
            int(s.executed_step)
            for s in samples
            if isinstance(s.executed_step, int) and not isinstance(s.executed_step, bool)
        }
    )
    total = int(total_native_steps) if isinstance(total_native_steps, int) and total_native_steps >= 0 else None
    if not sampled_steps:
        if total is not None and total > 0:
            return "unsampled", [[0, total]]
        return ("unsampled" if not samples else "unknown_steps"), []

    gaps: list[list[int]] = []
    n = len(sampled_steps)
    if n == 1:
        s0 = sampled_steps[0]
        if s0 > 0:
            gaps.append([0, s0 - 1])
        if total is not None and s0 < total:
            gaps.append([s0 + 1, total])
        return "sparse", gaps
    if n == 2:
        s0, s1 = sampled_steps[0], sampled_steps[1]
        if s0 > 0:
            gaps.append([0, s0 - 1])
        if s1 - s0 > 1:
            gaps.append([s0 + 1, s1 - 1])
        if total is not None and s1 < total:
            gaps.append([s1 + 1, total])
        status = "endpoints_only" if (s0 == 0 and (total is None or s1 >= total)) else "sparse"
        return status, gaps

    diffs = [sampled_steps[i + 1] - sampled_steps[i] for i in range(n - 1) if sampled_steps[i + 1] > sampled_steps[i]]
    base_stride = float(np.median(diffs)) if diffs else 1.0
    lead_tol = max(1, int(round(base_stride)))
    gap_thresh = max(2, int(math.ceil(base_stride * 1.5)))
    if sampled_steps[0] > lead_tol:
        gaps.append([0, sampled_steps[0] - 1])
    for i in range(n - 1):
        if sampled_steps[i + 1] - sampled_steps[i] > gap_thresh:
            gaps.append([sampled_steps[i] + 1, sampled_steps[i + 1] - 1])
    if total is not None and (total - sampled_steps[-1]) > lead_tol:
        gaps.append([sampled_steps[-1] + 1, total])
    status = "partial" if (gaps or int(frames_dropped) > 0) else "continuous"
    return status, gaps


def _normalize_table_for_endpoint_delta(table: Any) -> dict[str, Any] | None:
    """规范化起止观测 3D 物体表：同时支持标准 `columns`/`rows` 与原始 `objects` 列表格式。"""
    if not isinstance(table, dict):
        return None
    if isinstance(table.get("columns"), list) and isinstance(table.get("rows"), list):
        return table
    raw_objects = table.get("objects")
    if isinstance(raw_objects, list):
        rows: list[list[Any]] = []
        persistent = False
        for idx, obj in enumerate(raw_objects):
            if not isinstance(obj, dict):
                continue
            oid = str(obj.get("track_id") or obj.get("id") or f"o{idx + 1}")
            if obj.get("track_id"):
                persistent = True
            centre = obj.get("centre_m")
            if not isinstance(centre, (list, tuple)) or len(centre) != 3:
                continue
            rows.append([oid, [float(v) for v in centre], obj.get("yaw_deg"), obj.get("support") or "unknown"])
        track_meta = dict(table.get("track_meta") or {})
        if persistent and "persistent_ids" not in track_meta:
            track_meta["persistent_ids"] = True
        return dict(
            columns=["id", "centre_m", "yaw_deg", "support"],
            rows=rows,
            track_meta=track_meta,
            **({"held": table["held"]} if isinstance(table.get("held"), dict) else {}),
        )
    return None


def _extract_table_rows_by_id(
    table: dict[str, Any],
    *,
    is_held_fn: Callable[[dict[str, Any]], bool],
) -> dict[str, tuple[list[float], bool]]:
    """提取物体表中带有效 3D `centre_m` 的行坐标及是否属于持物行（供仅对持物行补齐起止位移）。"""
    cols = list(table.get("columns") or [])
    if "id" not in cols or "centre_m" not in cols:
        return {}
    out: dict[str, tuple[list[float], bool]] = {}
    for raw_row in table.get("rows") or []:
        if not isinstance(raw_row, (list, tuple)) or len(raw_row) < len(cols):
            continue
        row = dict(zip(cols, raw_row))
        oid = row.get("id")
        cen = row.get("centre_m")
        if not isinstance(oid, str) or not oid or not isinstance(cen, (list, tuple)) or len(cen) != 3:
            continue
        coords = [float(v) for v in cen]
        if all(math.isfinite(v) for v in coords):
            out[oid] = (coords, bool(is_held_fn(row)))
    return out


def _endpoint_3d_deltas(
    *,
    before_table: dict[str, Any] | None,
    after_table: dict[str, Any] | None,
    samples: list[AlignedVisualSample],
    process_trajectory: dict[str, Any] | None,
    held_track_by_arm: dict[str, str] | None,
) -> dict[str, Any]:
    """从端点标定 `obs3d` 表与 FK 轨迹构建严格米制 3D 端点差分（缺标定/缺表诚实回报 `unknown`）。"""
    out: dict[str, Any] = {}
    held_tids = set((held_track_by_arm or {}).values())
    b_tbl = _normalize_table_for_endpoint_delta(before_table)
    a_tbl = _normalize_table_for_endpoint_delta(after_table)
    if b_tbl is not None and a_tbl is not None:
        from .external.object_table import (
            _is_held_table_row,
            _table_has_persistent_ids,
            compute_object_table_delta,
        )

        delta = compute_object_table_delta(b_tbl, a_tbl)
        raw_moved = list(delta.get("moved") or []) if isinstance(delta, dict) else []
        seen_ids = {str(item.get("after_id") or item.get("before_id")) for item in raw_moved}
        # 仅对被 compute_object_table_delta 跳过的持物行补齐同 ID 3D 起止位移，严禁绕过非持久表重编号与 ID 互换护栏
        persistent_mode = _table_has_persistent_ids(b_tbl) and _table_has_persistent_ids(a_tbl)
        b_rows_map = _extract_table_rows_by_id(b_tbl, is_held_fn=_is_held_table_row)
        a_rows_map = _extract_table_rows_by_id(a_tbl, is_held_fn=_is_held_table_row)
        for oid in sorted(set(b_rows_map.keys()) & set(a_rows_map.keys())):
            if oid in seen_ids:
                continue
            bc, b_held = b_rows_map[oid]
            ac, a_held = a_rows_map[oid]
            if not (b_held or a_held):
                continue
            if not oid.startswith("held_") and not persistent_mode:
                continue
            dv = [ac[0] - bc[0], ac[1] - bc[1], ac[2] - bc[2]]
            disp = math.sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
            if disp >= 0.015 or abs(dv[2]) >= 0.015:
                raw_moved.append(
                    dict(
                        before_id=oid,
                        after_id=oid,
                        delta_m=[round(v, 4) for v in dv],
                        displacement_m=round(disp, 4),
                        lifted=bool(dv[2] >= 0.020),
                    )
                )
        raw_moved.sort(
            key=lambda item: (
                0 if (item.get("before_id") in held_tids or item.get("after_id") in held_tids) else 1,
                -float(item.get("displacement_m") or 0.0),
            )
        )
        moved_list: list[dict[str, Any]] = []
        for item in raw_moved[:4]:
            dm = item.get("delta_m")
            if isinstance(dm, list) and len(dm) == 3:
                entry = dict(
                    id=str(item.get("after_id") or item.get("before_id")),
                    d_m=[round(float(v), 3) for v in dm],
                    disp_m=round(float(item.get("displacement_m") or 0.0), 3),
                )
                if item.get("lifted"):
                    entry["lifted"] = True
                moved_list.append(entry)
        out["objects"] = moved_list
        out["objects_status"] = "ok"
    else:
        out["objects"] = None
        out["objects_status"] = "unknown"

    arms_fk: dict[str, dict[str, Any]] = {}
    # 优先从标定 FK 采样点或 process_trajectory 关键帧计算各活跃臂起止 3D 位移（单位 m）
    by_arm_pts: dict[str, list[np.ndarray]] = collections.defaultdict(list)
    for s in samples:
        if s.proprio is None or not isinstance(s.proprio.arms, dict):
            continue
        for arm, st in s.proprio.arms.items():
            if not isinstance(st, dict):
                continue
            pt = st.get("grasp_center_m") if st.get("grasp_center_m") is not None else st.get("tcp_position_m")
            if pt is None:
                continue
            arr = np.asarray(pt, dtype=np.float64).reshape(-1)
            if arr.size == 3 and np.isfinite(arr).all():
                by_arm_pts[str(arm)].append(arr)
    for arm, pts in by_arm_pts.items():
        if len(pts) >= 2:
            dv = pts[-1] - pts[0]
            disp = float(np.linalg.norm(dv))
            if disp >= 0.002 or arm in (held_track_by_arm or {}):
                arms_fk[arm] = dict(d_m=[round(float(v), 3) for v in dv], disp_m=round(disp, 3))
    if not arms_fk and isinstance(process_trajectory, dict):
        kfs = process_trajectory.get("event_keyframes") or []
        start_kf = next((k for k in kfs if isinstance(k, dict) and k.get("event") == "start" and k.get("tcp_position_m")), None)
        end_kf = next((k for k in kfs if isinstance(k, dict) and k.get("event") == "terminal" and k.get("tcp_position_m")), None)
        if start_kf is not None and end_kf is not None:
            p0 = np.asarray(start_kf["tcp_position_m"], dtype=np.float64).reshape(-1)
            p1 = np.asarray(end_kf["tcp_position_m"], dtype=np.float64).reshape(-1)
            if p0.size == 3 and p1.size == 3 and np.isfinite(p0).all() and np.isfinite(p1).all():
                dv = p1 - p0
                arms_fk["primary"] = dict(d_m=[round(float(v), 3) for v in dv], disp_m=round(float(np.linalg.norm(dv)), 3))
    out["arms_fk"] = arms_fk if arms_fk else None
    return out


def has_visual_ledger_content(vl: dict[str, Any] | None) -> bool:
    """判断 `visual_ledger` 是否包含真实追踪目标、持物共动、遮挡跃迁、静止背景或端点 3D 物体差分（零目标数据时抑制空块）。"""
    if not isinstance(vl, dict):
        return False
    ep = vl.get("endpoint_delta_3d_m") if isinstance(vl.get("endpoint_delta_3d_m"), dict) else {}
    return bool(
        vl.get("held")
        or vl.get("transitions")
        or int(vl.get("stationary_others") or 0) > 0
        or (isinstance(ep.get("objects"), list) and len(ep["objects"]) > 0)
    )


def build_visual_ledger(
    *,
    camera_id: str,
    samples: list[AlignedVisualSample],
    l1: dict[str, Any],
    frames_dropped: int = 0,
    total_native_steps: int | None = None,
    before_table: dict[str, Any] | None = None,
    after_table: dict[str, Any] | None = None,
    process_trajectory: dict[str, Any] | None = None,
    held_track_by_arm: dict[str, str] | None = None,
    max_tokens: int = DEFAULT_VISUAL_LEDGER_MAX_TOKENS,
) -> dict[str, Any]:
    """构建严格 `<250 tokens` 的标定 3D `visual_ledger`（端点 3D 米制差分 + 中间帧时序/共动占比/遮挡/稀疏跃迁 + 显式未采样区间）。"""
    frames_eval = len(samples)
    if frames_eval >= 2:
        dt = max(0.0, float(samples[-1].monotonic_s) - float(samples[0].monotonic_s))
        eff_hz: float | None = round(float(frames_eval - 1) / dt, 2) if dt > 1e-4 else None
    else:
        eff_hz = None

    matched_cnt = sum(1 for s in samples if s.clock_sync == "matched")
    if frames_eval == 0 or matched_cnt == 0:
        clock_sync = "unknown"
    elif matched_cnt == frames_eval:
        clock_sync = "matched"
    else:
        clock_sync = "partial"

    sampling_status, unsampled_ranges = _compute_unsampled_step_ranges(
        samples, total_native_steps, frames_dropped=frames_dropped
    )
    sampling: dict[str, Any] = dict(
        camera=str(camera_id),
        frames=int(frames_eval),
        dropped=int(frames_dropped),
        hz=eff_hz,
        clock_sync=clock_sync,
        status=sampling_status,
        unsampled_step_ranges=unsampled_ranges,
    )

    endpoint_delta = _endpoint_3d_deltas(
        before_table=before_table,
        after_table=after_table,
        samples=samples,
        process_trajectory=process_trajectory,
        held_track_by_arm=held_track_by_arm,
    )

    held_out: dict[str, dict[str, Any]] = {}
    for arm, row in (l1.get("held_co_motion") or {}).items():
        h_entry: dict[str, Any] = dict(
            id=row.get("track_id"),
            anchor_step=row.get("anchor_step"),
            co_moved_frac=row.get("co_moved_frac"),
            occluded=int(row.get("occluded_frames") or 0),
            peak_drift_px=row.get("peak_ee_drift_px"),
            peak_drift_m=row.get("peak_ee_drift_approx_m"),
            vel_cos=row.get("vel_cosine_mean"),
            end_vis=row.get("terminal_visibility") or "unknown",
        )
        if row.get("release_step") is not None:
            h_entry["release_step"] = row["release_step"]
        held_out[str(arm)] = h_entry

    transitions: list[dict[str, Any]] = []
    for tr in (l1.get("visibility_transitions") or [])[:3]:
        transitions.append(
            dict(
                t="vis",
                id=tr.get("track_id"),
                ev=tr.get("event"),
                steps=tr.get("step_range"),
                arm_ov=tr.get("arm_overlap_frac"),
            )
        )
    for col in (l1.get("collateral_motion") or [])[:2]:
        transitions.append(
            dict(
                t="col",
                id=col.get("track_id"),
                step=col.get("onset_step"),
                disp_px=col.get("displacement_px"),
            )
        )

    ledger: dict[str, Any] = dict(
        sampling=sampling,
        endpoint_delta_3d_m=endpoint_delta,
        stationary_others=int(l1.get("stationary_other_count", 0)),
    )
    if held_out:
        ledger["held"] = held_out
    else:
        ledger["held_binding"] = "unknown"
    if transitions:
        ledger["transitions"] = transitions

    # 严格执行 <250 tokens 硬预算（双重校验 char/3.5 与 utf8_bytes/4）
    budget = min(int(max_tokens), 249)
    while _visual_ledger_token_cost(ledger) > budget:
        if ledger.get("transitions"):
            ledger["transitions"] = ledger["transitions"][:-1]
            if not ledger["transitions"]:
                ledger.pop("transitions", None)
        elif isinstance(endpoint_delta.get("objects"), list) and len(endpoint_delta["objects"]) > 1:
            endpoint_delta["objects"] = endpoint_delta["objects"][:-1]
        elif len(sampling.get("unsampled_step_ranges") or []) > 2:
            rngs = sampling["unsampled_step_ranges"]
            sampling["unsampled_step_ranges"] = [rngs[0], [rngs[1][0], rngs[-1][1]]]
        elif endpoint_delta.get("arms_fk") is not None:
            endpoint_delta["arms_fk"] = None
        elif "stationary_others" in ledger:
            ledger.pop("stationary_others", None)
        else:
            break
    return ledger


def _read_guard_field(spec: Any, key: str, default: Any) -> Any:
    if isinstance(spec, dict):
        val = spec.get(key, default)
    else:
        val = getattr(spec, key, default)
    return default if val is None else val


def evaluate_visual_guard_from_l1(
    guard_spec: Any,
    *,
    samples: list[AlignedVisualSample],
    l1: dict[str, Any],
) -> dict[str, Any]:
    """纯只读 `evaluate_visual_guard(guard_spec)` 求值接口（供 D1-A 调用，零副作用、零隐藏阈值）。

    诚实性硬规则：
    - 默认 `mode == "off"` 永不触发。
    - `arm_overlap_frac >= ignore_when_arm_overlap_gte` 的手臂遮挡帧与 `clock_sync != "matched"` 帧
      严格豁免，绝不累加连续触发计数。
    - 实际覆盖率 `effective_hz < min_coverage_hz` 时如实回报 `coverage_status="insufficient_coverage"`。
    """
    mode = str(_read_guard_field(guard_spec, "mode", "off")).strip().lower()
    target_id = str(_read_guard_field(guard_spec, "target_id", "") or "").strip() or None
    max_drift = float(_read_guard_field(guard_spec, "max_ee_drift_px", 24.0))
    min_logit = float(_read_guard_field(guard_spec, "min_obj_logit", -1.0))
    consec_req = max(1, int(_read_guard_field(guard_spec, "consecutive_frames", 2)))
    ignore_overlap = float(_read_guard_field(guard_spec, "ignore_when_arm_overlap_gte", 0.75))
    min_cov_hz = float(_read_guard_field(guard_spec, "min_coverage_hz", 2.0))

    effective_spec = dict(
        mode=mode,
        target_id=target_id,
        max_ee_drift_px=max_drift,
        min_obj_logit=min_logit,
        consecutive_frames=consec_req,
        ignore_when_arm_overlap_gte=ignore_overlap,
        min_coverage_hz=min_cov_hz,
    )

    frames_eval = len(samples)
    if frames_eval >= 2:
        dt = max(0.0, float(samples[-1].monotonic_s) - float(samples[0].monotonic_s))
        eff_hz = round(float(frames_eval - 1) / dt, 2) if dt > 1e-4 else 0.0
    else:
        eff_hz = 0.0

    if mode == "off" or not target_id:
        return dict(
            triggered=False,
            mode=mode,
            target_id=target_id,
            effective_visual_guard=effective_spec,
            coverage_status="not_applicable",
            effective_hz=eff_hz,
            frames_evaluated=frames_eval,
            occluded_exempt_frames=0,
            clock_unsynced_exempt_frames=0,
            consecutive_violations=0,
            measured_drift_px=None,
            obj_logit=None,
            arm_overlap_frac=None,
            onset_step=None,
            onset_obs_id=None,
        )

    if mode != "co_motion_loss":
        raise ValueError(f"unsupported_visual_guard_mode:{mode}")

    # 优先读取 L1 共动轨迹；若目标未在 held_map 中，则回退读取 per_track_timeline（仅检查 logit 与遮挡）
    rows = (l1.get("co_motion_traces") or {}).get(target_id)
    if rows is None:
        rows = (l1.get("per_track_timeline") or {}).get(target_id, [])

    occluded_exempt = 0
    unsynced_exempt = 0
    consec = 0
    triggered = False
    trigger_row: dict[str, Any] | None = None
    last_valid_row: dict[str, Any] | None = None

    for row in rows:
        if row.get("clock_sync") != "matched":
            unsynced_exempt += 1
            continue
        raw_ov = row.get("arm_overlap_frac")
        overlap = float(raw_ov) if raw_ov is not None else None
        if (overlap is not None and overlap >= ignore_overlap) or row.get("visibility") == "occluded_by_arm":
            occluded_exempt += 1
            continue
        last_valid_row = row
        drift_val = row.get("ee_drift_px")
        logit_val = row.get("object_score_logit")
        drift_bad = (drift_val is not None) and (float(drift_val) > max_drift)
        logit_bad = (logit_val is not None) and (float(logit_val) < min_logit)
        if drift_bad or logit_bad:
            consec += 1
            if consec >= consec_req and not triggered:
                triggered = True
                trigger_row = row
        else:
            consec = 0

    coverage_ok = (frames_eval >= 2 and eff_hz >= min_cov_hz) or (min_cov_hz <= 0.0 and frames_eval >= 1)
    coverage_status = "ok" if coverage_ok else "insufficient_coverage"
    report_row = trigger_row or last_valid_row or {}
    return dict(
        triggered=bool(triggered),
        mode=mode,
        target_id=target_id,
        effective_visual_guard=effective_spec,
        coverage_status=coverage_status,
        effective_hz=eff_hz,
        frames_evaluated=frames_eval,
        occluded_exempt_frames=int(occluded_exempt),
        clock_unsynced_exempt_frames=int(unsynced_exempt),
        consecutive_violations=int(consec),
        measured_drift_px=report_row.get("ee_drift_px"),
        obj_logit=report_row.get("object_score_logit"),
        arm_overlap_frac=report_row.get("arm_overlap_frac"),
        onset_step=report_row.get("executed_step") if triggered else None,
        onset_obs_id=report_row.get("observation_id") if triggered else None,
    )


# -------------------- 可插拔流式客户端与 VisualRolloutTracker 门面 --------------------


def _select_affinity_endpoint(raw_endpoint: str, session_id: str) -> str:
    """复用 `_service_http.route_endpoint`（Rendezvous 哈希）亲和路由，与 `obs3d`/`object_table` 100% 一致。"""
    raw = str(raw_endpoint or "").strip()
    if not raw:
        return ""
    return route_endpoint(raw, str(session_id))


def make_sam31_stream_step_fn(
    endpoint: str,
    *,
    session_id: str,
    camera_id: str | None = None,
    epoch: int | None = None,
    timeout_s: float = 2.0,
    max_consecutive_errors: int = 2,
) -> Callable[[VisualFramePacket], list[dict[str, Any]]]:
    """构造面向 `/stream_step`（未初始化时自动 `/stream_init`）的轻量非阻塞 Keep-Alive HTTP 旁路回调。

    - 统一复用 `_service_http.route_endpoint`（Rendezvous 哈希）与 HTTP/1.1 Keep-Alive 连接池，
      支持直连 `:8333` 或经 `:8331` 无锁代理透传，连续失败达到阈值时熔断降级，绝不阻断物理执行。
    """
    base = _select_affinity_endpoint(endpoint, session_id)
    state = {"consecutive_errors": 0, "tripped": False}

    def _post_json(path_suffix: str, payload: dict[str, Any], req_timeout_s: float) -> tuple[int, dict[str, Any]]:
        if urllib.request.urlopen is _STDLIB_URLOPEN:
            return post_json_endpoint(
                base,
                path_suffix,
                payload,
                req_timeout_s,
            )
        req = urllib.request.Request(
            base.rstrip("/") + path_suffix,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(req_timeout_s)) as resp:
                return int(getattr(resp, "status", 200)), json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            body_txt = ""
            try:
                body_txt = err.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            try:
                parsed = json.loads(body_txt) if body_txt else {}
            except ValueError:
                parsed = {"status": "error", "error": body_txt[:200] or f"http_{err.code}"}
            return int(err.code), (parsed if isinstance(parsed, dict) else {"status": "error", "error": str(parsed)[:200]})

    def _run_init_handshake(img_b64: str, cam: str | None) -> dict[str, Any] | None:
        init_payload: dict[str, Any] = dict(
            session_id=session_id,
            image_b64=img_b64,
            pixel_domain="raw",
            phrases=["object"],
            generic_phrases=["object"],
            return_masks=False,
            priority="init",
            timeout_s=max(float(timeout_s), 5.0),
        )
        if cam:
            init_payload["camera_id"] = cam
        try:
            status_code, ans = _post_json("/stream_init", init_payload, max(float(timeout_s), 5.0))
            if status_code >= 400:
                state["consecutive_errors"] += 1
                if state["consecutive_errors"] >= max_consecutive_errors:
                    state["tripped"] = True
                return None
            return ans
        except Exception:
            state["consecutive_errors"] += 1
            if state["consecutive_errors"] >= max_consecutive_errors:
                state["tripped"] = True
            return None

    def _call(packet: VisualFramePacket) -> list[dict[str, Any]]:
        if packet.precomputed_tracks is not None:
            return list(packet.precomputed_tracks)
        if not packet.image_bytes or state["tripped"] or not base:
            return []
        cam = camera_id
        img_b64 = base64.b64encode(packet.image_bytes).decode("ascii")
        payload: dict[str, Any] = dict(
            session_id=session_id,
            image_b64=img_b64,
            pixel_domain="raw",
            priority="terminal" if packet.must_deliver else "progress",
            return_masks=False,
            include_occluded=True,
            timeout_s=float(timeout_s),
        )
        if cam:
            payload["camera_id"] = cam
        if isinstance(epoch, int) and not isinstance(epoch, bool):
            payload["epoch"] = int(epoch)
        cap_seq = packet.sim_step if packet.sim_step is not None else packet.executed_step
        if isinstance(cap_seq, int) and not isinstance(cap_seq, bool):
            payload["capture_seq"] = int(cap_seq)
        try:
            status_code, ans = _post_json("/stream_step", payload, float(timeout_s))
        except Exception:
            state["consecutive_errors"] += 1
            if state["consecutive_errors"] >= max_consecutive_errors:
                state["tripped"] = True
            return []

        err_blob = str(ans.get("error") or "") + " " + str(ans.get("reason") or "")
        if status_code == 422 or (ans.get("status") != "ok" and "session_not_initialized" in err_blob):
            ans = _run_init_handshake(img_b64, cam)
            if ans is None:
                return []
        elif status_code >= 400:
            state["consecutive_errors"] += 1
            if state["consecutive_errors"] >= max_consecutive_errors:
                state["tripped"] = True
            return []

        state["consecutive_errors"] = 0
        if ans.get("status") != "ok" or ans.get("skipped"):
            return []
        return list(ans.get("instances") or [])

    return _call


def _parse_track_observations(raw_instances: list[dict[str, Any]]) -> dict[str, TrackObservation]:
    out: dict[str, TrackObservation] = {}
    for inst in raw_instances:
        tid = str(inst.get("track_id") or "").strip()
        if not tid:
            continue
        box = inst.get("box_xyxy") or [0.0, 0.0, 0.0, 0.0]
        bx = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        cent = inst.get("centroid_uv")
        if cent is not None and len(cent) >= 2:
            cuv = (float(cent[0]), float(cent[1]))
        else:
            cuv = (0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]))
        logit = float(inst.get("object_score_logit", inst.get("obj_logit", 4.0 if int(inst.get("area", 0)) > 0 else -4.0)))
        ov = inst.get("arm_overlap_frac")
        out[tid] = TrackObservation(
            track_id=tid,
            centroid_uv=cuv,
            box_xyxy=bx,
            area_px=int(inst.get("area", inst.get("area_px", 0))),
            object_score_logit=logit,
            arm_overlap_frac=float(ov) if ov is not None else None,
        )
    return out


class VisualRolloutTracker:
    """可插拔的 L0 → L1 → L2 视觉过程追踪器。

    - 支持异步后台线程消费 `LatestFrameQueue(maxsize=2)`（生产旁路），也支持同步直喂（单元测试/离线回放）。
    - 始终保持无状态客观测量，严禁写入裁判性结论；暴露只读 `evaluate_visual_guard(guard_spec)` 供 D1-A 调用。
    """

    def __init__(
        self,
        *,
        camera_id: str = "cam_head",
        held_track_by_arm: dict[str, str] | None = None,
        track_step_fn: Callable[[VisualFramePacket], list[dict[str, Any]]] | None = None,
        action: dict[str, Any] | None = None,
        profile: Any = None,
        async_worker: bool = False,
        queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        max_step_delta: int = DEFAULT_MAX_STEP_DELTA,
        max_clock_skew_s: float = DEFAULT_MAX_CLOCK_SKEW_S,
        arm_occlusion_thresh: float = DEFAULT_ARM_OCCLUSION_THRESH,
        co_motion_occlusion_thresh: float = DEFAULT_CO_MOTION_OCCLUSION_THRESH,
        stream_max_hz: float | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.camera_id = str(camera_id)
        self.held_track_by_arm = dict(held_track_by_arm or {})
        self._track_step_fn = track_step_fn
        self._action = action if isinstance(action, dict) else None
        self._profile = profile
        self._max_step_delta = int(max_step_delta)
        self._max_clock_skew_s = float(max_clock_skew_s)
        self._arm_occlusion_thresh = float(arm_occlusion_thresh)
        self._co_motion_occlusion_thresh = float(co_motion_occlusion_thresh)
        self.stream_max_hz = resolve_stream_max_hz(stream_max_hz) if stream_max_hz is not None else None
        self._min_progress_interval_s = (1.0 / self.stream_max_hz) if self.stream_max_hz is not None else None
        self._clock_fn = clock_fn

        self._lock = threading.RLock()
        self._proprio_samples: list[ProprioSample] = []
        self._aligned_samples: list[AlignedVisualSample] = []
        self._prev_monotonic_s: float | None = None
        self._prev_step: int | None = None
        self._worker_errors: int = 0
        self._l1_push_errors: int = 0
        self._guard_cursor: dict[str, int] = {}
        self._l1_push_cursor: dict[str, int] = {}
        self._l1_snapshot_callback: Callable[[dict[str, Any]], None] | None = None
        self._last_snapshot: tuple[list[AlignedVisualSample], dict[str, Any]] | None = None
        self._last_progress_dispatch_s: float | None = None
        self._deferred_sync_progress: VisualFramePacket | None = None
        self.frames_rate_limited: int = 0

        self.queue = LatestFrameQueue(maxsize=queue_maxsize)
        self._async_worker = bool(async_worker)
        self._thread: threading.Thread | None = None
        if self._async_worker:
            self._thread = threading.Thread(target=self._worker_loop, name="ni-rua-visual-bypass", daemon=True)
            self._thread.start()

    def _bypasses_rate_limit(self, packet: VisualFramePacket) -> bool:
        """终态帧（`must_deliver`）、显式边界帧（`bypass_rate_limit`）与首帧永远绕过限频立即执行。"""
        return bool(packet.must_deliver or packet.bypass_rate_limit or self._last_progress_dispatch_s is None)

    def set_action_context(self, *, action: dict[str, Any] | None = None, profile: Any = None) -> None:
        """补充动作阶段声明与本体配置（用于 `grasp_settled -> release` 阶段门控与指垫中心投影）。"""
        with self._lock:
            if isinstance(action, dict):
                self._action = action
            if profile is not None:
                self._profile = profile

    def set_l1_snapshot_callback(self, callback: Callable[[dict[str, Any]], None] | None) -> None:
        """注册或清除每帧 L1 视觉测量产出后的只读快照回调（供 Harness 推送至跨进程 Worker）。"""
        with self._lock:
            self._l1_snapshot_callback = callback if callable(callback) else None

    def record_proprio(self, sample: ProprioSample) -> None:
        """记录一条 25 Hz 本体 FK/夹爪采样。"""
        with self._lock:
            self._proprio_samples.append(sample)

    def submit_frame(self, packet: VisualFramePacket) -> bool:
        """提交一帧主视角旁路图像；异步模式下严格非阻塞（Latest-Frame-Wins + 可选 `stream_max_hz` 限频）。"""
        if self._async_worker:
            return self.queue.push(packet)
        if self._min_progress_interval_s is None or self._bypasses_rate_limit(packet):
            # 若已有更旧或同期的冷却暂存中间帧，优先帧直接将其作废并补齐 frames_dropped，杜绝漏计与倒序
            if self._deferred_sync_progress is not None and _packet_is_not_newer_than(self._deferred_sync_progress, packet):
                self._deferred_sync_progress = None
                self.queue.frames_dropped += 1
            now_s = float(self._clock_fn())
            is_first = self._last_progress_dispatch_s is None
            self._process_packet(packet)
            if (not packet.must_deliver and not packet.bypass_rate_limit) or is_first:
                self._last_progress_dispatch_s = now_s
            return True
        now_s = float(self._clock_fn())
        if (now_s - self._last_progress_dispatch_s) < self._min_progress_interval_s:
            # 冷却窗口内保留最新候选帧，替换更旧候选并记录限频计数
            if self._deferred_sync_progress is not None:
                self.queue.frames_dropped += 1
            self._deferred_sync_progress = packet
            self.frames_rate_limited += 1
            return True
        if self._deferred_sync_progress is not None:
            self.queue.frames_dropped += 1
        self._deferred_sync_progress = None
        self._process_packet(packet)
        self._last_progress_dispatch_s = now_s
        return True

    def _dispatch_worker_packet(self, pkt: VisualFramePacket, *, is_progress: bool) -> None:
        try:
            now_s = float(self._clock_fn())
            is_first = self._last_progress_dispatch_s is None
            self._process_packet(pkt)
            if is_progress or is_first:
                self._last_progress_dispatch_s = now_s
        except Exception:
            with self._lock:
                self._worker_errors += 1
        finally:
            self.queue.mark_done(is_priority=(not is_progress))

    def _worker_loop(self) -> None:
        while True:
            pkt = self.queue.pop(timeout_s=0.02)
            if pkt is None:
                if self.queue.is_closed():
                    return
                continue
            is_priority = bool(pkt.must_deliver or pkt.bypass_rate_limit)
            if is_priority or self._min_progress_interval_s is None or self._last_progress_dispatch_s is None:
                self._dispatch_worker_packet(pkt, is_progress=(not is_priority))
                if is_priority:
                    stale_q = self.queue.drop_stale_progress_up_to(pkt)
                    if stale_q > 0:
                        self.frames_rate_limited += stale_q
                continue

            # 普通中间过程帧受 stream_max_hz 限频：窗口未到前保留最新候选，若终态/边界帧到达立即抢占放行并作废更旧候选
            pending_prog = pkt
            dispatched = False
            try:
                while True:
                    deadline = self._last_progress_dispatch_s + self._min_progress_interval_s
                    if float(self._clock_fn()) >= deadline:
                        pending_prog, n_sup = self.queue.supersede_progress_with_latest(pending_prog)
                        if n_sup > 0:
                            self.frames_rate_limited += n_sup
                        dispatched = True
                        self._dispatch_worker_packet(pending_prog, is_progress=True)
                        break
                    prio_pkt = self.queue.wait_for_priority_or_deadline(deadline, self._clock_fn)
                    if prio_pkt is not None:
                        self._dispatch_worker_packet(prio_pkt, is_progress=False)
                        stale_q = self.queue.drop_stale_progress_up_to(prio_pkt)
                        if stale_q > 0:
                            self.frames_rate_limited += stale_q
                        if _packet_is_not_newer_than(pending_prog, prio_pkt):
                            # 优先帧已推进时间/步序，作废被超越的旧中间候选，杜绝倒序派发污染终态
                            self.frames_rate_limited += 1
                            self.queue.frames_dropped += 1
                            break
                        continue
                    if self.queue.is_closed():
                        self.frames_rate_limited += 1
                        self.queue.frames_dropped += 1
                        break
                    pending_prog, n_sup = self.queue.supersede_progress_with_latest(pending_prog)
                    if n_sup > 0:
                        self.frames_rate_limited += n_sup
                    if float(self._clock_fn()) >= self._last_progress_dispatch_s + self._min_progress_interval_s:
                        dispatched = True
                        self._dispatch_worker_packet(pending_prog, is_progress=True)
                        break
            finally:
                if not dispatched:
                    self.queue.mark_done(is_priority=False)

    def _process_packet(self, packet: VisualFramePacket) -> None:
        if packet.precomputed_tracks is not None:
            raw_tracks = list(packet.precomputed_tracks)
        elif self._track_step_fn is not None:
            raw_tracks = list(self._track_step_fn(packet) or [])
        else:
            raw_tracks = []

        parsed = _parse_track_observations(raw_tracks)
        with self._lock:
            matched_proprio, sync_status, skew = pair_frame_with_proprio(
                packet,
                self._proprio_samples,
                prev_monotonic_s=self._prev_monotonic_s,
                prev_step=self._prev_step,
                max_step_delta=self._max_step_delta,
                max_clock_skew_s=self._max_clock_skew_s,
            )
            if sync_status == "matched":
                self._prev_monotonic_s = float(packet.monotonic_s)
                cur_step = packet.sim_step if packet.sim_step is not None else packet.executed_step
                if cur_step is not None:
                    self._prev_step = int(cur_step)
            self._aligned_samples.append(
                AlignedVisualSample(
                    frame_index=len(self._aligned_samples),
                    camera_id=packet.camera_id or self.camera_id,
                    monotonic_s=float(packet.monotonic_s),
                    executed_step=packet.executed_step,
                    sim_step=packet.sim_step,
                    stage_id=packet.stage_id,
                    observation_id=packet.observation_id,
                    clock_sync=sync_status,
                    clock_skew_s=skew,
                    tracks=parsed,
                    proprio=matched_proprio,
                    K=packet.K,
                    T_world_camera=packet.T_world_camera,
                    image_size_wh=packet.image_size_wh,
                )
            )
        self._emit_l1_snapshot()

    @staticmethod
    def _effective_hz(samples: list[AlignedVisualSample]) -> float:
        frames_eval = len(samples)
        if frames_eval >= 2:
            dt = max(0.0, float(samples[-1].monotonic_s) - float(samples[0].monotonic_s))
            return round(float(frames_eval - 1) / dt, 2) if dt > 1e-4 else 0.0
        return 0.0

    @staticmethod
    def _format_guard_sample(
        tid: str,
        row: Mapping[str, Any],
        *,
        eff_hz: float,
        ts_by_idx: Mapping[int, float],
        stage_id: str | None = None,
        step_index: int | None = None,
    ) -> dict[str, Any]:
        fidx = int(row["frame_index"])
        return dict(
            target_id=tid,
            ee_drift_px=row.get("ee_drift_px"),
            obj_logit=row.get("object_score_logit"),
            arm_overlap_frac=row.get("arm_overlap_frac"),
            clock_sync=str(row.get("clock_sync") or "unknown"),
            effective_hz=eff_hz,
            frame_index=fidx,
            step_index=row.get("executed_step") if row.get("executed_step") is not None else step_index,
            stage_id=row.get("stage_id") or stage_id,
            timestamp_s=ts_by_idx.get(fidx),
            visibility=row.get("visibility"),
            keyframe_obs_id=row.get("observation_id"),
        )

    def _emit_l1_snapshot(self) -> None:
        """在注册了快照回调时，使用独立游标增量构建最新 L1 视觉快照并锁外推送。"""
        with self._lock:
            cb = self._l1_snapshot_callback
        if cb is None:
            return
        samples, l1 = self._compute_l1_snapshot()
        if not samples:
            return
        eff_hz = self._effective_hz(samples)
        ts_by_idx = {s.frame_index: s.monotonic_s for s in samples}
        co_traces = l1.get("co_motion_traces") or {}
        per_track = l1.get("per_track_timeline") or {}
        all_tids = list(dict.fromkeys([*co_traces.keys(), *per_track.keys()]))
        fresh_samples: list[dict[str, Any]] = []
        with self._lock:
            for tid in all_tids:
                rows = co_traces.get(tid)
                if rows is None:
                    rows = per_track.get(tid, [])
                if not rows:
                    continue
                cursor = int(self._l1_push_cursor.get(tid, -1))
                new_rows = [r for r in rows if int(r.get("frame_index", -1)) > cursor]
                if not new_rows:
                    continue
                self._l1_push_cursor[tid] = max(int(r["frame_index"]) for r in new_rows)
                for r in new_rows:
                    fresh_samples.append(self._format_guard_sample(tid, r, eff_hz=eff_hz, ts_by_idx=ts_by_idx))
        if fresh_samples:
            try:
                cb({"effective_hz": eff_hz, "samples": fresh_samples})
            except Exception:
                with self._lock:
                    self._l1_push_errors += 1

    def _compute_l1_snapshot(self) -> tuple[list[AlignedVisualSample], dict[str, Any]]:
        with self._lock:
            samples = list(self._aligned_samples)
            held = dict(self.held_track_by_arm)
            action = self._action
            profile = self._profile
        l1 = compute_l1_measurements(
            samples,
            held_track_by_arm=held,
            action=action,
            profile=profile,
            arm_occlusion_thresh=self._arm_occlusion_thresh,
            co_motion_occlusion_thresh=self._co_motion_occlusion_thresh,
        )
        return samples, l1

    def evaluate_visual_guard(self, guard_spec: Any) -> dict[str, Any]:
        """只读求值当前 L1 轨迹是否满足 `guard_spec` 条件（供 D1-A 调用，无任何副作用）。"""
        samples, l1 = self._compute_l1_snapshot()
        return evaluate_visual_guard_from_l1(guard_spec, samples=samples, l1=l1)

    def sample_visual_guard(
        self,
        target_id: str,
        *,
        stage_id: str | None = None,
        step_index: int | None = None,
    ) -> list[dict[str, Any]] | None:
        """对齐 D1-A `VisualGuardMeasurementSource` 协议：增量返回新到达的 L1 客观测量样本。

        无新帧时返回 `None`；每条样本严格包含 `target_id`、`ee_drift_px`、`obj_logit`、
        `arm_overlap_frac`、`clock_sync`、`effective_hz`、`frame_index`、`step_index`、`stage_id`、
        `timestamp_s`、`visibility` 与 `keyframe_obs_id`。
        """
        tid = str(target_id or "").strip()
        if not tid:
            return None
        samples, l1 = self._compute_l1_snapshot()
        if not samples:
            return None
        eff_hz = self._effective_hz(samples)

        rows = (l1.get("co_motion_traces") or {}).get(tid)
        if rows is None:
            rows = (l1.get("per_track_timeline") or {}).get(tid, [])
        if not rows:
            return None

        with self._lock:
            cursor = int(self._guard_cursor.get(tid, -1))
            new_rows = [r for r in rows if int(r.get("frame_index", -1)) > cursor]
            if not new_rows:
                return None
            self._guard_cursor[tid] = max(int(r["frame_index"]) for r in new_rows)

        ts_by_idx = {s.frame_index: s.monotonic_s for s in samples}
        return [
            self._format_guard_sample(
                tid,
                r,
                eff_hz=eff_hz,
                ts_by_idx=ts_by_idx,
                stage_id=stage_id,
                step_index=step_index,
            )
            for r in new_rows
        ]

    def flush(self, timeout_s: float = 1.0) -> None:
        """等待异步队列排空（限频开启时确保全部必达/终态帧与在途推理完成后收口，不空等过期中间帧冷却）。"""
        if not self._async_worker:
            return
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        prio_only = self._min_progress_interval_s is not None
        while self.queue.has_work(priority_only=prio_only) and time.monotonic() < deadline:
            time.sleep(0.005)

    def finalize(self, *, held_track_by_arm: dict[str, str] | None = None, flush_timeout_s: float = 0.5) -> dict[str, Any]:
        """动作终态收口：排空旁路队列、关闭后台线程并产出 `<300 tokens` 紧凑 `visual_tracks` 摘要。"""
        if held_track_by_arm:
            with self._lock:
                self.held_track_by_arm.update({str(k): str(v) for k, v in held_track_by_arm.items() if k and v})
        self.flush(timeout_s=flush_timeout_s)
        self.close()
        if self._deferred_sync_progress is not None:
            self._deferred_sync_progress = None
            self.queue.frames_dropped += 1
        samples, l1 = self._compute_l1_snapshot()
        self._last_snapshot = (samples, l1)
        return build_visual_tracks_summary(
            camera_id=self.camera_id,
            samples=samples,
            frames_dropped=self.queue.frames_dropped,
            l1=l1,
        )

    def build_visual_ledger(
        self,
        *,
        total_native_steps: int | None = None,
        before_table: dict[str, Any] | None = None,
        after_table: dict[str, Any] | None = None,
        process_trajectory: dict[str, Any] | None = None,
        max_tokens: int = DEFAULT_VISUAL_LEDGER_MAX_TOKENS,
    ) -> dict[str, Any]:
        """复用已收口 L1 快照构建 `<250 tokens` 标定 3D `visual_ledger`（零重复 L1 计算）。"""
        if self._last_snapshot is not None:
            samples, l1 = self._last_snapshot
        else:
            samples, l1 = self._compute_l1_snapshot()
        with self._lock:
            held = dict(self.held_track_by_arm)
        return build_visual_ledger(
            camera_id=self.camera_id,
            samples=samples,
            l1=l1,
            frames_dropped=self.queue.frames_dropped,
            total_native_steps=total_native_steps,
            before_table=before_table,
            after_table=after_table,
            process_trajectory=process_trajectory,
            held_track_by_arm=held,
            max_tokens=max_tokens,
        )

    def close(self) -> None:
        """立即关闭旁路队列与后台线程，确保退出零残留。"""
        self.queue.close()
        th = self._thread
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)
        self._thread = None


# -------------------- 供 Harness / ProcessRolloutTracker 使用的最小侵入辅助钩子 --------------------


def _read_artifact_bytes(store: Any, ref: Any) -> bytes | None:
    """兼容真实 `Store.artifact(ref) -> (meta, Path)` 及单测桩 `get_artifact(ref)` 读取字节载荷。"""
    if store is None or not isinstance(ref, str) or not ref:
        return None
    if hasattr(store, "artifact"):
        try:
            res = store.artifact(ref)
            if isinstance(res, tuple) and len(res) >= 2:
                payload = res[1]
                if hasattr(payload, "read_bytes"):
                    return payload.read_bytes()
                if isinstance(payload, (bytes, bytearray)):
                    return bytes(payload)
            elif hasattr(res, "read_bytes"):
                return res.read_bytes()
            elif isinstance(res, (bytes, bytearray)):
                return bytes(res)
        except Exception:
            return None
    if hasattr(store, "get_artifact"):
        try:
            data = store.get_artifact(ref)
            return bytes(data) if isinstance(data, (bytes, bytearray)) else None
        except Exception:
            return None
    return None


def _read_artifact_json(store: Any, ref: Any) -> dict[str, Any] | None:
    """读取并解析 JSON artifact（如 `calibration_ref`、`pose_sample_ref`、`robot_state_ref`）。"""
    raw = _read_artifact_bytes(store, ref)
    if not raw:
        return None
    try:
        doc = json.loads(raw.decode("utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def _select_camera_entry(cameras: Any, camera_id: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """兼容真实 NI-RUA `list[dict]` 与测试用 `dict[str, dict]` 两种 `bundle['cameras']` 结构。"""
    if isinstance(cameras, list):
        if not cameras:
            return None, None
        if camera_id:
            for item in cameras:
                if isinstance(item, dict) and str(item.get("camera_id") or "") == str(camera_id):
                    return str(camera_id), item
        first = next((item for item in cameras if isinstance(item, dict)), None)
        if first is None:
            return None, None
        return str(first.get("camera_id") or camera_id or "cam_head"), first
    if isinstance(cameras, dict) and cameras:
        chosen = camera_id if (camera_id and camera_id in cameras) else next(iter(cameras.keys()))
        entry = cameras.get(chosen)
        return (str(chosen), entry) if isinstance(entry, dict) else (None, None)
    return None, None


def extract_camera_packet_from_bundle(
    progress_value: dict[str, Any] | None,
    bundle: dict[str, Any] | None,
    *,
    camera_id: str | None = None,
    store: Any = None,
    must_deliver: bool = False,
) -> VisualFramePacket | None:
    """从已发布观测包 `bundle`（支持真实 list `cameras` + artifact refs 与内联 dict）提取 L0 `VisualFramePacket`。"""
    if not isinstance(bundle, dict):
        return None
    obs_id = bundle.get("observation_id")
    chosen_cam, cam_entry = _select_camera_entry(bundle.get("cameras"), camera_id)
    if not chosen_cam or not isinstance(cam_entry, dict):
        return None

    img_bytes = cam_entry.get("image_bytes")
    if img_bytes is None and store is not None:
        ref = cam_entry.get("rgb_ref") or cam_entry.get("image_ref")
        img_bytes = _read_artifact_bytes(store, ref)

    K_raw = cam_entry.get("K")
    T_raw = cam_entry.get("T_world_camera")
    if (K_raw is None or T_raw is None) and store is not None:
        cal_doc = _read_artifact_json(store, cam_entry.get("calibration_ref"))
        if isinstance(cal_doc, dict):
            cal_cam = (cal_doc.get("cameras") or {}).get(chosen_cam) if isinstance(cal_doc.get("cameras"), dict) else cal_doc
            if isinstance(cal_cam, dict):
                if K_raw is None and cal_cam.get("K") is not None:
                    K_raw = cal_cam["K"]
                if T_raw is None and cal_cam.get("T_world_camera") is not None:
                    T_raw = cal_cam["T_world_camera"]
        if T_raw is None:
            pose_doc = _read_artifact_json(store, cam_entry.get("pose_sample_ref"))
            if isinstance(pose_doc, dict):
                pose_cam = (pose_doc.get("cameras") or {}).get(chosen_cam) if isinstance(pose_doc.get("cameras"), dict) else pose_doc
                if isinstance(pose_cam, dict) and pose_cam.get("T_world_camera") is not None:
                    T_raw = pose_cam["T_world_camera"]

    K = np.asarray(K_raw, dtype=np.float64) if K_raw is not None else None
    T = np.asarray(T_raw, dtype=np.float64) if T_raw is not None else None
    img_wh = None
    if cam_entry.get("width") and cam_entry.get("height"):
        img_wh = (int(cam_entry["width"]), int(cam_entry["height"]))

    pv = progress_value if isinstance(progress_value, dict) else {}
    raw_exec = pv.get("executed_steps")
    exec_step = int(raw_exec) if isinstance(raw_exec, (int, float)) and not isinstance(raw_exec, bool) else None
    raw_sim = bundle.get("sim_step", pv.get("sim_step"))
    sim_step = int(raw_sim) if isinstance(raw_sim, (int, float)) and not isinstance(raw_sim, bool) else None
    mono = pv.get("monotonic_s", bundle.get("monotonic_s"))
    mono_f = float(mono) if isinstance(mono, (int, float)) and not isinstance(mono, bool) else time.monotonic()

    return VisualFramePacket(
        camera_id=str(chosen_cam),
        monotonic_s=mono_f,
        executed_step=exec_step,
        sim_step=sim_step,
        stage_id=pv.get("stage_id"),
        observation_id=str(obs_id) if isinstance(obs_id, str) and obs_id else None,
        image_bytes=img_bytes if isinstance(img_bytes, (bytes, bytearray)) else None,
        image_size_wh=img_wh,
        K=K,
        T_world_camera=T,
        must_deliver=bool(must_deliver),
    )


def _extract_grasp_center_m(arm_val: dict[str, Any], *, profile: Any = None) -> list[float] | None:
    """与 `compact_trajectory_summary.py:60-71` 同源计算指垫夹持中心 `grasp_center_m`（+15cm 沿 `link6` +x 轴）。"""
    gc_explicit = arm_val.get("grasp_center_m")
    if isinstance(gc_explicit, (list, tuple, np.ndarray)) and len(gc_explicit) == 3:
        arr = np.asarray(gc_explicit, dtype=np.float64)
        if np.isfinite(arr).all():
            return arr.tolist()
    gp = arm_val.get("grasp_pose")
    if isinstance(gp, dict) and isinstance(gp.get("position_m"), (list, tuple, np.ndarray)) and len(gp["position_m"]) == 3:
        arr = np.asarray(gp["position_m"], dtype=np.float64)
        if np.isfinite(arr).all():
            return arr.tolist()

    prof = profile if profile is not None else ARX_X5_PROFILE
    grip_spec = getattr(prof, "gripper", None) or ARX_X5_PROFILE.gripper
    offset_m = (
        float(grip_spec.grasp_reference_offset_m)
        if getattr(grip_spec, "grasp_reference", None) == "tcp_offset" and getattr(grip_spec, "grasp_reference_offset_m", None) is not None
        else 0.0
    )
    raw_app = getattr(grip_spec, "approach_axis_local", None)
    app_axis = (
        np.asarray(raw_app, dtype=np.float64).reshape(3)
        if isinstance(raw_app, (list, tuple, np.ndarray)) and len(raw_app) == 3
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    tcp_link = getattr(prof, "tcp_link", None) or ARX_X5_PROFILE.tcp_link
    tcp_cfg_id = getattr(prof, "tcp_config_id", None) or ARX_X5_PROFILE.tcp_config_id

    # 1. 公开 FK link6_pose / tcp_pose（含 rotation_matrix）
    l6 = arm_val.get(f"{tcp_link}_pose") or arm_val.get("link6_pose") or arm_val.get("tcp_pose")
    if isinstance(l6, dict) and "position_m" in l6:
        pos = np.asarray(l6["position_m"], dtype=np.float64).reshape(-1)
        if pos.size == 3 and np.isfinite(pos).all():
            rot = l6.get("rotation_matrix")
            if rot is not None:
                rot_arr = np.asarray(rot, dtype=np.float64)
                if rot_arr.shape == (3, 3) and np.isfinite(rot_arr).all():
                    return (pos + offset_m * (rot_arr @ app_axis)).tolist()
            return pos.tolist()

    # 2. 实测 measured_ee_pose / ee_pose（含 quaternion_xyzw -> 旋转矩阵 +15cm 偏移）
    ee = arm_val.get("measured_ee_pose") or arm_val.get("ee_pose")
    if isinstance(ee, dict) and "position_m" in ee:
        pos = np.asarray(ee["position_m"], dtype=np.float64).reshape(-1)
        if pos.size == 3 and np.isfinite(pos).all():
            quat = ee.get("quaternion_xyzw")
            if isinstance(quat, (list, tuple, np.ndarray)) and len(quat) == 4:
                q_arr = np.asarray(quat, dtype=np.float64).reshape(4)
                norm = float(np.linalg.norm(q_arr))
                if np.isfinite(q_arr).all() and norm > 1e-12:
                    qx, qy, qz, qw = (float(v / norm) for v in q_arr)
                    rot_mat = quat_wxyz_to_matrix(np.array([qw, qx, qy, qz], dtype=np.float64))
                    if offset_m > 0.0 and ee.get("tcp_config_id") in (None, tcp_cfg_id):
                        return (pos + offset_m * (rot_mat @ app_axis)).tolist()
            return pos.tolist()

    # 3. 兼容仅有裸三维坐标的轻量测试载荷
    raw_tcp = arm_val.get("tcp_position_m") or arm_val.get("ee_position_m")
    if raw_tcp is not None:
        arr = np.asarray(raw_tcp, dtype=np.float64).reshape(-1)
        if arr.size == 3 and np.isfinite(arr).all():
            return arr.tolist()
    return None


def _extract_aperture_and_goal(arm_val: dict[str, Any]) -> tuple[float | None, float | None]:
    """提取实测双指物理孔径 [m]（兼容 `gripper.position_m` / `measured_jaw.position_m` / `aperture_m`）及目标开度。"""
    aperture: float | None = None
    raw_ap = arm_val.get("aperture_m")
    if isinstance(raw_ap, (int, float)) and not isinstance(raw_ap, bool) and math.isfinite(float(raw_ap)):
        aperture = float(raw_ap)
    jaw = arm_val.get("measured_jaw") if isinstance(arm_val.get("measured_jaw"), dict) else None
    if jaw is None and isinstance(arm_val.get("gripper"), dict):
        g_dict = arm_val["gripper"]
        if g_dict.get("position_source_kind") in (None, "measurement"):
            jaw = g_dict
    if aperture is None and isinstance(jaw, dict):
        j_ap = jaw.get("aperture_m")
        if isinstance(j_ap, (int, float)) and not isinstance(j_ap, bool) and math.isfinite(float(j_ap)):
            aperture = float(j_ap)
        else:
            pos = jaw.get("position_m")
            if isinstance(pos, (list, tuple, np.ndarray)) and len(pos) > 0:
                arr = np.asarray(pos, dtype=np.float64).reshape(-1)
                if np.isfinite(arr).all():
                    aperture = max(0.0, float(arr[0])) * 2.0 if arr.size == 1 else float(sum(max(0.0, float(v)) for v in arr[:2]))

    goal: float | None = None
    for key in ("jaw_goal_normalized", "jaw_command_normalized"):
        val = arm_val.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            goal = float(val)
            break
    if goal is None and isinstance(arm_val.get("gripper"), dict):
        for key in ("goal_normalized", "command_normalized"):
            val = arm_val["gripper"].get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                goal = float(val)
                break
    return aperture, goal


def proprio_sample_from_robot_state(
    robot_state: dict[str, Any] | None,
    *,
    executed_step: int | None = None,
    sim_step: int | None = None,
    stage_id: str | None = None,
    monotonic_s: float | None = None,
    profile: Any = None,
) -> ProprioSample | None:
    """将标准 `robot_state` 映射为 L0 `ProprioSample`：同源投影 +15cm 指垫中心 `grasp_center_m`、解析真实孔径与 `link_segments_m`。"""
    if not isinstance(robot_state, dict) or not isinstance(robot_state.get("arms"), dict):
        return None
    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, arm_val in robot_state["arms"].items():
        if not isinstance(arm_val, dict):
            continue
        gc = _extract_grasp_center_m(arm_val, profile=profile)
        aperture, goal = _extract_aperture_and_goal(arm_val)
        arms_out[str(arm_name)] = dict(
            grasp_center_m=gc,
            tcp_position_m=gc,
            aperture_m=aperture,
            jaw_goal_normalized=goal,
            link_segments_m=arm_val.get("link_segments_m"),
        )
    s_step = sim_step if sim_step is not None else robot_state.get("sim_step")
    top_segs = robot_state.get("link_segments_m") if isinstance(robot_state.get("link_segments_m"), list) else None
    return ProprioSample(
        monotonic_s=monotonic_s if monotonic_s is not None else time.monotonic(),
        executed_step=executed_step,
        sim_step=int(s_step) if isinstance(s_step, (int, float)) and not isinstance(s_step, bool) else None,
        stage_id=stage_id,
        arms=arms_out,
        link_segments_m=top_segs,
    )


def proprio_sample_from_bundle(
    bundle: dict[str, Any] | None,
    *,
    store: Any = None,
    executed_step: int | None = None,
    sim_step: int | None = None,
    stage_id: str | None = None,
    monotonic_s: float | None = None,
    profile: Any = None,
) -> ProprioSample | None:
    """从 `bundle`（支持内联 `robot_state` 与真实 `robot_state_ref` artifact）解析 L0 `ProprioSample`。"""
    if not isinstance(bundle, dict):
        return None
    rstate = bundle.get("robot_state")
    if not isinstance(rstate, dict) and store is not None and bundle.get("robot_state_ref"):
        rstate = _read_artifact_json(store, bundle.get("robot_state_ref"))
    return proprio_sample_from_robot_state(
        rstate,
        executed_step=executed_step,
        sim_step=sim_step if sim_step is not None else bundle.get("sim_step"),
        stage_id=stage_id,
        monotonic_s=monotonic_s,
        profile=profile,
    )


def _valid_track_id(val: Any) -> str | None:
    if isinstance(val, str):
        s = val.strip()
        if s:
            return s
    return None


def _extract_explicit_object_id(obj: Any) -> str | None:
    """仅从携带显式目标短 ID 的对象中提取 `track_id`；严格拒绝 AABB 碰撞代理盒（`center_m`/`half_extents_m`/`size_m`/`min_m`/`max_m`）。"""
    if isinstance(obj, str):
        return _valid_track_id(obj)
    if not isinstance(obj, dict):
        return None
    for key in ("track_id", "entity_id", "object_id", "target_id"):
        tid = _valid_track_id(obj.get(key))
        if tid:
            return tid
    # 拒绝把 AABB 碰撞代理盒（无显式 track_id/entity_id/object_id）误当成目标身份
    if any(k in obj for k in _AABB_GEOM_KEYS):
        return None
    return _valid_track_id(obj.get("id"))


def _extract_continue_if_target_id(cond: Any) -> str | None:
    if isinstance(cond, dict):
        tid = _valid_track_id(cond.get("target_id"))
        if tid:
            return tid
        for list_key in ("predicates", "all", "any", "checks"):
            items = cond.get(list_key)
            if isinstance(items, list):
                for sub in items:
                    sub_tid = _extract_continue_if_target_id(sub)
                    if sub_tid:
                        return sub_tid
    elif isinstance(cond, list):
        for sub in cond:
            sub_tid = _extract_continue_if_target_id(sub)
            if sub_tid:
                return sub_tid
    return None


def _extract_held_track_map(action: dict[str, Any] | None, *, runtime: Any = None) -> dict[str, str]:
    """提取真实持物目标短引用映射（`arm -> track_id`）；严禁误读 AABB 碰撞盒，缺绑定返回 `{}`（绝不猜测）。"""
    out: dict[str, str] = {}
    if isinstance(action, dict):
        # 1. 显式映射 held_track_by_arm
        htb = action.get("held_track_by_arm")
        if isinstance(htb, dict):
            for arm, raw_id in htb.items():
                tid = _valid_track_id(raw_id)
                if arm and tid:
                    out[str(arm)] = tid

        # 2. 显式携带真实 ID 的 held_object / held_objects（自动跳过纯 AABB 碰撞代理盒）
        ho = action.get("held_object")
        if isinstance(ho, dict):
            ho_arm = ho.get("arm")
            ho_tid = _extract_explicit_object_id(ho)
            if ho_arm and ho_tid:
                out.setdefault(str(ho_arm), ho_tid)
            elif ho_arm is None and ho_tid is None:
                # 兼容 {arm: {track_id: ...}} 映射
                for arm_k, sub_v in ho.items():
                    if arm_k not in _AABB_GEOM_KEYS:
                        sub_tid = _extract_explicit_object_id(sub_v)
                        if sub_tid:
                            out.setdefault(str(arm_k), sub_tid)

        hos = action.get("held_objects")
        if isinstance(hos, list):
            for item in hos:
                if isinstance(item, dict) and item.get("arm"):
                    tid = _extract_explicit_object_id(item)
                    if tid:
                        out.setdefault(str(item["arm"]), tid)
        elif isinstance(hos, dict):
            for arm_k, sub_v in hos.items():
                tid = _extract_explicit_object_id(sub_v)
                if arm_k and tid:
                    out.setdefault(str(arm_k), tid)

        # 3. 各阶段显式声明（visual_guard / continue_if / held_target_id / track_id 及仅限抓取语义的 target_ref.id）
        stages = action.get("stages") if isinstance(action.get("stages"), list) else []
        for st in stages:
            if not isinstance(st, dict):
                continue
            st_arm = st.get("arm")
            st_vg = st.get("visual_guard")
            if isinstance(st_vg, dict):
                vg_arm = st_vg.get("arm") or st_arm
                vg_tid = _valid_track_id(st_vg.get("target_id"))
                if vg_arm and vg_tid:
                    out.setdefault(str(vg_arm), vg_tid)
            if st_arm:
                ci_tid = _extract_continue_if_target_id(st.get("continue_if"))
                if ci_tid:
                    out.setdefault(str(st_arm), ci_tid)
                for key in ("held_target_id", "track_id", "target_track_id"):
                    tid = _valid_track_id(st.get(key))
                    if tid:
                        out.setdefault(str(st_arm), tid)
                tref = st.get("target_ref")
                is_grasp_stage = (
                    str(st.get("kind") or "").strip().lower() in _GRASP_STAGE_KINDS
                    or str(st.get("anchor") or "").strip().lower() == "grasp_center"
                    or _is_tight_closing_stage(st)
                )
                if is_grasp_stage and isinstance(tref, dict):
                    tref_tid = _valid_track_id(tref.get("id") or tref.get("track_id") or tref.get("object_id"))
                    if tref_tid:
                        out.setdefault(str(st_arm), tref_tid)

        # 4. 顶层 visual_guard（显式 arm 或单臂动作）
        vg = action.get("visual_guard")
        if isinstance(vg, dict):
            vg_tid = _valid_track_id(vg.get("target_id"))
            if vg_tid:
                vg_arm = vg.get("arm")
                if vg_arm:
                    out.setdefault(str(vg_arm), vg_tid)
                else:
                    arms = {str(st.get("arm")) for st in stages if isinstance(st, dict) and st.get("arm")}
                    if not arms and action.get("arm"):
                        arms.add(str(action["arm"]))
                    if len(arms) == 1:
                        out.setdefault(next(iter(arms)), vg_tid)

    # 5. 动作前正式观测已确认的持物绑定（WorldObservation3D.held_by_arm / obs3d.attached_table held 行）
    if runtime is not None:
        latest = getattr(runtime, "latest", None)
        obs_id = latest.get("observation_id") if isinstance(latest, dict) else None
        if isinstance(obs_id, str) and obs_id:
            from .world_model import get_world_observation

            wobs = get_world_observation(runtime, obs_id)
            if wobs is not None and getattr(wobs, "held_by_arm", None):
                for arm, oid in wobs.held_by_arm.items():
                    tid = _valid_track_id(oid)
                    if arm and tid:
                        out.setdefault(str(arm), tid)
            else:
                from .external.obs3d import attached_table

                tbl = attached_table(runtime, obs_id)
                if isinstance(tbl, dict):
                    held_dict = tbl.get("held")
                    if isinstance(held_dict, dict):
                        for oid, meta in held_dict.items():
                            if isinstance(meta, dict) and meta.get("arm") and _valid_track_id(oid):
                                out.setdefault(str(meta["arm"]), str(oid))
                    cols = list(tbl.get("columns") or [])
                    if "id" in cols and "support" in cols:
                        id_i, sup_i = cols.index("id"), cols.index("support")
                        for row in tbl.get("rows") or []:
                            if isinstance(row, (list, tuple)) and len(row) > max(id_i, sup_i):
                                sup = str(row[sup_i] or "")
                                tid = _valid_track_id(row[id_i])
                                if sup.startswith("held_") and len(sup) > 5 and tid:
                                    out.setdefault(sup[5:], tid)

    return out


def default_visual_rollout_tracker_factory(
    *,
    action: dict[str, Any] | None = None,
    runtime: Any = None,
) -> VisualRolloutTracker | None:
    """默认 `VisualRolloutTracker` 构造工厂：当开启 `external_perception` 与 `persistent_object_tracking` 时自动启用。"""
    cfg = getattr(runtime, "config", None)
    features = getattr(cfg, "features", None) if cfg is not None else None
    if features is None:
        return None
    if not bool(getattr(features, "external_perception", False)):
        return None
    if not bool(getattr(features, "persistent_object_tracking", False)):
        return None
    endpoint = getattr(features, "vggt_endpoint", None)
    if not isinstance(endpoint, str) or not endpoint.strip():
        return None

    identity = getattr(runtime, "identity", None)
    session_id = str((identity or {}).get("episode_id") or "default").strip() or "default"
    emb = getattr(runtime, "embodiment", None)
    cam_id = str(getattr(emb, "overview_camera", None) or getattr(emb, "primary_camera_id", None) or "cam_head")
    held_map = _extract_held_track_map(action, runtime=runtime)
    rt_epoch = getattr(runtime, "perception_epoch", None)
    epoch_val = int(rt_epoch) if isinstance(rt_epoch, int) and not isinstance(rt_epoch, bool) else None
    stream_max_hz = resolve_stream_max_hz(getattr(features, "sam31_stream_max_hz", None))
    # 主视角不附加 camera_id 后缀，直接复用 Turn-0 object_table(/track) 创建的共享 session_id 记忆库与 o1..oN 编号
    step_fn = make_sam31_stream_step_fn(endpoint, session_id=session_id, camera_id=None, epoch=epoch_val, timeout_s=2.0)
    return VisualRolloutTracker(
        camera_id=cam_id,
        held_track_by_arm=held_map,
        track_step_fn=step_fn,
        action=action,
        profile=emb,
        async_worker=True,
        stream_max_hz=stream_max_hz,
    )
