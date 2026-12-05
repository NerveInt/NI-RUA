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
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np


DEFAULT_QUEUE_MAXSIZE = 2
DEFAULT_MAX_STEP_DELTA = 2
DEFAULT_MAX_CLOCK_SKEW_S = 0.15
DEFAULT_ARM_OCCLUSION_THRESH = 0.75
DEFAULT_CO_MOTION_OCCLUSION_THRESH = 0.85
DEFAULT_COLLATERAL_DISP_PX = 8.0
DEFAULT_COLLATERAL_ASPECT_DELTA = 0.35
DEFAULT_MAX_KEYFRAMES = 4
DEFAULT_MAX_SUMMARY_TOKENS = 280  # 严格留余量确保 < 300 tokens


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
    # 允许单测或上游直接注入已追踪实例列表（跳过 HTTP 调用）
    precomputed_tracks: list[dict[str, Any]] | None = None


@dataclass
class ProprioSample:
    """L0 本体 FK 与夹爪开度采样点。"""

    monotonic_s: float | None = None
    executed_step: int | None = None
    sim_step: int | None = None
    stage_id: str | None = None
    # arm_name -> {tcp_position_m, aperture_m, gripper_command?, link_segments_m?}
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)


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


class LatestFrameQueue:
    """有界非阻塞 `Latest-Frame-Wins` 队列（默认 `maxsize=2`）。

    - 普通中间帧（`must_deliver=False`）入队时若队列已满，立即丢弃最旧的非必达中间帧并记录 `frames_dropped`。
    - 起止/终态帧（`must_deliver=True`）绝不丢弃，保证关键边界完整送达。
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

    def push(self, packet: VisualFramePacket) -> bool:
        """非阻塞压入一帧；返回是否成功入队（队列已关闭时返回 False）。"""
        with self._cond:
            if self._closed:
                return False
            if not packet.must_deliver and len(self._buf) >= self.maxsize:
                # 丢弃最旧的非必达中间帧，保留起止必达帧与最新帧
                dropped = False
                for idx, existing in enumerate(self._buf):
                    if not existing.must_deliver:
                        del self._buf[idx]
                        self.frames_dropped += 1
                        dropped = True
                        break
                if not dropped:
                    # 队列中全是必达帧时，丢弃当前普通中间帧避免无限膨胀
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
            return self._buf.popleft()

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


def compute_arm_overlap_frac(
    box_xyxy: tuple[float, float, float, float],
    link_segments_m: list[Any] | None,
    K: np.ndarray | None,
    T_world_camera: np.ndarray | None,
    *,
    image_size_wh: tuple[int, int] | None = None,
    robot_radius_m: float = 0.055,
) -> float:
    """通过 FK 机械臂连杆胶囊投影计算与目标包围盒的重叠比例 `arm_overlap_frac` ∈ [0, 1]。"""
    if not link_segments_m or K is None or T_world_camera is None:
        return 0.0
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    if x1 <= x0 or y1 <= y0:
        return 0.0
    ix0, iy0 = int(math.floor(x0)), int(math.floor(y0))
    ix1, iy1 = int(math.ceil(x1)), int(math.ceil(y1))
    if image_size_wh is not None:
        W, H = int(image_size_wh[0]), int(image_size_wh[1])
        ix0, iy0 = max(0, ix0), max(0, iy0)
        ix1, iy1 = min(W, ix1), min(H, iy1)
    bw, bh = ix1 - ix0, iy1 - iy0
    if bw <= 0 or bh <= 0:
        return 0.0

    roi = np.zeros((bh, bw), dtype=np.uint8)
    fx = float(np.asarray(K, dtype=np.float64)[0, 0])
    for seg in link_segments_m:
        arr = np.asarray(seg, dtype=np.float64).reshape(-1)
        if arr.size != 6 or not np.isfinite(arr).all():
            continue
        a, b = arr[:3], arr[3:]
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
    arm_overlap_frac: float = 0.0,
    arm_occlusion_thresh: float = DEFAULT_ARM_OCCLUSION_THRESH,
) -> str:
    """基于原生 `object_score_logits` 与 FK 机械臂投影重叠率的三态客观遮挡归因。

    返回值严格属于 `{"visible", "occluded_by_arm", "out_of_view_or_missing"}`。
    """
    logit = float(object_score_logit)
    overlap = float(arm_overlap_frac)
    if overlap >= float(arm_occlusion_thresh) and (
        logit <= 0.0 or int(area_px) <= 0 or (area_ratio is not None and float(area_ratio) <= 0.35)
    ):
        return "occluded_by_arm"
    if logit > 0.0 and int(area_px) > 0:
        return "visible"
    return "out_of_view_or_missing"


def _collect_all_link_segments(proprio: ProprioSample | None) -> list[Any]:
    if proprio is None or not isinstance(proprio.arms, dict):
        return []
    segs: list[Any] = []
    for arm_data in proprio.arms.values():
        if isinstance(arm_data, dict) and arm_data.get("link_segments_m"):
            segs.extend(arm_data["link_segments_m"])
    return segs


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
    arm_occlusion_thresh: float = DEFAULT_ARM_OCCLUSION_THRESH,
    co_motion_occlusion_thresh: float = DEFAULT_CO_MOTION_OCCLUSION_THRESH,
    collateral_disp_px: float = DEFAULT_COLLATERAL_DISP_PX,
    collateral_aspect_delta: float = DEFAULT_COLLATERAL_ASPECT_DELTA,
) -> dict[str, Any]:
    """L1 无状态纯客观物理抽象：计算共动残差、遮挡归因、非目标扰动与事件关键帧候选。"""
    held_map = {str(arm): str(tid) for arm, tid in (held_track_by_arm or {}).items() if arm and tid}
    held_tids = set(held_map.values())

    # 1. 为每帧每个目标解析客观可见度、FK 重叠率与面积比
    baseline_area: dict[str, int] = {}
    baseline_centroid: dict[str, tuple[float, float]] = {}
    baseline_aspect: dict[str, float | None] = {}
    # track_id -> list of per-frame objective records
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
                overlap = float(np.clip(obs.arm_overlap_frac, 0.0, 1.0))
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
                    arm_overlap_frac=round(overlap, 3),
                    visibility=vis,
                )
            )

    # 2. 视觉-运动学共动残差（每条持物臂独立计算）
    held_co_motion: dict[str, dict[str, Any]] = {}
    co_motion_traces: dict[str, list[dict[str, Any]]] = {}  # track_id -> 逐帧共动轨迹（供 visual_guard 只读查询）

    for arm, tid in held_map.items():
        anchor_du: np.ndarray | None = None
        prev_obj_uv: np.ndarray | None = None
        prev_ee_uv: np.ndarray | None = None
        tracked_frames = 0
        occluded_frames = 0
        peak_drift_px: float | None = None
        peak_drift_m: float | None = None
        peak_drift_step: int | None = None
        peak_drift_stage: str | None = None
        peak_drift_obs_id: str | None = None
        vel_cosines: list[float] = []
        terminal_logit: float | None = None
        terminal_vis: str = "out_of_view_or_missing"
        trace_rows: list[dict[str, Any]] = []

        t_rows = {row["frame_index"]: row for row in per_track_timeline.get(tid, [])}
        for s in samples:
            row = t_rows.get(s.frame_index)
            if row is None:
                continue
            terminal_logit = float(row["object_score_logit"])
            terminal_vis = str(row["visibility"])
            overlap = float(row["arm_overlap_frac"])

            # 投影该臂末端 TCP
            arm_state = (s.proprio.arms.get(arm) if (s.proprio and isinstance(s.proprio.arms, dict)) else None) or {}
            ee_proj = project_world_point(arm_state.get("tcp_position_m"), s.K, s.T_world_camera)
            ee_uv = np.array([ee_proj[0], ee_proj[1]], dtype=np.float64) if ee_proj is not None else None
            z_cam = ee_proj[2] if ee_proj is not None else None

            if row["visibility"] == "occluded_by_arm" or overlap >= co_motion_occlusion_thresh:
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
                )
            )

        co_motion_traces[tid] = trace_rows
        held_co_motion[arm] = dict(
            track_id=tid,
            tracked_frames=int(tracked_frames),
            occluded_frames=int(occluded_frames),
            peak_ee_drift_px=round(peak_drift_px, 2) if peak_drift_px is not None else None,
            peak_ee_drift_approx_m=round(peak_drift_m, 4) if peak_drift_m is not None else None,
            vel_cosine_mean=round(float(np.mean(vel_cosines)), 3) if vel_cosines else None,
            terminal_obj_logit=round(terminal_logit, 2) if terminal_logit is not None else None,
            terminal_visibility=terminal_vis,
            _peak_meta=dict(step=peak_drift_step, stage_id=peak_drift_stage, obs_id=peak_drift_obs_id),
        )

    # 3. 遮挡/可见度状态跃迁区间（合并连续同态区段）
    visibility_transitions: list[dict[str, Any]] = []
    for tid in sorted(per_track_timeline.keys()):
        rows = per_track_timeline[tid]
        idx = 0
        while idx < len(rows):
            vis = rows[idx]["visibility"]
            if vis != "visible":
                j = idx
                max_ov = float(rows[idx]["arm_overlap_frac"])
                while j + 1 < len(rows) and rows[j + 1]["visibility"] == vis:
                    j += 1
                    max_ov = max(max_ov, float(rows[j]["arm_overlap_frac"]))
                st0 = rows[idx]["executed_step"] if rows[idx]["executed_step"] is not None else rows[idx]["frame_index"]
                st1 = rows[j]["executed_step"] if rows[j]["executed_step"] is not None else rows[j]["frame_index"]
                visibility_transitions.append(
                    dict(
                        track_id=tid,
                        event=vis,
                        step_range=[int(st0), int(st1)],
                        arm_overlap_frac=round(max_ov, 3),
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
        overlap = float(row.get("arm_overlap_frac") or 0.0)
        if overlap >= ignore_overlap or row.get("visibility") == "occluded_by_arm":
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
    """支持单 URL 或逗号分隔多副本 URL，按 `session_id` 稳定哈希亲和路由（与 P0-2 一致）。"""
    parts = [p.strip().rstrip("/") for p in str(raw_endpoint or "").split(",") if p.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    import hashlib
    digest = int(hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()[:8], 16)
    return parts[digest % len(parts)]


def make_sam31_stream_step_fn(
    endpoint: str,
    *,
    session_id: str,
    camera_id: str | None = None,
    timeout_s: float = 2.0,
    max_consecutive_errors: int = 2,
) -> Callable[[VisualFramePacket], list[dict[str, Any]]]:
    """构造面向 `/stream_step`（未初始化时自动 `/stream_init`）的轻量非阻塞 HTTP 旁路回调。

    - 支持直连 `:8333` 或经 `:8331` 无锁代理透传，连续失败达到阈值时熔断降级，绝不阻断物理执行。
    """
    base = _select_affinity_endpoint(endpoint, session_id)
    step_url = base + "/stream_step"
    init_url = base + "/stream_init"
    state = {"consecutive_errors": 0, "tripped": False}

    def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _run_init_handshake(img_b64: str, cam: str | None) -> dict[str, Any] | None:
        init_payload: dict[str, Any] = dict(
            session_id=session_id,
            image_b64=img_b64,
            phrases=["object"],
            generic_phrases=["object"],
            return_masks=False,
            priority="init",
            timeout_s=max(float(timeout_s), 5.0),
        )
        if cam:
            init_payload["camera_id"] = cam
        try:
            return _post_json(init_url, init_payload)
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
            priority="terminal" if packet.must_deliver else "progress",
            return_masks=False,
            include_occluded=True,
            timeout_s=float(timeout_s),
        )
        if cam:
            payload["camera_id"] = cam
        try:
            ans = _post_json(step_url, payload)
        except urllib.error.HTTPError as err:
            # 收到 422 或响应体含 session_not_initialized 时自动执行一次 /stream_init 握手
            body_txt = ""
            try:
                body_txt = err.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            if err.code == 422 or "session_not_initialized" in body_txt:
                ans = _run_init_handshake(img_b64, cam)
                if ans is None:
                    return []
            else:
                state["consecutive_errors"] += 1
                if state["consecutive_errors"] >= max_consecutive_errors:
                    state["tripped"] = True
                return []
        except Exception:
            state["consecutive_errors"] += 1
            if state["consecutive_errors"] >= max_consecutive_errors:
                state["tripped"] = True
            return []

        if ans.get("status") != "ok" and "session_not_initialized" in (
            str(ans.get("error") or "") + " " + str(ans.get("reason") or "")
        ):
            ans = _run_init_handshake(img_b64, cam)
            if ans is None:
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
        async_worker: bool = False,
        queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE,
        max_step_delta: int = DEFAULT_MAX_STEP_DELTA,
        max_clock_skew_s: float = DEFAULT_MAX_CLOCK_SKEW_S,
        arm_occlusion_thresh: float = DEFAULT_ARM_OCCLUSION_THRESH,
        co_motion_occlusion_thresh: float = DEFAULT_CO_MOTION_OCCLUSION_THRESH,
    ) -> None:
        self.camera_id = str(camera_id)
        self.held_track_by_arm = dict(held_track_by_arm or {})
        self._track_step_fn = track_step_fn
        self._max_step_delta = int(max_step_delta)
        self._max_clock_skew_s = float(max_clock_skew_s)
        self._arm_occlusion_thresh = float(arm_occlusion_thresh)
        self._co_motion_occlusion_thresh = float(co_motion_occlusion_thresh)

        self._lock = threading.RLock()
        self._proprio_samples: list[ProprioSample] = []
        self._aligned_samples: list[AlignedVisualSample] = []
        self._prev_monotonic_s: float | None = None
        self._prev_step: int | None = None
        self._worker_errors: int = 0
        self._guard_cursor: dict[str, int] = {}

        self.queue = LatestFrameQueue(maxsize=queue_maxsize)
        self._async_worker = bool(async_worker)
        self._thread: threading.Thread | None = None
        if self._async_worker:
            self._thread = threading.Thread(target=self._worker_loop, name="ni-rua-visual-bypass", daemon=True)
            self._thread.start()

    def record_proprio(self, sample: ProprioSample) -> None:
        """记录一条 25 Hz 本体 FK/夹爪采样。"""
        with self._lock:
            self._proprio_samples.append(sample)

    def submit_frame(self, packet: VisualFramePacket) -> bool:
        """提交一帧主视角旁路图像；异步模式下严格非阻塞（Latest-Frame-Wins）。"""
        if self._async_worker:
            return self.queue.push(packet)
        self._process_packet(packet)
        return True

    def _worker_loop(self) -> None:
        while True:
            pkt = self.queue.pop(timeout_s=0.02)
            if pkt is None:
                if self.queue.is_closed():
                    return
                continue
            try:
                self._process_packet(pkt)
            except Exception:
                with self._lock:
                    self._worker_errors += 1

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

    def _compute_l1_snapshot(self) -> tuple[list[AlignedVisualSample], dict[str, Any]]:
        with self._lock:
            samples = list(self._aligned_samples)
            held = dict(self.held_track_by_arm)
        l1 = compute_l1_measurements(
            samples,
            held_track_by_arm=held,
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
        frames_eval = len(samples)
        if frames_eval >= 2:
            dt = max(0.0, float(samples[-1].monotonic_s) - float(samples[0].monotonic_s))
            eff_hz = round(float(frames_eval - 1) / dt, 2) if dt > 1e-4 else 0.0
        else:
            eff_hz = 0.0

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
        out: list[dict[str, Any]] = []
        for r in new_rows:
            fidx = int(r["frame_index"])
            out.append(
                dict(
                    target_id=tid,
                    ee_drift_px=r.get("ee_drift_px"),
                    obj_logit=r.get("object_score_logit"),
                    arm_overlap_frac=r.get("arm_overlap_frac"),
                    clock_sync=str(r.get("clock_sync") or "unknown"),
                    effective_hz=eff_hz,
                    frame_index=fidx,
                    step_index=r.get("executed_step") if r.get("executed_step") is not None else step_index,
                    stage_id=r.get("stage_id") or stage_id,
                    timestamp_s=ts_by_idx.get(fidx),
                    visibility=r.get("visibility"),
                    keyframe_obs_id=r.get("observation_id"),
                )
            )
        return out

    def flush(self, timeout_s: float = 1.0) -> None:
        """等待异步队列排空（用于动作终态收口）。"""
        if not self._async_worker:
            return
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while not self.queue.is_empty() and time.monotonic() < deadline:
            time.sleep(0.005)

    def finalize(self, *, held_track_by_arm: dict[str, str] | None = None, flush_timeout_s: float = 0.5) -> dict[str, Any]:
        """动作终态收口：排空旁路队列、关闭后台线程并产出 `<300 tokens` 紧凑 `visual_tracks` 摘要。"""
        if held_track_by_arm:
            with self._lock:
                self.held_track_by_arm.update({str(k): str(v) for k, v in held_track_by_arm.items() if k and v})
        self.flush(timeout_s=flush_timeout_s)
        self.close()
        samples, l1 = self._compute_l1_snapshot()
        return build_visual_tracks_summary(
            camera_id=self.camera_id,
            samples=samples,
            frames_dropped=self.queue.frames_dropped,
            l1=l1,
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


def proprio_sample_from_robot_state(
    robot_state: dict[str, Any] | None,
    *,
    executed_step: int | None = None,
    sim_step: int | None = None,
    stage_id: str | None = None,
    monotonic_s: float | None = None,
) -> ProprioSample | None:
    """将标准 `robot_state` 字典轻量映射为 L0 `ProprioSample`（兼容 `gripper.aperture_m` 与直放 `aperture_m`）。"""
    if not isinstance(robot_state, dict) or not isinstance(robot_state.get("arms"), dict):
        return None
    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, arm_val in robot_state["arms"].items():
        if not isinstance(arm_val, dict):
            continue
        tcp = arm_val.get("tcp_position_m") or arm_val.get("ee_position_m")
        if tcp is None and isinstance(arm_val.get("ee_pose"), dict):
            tcp = arm_val["ee_pose"].get("position_m")
        aperture = arm_val.get("aperture_m")
        if aperture is None and isinstance(arm_val.get("gripper"), dict):
            aperture = arm_val["gripper"].get("aperture_m")
        arms_out[str(arm_name)] = dict(
            tcp_position_m=tcp,
            aperture_m=aperture,
            link_segments_m=arm_val.get("link_segments_m"),
        )
    s_step = sim_step if sim_step is not None else robot_state.get("sim_step")
    return ProprioSample(
        monotonic_s=monotonic_s if monotonic_s is not None else time.monotonic(),
        executed_step=executed_step,
        sim_step=int(s_step) if isinstance(s_step, (int, float)) and not isinstance(s_step, bool) else None,
        stage_id=stage_id,
        arms=arms_out,
    )


def proprio_sample_from_bundle(
    bundle: dict[str, Any] | None,
    *,
    store: Any = None,
    executed_step: int | None = None,
    sim_step: int | None = None,
    stage_id: str | None = None,
    monotonic_s: float | None = None,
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
    )


def _extract_held_track_map(action: dict[str, Any] | None) -> dict[str, str]:
    """从动作载荷中提取已知的持物目标短引用映射（`arm -> track_id`），无启发式猜测。"""
    if not isinstance(action, dict):
        return {}
    out: dict[str, str] = {}
    ho = action.get("held_object")
    if isinstance(ho, dict) and ho.get("arm") and (ho.get("track_id") or ho.get("entity_id") or ho.get("object_id")):
        out[str(ho["arm"])] = str(ho.get("track_id") or ho.get("entity_id") or ho.get("object_id"))
    for item in action.get("held_objects") or []:
        if isinstance(item, dict) and item.get("arm") and (item.get("track_id") or item.get("entity_id") or item.get("object_id")):
            out[str(item["arm"])] = str(item.get("track_id") or item.get("entity_id") or item.get("object_id"))
    vg = action.get("visual_guard")
    if isinstance(vg, dict) and vg.get("target_id"):
        # 若显式声明了 visual_guard.target_id 且动作只有单臂，则绑定该臂以启用共动残差计算
        arms = {
            str(st.get("arm"))
            for st in (action.get("stages") or [])
            if isinstance(st, dict) and st.get("arm")
        }
        if len(arms) == 1:
            arm_only = next(iter(arms))
            out.setdefault(arm_only, str(vg["target_id"]))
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
    cam_id = str(getattr(emb, "primary_camera_id", None) or "cam_head")
    held_map = _extract_held_track_map(action)
    # 主视角不附加 camera_id 后缀，直接复用 Turn-0 object_table(/track) 创建的共享 session_id 记忆库与 o1..oN 编号
    step_fn = make_sam31_stream_step_fn(endpoint, session_id=session_id, camera_id=None, timeout_s=2.0)
    return VisualRolloutTracker(
        camera_id=cam_id,
        held_track_by_arm=held_map,
        track_step_fn=step_fn,
        async_worker=True,
    )
