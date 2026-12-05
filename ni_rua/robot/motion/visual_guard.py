"""显式可配置视觉护栏（visual_guard）核心契约、测量协议与无状态求值引擎。

零向上依赖（仅依赖 Python 标准库），供 ``ni_rua.robot.motion`` 与 ``ni_rua.runtime.actions`` 共同复用。

设计红线：
1. 严格默认关闭（mode="off"），零隐式开启、零隐藏阈值、零暗中改写调用方参数；
2. 所有测量与求值均基于公开授权的 L1 客观物理指标（共动像素残差、原生存在度 logit、
   机械臂 FK 投影遮挡率、时钟配对状态与实际覆盖帧率）；
3. 遮挡帧（arm_overlap_frac >= ignore_when_arm_overlap_gte）或时钟未匹配帧
   （clock_sync != "matched"）严格豁免，绝不计入连续触发计数；
4. 执行期间若实际覆盖帧率低于 min_coverage_hz，必须诚实回报
   coverage_status="insufficient_coverage"，严禁静默伪装正常保护；
5. 触发时仅安全停止当前动作并回报客观现场回执，严禁自动重抓、撤销或隐藏重试。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

VISUAL_GUARD_FIELD = "visual_guard"
VISUAL_GUARD_MODES: tuple[str, ...] = ("off", "co_motion_loss")
VISUAL_GUARD_REASON = "visual_guard_co_motion_loss"

# 公开契约默认参数与合法边界（单位均在契约描述中显式写明）
DEFAULT_MAX_EE_DRIFT_PX = 24.0
DEFAULT_MIN_OBJ_LOGIT = -1.0
DEFAULT_CONSECUTIVE_FRAMES = 2
DEFAULT_IGNORE_ARM_OVERLAP_GTE = 0.75
DEFAULT_MIN_COVERAGE_HZ = 2.0

MAX_EE_DRIFT_PX_BOUNDS: tuple[float, float] = (0.0, 500.0)
MIN_OBJ_LOGIT_BOUNDS: tuple[float, float] = (-20.0, 20.0)
CONSECUTIVE_FRAMES_BOUNDS: tuple[int, int] = (1, 20)
ARM_OVERLAP_BOUNDS: tuple[float, float] = (0.0, 1.0)
MIN_COVERAGE_HZ_BOUNDS: tuple[float, float] = (0.0, 60.0)

VISUAL_GUARD_ALLOWED_KEYS: frozenset[str] = frozenset({
    "mode",
    "target_id",
    "max_ee_drift_px",
    "min_obj_logit",
    "consecutive_frames",
    "ignore_when_arm_overlap_gte",
    "min_coverage_hz",
})


def _finite_number(value: Any, error_code: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(error_code)
    return float(value)


def _optional_finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


@dataclass(frozen=True)
class VisualGuardSpec:
    """显式可配置视觉护栏规范（默认严格关闭 mode='off'）。"""

    mode: str = "off"
    target_id: str | None = None
    max_ee_drift_px: float | None = DEFAULT_MAX_EE_DRIFT_PX
    min_obj_logit: float | None = DEFAULT_MIN_OBJ_LOGIT
    consecutive_frames: int = DEFAULT_CONSECUTIVE_FRAMES
    ignore_when_arm_overlap_gte: float = DEFAULT_IGNORE_ARM_OVERLAP_GTE
    min_coverage_hz: float = DEFAULT_MIN_COVERAGE_HZ

    @property
    def is_active(self) -> bool:
        return self.mode != "off"

    def to_dict(self) -> dict[str, Any]:
        """返回面向模型与回执的透明生效配置（100% 忠实于显式入参，零静默篡改）。"""
        if self.mode == "off":
            out: dict[str, Any] = {"mode": "off"}
            if self.target_id is not None:
                out["target_id"] = self.target_id
            return out
        return {
            "mode": self.mode,
            "target_id": self.target_id,
            "max_ee_drift_px": self.max_ee_drift_px,
            "min_obj_logit": self.min_obj_logit,
            "consecutive_frames": self.consecutive_frames,
            "ignore_when_arm_overlap_gte": self.ignore_when_arm_overlap_gte,
            "min_coverage_hz": self.min_coverage_hz,
        }

    def off_report(self) -> dict[str, Any]:
        """关闭态标准回执摘要。"""
        return {
            "mode": "off",
            "effective_visual_guard": self.to_dict(),
            "triggered": False,
            "reason": None,
            "frames_total": 0,
            "frames_evaluated": 0,
            "occluded_exempt_frames": 0,
            "clock_unmatched_exempt_frames": 0,
            "effective_hz": None,
            "coverage_status": "off",
            "peak_ee_drift_px": None,
            "min_observed_obj_logit": None,
            "max_consecutive_violations": 0,
            "triggered_sample": None,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | VisualGuardSpec | None) -> VisualGuardSpec:
        """校验并解析原始 visual_guard 配置字典。"""
        if raw is None:
            return cls(mode="off")
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("invalid_visual_guard: visual_guard must be an object")
        extra = set(raw.keys()) - VISUAL_GUARD_ALLOWED_KEYS
        if extra:
            raise ValueError(f"invalid_visual_guard_fields: unsupported keys {sorted(extra)}")

        mode = raw.get("mode", "off")
        if not isinstance(mode, str) or mode not in VISUAL_GUARD_MODES:
            raise ValueError(f"invalid_visual_guard_mode: mode must be one of {VISUAL_GUARD_MODES}")

        raw_target = raw.get("target_id")
        if raw_target is not None:
            if not isinstance(raw_target, str) or not raw_target.strip():
                raise ValueError("invalid_visual_guard_target_id: target_id must be a non-empty string")
            target_id: str | None = raw_target.strip()
        else:
            target_id = None

        if "max_ee_drift_px" in raw:
            if raw["max_ee_drift_px"] is None:
                max_drift: float | None = None
            else:
                max_drift = _finite_number(raw["max_ee_drift_px"], "invalid_visual_guard_max_ee_drift_px")
                lo, hi = MAX_EE_DRIFT_PX_BOUNDS
                if not (lo < max_drift <= hi):
                    raise ValueError(
                        f"invalid_visual_guard_max_ee_drift_px: must be in ({lo}, {hi}] px"
                    )
        else:
            max_drift = DEFAULT_MAX_EE_DRIFT_PX

        if "min_obj_logit" in raw:
            if raw["min_obj_logit"] is None:
                min_logit: float | None = None
            else:
                min_logit = _finite_number(raw["min_obj_logit"], "invalid_visual_guard_min_obj_logit")
                lo, hi = MIN_OBJ_LOGIT_BOUNDS
                if not (lo <= min_logit <= hi):
                    raise ValueError(
                        f"invalid_visual_guard_min_obj_logit: must be in [{lo}, {hi}]"
                    )
        else:
            min_logit = DEFAULT_MIN_OBJ_LOGIT

        if "consecutive_frames" in raw:
            consec = raw["consecutive_frames"]
            lo_c, hi_c = CONSECUTIVE_FRAMES_BOUNDS
            if type(consec) is not int or not (lo_c <= consec <= hi_c):
                raise ValueError(
                    f"invalid_visual_guard_consecutive_frames: must be an integer in [{lo_c}, {hi_c}]"
                )
        else:
            consec = DEFAULT_CONSECUTIVE_FRAMES

        if "ignore_when_arm_overlap_gte" in raw:
            arm_ov = _finite_number(raw["ignore_when_arm_overlap_gte"], "invalid_visual_guard_arm_overlap")
            lo_a, hi_a = ARM_OVERLAP_BOUNDS
            if not (lo_a <= arm_ov <= hi_a):
                raise ValueError(
                    f"invalid_visual_guard_arm_overlap: must be in [{lo_a}, {hi_a}]"
                )
        else:
            arm_ov = DEFAULT_IGNORE_ARM_OVERLAP_GTE

        if "min_coverage_hz" in raw:
            min_hz = _finite_number(raw["min_coverage_hz"], "invalid_visual_guard_min_coverage_hz")
            lo_h, hi_h = MIN_COVERAGE_HZ_BOUNDS
            if not (lo_h <= min_hz <= hi_h):
                raise ValueError(
                    f"invalid_visual_guard_min_coverage_hz: must be in [{lo_h}, {hi_h}] Hz"
                )
        else:
            min_hz = DEFAULT_MIN_COVERAGE_HZ

        if mode == "co_motion_loss":
            if target_id is None:
                raise ValueError(
                    "invalid_visual_guard_target_id: target_id is required when mode='co_motion_loss'"
                )
            if max_drift is None and min_logit is None:
                raise ValueError(
                    "invalid_visual_guard_thresholds: at least one of max_ee_drift_px or min_obj_logit must be set"
                )

        return cls(
            mode=mode,
            target_id=target_id,
            max_ee_drift_px=max_drift,
            min_obj_logit=min_logit,
            consecutive_frames=consec,
            ignore_when_arm_overlap_gte=arm_ov,
            min_coverage_hz=min_hz,
        )


@dataclass(frozen=True)
class VisualGuardSample:
    """L1 rollout_tracker 产出的单帧客观视觉-运动学测量样本。"""

    target_id: str
    ee_drift_px: float | None = None
    obj_logit: float | None = None
    arm_overlap_frac: float | None = None
    clock_sync: str = "unknown"
    effective_hz: float | None = None
    frame_index: int | None = None
    step_index: int | None = None
    stage_id: str | None = None
    timestamp_s: float | None = None
    visibility: str | None = None
    keyframe_obs_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """导出为简洁可序列化字典（用于回执 triggered_sample）。"""
        out: dict[str, Any] = {
            "target_id": self.target_id,
            "ee_drift_px": round(self.ee_drift_px, 3) if self.ee_drift_px is not None else None,
            "obj_logit": round(self.obj_logit, 3) if self.obj_logit is not None else None,
            "arm_overlap_frac": round(self.arm_overlap_frac, 4) if self.arm_overlap_frac is not None else None,
            "clock_sync": self.clock_sync,
        }
        if self.stage_id is not None:
            out["stage_id"] = self.stage_id
        if self.step_index is not None:
            out["step_index"] = self.step_index
        if self.frame_index is not None:
            out["frame_index"] = self.frame_index
        if self.timestamp_s is not None:
            out["timestamp_s"] = round(self.timestamp_s, 4)
        if self.visibility is not None:
            out["visibility"] = self.visibility
        if self.keyframe_obs_id is not None:
            out["keyframe_obs_id"] = self.keyframe_obs_id
        return out

    @classmethod
    def from_mapping(
        cls,
        data: VisualGuardSample | Mapping[str, Any],
        *,
        default_target_id: str | None = None,
        default_stage_id: str | None = None,
        default_step_index: int | None = None,
    ) -> VisualGuardSample:
        """从 L1 字典或样本实例零摩擦构造 VisualGuardSample。"""
        if isinstance(data, cls):
            if (
                (data.stage_id is None and default_stage_id is not None)
                or (data.step_index is None and default_step_index is not None)
            ):
                return cls(
                    target_id=data.target_id,
                    ee_drift_px=data.ee_drift_px,
                    obj_logit=data.obj_logit,
                    arm_overlap_frac=data.arm_overlap_frac,
                    clock_sync=data.clock_sync,
                    effective_hz=data.effective_hz,
                    frame_index=data.frame_index,
                    step_index=default_step_index if data.step_index is None else data.step_index,
                    stage_id=default_stage_id if data.stage_id is None else data.stage_id,
                    timestamp_s=data.timestamp_s,
                    visibility=data.visibility,
                    keyframe_obs_id=data.keyframe_obs_id,
                )
            return data
        if not isinstance(data, Mapping):
            raise TypeError("visual_guard sample must be a VisualGuardSample or mapping")
        raw_tid = data.get("target_id", data.get("track_id", default_target_id))
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            raise ValueError("visual_guard sample missing target_id/track_id")
        raw_clock = data.get("clock_sync", data.get("clock_sync_status", "unknown"))
        clock_sync = str(raw_clock) if isinstance(raw_clock, str) and raw_clock else "unknown"
        raw_frame = data.get("frame_index")
        frame_index = int(raw_frame) if type(raw_frame) is int else None
        raw_step = data.get("step_index", default_step_index)
        step_index = int(raw_step) if type(raw_step) is int else None
        raw_stage = data.get("stage_id", default_stage_id)
        stage_id = str(raw_stage) if isinstance(raw_stage, str) and raw_stage else None
        raw_vis = data.get("visibility", data.get("terminal_visibility"))
        visibility = str(raw_vis) if isinstance(raw_vis, str) and raw_vis else None
        raw_kf = data.get("keyframe_obs_id")
        keyframe_obs_id = str(raw_kf) if isinstance(raw_kf, str) and raw_kf else None
        return cls(
            target_id=raw_tid.strip(),
            ee_drift_px=_optional_finite(data.get("ee_drift_px", data.get("peak_ee_drift_px"))),
            obj_logit=_optional_finite(data.get("obj_logit", data.get("terminal_obj_logit"))),
            arm_overlap_frac=_optional_finite(data.get("arm_overlap_frac")),
            clock_sync=clock_sync,
            effective_hz=_optional_finite(data.get("effective_hz")),
            frame_index=frame_index,
            step_index=step_index,
            stage_id=stage_id,
            timestamp_s=_optional_finite(data.get("timestamp_s")),
            visibility=visibility,
            keyframe_obs_id=keyframe_obs_id,
        )


@runtime_checkable
class VisualGuardMeasurementSource(Protocol):
    """L1 rollout_tracker 或外部视觉追踪器向运动调度器喂帧的抽象协议。"""

    def sample_visual_guard(
        self,
        target_id: str,
        *,
        stage_id: str | None = None,
        step_index: int | None = None,
    ) -> VisualGuardSample | Mapping[str, Any] | Sequence[VisualGuardSample | Mapping[str, Any]] | None:
        """返回本步新到达的目标观测样本（无新帧时返回 None）。"""
        ...


def evaluate_visual_guard_sample(
    spec: VisualGuardSpec,
    sample: VisualGuardSample,
) -> tuple[str, tuple[str, ...]]:
    """无状态单帧求值器：严格执行时钟与手臂遮挡豁免，再对照显式阈值判定违例。"""
    if not spec.is_active:
        return "off", ()
    if spec.target_id is not None and sample.target_id != spec.target_id:
        return "ignored_target", ()
    if sample.clock_sync != "matched":
        return "exempt_clock", ()
    if (
        sample.arm_overlap_frac is not None
        and sample.arm_overlap_frac >= spec.ignore_when_arm_overlap_gte - 1e-12
    ):
        return "exempt_occluded", ()

    reasons: list[str] = []
    if (
        spec.max_ee_drift_px is not None
        and sample.ee_drift_px is not None
        and sample.ee_drift_px > spec.max_ee_drift_px
    ):
        reasons.append("ee_drift_px_exceeded")
    if (
        spec.min_obj_logit is not None
        and sample.obj_logit is not None
        and sample.obj_logit < spec.min_obj_logit
    ):
        reasons.append("obj_logit_below_min")
    if reasons:
        return "violation", tuple(reasons)
    return "ok", ()


class VisualGuardMonitor:
    """基于无状态单帧求值器的实时步进监视器（仅记录事实与早停判定，零自动恢复）。"""

    def __init__(self, spec: VisualGuardSpec | Mapping[str, Any] | None) -> None:
        self.spec = VisualGuardSpec.from_mapping(spec)
        self.frames_total: int = 0
        self.frames_evaluated: int = 0
        self.occluded_exempt_frames: int = 0
        self.clock_unmatched_exempt_frames: int = 0
        self.consecutive_violations: int = 0
        self.max_consecutive_violations: int = 0
        self.peak_ee_drift_px: float | None = None
        self.min_observed_obj_logit: float | None = None
        self.triggered: bool = False
        self.reason: str | None = None
        self.triggered_sample: dict[str, Any] | None = None
        self._reported_hz: float | None = None
        self._first_ts: float | None = None
        self._last_ts: float | None = None
        self._ts_count: int = 0

    @property
    def effective_visual_guard(self) -> dict[str, Any]:
        return self.spec.to_dict()

    def observe(
        self,
        raw_sample: VisualGuardSample | Mapping[str, Any],
        *,
        stage_id: str | None = None,
        step_index: int | None = None,
    ) -> dict[str, Any] | None:
        """消费一帧 L1 测量样本；达到连续触发帧数时返回触发详情，否则返回 None。"""
        if not self.spec.is_active:
            return None
        sample = VisualGuardSample.from_mapping(
            raw_sample,
            default_target_id=self.spec.target_id,
            default_stage_id=stage_id,
            default_step_index=step_index,
        )
        disposition, reasons = evaluate_visual_guard_sample(self.spec, sample)
        if disposition in ("off", "ignored_target"):
            return None

        self.frames_total += 1
        if sample.effective_hz is not None and sample.effective_hz >= 0.0:
            self._reported_hz = sample.effective_hz
        if sample.timestamp_s is not None:
            if self._first_ts is None:
                self._first_ts = sample.timestamp_s
            self._last_ts = sample.timestamp_s
            self._ts_count += 1

        if disposition == "exempt_clock":
            self.clock_unmatched_exempt_frames += 1
            self.consecutive_violations = 0
            return None
        if disposition == "exempt_occluded":
            self.occluded_exempt_frames += 1
            self.consecutive_violations = 0
            return None

        self.frames_evaluated += 1
        if sample.ee_drift_px is not None:
            self.peak_ee_drift_px = (
                sample.ee_drift_px
                if self.peak_ee_drift_px is None
                else max(self.peak_ee_drift_px, sample.ee_drift_px)
            )
        if sample.obj_logit is not None:
            self.min_observed_obj_logit = (
                sample.obj_logit
                if self.min_observed_obj_logit is None
                else min(self.min_observed_obj_logit, sample.obj_logit)
            )

        if disposition == "violation":
            self.consecutive_violations += 1
            self.max_consecutive_violations = max(
                self.max_consecutive_violations,
                self.consecutive_violations,
            )
            if not self.triggered and self.consecutive_violations >= self.spec.consecutive_frames:
                self.triggered = True
                self.reason = VISUAL_GUARD_REASON
                self.triggered_sample = {
                    **sample.to_dict(),
                    "violation_reasons": list(reasons),
                    "consecutive_violations": self.consecutive_violations,
                }
                return deepcopy(self.triggered_sample)
        else:
            self.consecutive_violations = 0
        return None

    def compute_effective_hz(
        self,
        *,
        duration_s: float | None = None,
        effective_hz: float | None = None,
    ) -> float | None:
        """计算诚实覆盖帧率（Hz）：优先使用上游 tracker 显式帧率，其次使用执行时长或样本时间戳推算。"""
        if not self.spec.is_active:
            return None
        explicit = _optional_finite(effective_hz)
        if explicit is not None and explicit >= 0.0:
            return explicit
        if self._reported_hz is not None:
            return self._reported_hz
        dur = _optional_finite(duration_s)
        if dur is not None and dur > 0.0:
            return self.frames_total / dur
        if self._ts_count >= 2 and self._first_ts is not None and self._last_ts is not None:
            span = self._last_ts - self._first_ts
            if span > 0.0:
                return (self._ts_count - 1) / span
        if self.frames_total == 0:
            return 0.0
        return None

    def finalize(
        self,
        *,
        duration_s: float | None = None,
        effective_hz: float | None = None,
    ) -> dict[str, Any]:
        """生成最终透明回执报告，包含实测覆盖率与诚实 coverage_status。"""
        if not self.spec.is_active:
            return self.spec.off_report()
        measured_hz = self.compute_effective_hz(duration_s=duration_s, effective_hz=effective_hz)
        if self.spec.min_coverage_hz <= 0.0:
            coverage_status = "ok"
        elif measured_hz is None or measured_hz < self.spec.min_coverage_hz - 1e-9:
            coverage_status = "insufficient_coverage"
        else:
            coverage_status = "ok"
        return {
            "mode": self.spec.mode,
            "effective_visual_guard": self.spec.to_dict(),
            "triggered": self.triggered,
            "reason": self.reason,
            "frames_total": self.frames_total,
            "frames_evaluated": self.frames_evaluated,
            "occluded_exempt_frames": self.occluded_exempt_frames,
            "clock_unmatched_exempt_frames": self.clock_unmatched_exempt_frames,
            "effective_hz": round(measured_hz, 3) if measured_hz is not None else None,
            "coverage_status": coverage_status,
            "peak_ee_drift_px": round(self.peak_ee_drift_px, 3) if self.peak_ee_drift_px is not None else None,
            "min_observed_obj_logit": (
                round(self.min_observed_obj_logit, 3) if self.min_observed_obj_logit is not None else None
            ),
            "max_consecutive_violations": self.max_consecutive_violations,
            "triggered_sample": deepcopy(self.triggered_sample) if self.triggered_sample is not None else None,
        }


def evaluate_visual_guard(
    spec: VisualGuardSpec | Mapping[str, Any] | None,
    samples: Iterable[VisualGuardSample | Mapping[str, Any]] = (),
    *,
    duration_s: float | None = None,
    effective_hz: float | None = None,
) -> dict[str, Any]:
    """无状态批量求值入口（供 rollout_tracker.evaluate_visual_guard 与单测直接调用）。"""
    monitor = VisualGuardMonitor(spec)
    if not monitor.spec.is_active:
        return monitor.finalize()
    for sample in samples:
        monitor.observe(sample)
        if monitor.triggered:
            break
    return monitor.finalize(duration_s=duration_s, effective_hz=effective_hz)


def validate_visual_guard(raw: Any) -> dict[str, Any]:
    """校验并返回规范化的 effective_visual_guard 字典。"""
    return VisualGuardSpec.from_mapping(raw).to_dict()


def resolve_visual_guard(action: Mapping[str, Any] | None) -> VisualGuardSpec | None:
    """从动作字典解析显式配置的 VisualGuardSpec；未传 visual_guard 时返回 None（默认关闭零影响）。"""
    if not isinstance(action, Mapping) or VISUAL_GUARD_FIELD not in action or action[VISUAL_GUARD_FIELD] is None:
        return None
    return VisualGuardSpec.from_mapping(action[VISUAL_GUARD_FIELD])


def poll_visual_guard_source(
    source: Any,
    spec: VisualGuardSpec,
    *,
    stage_id: str | None = None,
    step_index: int | None = None,
) -> list[VisualGuardSample | Mapping[str, Any]]:
    """从 L1 测量源拉取当前步的新样本列表（无源或无新帧返回空列表）。"""
    if source is None or not spec.is_active or spec.target_id is None:
        return []
    sample_fn = getattr(source, "sample_visual_guard", None)
    if callable(sample_fn):
        raw = sample_fn(spec.target_id, stage_id=stage_id, step_index=step_index)
    elif callable(source):
        raw = source(spec.target_id, stage_id=stage_id, step_index=step_index)
    else:
        return []
    if raw is None:
        return []
    if isinstance(raw, (VisualGuardSample, Mapping)):
        return [raw]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return list(raw)
    raise TypeError("visual_guard source must return None, a sample/mapping, or a sequence of samples")


def source_effective_hz(source: Any) -> float | None:
    """读取测量源上报的实际覆盖率（Hz），无则返 None。"""
    if source is None:
        return None
    fn = getattr(source, "visual_guard_effective_hz", None)
    if callable(fn):
        return _optional_finite(fn())
    return _optional_finite(getattr(source, "effective_hz", None))


def format_visual_guard_pause_message(report: Mapping[str, Any]) -> str:
    """生成客观简洁的视觉护栏早停说明（仅陈述实测值，不做因果推断或自动恢复）。"""
    eff = report.get("effective_visual_guard") or {}
    sample = report.get("triggered_sample") or {}
    target_id = eff.get("target_id", sample.get("target_id", "unknown"))
    drift = sample.get("ee_drift_px")
    logit = sample.get("obj_logit")
    consec = sample.get("consecutive_violations")
    parts = [f"Visual guard triggered ({VISUAL_GUARD_REASON}) on target {target_id}"]
    if drift is not None:
        parts.append(f"ee_drift_px={drift} (limit={eff.get('max_ee_drift_px')} px)")
    if logit is not None:
        parts.append(f"obj_logit={logit} (min={eff.get('min_obj_logit')})")
    if consec is not None:
        parts.append(f"consecutive_frames={consec}")
    return ": ".join([parts[0], ", ".join(parts[1:])]) + "." if len(parts) > 1 else parts[0] + "."


__all__ = [
    "ARM_OVERLAP_BOUNDS",
    "CONSECUTIVE_FRAMES_BOUNDS",
    "DEFAULT_CONSECUTIVE_FRAMES",
    "DEFAULT_IGNORE_ARM_OVERLAP_GTE",
    "DEFAULT_MAX_EE_DRIFT_PX",
    "DEFAULT_MIN_COVERAGE_HZ",
    "DEFAULT_MIN_OBJ_LOGIT",
    "MAX_EE_DRIFT_PX_BOUNDS",
    "MIN_COVERAGE_HZ_BOUNDS",
    "MIN_OBJ_LOGIT_BOUNDS",
    "VISUAL_GUARD_ALLOWED_KEYS",
    "VISUAL_GUARD_FIELD",
    "VISUAL_GUARD_MODES",
    "VISUAL_GUARD_REASON",
    "VisualGuardMeasurementSource",
    "VisualGuardMonitor",
    "VisualGuardSample",
    "VisualGuardSpec",
    "evaluate_visual_guard",
    "evaluate_visual_guard_sample",
    "format_visual_guard_pause_message",
    "poll_visual_guard_source",
    "resolve_visual_guard",
    "source_effective_hz",
    "validate_visual_guard",
]
