"""基于 SAM 3.1 与本体停稳门控的显式阶段边界门（``continue_if``）核心协议与求值引擎。

零向上依赖（仅依赖 Python 标准库），供 ``ni_rua.robot.motion``、``ni_rua.robot.ipc`` 与
``ni_rua.runtime.actions`` 共同复用。

设计红线（严格遵守四问自检）：
1. 零默认魔法数字：所有阈值与谓词均须由模型显式传入；未传 ``continue_if`` 则阶段门完全关闭；
2. 零黑盒猜测：回执透明回报 ``effective_continue_if``、``measured``、``measurement_uncertainty_m``、
   ``settle_confirmed``、``stop_confirmed``、``decision``（``"proceed" | "stopped"``）与精确 ``stop_reason``；
3. 本体停稳前置门禁强制生效：Worker 必须在阶段末尾确认 ``stop_confirmed=True``（且满足显式
   ``max_joint_speed_rad_s`` 阈值，若配置）；未确认停稳一律诚实返回 ``status="unknown"``，绝不伪装停稳；
4. 诚实失败原则：任一必需测量缺失、超时、断链、信封 ``(action_id, stage_id, epoch, seq)`` 失配、
   时钟未对齐、被遮挡（默认 ``occlusion_policy="stop"``）或超阈值，立即中止后续阶段，绝不盲进下一阶段。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

CONTINUE_IF_FIELD = "continue_if"
OCCLUSION_POLICIES: tuple[str, ...] = ("stop", "exempt_arm_overlap")
DEFAULT_BOUNDARY_TIMEOUT_S = 2.0

# 各参数合法物理边界（仅用于输入范围校验，绝不作为隐藏默认阈值）
APERTURE_M_BOUNDS: tuple[float, float] = (0.0, 0.25)
EE_POS_ERR_M_BOUNDS: tuple[float, float] = (0.0, 0.50)
EE_ORI_ERR_RAD_BOUNDS: tuple[float, float] = (0.0, math.pi)
JOINT_SPEED_RAD_S_BOUNDS: tuple[float, float] = (0.0, 10.0)
TRACK_CONFIDENCE_BOUNDS: tuple[float, float] = (0.0, 1.0)
CO_MOVED_FRAC_BOUNDS: tuple[float, float] = (0.0, 1.0)
PAD_DRIFT_M_BOUNDS: tuple[float, float] = (0.0, 0.50)
TARGET_SHIFT_M_BOUNDS: tuple[float, float] = (0.0, 1.0)
ARM_OVERLAP_EXEMPT_BOUNDS: tuple[float, float] = (0.0, 1.0)
BOUNDARY_TIMEOUT_S_BOUNDS: tuple[float, float] = (0.05, 10.0)

PROPRIO_PREDICATE_KEYS: frozenset[str] = frozenset({
    "min_aperture_m",
    "max_aperture_m",
    "max_ee_pos_err_m",
    "max_ee_ori_err_rad",
})

VISUAL_PREDICATE_KEYS: frozenset[str] = frozenset({
    "require_tracked",
    "min_track_confidence",
    "min_co_moved_frac",
    "max_pad_drift_m",
    "max_target_shift_m",
})

CONTINUE_IF_ALLOWED_KEYS: frozenset[str] = frozenset({
    "max_joint_speed_rad_s",
    "timeout_s",
    "target_id",
    "occlusion_policy",
    "arm_overlap_exempt_gte",
    *PROPRIO_PREDICATE_KEYS,
    *VISUAL_PREDICATE_KEYS,
})

CONTINUE_IF_REASON_PREFIX = "continue_if_"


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


def _round_opt(value: float | None, digits: int = 5) -> float | None:
    return round(float(value), digits) if value is not None else None


def _fail_item(predicate: str, limit: Any, measured: Any, unit: str, reason: str) -> dict[str, Any]:
    return {"predicate": predicate, "limit": limit, "measured": measured, "unit": unit, "reason": reason}


def _check_threshold(
    failed: list[dict[str, Any]],
    *,
    predicate: str,
    limit: float | None,
    measured: float | None,
    op: str,
    unit: str,
    missing_reason: str,
    violated_reason: str,
    digits: int = 5,
) -> None:
    """检查单条显式标量阈值谓词（缺失或超阈均记录精确失败项）。"""
    if limit is None:
        return
    if measured is None:
        failed.append(_fail_item(predicate, limit, None, unit, missing_reason))
        return
    violated = (measured < limit - 1e-12) if op == "min" else (measured > limit + 1e-12)
    if violated:
        failed.append(_fail_item(predicate, limit, round(measured, digits), unit, violated_reason))


def _tracked_from_visibility(visibility: str | None) -> bool | None:
    """将 SAM 3.1 / rollout_tracker 三态可见度映射为布尔追踪态（未知态保持 ``None``）。"""
    if visibility in ("visible", "tracked"):
        return True
    if visibility in ("lost", "occluded_by_arm", "occluded", "out_of_view_or_missing"):
        return False
    return None


def is_stop_confirmed(stop_confirmation: Any) -> bool:
    """判定后端停机回执是否明确确认已停稳（仿真暂停时钟或硬件显式 confirmed=True）。"""
    if not isinstance(stop_confirmation, Mapping):
        return False
    if stop_confirmation.get("confirmed") is False:
        return False
    if stop_confirmation.get("status") in ("unknown", "status_unknown", "unconfirmed", "failed"):
        return False
    return stop_confirmation.get("confirmed") is True or stop_confirmation.get("clock") == "paused"


def extract_max_joint_speed_rad_s(robot_state: Mapping[str, Any] | None, arm: str | None) -> float | None:
    """从标准 ``robot_state`` 提取指定手臂最大关节角速度绝对值（``rad/s``）；缺失或非有限返回 ``None``。"""
    if not isinstance(robot_state, Mapping) or not arm:
        return None
    arm_state = (robot_state.get("arms") or {}).get(arm) if isinstance(robot_state.get("arms"), Mapping) else None
    qdot = arm_state.get("qdot_rad_s") if isinstance(arm_state, Mapping) else None
    if not isinstance(qdot, Sequence) or isinstance(qdot, (str, bytes)) or not qdot:
        return None
    vals = [_optional_finite(item) for item in qdot]
    if any(v is None for v in vals):
        return None
    return max(abs(v) for v in vals if v is not None)


@dataclass(frozen=True)
class ContinueIfSpec:
    """单个阶段的显式 ``continue_if`` 边界门配置（零隐藏默认阈值）。"""

    max_joint_speed_rad_s: float | None = None
    min_aperture_m: float | None = None
    max_aperture_m: float | None = None
    max_ee_pos_err_m: float | None = None
    max_ee_ori_err_rad: float | None = None
    target_id: str | None = None
    require_tracked: bool | None = None
    min_track_confidence: float | None = None
    min_co_moved_frac: float | None = None
    max_pad_drift_m: float | None = None
    max_target_shift_m: float | None = None
    occlusion_policy: str = "stop"
    arm_overlap_exempt_gte: float | None = None
    timeout_s: float | None = None

    @property
    def has_proprio_predicates(self) -> bool:
        return any(
            v is not None
            for v in (self.min_aperture_m, self.max_aperture_m, self.max_ee_pos_err_m, self.max_ee_ori_err_rad)
        )

    @property
    def has_visual_predicates(self) -> bool:
        return (
            self.require_tracked is True
            or self.min_track_confidence is not None
            or self.min_co_moved_frac is not None
            or self.max_pad_drift_m is not None
            or self.max_target_shift_m is not None
        )

    @property
    def effective_timeout_s(self) -> float:
        return float(self.timeout_s) if self.timeout_s is not None else DEFAULT_BOUNDARY_TIMEOUT_S

    def to_dict(self) -> dict[str, Any]:
        """返回 100% 忠实于显式入参的 ``effective_continue_if`` 字典。"""
        out: dict[str, Any] = {}
        for key in (
            "max_joint_speed_rad_s", "min_aperture_m", "max_aperture_m",
            "max_ee_pos_err_m", "max_ee_ori_err_rad", "target_id", "require_tracked",
            "min_track_confidence", "min_co_moved_frac", "max_pad_drift_m", "max_target_shift_m",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.has_visual_predicates:
            out["occlusion_policy"] = self.occlusion_policy
            if self.arm_overlap_exempt_gte is not None:
                out["arm_overlap_exempt_gte"] = self.arm_overlap_exempt_gte
            out["timeout_s"] = self.effective_timeout_s
        elif self.timeout_s is not None:
            out["timeout_s"] = self.timeout_s
        return out

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | ContinueIfSpec) -> ContinueIfSpec:
        """严格校验并解析原始 ``continue_if`` 配置字典，禁止任何隐藏默认阈值。"""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("invalid_continue_if: continue_if must be an object")
        extra = set(raw.keys()) - CONTINUE_IF_ALLOWED_KEYS
        if extra:
            raise ValueError(f"invalid_continue_if_fields: unsupported keys {sorted(extra)}")

        def _opt(key: str, bounds: tuple[float, float], code: str, *, exclusive_min: bool = False) -> float | None:
            if key not in raw or raw[key] is None:
                return None
            val = _finite_number(raw[key], code)
            lo, hi = bounds
            if not ((val > lo if exclusive_min else val >= lo) and val <= hi):
                raise ValueError(f"{code}: must be in {'(' if exclusive_min else '['}{lo}, {hi}]")
            return val

        max_joint_speed = _opt("max_joint_speed_rad_s", JOINT_SPEED_RAD_S_BOUNDS, "invalid_continue_if_max_joint_speed_rad_s")
        min_ap = _opt("min_aperture_m", APERTURE_M_BOUNDS, "invalid_continue_if_min_aperture_m")
        max_ap = _opt("max_aperture_m", APERTURE_M_BOUNDS, "invalid_continue_if_max_aperture_m")
        if min_ap is not None and max_ap is not None and min_ap > max_ap:
            raise ValueError("invalid_continue_if_aperture_bounds: min_aperture_m must be <= max_aperture_m")
        max_pos = _opt("max_ee_pos_err_m", EE_POS_ERR_M_BOUNDS, "invalid_continue_if_max_ee_pos_err_m", exclusive_min=True)
        max_ori = _opt("max_ee_ori_err_rad", EE_ORI_ERR_RAD_BOUNDS, "invalid_continue_if_max_ee_ori_err_rad", exclusive_min=True)

        raw_target = raw.get("target_id")
        if raw_target is not None:
            if not isinstance(raw_target, str) or not raw_target.strip():
                raise ValueError("invalid_continue_if_target_id: target_id must be a non-empty string")
            target_id: str | None = raw_target.strip()
        else:
            target_id = None

        raw_req_tracked = raw.get("require_tracked")
        if raw_req_tracked is not None and not isinstance(raw_req_tracked, bool):
            raise ValueError("invalid_continue_if_require_tracked: require_tracked must be a boolean")
        require_tracked: bool | None = raw_req_tracked

        min_conf = _opt("min_track_confidence", TRACK_CONFIDENCE_BOUNDS, "invalid_continue_if_min_track_confidence")
        min_co = _opt("min_co_moved_frac", CO_MOVED_FRAC_BOUNDS, "invalid_continue_if_min_co_moved_frac")
        max_pad = _opt("max_pad_drift_m", PAD_DRIFT_M_BOUNDS, "invalid_continue_if_max_pad_drift_m", exclusive_min=True)
        max_shift = _opt("max_target_shift_m", TARGET_SHIFT_M_BOUNDS, "invalid_continue_if_max_target_shift_m", exclusive_min=True)
        arm_ov_exempt = _opt("arm_overlap_exempt_gte", ARM_OVERLAP_EXEMPT_BOUNDS, "invalid_continue_if_arm_overlap_exempt_gte")
        timeout_s = _opt("timeout_s", BOUNDARY_TIMEOUT_S_BOUNDS, "invalid_continue_if_timeout_s")

        occlusion_policy = raw.get("occlusion_policy", "stop")
        if not isinstance(occlusion_policy, str) or occlusion_policy not in OCCLUSION_POLICIES:
            raise ValueError(f"invalid_continue_if_occlusion_policy: must be one of {OCCLUSION_POLICIES}")

        has_visual = (
            require_tracked is True or min_conf is not None or min_co is not None
            or max_pad is not None or max_shift is not None
        )
        if require_tracked is False and not has_visual:
            raise ValueError(
                "invalid_continue_if_require_tracked: omit require_tracked instead of setting false without another visual predicate"
            )
        if occlusion_policy == "exempt_arm_overlap":
            if arm_ov_exempt is None:
                raise ValueError("invalid_continue_if_occlusion_policy: arm_overlap_exempt_gte is required when occlusion_policy='exempt_arm_overlap'")
            if not has_visual:
                raise ValueError("invalid_continue_if_occlusion_policy: occlusion_policy='exempt_arm_overlap' requires at least one visual predicate")
        elif arm_ov_exempt is not None:
            raise ValueError("invalid_continue_if_arm_overlap_exempt_gte: arm_overlap_exempt_gte requires occlusion_policy='exempt_arm_overlap'")
        if has_visual and target_id is None:
            raise ValueError("invalid_continue_if_target_id: target_id is required when visual predicates are configured")
        if target_id is not None and not has_visual:
            raise ValueError("invalid_continue_if_visual_predicates: target_id requires at least one visual predicate")

        spec = cls(
            max_joint_speed_rad_s=max_joint_speed,
            min_aperture_m=min_ap,
            max_aperture_m=max_ap,
            max_ee_pos_err_m=max_pos,
            max_ee_ori_err_rad=max_ori,
            target_id=target_id,
            require_tracked=require_tracked,
            min_track_confidence=min_conf,
            min_co_moved_frac=min_co,
            max_pad_drift_m=max_pad,
            max_target_shift_m=max_shift,
            occlusion_policy=occlusion_policy,
            arm_overlap_exempt_gte=arm_ov_exempt,
            timeout_s=timeout_s,
        )
        if not (spec.has_proprio_predicates or spec.has_visual_predicates or spec.max_joint_speed_rad_s is not None):
            raise ValueError("invalid_continue_if_empty: at least one explicit predicate must be specified")
        return spec


@dataclass(frozen=True)
class StageBoundaryEnvelope:
    """阶段边界请求的确定性防重放/防过期身份信封。"""

    action_id: str
    stage_id: str
    epoch: int
    seq: int

    def to_dict(self) -> dict[str, Any]:
        return {"action_id": self.action_id, "stage_id": self.stage_id, "epoch": self.epoch, "seq": self.seq}

    def matches(self, other: StageBoundaryEnvelope | Mapping[str, Any]) -> bool:
        if isinstance(other, StageBoundaryEnvelope):
            return (self.action_id, self.stage_id, self.epoch, self.seq) == (
                other.action_id, other.stage_id, other.epoch, other.seq
            )
        if not isinstance(other, Mapping):
            return False
        return (
            other.get("action_id") == self.action_id
            and other.get("stage_id") == self.stage_id
            and type(other.get("epoch")) is int and other.get("epoch") == self.epoch
            and type(other.get("seq")) is int and other.get("seq") == self.seq
        )


@dataclass(frozen=True)
class StageBoundaryRequest:
    """Worker 在阶段停稳边界向 Host 发起的轻量边界校验请求。"""

    action_id: str
    stage_id: str
    epoch: int
    seq: int
    control_step: int
    settle_confirmed: bool
    stop_confirmed: bool
    arm: str | None
    continue_if: dict[str, Any]
    robot_state: dict[str, Any]
    proprio_measured: dict[str, Any]
    timeout_s: float = DEFAULT_BOUNDARY_TIMEOUT_S

    @property
    def envelope(self) -> StageBoundaryEnvelope:
        return StageBoundaryEnvelope(self.action_id, self.stage_id, self.epoch, self.seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.envelope.to_dict(),
            "control_step": self.control_step,
            "settle_confirmed": self.settle_confirmed,
            "stop_confirmed": self.stop_confirmed,
            "arm": self.arm,
            "continue_if": deepcopy(self.continue_if),
            "robot_state": deepcopy(self.robot_state),
            "proprio_measured": deepcopy(self.proprio_measured),
            "timeout_s": self.timeout_s,
        }

    @classmethod
    def from_mapping(cls, raw: StageBoundaryRequest | Mapping[str, Any]) -> StageBoundaryRequest:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("invalid_boundary_request")
        action_id, stage_id = raw.get("action_id"), raw.get("stage_id")
        epoch, seq, control_step = raw.get("epoch"), raw.get("seq"), raw.get("control_step")
        if (
            not isinstance(action_id, str) or not action_id
            or not isinstance(stage_id, str) or not stage_id
            or type(epoch) is not int or type(seq) is not int or type(control_step) is not int
        ):
            raise ValueError("invalid_boundary_request_envelope")
        timeout_val = _optional_finite(raw.get("timeout_s"))
        return cls(
            action_id=action_id,
            stage_id=stage_id,
            epoch=epoch,
            seq=seq,
            control_step=control_step,
            settle_confirmed=bool(raw.get("settle_confirmed") is True),
            stop_confirmed=bool(raw.get("stop_confirmed") is True),
            arm=str(raw["arm"]) if isinstance(raw.get("arm"), str) and raw["arm"] else None,
            continue_if=deepcopy(dict(raw.get("continue_if") or {})),
            robot_state=deepcopy(dict(raw.get("robot_state") or {})),
            proprio_measured=deepcopy(dict(raw.get("proprio_measured") or {})),
            timeout_s=timeout_val if timeout_val is not None and timeout_val > 0 else DEFAULT_BOUNDARY_TIMEOUT_S,
        )


@dataclass(frozen=True)
class VisualBoundaryMeasurement:
    """Host 侧 SAM 3.1 + 标定 3D 端点测量快照（严禁使用受限特权字段名）。"""

    target_id: str
    tracked: bool | None = None
    visibility: str | None = None
    track_confidence: float | None = None
    co_moved_frac: float | None = None
    pad_drift_m: float | None = None
    target_shift_m: float | None = None
    arm_overlap_frac: float | None = None
    measurement_uncertainty_m: float | None = None
    clock_sync: str = "unknown"
    sample_control_step: int | None = None
    observation_id: str | None = None
    geometry_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "target_id": self.target_id,
            "tracked": self.tracked,
            "visibility": self.visibility,
            "track_confidence": _round_opt(self.track_confidence, 4),
            "co_moved_frac": _round_opt(self.co_moved_frac, 4),
            "pad_drift_m": _round_opt(self.pad_drift_m, 5),
            "target_shift_m": _round_opt(self.target_shift_m, 5),
            "arm_overlap_frac": _round_opt(self.arm_overlap_frac, 4),
            "measurement_uncertainty_m": _round_opt(self.measurement_uncertainty_m, 5),
            "clock_sync": self.clock_sync,
        }
        if self.sample_control_step is not None:
            out["sample_control_step"] = self.sample_control_step
        if self.observation_id is not None:
            out["observation_id"] = self.observation_id
        if self.geometry_source is not None:
            out["geometry_source"] = self.geometry_source
        return out

    @classmethod
    def from_mapping(
        cls,
        raw: VisualBoundaryMeasurement | Mapping[str, Any],
        *,
        default_target_id: str | None = None,
    ) -> VisualBoundaryMeasurement:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise TypeError("visual boundary measurement must be a VisualBoundaryMeasurement or mapping")
        raw_tid = raw.get("target_id", raw.get("track_id", default_target_id))
        if not isinstance(raw_tid, str) or not raw_tid.strip():
            raise ValueError("visual_boundary_measurement_missing_target_id")
        tracked = raw.get("tracked") if isinstance(raw.get("tracked"), bool) else None
        raw_vis = raw.get("visibility", raw.get("status"))
        visibility = str(raw_vis) if isinstance(raw_vis, str) and raw_vis else None
        if tracked is None and visibility is not None:
            tracked = _tracked_from_visibility(visibility)
        raw_clock = raw.get("clock_sync", raw.get("clock_sync_status", "unknown"))
        raw_step = raw.get("sample_control_step", raw.get("control_step", raw.get("executed_step")))
        raw_obs = raw.get("observation_id", raw.get("keyframe_obs_id"))
        raw_geo = raw.get("geometry_source")
        return cls(
            target_id=raw_tid.strip(),
            tracked=tracked,
            visibility=visibility,
            track_confidence=_optional_finite(raw.get("track_confidence")),
            co_moved_frac=_optional_finite(raw.get("co_moved_frac")),
            pad_drift_m=_optional_finite(raw.get("pad_drift_m")),
            target_shift_m=_optional_finite(raw.get("target_shift_m")),
            arm_overlap_frac=_optional_finite(raw.get("arm_overlap_frac")),
            measurement_uncertainty_m=_optional_finite(raw.get("measurement_uncertainty_m")),
            clock_sync=str(raw_clock) if isinstance(raw_clock, str) and raw_clock else "unknown",
            sample_control_step=int(raw_step) if type(raw_step) is int else None,
            observation_id=str(raw_obs) if isinstance(raw_obs, str) and raw_obs else None,
            geometry_source=str(raw_geo) if isinstance(raw_geo, str) and raw_geo else None,
        )


@dataclass(frozen=True)
class StageBoundaryResponse:
    """Host 返回给 Worker 的带信封签名的边界判定响应。"""

    action_id: str
    stage_id: str
    epoch: int
    seq: int
    decision: str
    stop_reason: str | None = None
    measured: dict[str, Any] | None = None
    measurement_uncertainty_m: float | None = None
    occlusion_exempted: bool = False
    failed_predicates: tuple[dict[str, Any], ...] = ()
    visual_measurement: dict[str, Any] | None = None

    @property
    def envelope(self) -> StageBoundaryEnvelope:
        return StageBoundaryEnvelope(self.action_id, self.stage_id, self.epoch, self.seq)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.envelope.to_dict(),
            "decision": self.decision,
            "stop_reason": self.stop_reason,
            "measured": deepcopy(self.measured or {}),
            "measurement_uncertainty_m": _round_opt(self.measurement_uncertainty_m, 5),
            "occlusion_exempted": self.occlusion_exempted,
            "failed_predicates": [deepcopy(item) for item in self.failed_predicates],
            "visual_measurement": deepcopy(self.visual_measurement) if self.visual_measurement is not None else None,
        }

    @classmethod
    def from_mapping(cls, raw: StageBoundaryResponse | Mapping[str, Any]) -> StageBoundaryResponse:
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("invalid_boundary_response")
        action_id, stage_id = raw.get("action_id"), raw.get("stage_id")
        epoch, seq, decision = raw.get("epoch"), raw.get("seq"), raw.get("decision")
        if (
            not isinstance(action_id, str) or not action_id
            or not isinstance(stage_id, str) or not stage_id
            or type(epoch) is not int or type(seq) is not int
            or decision not in ("proceed", "stopped")
        ):
            raise ValueError("invalid_boundary_response_envelope")
        raw_vis = raw.get("visual_measurement")
        return cls(
            action_id=action_id,
            stage_id=stage_id,
            epoch=epoch,
            seq=seq,
            decision=decision,
            stop_reason=str(raw["stop_reason"]) if isinstance(raw.get("stop_reason"), str) and raw["stop_reason"] else None,
            measured=deepcopy(dict(raw.get("measured") or {})),
            measurement_uncertainty_m=_optional_finite(raw.get("measurement_uncertainty_m")),
            occlusion_exempted=bool(raw.get("occlusion_exempted", False)),
            failed_predicates=tuple(dict(item) for item in (raw.get("failed_predicates") or ()) if isinstance(item, Mapping)),
            visual_measurement=deepcopy(dict(raw_vis)) if isinstance(raw_vis, Mapping) else None,
        )


@runtime_checkable
class StageBoundaryEvaluator(Protocol):
    """Worker 与 Host 共享的阶段边界校验协议（IPC 桥接与进程内直调复用同一接口）。"""

    def evaluate_stage_boundary(
        self,
        request: StageBoundaryRequest,
    ) -> StageBoundaryResponse | Mapping[str, Any]:
        """根据最新标定追踪结果对 ``request`` 求值并返回带同组信封签名的判定响应。"""
        ...


def evaluate_proprio_boundary_predicates(
    spec: ContinueIfSpec,
    *,
    stop_confirmed: bool,
    robot_state: Mapping[str, Any] | None = None,
    arm: str | None = None,
    measured_aperture_m: float | None = None,
    ee_pos_err_m: float | None = None,
    ee_ori_err_rad: float | None = None,
) -> dict[str, Any]:
    """无状态求值本体停稳前置门禁与本体端点谓词（零魔法数字、缺失必诚实失败）。"""
    max_qdot = extract_max_joint_speed_rad_s(robot_state, arm)
    ap_val = _optional_finite(measured_aperture_m)
    pos_err = _optional_finite(ee_pos_err_m)
    ori_err = _optional_finite(ee_ori_err_rad)

    measured: dict[str, Any] = {}
    if max_qdot is not None:
        measured["max_joint_speed_rad_s"] = round(max_qdot, 5)
    if ap_val is not None:
        measured["measured_aperture_m"] = round(ap_val, 5)
    if pos_err is not None:
        measured["ee_pos_err_m"] = round(pos_err, 5)
    if ori_err is not None:
        measured["ee_ori_err_rad"] = round(ori_err, 5)

    # 1. 必选强制：本体停稳前置门禁
    if not stop_confirmed:
        return {
            "decision": "stopped",
            "settle_confirmed": False,
            "stop_confirmed": False,
            "stop_reason": "continue_if_stop_unconfirmed",
            "measured": measured,
            "failed_predicates": [_fail_item("stop_confirmed", True, False, "bool", "continue_if_stop_unconfirmed")],
        }

    settle_failed: list[dict[str, Any]] = []
    _check_threshold(
        settle_failed,
        predicate="max_joint_speed_rad_s",
        limit=spec.max_joint_speed_rad_s,
        measured=max_qdot,
        op="max",
        unit="rad/s",
        missing_reason="continue_if_joint_speed_unavailable",
        violated_reason="continue_if_joint_speed_exceeded",
    )
    if settle_failed:
        return {
            "decision": "stopped",
            "settle_confirmed": False,
            "stop_confirmed": True,
            "stop_reason": settle_failed[0]["reason"],
            "measured": measured,
            "failed_predicates": settle_failed,
        }

    # 2. 本体端点谓词（仅对显式配置的字段求值）
    failed: list[dict[str, Any]] = []
    _check_threshold(
        failed, predicate="min_aperture_m", limit=spec.min_aperture_m, measured=ap_val,
        op="min", unit="m", missing_reason="continue_if_aperture_unavailable", violated_reason="continue_if_aperture_below_min_m",
    )
    _check_threshold(
        failed, predicate="max_aperture_m", limit=spec.max_aperture_m, measured=ap_val,
        op="max", unit="m", missing_reason="continue_if_aperture_unavailable", violated_reason="continue_if_aperture_above_max_m",
    )
    _check_threshold(
        failed, predicate="max_ee_pos_err_m", limit=spec.max_ee_pos_err_m, measured=pos_err,
        op="max", unit="m", missing_reason="continue_if_ee_pose_unavailable", violated_reason="continue_if_ee_pos_err_exceeded",
    )
    _check_threshold(
        failed, predicate="max_ee_ori_err_rad", limit=spec.max_ee_ori_err_rad, measured=ori_err,
        op="max", unit="rad", missing_reason="continue_if_ee_pose_unavailable", violated_reason="continue_if_ee_ori_err_exceeded",
    )
    return {
        "decision": "stopped" if failed else "proceed",
        "settle_confirmed": True,
        "stop_confirmed": True,
        "stop_reason": failed[0]["reason"] if failed else None,
        "measured": measured,
        "failed_predicates": failed,
    }


def _visual_result(
    decision: str,
    *,
    stop_reason: str | None = None,
    measured: dict[str, Any] | None = None,
    uncertainty: float | None = None,
    occlusion_exempted: bool = False,
    failed: list[dict[str, Any]] | None = None,
    visual_measurement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "decision": decision,
        "stop_reason": stop_reason,
        "measured": measured or {},
        "measurement_uncertainty_m": uncertainty,
        "occlusion_exempted": occlusion_exempted,
        "failed_predicates": failed or [],
        "visual_measurement": visual_measurement,
    }


def evaluate_visual_boundary_predicates(
    spec: ContinueIfSpec,
    measurement: VisualBoundaryMeasurement | Mapping[str, Any] | None,
) -> dict[str, Any]:
    """无状态求值 SAM 3.1 端点视觉谓词（默认遮挡即停，缺失/时钟未对齐一律诚实中止）。"""
    if not spec.has_visual_predicates:
        return _visual_result("proceed")
    if measurement is None:
        return _visual_result(
            "stopped",
            stop_reason="continue_if_visual_measurement_unavailable",
            failed=[_fail_item("visual_measurement", spec.target_id, None, "frame", "continue_if_visual_measurement_unavailable")],
        )

    sample = VisualBoundaryMeasurement.from_mapping(measurement, default_target_id=spec.target_id)
    sample_dict = sample.to_dict()
    measured = {
        k: sample_dict[k]
        for k in ("target_id", "tracked", "visibility", "track_confidence", "co_moved_frac", "pad_drift_m", "target_shift_m", "arm_overlap_frac", "clock_sync")
    }
    uncertainty = _round_opt(sample.measurement_uncertainty_m, 5)

    if spec.target_id is not None and sample.target_id != spec.target_id:
        return _visual_result(
            "stopped", stop_reason="continue_if_target_id_mismatch", measured=measured, uncertainty=uncertainty,
            failed=[_fail_item("target_id", spec.target_id, sample.target_id, "id", "continue_if_target_id_mismatch")],
            visual_measurement=sample_dict,
        )
    if sample.clock_sync != "matched":
        return _visual_result(
            "stopped", stop_reason="continue_if_visual_clock_unmatched", measured=measured, uncertainty=uncertainty,
            failed=[_fail_item("clock_sync", "matched", sample.clock_sync, "state", "continue_if_visual_clock_unmatched")],
            visual_measurement=sample_dict,
        )

    # 遮挡判定：默认 occlusion_policy="stop" 绝不静默通过；仅显式 exempt_arm_overlap 且
    # 实测 arm_overlap_frac >= arm_overlap_exempt_gte 时方予豁免
    is_occluded = sample.visibility in ("occluded_by_arm", "occluded")
    if spec.occlusion_policy == "exempt_arm_overlap" and spec.arm_overlap_exempt_gte is not None:
        if sample.arm_overlap_frac is not None and sample.arm_overlap_frac >= spec.arm_overlap_exempt_gte - 1e-12:
            if is_occluded or sample.tracked is False:
                return _visual_result(
                    "proceed", measured=measured, uncertainty=uncertainty,
                    occlusion_exempted=True, visual_measurement=sample_dict,
                )
        elif is_occluded:
            reason = "continue_if_arm_overlap_unavailable" if sample.arm_overlap_frac is None else "continue_if_visual_target_occluded"
            return _visual_result(
                "stopped", stop_reason=reason, measured=measured, uncertainty=uncertainty,
                failed=[_fail_item("arm_overlap_exempt_gte", spec.arm_overlap_exempt_gte, _round_opt(sample.arm_overlap_frac, 4), "ratio", reason)],
                visual_measurement=sample_dict,
            )
    elif is_occluded:
        return _visual_result(
            "stopped", stop_reason="continue_if_visual_target_occluded", measured=measured, uncertainty=uncertainty,
            failed=[_fail_item("occlusion_policy", "stop", sample.visibility, "state", "continue_if_visual_target_occluded")],
            visual_measurement=sample_dict,
        )

    failed: list[dict[str, Any]] = []
    if spec.require_tracked is True:
        if sample.tracked is None:
            failed.append(_fail_item("require_tracked", True, None, "bool", "continue_if_visual_tracked_unavailable"))
        elif sample.tracked is False:
            failed.append(_fail_item("require_tracked", True, False, "bool", "continue_if_visual_target_not_tracked"))
    _check_threshold(
        failed, predicate="min_track_confidence", limit=spec.min_track_confidence, measured=sample.track_confidence,
        op="min", unit="prob", missing_reason="continue_if_track_confidence_unavailable",
        violated_reason="continue_if_track_confidence_below_min", digits=4,
    )
    _check_threshold(
        failed, predicate="min_co_moved_frac", limit=spec.min_co_moved_frac, measured=sample.co_moved_frac,
        op="min", unit="ratio", missing_reason="continue_if_co_moved_frac_unavailable",
        violated_reason="continue_if_co_moved_frac_below_min", digits=4,
    )
    _check_threshold(
        failed, predicate="max_pad_drift_m", limit=spec.max_pad_drift_m, measured=sample.pad_drift_m,
        op="max", unit="m", missing_reason="continue_if_pad_drift_unavailable",
        violated_reason="continue_if_pad_drift_exceeded",
    )
    _check_threshold(
        failed, predicate="max_target_shift_m", limit=spec.max_target_shift_m, measured=sample.target_shift_m,
        op="max", unit="m", missing_reason="continue_if_target_shift_unavailable",
        violated_reason="continue_if_target_shift_exceeded",
    )
    return _visual_result(
        "stopped" if failed else "proceed",
        stop_reason=failed[0]["reason"] if failed else None,
        measured=measured,
        uncertainty=uncertainty,
        failed=failed,
        visual_measurement=sample_dict,
    )


class HostStageBoundaryEvaluator:
    """Host 侧阶段边界评估器：读取最新标定 SAM 3.1 追踪快照并签发带信封响应。"""

    def __init__(
        self,
        measurement_provider: Callable[[StageBoundaryRequest], VisualBoundaryMeasurement | Mapping[str, Any] | None],
    ) -> None:
        self._provider = measurement_provider

    def evaluate_stage_boundary(self, request: StageBoundaryRequest | Mapping[str, Any]) -> StageBoundaryResponse:
        req = StageBoundaryRequest.from_mapping(request)
        if not req.stop_confirmed or not req.settle_confirmed:
            reason = "continue_if_stop_unconfirmed" if not req.stop_confirmed else "continue_if_settle_unconfirmed"
            return StageBoundaryResponse(
                action_id=req.action_id,
                stage_id=req.stage_id,
                epoch=req.epoch,
                seq=req.seq,
                decision="stopped",
                stop_reason=reason,
                measured=deepcopy(req.proprio_measured),
                failed_predicates=(_fail_item("settle_confirmed", True, req.settle_confirmed, "bool", reason),),
            )
        spec = ContinueIfSpec.from_mapping(req.continue_if)
        vis = evaluate_visual_boundary_predicates(spec, self._provider(req))
        return StageBoundaryResponse(
            action_id=req.action_id,
            stage_id=req.stage_id,
            epoch=req.epoch,
            seq=req.seq,
            decision=vis["decision"],
            stop_reason=vis["stop_reason"],
            measured=vis["measured"],
            measurement_uncertainty_m=vis["measurement_uncertainty_m"],
            occlusion_exempted=vis["occlusion_exempted"],
            failed_predicates=tuple(vis["failed_predicates"]),
            visual_measurement=vis["visual_measurement"],
        )

    def __call__(self, request: StageBoundaryRequest | Mapping[str, Any]) -> StageBoundaryResponse:
        return self.evaluate_stage_boundary(request)


class InProcessStageBoundaryBridge:
    """进程内直调桥接适配器（供单测与非子进程后端与 IPC 共享同一协议对象）。"""

    def __init__(
        self,
        handler: StageBoundaryEvaluator | Callable[[StageBoundaryRequest], StageBoundaryResponse | Mapping[str, Any]],
    ) -> None:
        self._handler = handler

    def evaluate_stage_boundary(self, request: StageBoundaryRequest) -> StageBoundaryResponse:
        fn = getattr(self._handler, "evaluate_stage_boundary", None)
        return StageBoundaryResponse.from_mapping(fn(request) if callable(fn) else self._handler(request))


def build_rollout_visual_boundary_provider(
    tracker: Any,
) -> Callable[[StageBoundaryRequest], VisualBoundaryMeasurement | Mapping[str, Any] | None]:
    """将 ``ProcessRolloutTracker`` / ``VisualRolloutTracker`` 适配为只读边界视觉测量源。

    缺失标定 3D 测量或手臂遮挡率时严格保持 ``None``，绝不伪造数值。
    """

    def _provider(req: StageBoundaryRequest) -> VisualBoundaryMeasurement | Mapping[str, Any] | None:
        if tracker is None:
            return None
        target_id = req.continue_if.get("target_id")
        if not isinstance(target_id, str) or not target_id.strip():
            return None
        tid = target_id.strip()

        direct = getattr(tracker, "snapshot_boundary_measurement", None)
        if callable(direct):
            return direct(tid, arm=req.arm, stage_id=req.stage_id, control_step=req.control_step, robot_state=req.robot_state)

        vt = getattr(tracker, "visual_tracker", tracker)
        snap_fn = getattr(vt, "_compute_l1_snapshot", None)
        if not callable(snap_fn):
            return None
        samples, l1 = snap_fn()
        if not samples or not isinstance(l1, Mapping):
            return None
        rows = (l1.get("co_motion_traces") or {}).get(tid) or (l1.get("per_track_timeline") or {}).get(tid)
        if not rows or not isinstance(rows[-1], Mapping):
            return None
        last_row = rows[-1]

        conf = _optional_finite(last_row.get("track_confidence"))
        if conf is None:
            logit = _optional_finite(last_row.get("object_score_logit"))
            if logit is not None:
                conf = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
        vis = last_row.get("visibility")
        vis_str = str(vis) if isinstance(vis, str) and vis else None
        tracked = _tracked_from_visibility(vis_str)
        held_map = l1.get("held_co_motion") if isinstance(l1.get("held_co_motion"), Mapping) else {}
        co_summary: Mapping[str, Any] | None = None
        if req.arm and isinstance(held_map.get(req.arm), Mapping):
            arm_entry = held_map[req.arm]
            if arm_entry.get("track_id") in (None, tid):
                co_summary = arm_entry
        if co_summary is None and isinstance(held_map.get(tid), Mapping):
            co_summary = held_map[tid]
        if co_summary is None:
            for entry in held_map.values():
                if isinstance(entry, Mapping) and entry.get("track_id") == tid:
                    co_summary = entry
                    break
        co_moved = _optional_finite(last_row.get("co_moved_frac"))
        if co_moved is None and isinstance(co_summary, Mapping):
            co_moved = _optional_finite(co_summary.get("co_moved_frac"))

        raw_step = last_row.get("sim_step") if type(last_row.get("sim_step")) is int else last_row.get("executed_step")
        return VisualBoundaryMeasurement(
            target_id=tid,
            tracked=tracked,
            visibility=vis_str,
            track_confidence=conf,
            co_moved_frac=co_moved,
            pad_drift_m=_optional_finite(last_row.get("pad_drift_m")),
            target_shift_m=_optional_finite(last_row.get("target_shift_m")),
            arm_overlap_frac=_optional_finite(last_row.get("arm_overlap_frac")),
            measurement_uncertainty_m=_optional_finite(last_row.get("measurement_uncertainty_m")),
            clock_sync=str(last_row.get("clock_sync") or "unknown"),
            sample_control_step=int(raw_step) if type(raw_step) is int else None,
            observation_id=str(last_row["observation_id"]) if isinstance(last_row.get("observation_id"), str) else None,
            geometry_source=str(last_row["geometry_source"]) if isinstance(last_row.get("geometry_source"), str) else None,
        )

    return _provider


def evaluate_stage_boundary_gate(
    spec_or_raw: ContinueIfSpec | Mapping[str, Any],
    *,
    action_id: str,
    stage_id: str,
    epoch: int,
    seq: int,
    control_step: int,
    stop_confirmed: bool,
    robot_state: Mapping[str, Any] | None = None,
    arm: str | None = None,
    measured_aperture_m: float | None = None,
    ee_pos_err_m: float | None = None,
    ee_ori_err_rad: float | None = None,
    evaluator: StageBoundaryEvaluator | Callable[[StageBoundaryRequest], Any] | None = None,
) -> dict[str, Any]:
    """在阶段末尾执行完整的 ``continue_if`` 边界门求值（本体停稳 → 本体谓词 → SAM 3.1 视觉谓词）。"""
    spec = ContinueIfSpec.from_mapping(spec_or_raw)
    effective = spec.to_dict()
    envelope = StageBoundaryEnvelope(str(action_id or "action"), str(stage_id), int(epoch), int(seq))

    def _report(
        *,
        decision: str,
        stop_reason: str | None,
        measured: dict[str, Any],
        failed_predicates: list[dict[str, Any]],
        stop_ok: bool = True,
        settle_ok: bool = True,
        uncertainty: float | None = None,
        occlusion_exempted: bool = False,
        visual_measurement: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "effective_continue_if": effective,
            "envelope": envelope.to_dict(),
            "control_step": int(control_step),
            "stop_confirmed": stop_ok,
            "settle_confirmed": settle_ok,
            "decision": decision,
            "stop_reason": stop_reason,
            "measured": measured,
            "measurement_uncertainty_m": _round_opt(uncertainty, 5),
            "occlusion_exempted": occlusion_exempted,
            "failed_predicates": failed_predicates,
        }
        if visual_measurement is not None:
            out["visual_measurement"] = deepcopy(visual_measurement)
        return out

    proprio = evaluate_proprio_boundary_predicates(
        spec,
        stop_confirmed=stop_confirmed,
        robot_state=robot_state,
        arm=arm,
        measured_aperture_m=measured_aperture_m,
        ee_pos_err_m=ee_pos_err_m,
        ee_ori_err_rad=ee_ori_err_rad,
    )
    if proprio["decision"] != "proceed" or not spec.has_visual_predicates:
        return _report(
            decision=proprio["decision"],
            stop_reason=proprio["stop_reason"],
            measured=proprio["measured"],
            failed_predicates=proprio["failed_predicates"],
            stop_ok=proprio["stop_confirmed"],
            settle_ok=proprio["settle_confirmed"],
        )

    if evaluator is None:
        return _report(
            decision="stopped",
            stop_reason="continue_if_visual_evaluator_unavailable",
            measured=proprio["measured"],
            failed_predicates=[_fail_item("visual_evaluator", spec.target_id, None, "bridge", "continue_if_visual_evaluator_unavailable")],
        )

    request = StageBoundaryRequest(
        action_id=envelope.action_id,
        stage_id=envelope.stage_id,
        epoch=envelope.epoch,
        seq=envelope.seq,
        control_step=int(control_step),
        settle_confirmed=True,
        stop_confirmed=True,
        arm=arm,
        continue_if=effective,
        robot_state=deepcopy(dict(robot_state or {})),
        proprio_measured=deepcopy(proprio["measured"]),
        timeout_s=spec.effective_timeout_s,
    )
    try:
        eval_fn = getattr(evaluator, "evaluate_stage_boundary", None)
        raw_resp = eval_fn(request) if callable(eval_fn) else evaluator(request)
    except TimeoutError:
        return _report(
            decision="stopped",
            stop_reason="continue_if_boundary_timeout",
            measured=proprio["measured"],
            failed_predicates=[_fail_item("timeout_s", spec.effective_timeout_s, None, "s", "continue_if_boundary_timeout")],
        )
    except (ConnectionError, BrokenPipeError, EOFError, OSError):
        return _report(
            decision="stopped",
            stop_reason="continue_if_boundary_disconnected",
            measured=proprio["measured"],
            failed_predicates=[_fail_item("ipc_bridge", "connected", "disconnected", "state", "continue_if_boundary_disconnected")],
        )

    try:
        response = StageBoundaryResponse.from_mapping(raw_resp)
    except (TypeError, ValueError):
        return _report(
            decision="stopped",
            stop_reason="continue_if_envelope_mismatch",
            measured=proprio["measured"],
            failed_predicates=[_fail_item("envelope", envelope.to_dict(), None, "envelope", "continue_if_envelope_mismatch")],
        )

    if not envelope.matches(response.envelope):
        return _report(
            decision="stopped",
            stop_reason="continue_if_envelope_mismatch",
            measured=proprio["measured"],
            uncertainty=response.measurement_uncertainty_m,
            failed_predicates=[_fail_item("envelope", envelope.to_dict(), response.envelope.to_dict(), "envelope", "continue_if_envelope_mismatch")],
        )

    stop_reason = response.stop_reason or ("continue_if_host_rejected" if response.decision != "proceed" else None)
    return _report(
        decision=response.decision,
        stop_reason=stop_reason,
        measured={**proprio["measured"], **(response.measured or {})},
        uncertainty=response.measurement_uncertainty_m,
        occlusion_exempted=bool(response.occlusion_exempted),
        failed_predicates=[deepcopy(item) for item in response.failed_predicates],
        visual_measurement=response.visual_measurement,
    )


def validate_continue_if(raw: Any) -> dict[str, Any]:
    """校验并返回规范化的 ``effective_continue_if`` 字典。"""
    return ContinueIfSpec.from_mapping(raw).to_dict()


def resolve_stage_continue_if(stage: Mapping[str, Any] | None) -> ContinueIfSpec | None:
    """从阶段字典解析显式配置的 ``ContinueIfSpec``；未传或为 ``None`` 时返回 ``None``（关闭）。"""
    if not isinstance(stage, Mapping) or CONTINUE_IF_FIELD not in stage or stage[CONTINUE_IF_FIELD] is None:
        return None
    return ContinueIfSpec.from_mapping(stage[CONTINUE_IF_FIELD])


def format_continue_if_stop_message(stage_id: str, report: Mapping[str, Any]) -> str:
    """生成客观简洁的阶段边界停止说明（仅陈述实测值与停止原因，不做推测）。"""
    reason = str(report.get("stop_reason") or "continue_if_stopped")
    parts = [f"Stage boundary continue_if stopped after '{stage_id}' ({reason})"]
    failed = report.get("failed_predicates") or ()
    if failed and isinstance(failed[0], Mapping):
        item = failed[0]
        parts.append(
            f"{item.get('predicate')}={item.get('measured')} (limit={item.get('limit')} {item.get('unit', '')})".strip()
        )
    unc = report.get("measurement_uncertainty_m")
    if unc is not None:
        parts.append(f"uncertainty_m={unc}")
    return ": ".join([parts[0], ", ".join(parts[1:])]) + "." if len(parts) > 1 else parts[0] + "."


__all__ = [
    "APERTURE_M_BOUNDS",
    "ARM_OVERLAP_EXEMPT_BOUNDS",
    "BOUNDARY_TIMEOUT_S_BOUNDS",
    "CONTINUE_IF_ALLOWED_KEYS",
    "CONTINUE_IF_FIELD",
    "CONTINUE_IF_REASON_PREFIX",
    "CO_MOVED_FRAC_BOUNDS",
    "DEFAULT_BOUNDARY_TIMEOUT_S",
    "EE_ORI_ERR_RAD_BOUNDS",
    "EE_POS_ERR_M_BOUNDS",
    "JOINT_SPEED_RAD_S_BOUNDS",
    "OCCLUSION_POLICIES",
    "PAD_DRIFT_M_BOUNDS",
    "PROPRIO_PREDICATE_KEYS",
    "TARGET_SHIFT_M_BOUNDS",
    "TRACK_CONFIDENCE_BOUNDS",
    "VISUAL_PREDICATE_KEYS",
    "ContinueIfSpec",
    "HostStageBoundaryEvaluator",
    "InProcessStageBoundaryBridge",
    "StageBoundaryEnvelope",
    "StageBoundaryEvaluator",
    "StageBoundaryRequest",
    "StageBoundaryResponse",
    "VisualBoundaryMeasurement",
    "build_rollout_visual_boundary_provider",
    "evaluate_proprio_boundary_predicates",
    "evaluate_stage_boundary_gate",
    "evaluate_visual_boundary_predicates",
    "extract_max_joint_speed_rad_s",
    "format_continue_if_stop_message",
    "is_stop_confirmed",
    "resolve_stage_continue_if",
    "validate_continue_if",
]
