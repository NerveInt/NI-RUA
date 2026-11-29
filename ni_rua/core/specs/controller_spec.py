"""Controller execution capabilities and 3D directional compliance contracts.

Pure Python 3.10+ leaf contract module in ``ni_rua.core.specs``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np

ControlMode = Literal[
    "joint_position",
    "joint_velocity",
    "cartesian_impedance",
    "keyframe_planner",
    "hybrid_mobile_osc",
]
ExecutionSemantics = Literal[
    "cached_trajectory_replay",
    "closed_loop_cartesian_servo",
    "direct_joint_servo",
    "keyframe_waypoint",
]
ComplianceMode = Literal[
    "free_space",
    "directional_contact",
    "compliant_push",
    "articulated_arc",
]

_VALID_CONTROL_MODES = frozenset({
    "joint_position",
    "joint_velocity",
    "cartesian_impedance",
    "keyframe_planner",
    "hybrid_mobile_osc",
})
_VALID_EXECUTION_SEMANTICS = frozenset({
    "cached_trajectory_replay",
    "closed_loop_cartesian_servo",
    "direct_joint_servo",
    "keyframe_waypoint",
})
_VALID_COMPLIANCE_MODES = frozenset({
    "free_space",
    "directional_contact",
    "compliant_push",
    "articulated_arc",
})


def _normalize_direction(vec: Any) -> tuple[float, float, float]:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError("invalid_contact_direction_world: expected 3 finite numbers")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        raise ValueError("zero_norm_contact_direction_world")
    u = arr / norm
    u = np.where(np.abs(u) <= 1e-12, 0.0, u)
    return (float(u[0]) + 0.0, float(u[1]) + 0.0, float(u[2]) + 0.0)


@dataclass(frozen=True)
class ControllerCapabilities:
    """Low-level controller rate, stiffness, and step saturation bounds."""

    control_mode: ControlMode
    execution_semantics: ExecutionSemantics
    supports_variable_stiffness: bool
    nominal_translational_kp_n_per_m: float | None
    max_step_pos_delta_m: float | None
    max_step_ori_delta_rad: float | None
    has_gravity_sag: bool
    native_action_hz: float

    def __post_init__(self) -> None:
        if self.control_mode not in _VALID_CONTROL_MODES:
            raise ValueError(f"invalid_control_mode:{self.control_mode}")
        if self.execution_semantics not in _VALID_EXECUTION_SEMANTICS:
            raise ValueError(f"invalid_execution_semantics:{self.execution_semantics}")
        if type(self.native_action_hz) not in (int, float) or not math.isfinite(self.native_action_hz) or self.native_action_hz <= 0.0:
            raise ValueError("invalid_native_action_hz")
        for attr in ("nominal_translational_kp_n_per_m", "max_step_pos_delta_m", "max_step_ori_delta_rad"):
            val = getattr(self, attr)
            if val is not None and (type(val) not in (int, float) or not math.isfinite(val) or val <= 0.0):
                raise ValueError(f"invalid_{attr}")


@dataclass(frozen=True)
class TaskComplianceSpec:
    """3D directional compliance, stop-window, and impedance overdrive contract."""

    mode: ComplianceMode = "free_space"
    contact_direction_world: tuple[float, float, float] | None = None
    max_overshoot_past_nominal_m: float = 0.0
    max_early_shortfall_m: float = 0.0
    lateral_tolerance_m: float = 0.010
    impedance_overdrive_m: float = 0.0
    task_stiffness_scale: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    retain_contact_preload_on_hold: bool = False
    max_preload_hold_m: float = 0.015

    def __post_init__(self) -> None:
        if self.mode not in _VALID_COMPLIANCE_MODES:
            raise ValueError(f"invalid_compliance_mode:{self.mode}")
        for attr in (
            "max_overshoot_past_nominal_m",
            "max_early_shortfall_m",
            "impedance_overdrive_m",
            "max_preload_hold_m",
        ):
            val = getattr(self, attr)
            if type(val) not in (int, float) or not math.isfinite(val) or float(val) < 0.0:
                raise ValueError(f"invalid_{attr}")
            object.__setattr__(self, attr, float(val))
        if (
            type(self.lateral_tolerance_m) not in (int, float)
            or not math.isfinite(self.lateral_tolerance_m)
            or float(self.lateral_tolerance_m) <= 0.0
        ):
            raise ValueError("invalid_lateral_tolerance_m")
        object.__setattr__(self, "lateral_tolerance_m", float(self.lateral_tolerance_m))

        if len(self.task_stiffness_scale) != 6:
            raise ValueError("invalid_task_stiffness_scale_length")
        cleaned_scale = tuple(float(s) for s in self.task_stiffness_scale)
        if any(not math.isfinite(s) or s < 0.0 for s in cleaned_scale):
            raise ValueError("invalid_task_stiffness_scale_values")
        object.__setattr__(self, "task_stiffness_scale", cleaned_scale)

        if self.mode == "free_space":
            if self.impedance_overdrive_m != 0.0:
                raise ValueError("free_space_mode_forbids_nonzero_impedance_overdrive")
            if self.contact_direction_world is not None:
                object.__setattr__(self, "contact_direction_world", _normalize_direction(self.contact_direction_world))
        else:
            if self.contact_direction_world is None:
                if self.mode in ("directional_contact", "compliant_push"):
                    raise ValueError(f"{self.mode}_requires_contact_direction_world")
            else:
                object.__setattr__(self, "contact_direction_world", _normalize_direction(self.contact_direction_world))

    @property
    def axial_stop_window_m(self) -> tuple[float, float]:
        """Named-field pair ``(max_overshoot_past_nominal_m, max_early_shortfall_m)``."""
        return (self.max_overshoot_past_nominal_m, self.max_early_shortfall_m)

    @classmethod
    def from_stage_tolerances(
        cls,
        *,
        pos_tol_m: float,
        max_upward_dz_m: float = 0.0,
        max_downward_dz_m: float = 0.0,
        stall_guard_preset: str = "off",
        control_mode: ControlMode = "cartesian_impedance",
        explicit_compliance: Mapping[str, Any] | None = None,
    ) -> TaskComplianceSpec:
        """Upgrade stage tolerances or an explicit ``compliance`` mapping into a validated ``TaskComplianceSpec``."""
        if type(pos_tol_m) not in (int, float) or not math.isfinite(pos_tol_m) or pos_tol_m <= 0.0:
            raise ValueError("invalid_pos_tol_m")
        if type(max_upward_dz_m) not in (int, float) or not math.isfinite(max_upward_dz_m) or max_upward_dz_m < 0.0:
            raise ValueError("invalid_max_upward_dz_m")
        if type(max_downward_dz_m) not in (int, float) or not math.isfinite(max_downward_dz_m) or max_downward_dz_m < 0.0:
            raise ValueError("invalid_max_downward_dz_m")

        default_lat_tol = max(0.010, float(pos_tol_m))

        if explicit_compliance is not None:
            mode: ComplianceMode = explicit_compliance.get("mode", "free_space")
            raw_dir = explicit_compliance.get("contact_direction_world")
            has_named_win = (
                "max_overshoot_past_nominal_m" in explicit_compliance
                or "max_early_shortfall_m" in explicit_compliance
            )
            if has_named_win and "axial_stop_window_m" in explicit_compliance:
                raise ValueError("conflicting_axial_stop_window_fields")
            if has_named_win:
                overshoot = float(explicit_compliance.get("max_overshoot_past_nominal_m", max_downward_dz_m))
                shortfall = float(explicit_compliance.get("max_early_shortfall_m", max_upward_dz_m))
            elif "axial_stop_window_m" in explicit_compliance:
                win = explicit_compliance["axial_stop_window_m"]
                if not isinstance(win, (tuple, list)) or len(win) != 2:
                    raise ValueError("invalid_axial_stop_window_m")
                overshoot, shortfall = float(win[0]), float(win[1])
            else:
                overshoot, shortfall = float(max_downward_dz_m), float(max_upward_dz_m)

            if "impedance_overdrive_m" in explicit_compliance:
                overdrive = float(explicit_compliance["impedance_overdrive_m"])
            elif mode == "free_space":
                overdrive = 0.0
            elif (
                mode in ("directional_contact", "compliant_push")
                and control_mode in ("cartesian_impedance", "hybrid_mobile_osc")
                and stall_guard_preset == "contact_stop"
            ):
                overdrive = min(0.035, overshoot + 0.020)
            else:
                overdrive = 0.0

            stiffness = explicit_compliance.get("task_stiffness_scale", (1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
            return cls(
                mode=mode,
                contact_direction_world=tuple(raw_dir) if raw_dir is not None else (
                    (0.0, 0.0, -1.0) if mode in ("directional_contact", "compliant_push") else None
                ),
                max_overshoot_past_nominal_m=overshoot,
                max_early_shortfall_m=shortfall,
                lateral_tolerance_m=float(explicit_compliance.get("lateral_tolerance_m", default_lat_tol)),
                impedance_overdrive_m=overdrive,
                task_stiffness_scale=tuple(float(v) for v in stiffness),
                retain_contact_preload_on_hold=bool(explicit_compliance.get("retain_contact_preload_on_hold", False)),
                max_preload_hold_m=float(explicit_compliance.get("max_preload_hold_m", 0.015)),
            )

        has_vertical_window = float(max_upward_dz_m) > 0.0 or float(max_downward_dz_m) > 0.0
        is_contact_stop = stall_guard_preset == "contact_stop"
        if has_vertical_window or is_contact_stop:
            is_impedance = control_mode in ("cartesian_impedance", "hybrid_mobile_osc")
            overdrive = (
                min(0.035, float(max_downward_dz_m) + 0.020)
                if (is_impedance and is_contact_stop)
                else 0.0
            )
            return cls(
                mode="directional_contact",
                contact_direction_world=(0.0, 0.0, -1.0),
                max_overshoot_past_nominal_m=float(max_downward_dz_m),
                max_early_shortfall_m=float(max_upward_dz_m),
                lateral_tolerance_m=default_lat_tol,
                impedance_overdrive_m=overdrive,
            )

        return cls(
            mode="free_space",
            contact_direction_world=None,
            max_overshoot_past_nominal_m=0.0,
            max_early_shortfall_m=0.0,
            lateral_tolerance_m=default_lat_tol,
            impedance_overdrive_m=0.0,
        )
