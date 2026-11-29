"""Action and policy-chunk contract validators with arbitrary ``(N, D)`` chunk support.

Pure Python 3.10+ validator module; zero worker, planner, Pinocchio, or simulator imports.
"""
from __future__ import annotations

import math
from typing import Any

from ...core.action_validation import (
    capability_arms,
    validate_action_speed,
    validate_dual_arm_progression,
    validate_gripper_events,
    validate_hold_native_steps,
)

FRAME_ID = "env_origin"
TCP_CONFIG_ID = "arx-x5-link6-v1"


def _expected_chunk_dim_from_embodiment(embodiment: Any) -> int | None:
    if embodiment is None:
        return None
    chains = getattr(embodiment, "chains", None)
    if chains is not None:
        total = 0
        for ch in chains:
            total += int(ch.dof) + (1 if ch.end_effector is not None else 0)
        return total if total > 0 else None
    arms = getattr(embodiment, "arms", None)
    arm_joint_names = getattr(embodiment, "arm_joint_names", None)
    if arms and isinstance(arm_joint_names, dict):
        jaw_joint_names = getattr(embodiment, "jaw_joint_names", {}) or {}
        total = sum(len(arm_joint_names[a]) + (1 if jaw_joint_names.get(a) else 0) for a in arms)
        return total if total > 0 else None
    return None


def validate_policy_chunk(
    rows: Any,
    *,
    expected_dim: int | None = None,
    max_rows: int = 50,
) -> list[list[float]]:
    """Validate an ``(N, D)`` policy chunk of arbitrary dimension ``D >= 1`` (e.g. 7D, 14D, 29D)."""
    if hasattr(rows, "tolist") and not isinstance(rows, (list, tuple)):
        rows = rows.tolist()
    if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= int(max_rows):
        raise ValueError("joint_prefix_requires_1_to_50_actions")
    inferred_dim: int | None = int(expected_dim) if expected_dim is not None else None
    if inferred_dim is not None and inferred_dim < 1:
        raise ValueError("invalid_expected_chunk_dim")
    cleaned: list[list[float]] = []
    for row in rows:
        if hasattr(row, "tolist") and not isinstance(row, (list, tuple)):
            row = row.tolist()
        if not isinstance(row, (list, tuple)) or len(row) < 1:
            raise ValueError("joint_prefix_requires_finite_native_actions")
        if inferred_dim is None:
            inferred_dim = len(row)
        elif len(row) != inferred_dim:
            raise ValueError(f"joint_prefix_requires_finite_{inferred_dim}d_native_actions")
        parsed_row: list[float] = []
        for x in row:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
                raise ValueError(f"joint_prefix_requires_finite_{inferred_dim}d_native_actions")
            parsed_row.append(float(x))
        cleaned.append(parsed_row)
    return cleaned


def validate_action(
    action: dict[str, Any],
    *,
    frame_id: str = FRAME_ID,
    tcp_config_id: str = TCP_CONFIG_ID,
    allowed_limits_profiles: set[str] | frozenset[str] = frozenset({"robodojo-native-v1", "simulation-slow-v1"}),
    profile: Any = None,
    expected_chunk_dim: int | None = 14,
):
    """Validate one native EE or joint-prefix request without any worker access."""
    validate_dual_arm_progression(action, profile=profile)
    validate_action_speed(action, profile=profile)
    wait_steps = validate_hold_native_steps(action)
    if action.get("type") == "JointPrefixAction":
        validate_joint_prefix(action, expected_dim=expected_chunk_dim, embodiment=profile)
        return None, None
    if action.get("mode") != "absolute" or action.get("frame_id") != frame_id:
        raise ValueError(f"unsupported_capability: absolute EE in {frame_id} required")
    if action.get("tcp_config_id") != tcp_config_id:
        raise ValueError(f"unsupported_capability: TCP must be {tcp_config_id}")
    if action.get("limits_profile") not in allowed_limits_profiles:
        raise ValueError("unsupported_capability: unsupported limits_profile")
    path = action.get("path", {})
    if not isinstance(path, dict):
        raise ValueError("invalid_action: path must be an object")
    points = path.get("waypoints", [])
    if path.get("kind") == "hold":
        if points:
            raise ValueError("unsupported_capability: hold requires empty waypoints")
    elif path.get("kind") != "backend_free" or not isinstance(points, list) or not 1 <= len(points) <= 8:
        raise ValueError("unsupported_capability: one to eight backend_free waypoints required")
    if path.get("blend_radius_m", 0) != 0:
        raise ValueError("unsupported_capability: blending")
    if path.get("orientation", "backend_free") != "backend_free":
        raise ValueError("unsupported_capability: orientation")
    allowed_arms = set(capability_arms(None, profile))
    arm, pose, arms = None, None, None
    for point in points:
        if not isinstance(point, dict) or not point or set(point) - allowed_arms:
            raise ValueError("unsupported_capability: valid arm target required")
        if (
            arms is not None
            and arms != set(point)
            and action.get("dual_arm_progression") != "independent"
        ):
            raise ValueError("unsupported_capability: all waypoints must use the same arms")
        if len(point) >= 2:
            raise ValueError("unsupported_capability:dual_arm_motion")
        arms = set(point)
        arm, pose = next(iter(point.items()))
        for current in point.values():
            if not isinstance(current, dict):
                raise ValueError("invalid_pose: pose must be an object")
            for field, size in (("position_m", 3), ("quaternion_xyzw", 4)):
                value = current.get(field)
                if not isinstance(value, list) or len(value) != size or any(
                    isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in value
                ):
                    raise ValueError("invalid_pose: finite position and xyzw quaternion required")
            norm = math.sqrt(sum(x * x for x in current["quaternion_xyzw"]))
            if abs(norm - 1) > 1e-3:
                raise ValueError("invalid_pose: quaternion must be normalized")
            if any(abs(x) > 2 for x in current["position_m"]):
                raise ValueError("out_of_bounds: EE target outside the configured 2 m envelope")
    if "dual_arm_progression" in action or "arm_options" in action:
        raise ValueError("unsupported_capability:dual_arm_motion")
    for name, default, lower, upper in (("timeout_s", 20, 0.1, 300),):
        value = action.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"invalid_action: {name} must be in [{lower}, {upper}]")
    tolerance = path.get("position_tolerance_m", 0.005)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or not 0 < tolerance <= 0.10:
        raise ValueError("invalid_action: position_tolerance_m must be in (0, 0.10]")
    ori_tolerance = path.get("orientation_tolerance_rad", 0.1)
    if isinstance(ori_tolerance, bool) or not isinstance(ori_tolerance, (int, float)) or not math.isfinite(ori_tolerance) or not 0 < ori_tolerance <= math.pi:
        raise ValueError("invalid_action: orientation_tolerance_rad must be in (0, pi]")
    events = validate_gripper_events(action, profile=profile)
    if path.get("kind") == "hold" and not events and wait_steps is None:
        raise ValueError("invalid_action: hold requires a standalone gripper event")
    return arm, pose


def validate_joint_prefix(
    action: dict[str, Any],
    *,
    expected_dim: int | None = 14,
    embodiment: Any = None,
    max_rows: int = 50,
):
    """Validate a ``JointPrefixAction`` with arbitrary ``(N, D)`` chunk dimension when ``expected_dim=None`` or ``embodiment`` is given."""
    validate_dual_arm_progression(action, profile=embodiment)
    validate_action_speed(action, profile=embodiment)
    validate_hold_native_steps(action)
    if action.get("type") != "JointPrefixAction":
        raise ValueError("invalid_joint_prefix_type")
    if embodiment is not None:
        emb_dim = _expected_chunk_dim_from_embodiment(embodiment)
        resolved_dim = emb_dim if emb_dim is not None else expected_dim
    elif "action_dim" in action and action["action_dim"] is not None:
        resolved_dim = int(action["action_dim"])
    else:
        resolved_dim = expected_dim
    rows = validate_policy_chunk(action.get("actions"), expected_dim=resolved_dim, max_rows=max_rows)
    timeout = action.get("timeout_s", 20)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0.1 <= timeout <= 300:
        raise ValueError("invalid_joint_prefix_timeout")
    if not isinstance(action.get("policy_provenance"), dict) or not action["policy_provenance"]:
        raise ValueError("joint_prefix_requires_policy_provenance")
    return rows


def validate_preview_action(action: dict[str, Any], *, profile: Any = None):
    """Preview supports one native segment, with the same execution semantics."""
    if action.get("type") in {"BatchAction", "ArmQueueAction"}:
        raise ValueError("dual_arm_motion_preview_unsupported")
    arm, target = validate_action(action, profile=profile)
    if arm == "both":
        raise ValueError("dual_arm_motion_preview_unsupported")
    if (
        action.get("type") == "JointPrefixAction"
        or action.get("hold_native_steps") is not None
        or action.get("path", {}).get("kind") != "backend_free"
        or len(action["path"].get("waypoints", [])) != 1
        or arm is None
    ):
        raise ValueError("motion_preview_requires_one_backend_free_waypoint")
    if any(action["path"].get(key) for key in ("constraints", "path_constraints", "constraint_pose")):
        raise ValueError("motion_preview_unsupported_path_constraints")
    return arm, target
