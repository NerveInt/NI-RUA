"""Pure request compilation, validation, and actor prompt sections for RoboTwin 2.0 ``robotwin-aloha-agilex``.

Zero SAPIEN, mplib, cuRobo, or RoboTwin runtime imports so parent-side validation,
action compilation, and prompt construction run cleanly in any Python environment.
"""
from __future__ import annotations

import math
from typing import Any

from ....core.action_validation import (
    MAX_HOLD_NATIVE_STEPS,
    finite_vector,
    validate_gripper_motion,
)
from ....core.contracts import new_id
from ....core.embodiment import EmbodimentProfile, PUBLISHED_STALL_GUARD_PRESETS
from ....core.specs.controller_spec import ControllerCapabilities, TaskComplianceSpec
from ....core.specs.run_contract import BackendExecutionSpec, IkCapabilitySpec
from ...embodiments.robotwin_aloha_agilex import grasp_contact, pose_convention
from ...embodiments.robotwin_aloha_agilex.profile import (
    ARMS,
    ROBOTWIN_ALOHA_AGILEX,
    ROBOTWIN_LIMITS_PROFILES,
    robotwin_aloha_agilex_profile,
)
from ...motion.grip_guard import (
    CARRY_SLIP_GUARD_FIELDS,
    CLOSING_JAW_GOAL_BELOW,
    DOWNWARD_MOVE_DZ_M,
    GRIP_GUARD_FIELDS,
    GRIP_SQUEEZE_FIELD,
    SLIP_MAX_GAP_ABOVE_EMPTY_CLOSE_M,
    SLIP_MIN_JAW_DROP,
    preset_aperture_bounds,
    validate_batch_carry_slip_guard,
    validate_grip_guard_fields,
    validate_grip_squeeze,
)
from ...motion.motion_speed import SPEED_INPUT_FIELDS
from ...motion.motion_tolerance import MAX_DOWNWARD_DZ_M, MAX_UPWARD_DZ_M

ENVIRONMENT = "robotwin"
STEP_DOMAIN = "robotwin_control_step"
DEFAULT_CONTROL_HZ = 25.0
FRAME_ID = ROBOTWIN_ALOHA_AGILEX.frame_id
TCP_CONFIG_ID = ROBOTWIN_ALOHA_AGILEX.tcp_config_id
ROBOT_MODEL_ID = ROBOTWIN_ALOHA_AGILEX.robot_model_id
LIMITS_PROFILE = ROBOTWIN_LIMITS_PROFILES[0]
MAX_WAIT_STEPS = MAX_HOLD_NATIVE_STEPS
MAX_WAYPOINTS = 8

WORKSPACE_MIN_M: tuple[float, float, float] = (-0.95, -0.85, 0.50)
WORKSPACE_MAX_M: tuple[float, float, float] = (0.95, 0.85, 1.60)

CONTACT_FIELDS: tuple[str, ...] = ("contact_region", "contact_depth_m")
UNSUPPORTED_LEAF_FIELDS: tuple[str, ...] = (
    "waypoint_speed_presets",
    "waypoint_speed_scales",
    "grasp_centre_m",
    "object_width_m",
    "fixed_jaw_clearance_m",
    "grasp_depth_m",
    "fixed_jaw_yaw_deg",
    "input_grasp_centre",
    GRIP_SQUEEZE_FIELD,
)
UNSUPPORTED_BATCH_FIELDS: tuple[str, ...] = (
    "approach_tolerance_rad",
    "roll_tolerance_rad",
    "arrival_correction_rounds",
    "arrival_correction_max_offset_rad",
    GRIP_SQUEEZE_FIELD,
)
PATH_FIELDS: tuple[str, ...] = (
    "kind",
    "orientation",
    "blend_radius_m",
    "waypoints",
    "position_tolerance_m",
    "orientation_tolerance_rad",
    "max_upward_dz_m",
    "max_downward_dz_m",
    "tolerance_preset",
    "stall_guard_preset",
    "max_tracking_divergence_m",
    "compliance",
    "clearance_preset",
    "clearance_height_m",
    "allow_jaw_symmetry",
    "allow_approach_tilt",
    "joint_travel_preset",
    "max_joint_travel_rad",
    "max_backtracking_rad",
)
INHERITABLE_MOVE_STAGE_FIELDS: tuple[str, ...] = (
    "tolerance_preset",
    "position_tolerance_m",
    "orientation_tolerance_rad",
    "max_upward_dz_m",
    "max_downward_dz_m",
    "stall_guard_preset",
    "max_tracking_divergence_m",
    "compliance",
    "clearance_preset",
    "clearance_height_m",
    "allow_jaw_symmetry",
    "allow_approach_tilt",
    "joint_travel_preset",
    "max_joint_travel_rad",
    "max_backtracking_rad",
)
DURING_MOTION_EVENT_FIELDS = frozenset({"arm", "phase", "goal_normalized", "start_fraction", "end_fraction"})


def robotwin_controller_capabilities() -> ControllerCapabilities:
    return ControllerCapabilities(
        control_mode="joint_position",
        execution_semantics="cached_trajectory_replay",
        supports_variable_stiffness=False,
        nominal_translational_kp_n_per_m=None,
        max_step_pos_delta_m=0.05,
        max_step_ori_delta_rad=0.35,
        has_gravity_sag=False,
        native_action_hz=DEFAULT_CONTROL_HZ,
    )


def robotwin_execution_spec() -> BackendExecutionSpec:
    """Return canonical ``BackendExecutionSpec`` for RoboTwin 2.0 aligned with ``ROBOTWIN_SUPPORTS``."""
    return BackendExecutionSpec(
        environment_id=ENVIRONMENT,
        display_name="RoboTwin 2.0",
        controller=robotwin_controller_capabilities(),
        ik_capabilities=IkCapabilitySpec(
            solver_kind="pinocchio_pink_dls",
            supports_jaw_symmetry=True,
            supports_approach_tilt=False,
            reach_pose_forms=frozenset(),
        ),
        supported_modes=("preview", "preflight", "execute", "execute_if_clean", "direct"),
        implemented_batch_fields=frozenset({
            "mode",
            "image_delivery",
            "camera_id",
            "detail",
            "auto_execute_if_clean",
            "plan_update",
            "observation_id",
            "action_id",
            "plan_id",
            "source_plan_id",
            "start_from_stage_id",
            "stage_overrides",
            "skip_failed_stage",
            "expected_cursor",
            "expected_revision",
            "trajectory_ref",
            "path_kind",
            "stages",
            "checkpoint_after_gripper",
            "allow_jaw_symmetry",
            *GRIP_GUARD_FIELDS,
            *CARRY_SLIP_GUARD_FIELDS,
            "visual_guard",
            "joint_travel_preset",
            "max_joint_travel_rad",
            "max_backtracking_rad",
            "tolerance_preset",
            "position_tolerance_m",
            "orientation_tolerance_rad",
            "max_upward_dz_m",
            "max_downward_dz_m",
            "stall_guard_preset",
            "max_tracking_divergence_m",
            "clearance_preset",
            "clearance_height_m",
            "target_exemption_preset",
            "target_exemption_radius_m",
            "settle",
            "review_proxies",
            "obstacles",
            "obstacle_object_ids",
            "obstacle_policy",
            "ignore_obstacle_ids",
            "held_object",
            "held_objects",
            "contact_entity_id",
            "initial_contact",
            "placement_contact",
            *SPEED_INPUT_FIELDS,
            "timeout_s",
        }),
        implemented_stage_fields=frozenset({
            "id",
            "kind",
            "arm",
            "depends_on",
            "reason",
            "position_m",
            "quaternion_xyzw",
            "grasp_position_m",
            "angles_deg",
            "via_grasp_poses",
            "contact_region",
            "contact_depth_m",
            "goal_normalized",
            "gripper_goal_normalized",
            "gripper_motion",
            "checkpoint_after_gripper",
            "allow_jaw_symmetry",
            *GRIP_GUARD_FIELDS,
            *CARRY_SLIP_GUARD_FIELDS,
            "joint_travel_preset",
            "max_joint_travel_rad",
            "max_backtracking_rad",
            "tolerance_preset",
            "position_tolerance_m",
            "orientation_tolerance_rad",
            "max_upward_dz_m",
            "max_downward_dz_m",
            "stall_guard_preset",
            "max_tracking_divergence_m",
            "clearance_preset",
            "clearance_height_m",
            "settle_steps",
            *SPEED_INPUT_FIELDS,
        }),
        emitted_receipt_fields=frozenset({
            "status",
            "reason",
            "stop_reason",
            "failure_feedback",
            "batch_status",
            "action_id",
            "batch_plan_id",
            "batch_cursor",
            "batch_revision",
            "completed_stage_ids",
            "pending_stage_ids",
            "failed_stage_id",
            "failed_arm",
            "failed_waypoint_index",
            "physics_advanced",
            "executed_steps",
            "executed_native_steps",
            "completed_native_steps",
            "executed_control_steps",
            "wall_clock_duration_s",
            "execution_interval",
            "before_state",
            "before_observation",
            "terminal_observation",
            "result_observation_id",
            "stop_confirmed",
            "stop_confirmation",
            "checkpoint_reason",
            "checkpoint_reason_code",
            "actual_trace_ref",
            "planned_trace",
            "dispatched_trace",
            "actual_trace",
            "episode_terminal",
            "waypoint_results",
            "stage_results",
            "arm_results",
            "effective_tolerances",
            "position_error_m",
            "orientation_error_rad",
            "gripper_execution",
            "grip_facts",
            "grasp_contact_feedback",
            "contact_stopped",
            "contact_block_summary",
            "vertical_compliance_accepted",
            "endpoint_residual_m",
            "wait",
            "ik_result",
        }),
    )


def effective_stage_path(
    stage: dict[str, Any],
    batch_action: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge batch-level parent tolerances/compliance/symmetry flags into a move stage's ``path``."""
    leaf = stage.get("action") or {}
    merged = dict(leaf.get("path") or {})
    if isinstance(batch_action, dict):
        for key in INHERITABLE_MOVE_STAGE_FIELDS:
            if key not in merged and key in stage and stage[key] is not None:
                merged[key] = stage[key]
            elif key not in merged and key in batch_action and batch_action[key] is not None:
                merged[key] = batch_action[key]
    else:
        for key in INHERITABLE_MOVE_STAGE_FIELDS:
            if key not in merged and key in stage and stage[key] is not None:
                merged[key] = stage[key]
    return merged


def _profile(profile: EmbodimentProfile | None = None) -> EmbodimentProfile:
    if isinstance(profile, EmbodimentProfile) and profile.robot_model_id == ROBOT_MODEL_ID:
        return profile
    return robotwin_aloha_agilex_profile()


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _number(value: Any, low: float, high: float, name: str, *, low_open: bool = True) -> float:
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value > high
        or value < low
        or (low_open and value <= low)
    ):
        bracket = "(" if low_open else "["
        raise ValueError(f"invalid_action: {name} must be in {bracket}{low}, {high}]")
    return float(value)


def _arm(args: dict[str, Any], arms: tuple[str, ...] = ARMS) -> str:
    arm = args.get("arm")
    if arm not in arms:
        raise ValueError(f"unsupported_arm:{arm}")
    return str(arm)


def check_workspace(position_m: list[float] | tuple[float, ...]) -> None:
    for val, lo, hi, axis in zip(position_m, WORKSPACE_MIN_M, WORKSPACE_MAX_M, ("x", "y", "z")):
        if not _finite(val) or not (lo <= float(val) <= hi):
            raise ValueError(
                f"target_outside_workspace: {axis}={val} m outside [{lo}, {hi}] m in {FRAME_ID}"
            )


def offered_stall_guard_presets(profile: EmbodimentProfile | None = None) -> dict[str, float | None]:
    prof = _profile(profile)
    return {
        name: prof.stall_guard_presets_m[name]
        for name in PUBLISHED_STALL_GUARD_PRESETS
        if name in prof.stall_guard_presets_m
    }


def guard_parameters(profile: EmbodimentProfile | None = None) -> dict[str, Any]:
    prof = _profile(profile)
    return {
        "profile": prof,
        "empty_close_aperture_m": prof.gripper.empty_close_aperture_m,
        "max_aperture_m": prof.gripper.full_open_aperture_m,
    }


def grip_guard_capability(profile: EmbodimentProfile | None = None) -> dict[str, Any]:
    prof = _profile(profile)
    zero = float(prof.gripper.empty_close_aperture_m or 0.0)
    presets = {
        name: dict(
            zip(
                ("min_aperture_m", "max_aperture_m"),
                (None if v is None else round(v, 4) for v in preset_aperture_bounds(name, profile=prof)),
            )
        )
        for name in prof.gripper.preset_margins_m
        if name != "none"
    }
    return {
        "simulation_only": True,
        "empty_close_aperture_m": round(zero, 4),
        "full_open_aperture_m": round(float(prof.gripper.full_open_aperture_m), 4),
        "presets": presets,
        "post_grasp_recheck": {
            "available": True,
            "closing_goal_below": CLOSING_JAW_GOAL_BELOW,
            "min_jaw_drop_normalized": SLIP_MIN_JAW_DROP,
            "max_gap_above_empty_close_m": SLIP_MAX_GAP_ABOVE_EMPTY_CLOSE_M,
            "downward_move_skip_dz_m": DOWNWARD_MOVE_DZ_M,
        },
    }


def compile_action(
    kind: str,
    args: dict[str, Any],
    identity: dict[str, Any],
    capabilities: dict[str, Any],
) -> dict[str, Any]:
    """Compile a single public ``move`` / ``grasp`` / ``gripper`` / ``wait`` request into an ``EEAction``."""
    if kind not in {"move", "grasp", "gripper", "wait"}:
        raise ValueError(f"unsupported_robotwin_action_kind:{kind}")
    for field in UNSUPPORTED_LEAF_FIELDS:
        if field in args:
            raise ValueError(f"unsupported_capability: {field}")
    if kind != "grasp" and any(field in args for field in CONTACT_FIELDS):
        raise ValueError("contact_selection_requires_grasp_pose")
    if "gripper_motion" in args:
        if "during_motion" not in (capabilities.get("gripper_phases") or ("after_motion", "during_motion")):
            raise ValueError("unsupported_capability: gripper_motion")
        if kind not in {"move", "grasp"} or "gripper_goal_normalized" not in args:
            raise ValueError("invalid_gripper_motion: requires a move and gripper_goal_normalized")

    arms = tuple(capabilities.get("arms") or ARMS)
    defaults = capabilities.get("motion_tolerance_defaults") or {
        "position_tolerance_m": 0.015,
        "orientation_tolerance_rad": 0.15,
    }
    default_timeout = capabilities.get("default_timeout_s", 120.0)
    if kind == "wait":
        default_timeout = (capabilities.get("bounded_wait") or {}).get("default_timeout_s", 30.0)
    timeout = args.get("timeout_s", default_timeout)

    grasp_input: dict[str, Any] | None = None
    waypoints: list[dict[str, Any]] = []
    path: dict[str, Any] = {
        "kind": "hold" if kind in ("gripper", "wait") else "backend_free",
        "orientation": "backend_free",
        "blend_radius_m": 0.0,
        "waypoints": waypoints,
    }

    if kind == "grasp":
        if capabilities.get("tcp_config_id") != TCP_CONFIG_ID:
            raise ValueError("unsupported_grasp_tcp")
        arm = _arm(args, arms)
        via = args.get("via_grasp_poses", [])
        if not isinstance(via, list) or len(via) > 7:
            raise ValueError("invalid_via_grasp_poses: at most seven intermediate poses")
        pose_fields = {"grasp_position_m", "angles_deg"}
        if any(
            not isinstance(point, dict)
            or not pose_fields.issubset(point)
            or (set(point) - pose_fields - set(CONTACT_FIELDS))
            for point in via
        ):
            raise ValueError(
                "invalid_via_grasp_pose: requires grasp_position_m, angles_deg and optional contact selection"
            )
        contact = grasp_contact.resolve_contact_spec(args)
        contact_frames = []
        for point in [*via, args]:
            finite_vector(point.get("grasp_position_m"), 3, "grasp_position_m")
            finite_vector(point.get("angles_deg"), 3, "angles_deg")
            for value, (lower, upper) in zip(point["angles_deg"], pose_convention.ANGLE_BOUNDS.values()):
                if not lower <= value <= upper:
                    raise ValueError("grasp_angle_out_of_bounds")
            values = dict(
                zip(
                    (*pose_convention.POSITION_AXES, *pose_convention.ANGLE_AXES),
                    [*point["grasp_position_m"], *point["angles_deg"]],
                )
            )
            selected_contact = grasp_contact.resolve_contact_spec(point, inherited=contact)
            contact_frames.append(selected_contact)
            pose = grasp_contact.values_to_contact_pose(values, selected_contact).tolist()
            waypoints.append({arm: {"position_m": pose[:3], "quaternion_xyzw": [*pose[4:], pose[3]]}})
        grasp_input = {
            "position_m": [float(v) for v in args["grasp_position_m"]],
            "angles_deg": [float(v) for v in args["angles_deg"]],
            "convention": "robotwin_aloha_top_down_world_xyz_degrees",
            "offset_m": float(contact["offset_m"]),
        }
        if any(field in point for point in [*via, args] for field in CONTACT_FIELDS):
            grasp_input.update(
                contact_region=contact["contact_region"],
                contact_depth_m=contact["contact_depth_m"],
                contact_selection={field: args[field] for field in CONTACT_FIELDS if field in args},
                waypoint_contact_frames=contact_frames,
            )
        if via:
            grasp_input["via_grasp_poses"] = via
    elif kind == "move":
        arm = _arm(args, arms)
        waypoints.append(
            {
                arm: {
                    "position_m": args["position_m"],
                    "quaternion_xyzw": args["quaternion_xyzw"],
                }
            }
        )

    if kind in ("move", "grasp"):
        if "tolerance_preset" in args:
            path["tolerance_preset"] = args["tolerance_preset"]
            if "position_tolerance_m" in args:
                path["position_tolerance_m"] = args["position_tolerance_m"]
            if "orientation_tolerance_rad" in args:
                path["orientation_tolerance_rad"] = args["orientation_tolerance_rad"]
        else:
            path["position_tolerance_m"] = args.get("position_tolerance_m", defaults.get("position_tolerance_m", 0.015))
            path["orientation_tolerance_rad"] = args.get(
                "orientation_tolerance_rad", defaults.get("orientation_tolerance_rad", 0.15)
            )
        for extra_key in (
            "max_upward_dz_m",
            "max_downward_dz_m",
            "stall_guard_preset",
            "max_tracking_divergence_m",
            "compliance",
            "clearance_preset",
            "clearance_height_m",
            "allow_jaw_symmetry",
            "allow_approach_tilt",
            "joint_travel_preset",
            "max_joint_travel_rad",
            "max_backtracking_rad",
        ):
            if extra_key in args:
                path[extra_key] = args[extra_key]

    action: dict[str, Any] = {
        "schema_version": "0.1",
        **identity,
        "world_kind": "observed",
        "action_id": args.get("action_id", new_id("action")),
        "based_on_observation_id": args["observation_id"],
        "frame_id": capabilities.get("frame_id", FRAME_ID),
        "tcp_config_id": capabilities.get("tcp_config_id", TCP_CONFIG_ID),
        "mode": "absolute",
        "path": path,
        "gripper_events": [],
        "limits_profile": capabilities.get("limits_profile", LIMITS_PROFILE),
        "timeout_s": timeout,
    }
    for key in SPEED_INPUT_FIELDS:
        if key in args:
            action[key] = args[key]
    if grasp_input is not None:
        action["input_grasp_pose"] = grasp_input
    if kind == "gripper":
        action["gripper_events"] = [
            {"arm": _arm(args, arms), "phase": "after_motion", "goal_normalized": args["goal_normalized"]}
        ]
    elif kind == "wait":
        action["hold_native_steps"] = args["native_steps"]
    if "gripper_goal_normalized" in args:
        action["gripper_events"] = [
            {"arm": _arm(args, arms), "phase": "after_motion", "goal_normalized": args["gripper_goal_normalized"]}
        ]
    if "gripper_motion" in args:
        timing = validate_gripper_motion(args["gripper_motion"])
        action["gripper_events"][0].update(
            phase="during_motion",
            start_fraction=timing["start_fraction"],
            end_fraction=timing["end_fraction"],
        )
    return action


def _validate_path_fields(path: dict[str, Any], profile: EmbodimentProfile) -> None:
    honoured = set(PATH_FIELDS)
    for field in sorted(set(path) - honoured):
        raise ValueError(f"unsupported_capability: {field}")
    if path.get("max_upward_dz_m") is not None:
        _number(path["max_upward_dz_m"], 0.0, MAX_UPWARD_DZ_M, "max_upward_dz_m", low_open=False)
    if path.get("max_downward_dz_m") is not None:
        _number(path["max_downward_dz_m"], 0.0, MAX_DOWNWARD_DZ_M, "max_downward_dz_m", low_open=False)
    preset = path.get("tolerance_preset")
    if preset is not None and preset not in profile.tolerance_presets:
        raise ValueError(f"unsupported_capability: tolerance_preset {preset}")
    stall = path.get("stall_guard_preset")
    divergence = path.get("max_tracking_divergence_m")
    offered = offered_stall_guard_presets(profile)
    if stall is not None and stall not in offered:
        raise ValueError(f"unsupported_capability: stall_guard_preset {stall}")
    if divergence is not None:
        _number(divergence, *profile.tracking_divergence_range_m, "max_tracking_divergence_m", low_open=False)
    for bkey in ("allow_jaw_symmetry", "allow_approach_tilt"):
        if bkey in path and path[bkey] is not None and not isinstance(path[bkey], bool):
            raise ValueError(f"invalid_action: {bkey} must be a boolean")
    if path.get("compliance") is not None:
        if not isinstance(path["compliance"], dict):
            raise ValueError("invalid_action: compliance must be an object")
        pos_tol = float(path.get("position_tolerance_m", profile.default_tolerance.position_m))
        TaskComplianceSpec.from_stage_tolerances(
            pos_tol_m=pos_tol,
            max_upward_dz_m=float(path.get("max_upward_dz_m") or 0.0),
            max_downward_dz_m=float(path.get("max_downward_dz_m") or 0.0),
            stall_guard_preset=str(path.get("stall_guard_preset") or "off"),
            explicit_compliance=path["compliance"],
        )


def validate_grip_guard(mapping: dict[str, Any], profile: EmbodimentProfile | None = None) -> dict[str, Any] | None:
    prof = _profile(profile)
    if not any(field in mapping for field in GRIP_GUARD_FIELDS):
        return None
    return validate_grip_guard_fields(mapping, **guard_parameters(prof))


def validate_leaf(action: dict[str, Any], profile: EmbodimentProfile | None = None) -> str | None:
    prof = _profile(profile)
    arms = prof.arms
    if action.get("type", "EEAction") != "EEAction":
        raise ValueError("unsupported_capability: " + str(action.get("type")))
    if action.get("mode") != "absolute" or action.get("frame_id") != prof.frame_id:
        raise ValueError(f"unsupported_capability: absolute pose in {prof.frame_id} required")
    if action.get("tcp_config_id") != prof.tcp_config_id:
        raise ValueError(f"unsupported_capability: TCP must be {prof.tcp_config_id}")
    if action.get("limits_profile") not in prof.limits_profiles:
        raise ValueError(f"unsupported_capability: limits_profile must be one of {prof.limits_profiles}")
    for field in UNSUPPORTED_LEAF_FIELDS:
        if field in action:
            raise ValueError(f"unsupported_capability: {field}")
    for field, scale in (("speed_scale", prof.speed_scale), ("gripper_speed_scale", prof.gripper_speed_scale)):
        if field in action:
            _number(action[field], scale.min, scale.max, field, low_open=False)
    _number(action.get("timeout_s"), 0.0, prof.max_timeout_s, "timeout_s")
    path = action.get("path")
    if not isinstance(path, dict):
        raise ValueError("invalid_action: path must be an object")
    points = path.get("waypoints", [])
    events = action.get("gripper_events", [])
    if not isinstance(points, list) or not isinstance(events, list):
        raise ValueError("invalid_action: waypoints and gripper_events must be lists")
    if path.get("blend_radius_m", 0) != 0 or path.get("orientation", "backend_free") != "backend_free":
        raise ValueError("unsupported_capability: blending or orientation path constraints")
    _validate_path_fields(path, prof)
    for event in events:
        phase = event.get("phase") if isinstance(event, dict) else None
        if phase == "during_motion":
            if set(event) != DURING_MOTION_EVENT_FIELDS:
                raise ValueError(
                    "invalid_gripper_motion: a during_motion event has arm, phase, goal_normalized, start_fraction, end_fraction"
                )
            validate_gripper_motion({k: event[k] for k in ("start_fraction", "end_fraction")})
            if path.get("kind") != "backend_free" or not points:
                raise ValueError("invalid_gripper_motion: requires a moving arm")
        elif phase != "after_motion":
            raise ValueError(f"unsupported_capability:gripper_events:{phase}")
        if event.get("arm") not in arms:
            raise ValueError(f"unsupported_arm:{event.get('arm')}")
        _number(event.get("goal_normalized"), 0.0, 1.0, "goal_normalized", low_open=False)
    if len(events) > 2:
        raise ValueError("unsupported_capability: at most two gripper events")
    if path.get("kind") == "hold":
        if points:
            raise ValueError("unsupported_capability: hold requires empty waypoints")
        if "hold_native_steps" in action:
            steps = action["hold_native_steps"]
            if type(steps) is not int or not 1 <= steps <= MAX_WAIT_STEPS or events:
                raise ValueError(
                    f"invalid_action: hold_native_steps must be an integer in [1, {MAX_WAIT_STEPS}] without gripper events"
                )
            return None
        if not events:
            raise ValueError("invalid_action: hold requires a standalone gripper event")
        return str(events[0]["arm"])
    if path.get("kind") != "backend_free" or not 1 <= len(points) <= MAX_WAYPOINTS:
        raise ValueError(f"unsupported_capability: 1..{MAX_WAYPOINTS} backend_free waypoints required")
    if "hold_native_steps" in action:
        raise ValueError("invalid_action: hold_native_steps requires a hold path")
    for point in points:
        if not isinstance(point, dict) or not (1 <= len(point) <= len(arms)) or not set(point) <= set(arms):
            raise ValueError(
                "unsupported_arm:" + ",".join(sorted(set(point) - set(arms)))
                if isinstance(point, dict)
                else "invalid_pose: waypoint must be an object"
            )
        for pose in point.values():
            if not isinstance(pose, dict):
                raise ValueError("invalid_pose: pose must be an object")
            for field, size in (("position_m", 3), ("quaternion_xyzw", 4)):
                value = pose.get(field)
                if (
                    not isinstance(value, list)
                    or len(value) != size
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
                ):
                    raise ValueError("invalid_pose: finite position_m[3] and quaternion_xyzw[4] required")
            if abs(math.sqrt(sum(x * x for x in pose["quaternion_xyzw"])) - 1.0) > 1e-3:
                raise ValueError("invalid_pose: quaternion must be normalized")
            check_workspace(pose["position_m"])
    pos_tol = path.get("position_tolerance_m", prof.default_tolerance.position_m)
    ori_tol = path.get("orientation_tolerance_rad", prof.default_tolerance.orientation_rad)
    _number(pos_tol, 0.0, prof.max_position_tolerance_m, "position_tolerance_m")
    _number(ori_tol, 0.0, prof.max_orientation_tolerance_rad, "orientation_tolerance_rad")
    return "both" if len(points[0]) > 1 else str(next(iter(points[0])))


def validate_joint_prefix(
    action: dict[str, Any],
    profile: EmbodimentProfile | None = None,
    *,
    max_rows: int = 50,
) -> list[list[float]]:
    """Validate a 14-DoF RoboTwin ``JointPrefixAction`` (accepts ``actions``, ``chunk``, or ``trajectory``)."""
    prof = _profile(profile)
    if not isinstance(action, dict) or action.get("type") != "JointPrefixAction":
        raise ValueError("invalid_joint_prefix_type")
    raw_rows = action.get("chunk", action.get("trajectory", action.get("actions")))
    if raw_rows is None:
        raise ValueError("invalid_joint_prefix_action: actions, chunk, or trajectory required")
    if hasattr(raw_rows, "tolist"):
        raw_rows = raw_rows.tolist()
    if not isinstance(raw_rows, (list, tuple)) or not raw_rows:
        raise ValueError("invalid_joint_prefix_action: non-empty sequence required")
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_rows):
        raw_rows = [list(raw_rows)]
    if not 1 <= len(raw_rows) <= max_rows:
        raise ValueError(f"invalid_joint_prefix_action: expected 1..{max_rows} rows")
    expected_dim = sum(len(names) + 1 for names in prof.arm_joint_names.values())
    rows: list[list[float]] = []
    for row in raw_rows:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if (
            not isinstance(row, (list, tuple))
            or len(row) != expected_dim
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in row)
        ):
            raise ValueError(f"invalid_joint_prefix_action: each row must contain {expected_dim} finite numbers")
        rows.append([float(v) for v in row])
    if "timeout_s" in action and action["timeout_s"] is not None:
        _number(action["timeout_s"], 0.0, prof.max_timeout_s, "timeout_s")
    return rows


def validate_preview_action(
    action: dict[str, Any],
    profile: EmbodimentProfile | None = None,
) -> tuple[str, dict[str, Any]]:
    """Validate a single-arm single-waypoint ``preview_motion`` request."""
    prof = _profile(profile)
    if not isinstance(action, dict):
        raise ValueError("invalid_action: action must be an object")
    if "preview_plan_id" in action:
        raise ValueError("motion_preview_cannot_reference_existing_plan")
    if action.get("type") in {"BatchAction", "ArmQueueAction"}:
        raise ValueError("dual_arm_motion_preview_unsupported")
    arm, _ = validate_action(action, prof)
    if arm == "both":
        raise ValueError("dual_arm_motion_preview_unsupported")
    path = action.get("path") if isinstance(action.get("path"), dict) else {}
    points = path.get("waypoints") if isinstance(path.get("waypoints"), list) else []
    if (
        action.get("type", "EEAction") != "EEAction"
        or action.get("hold_native_steps") is not None
        or path.get("kind") != "backend_free"
        or len(points) != 1
        or arm not in prof.arms
    ):
        raise ValueError("motion_preview_requires_one_backend_free_waypoint")
    if any(path.get(key) for key in ("constraints", "path_constraints", "constraint_pose")):
        raise ValueError("motion_preview_unsupported_path_constraints")
    return str(arm), dict(points[0][arm])


def validate_action(action: dict[str, Any], profile: EmbodimentProfile | None = None) -> tuple[str | None, None]:
    """Backend numeric and capability gate for ``EEAction``, ``BatchAction``, and ``JointPrefixAction``."""
    prof = _profile(profile)
    arms = prof.arms
    kind = action.get("type", "EEAction")
    if kind == "JointPrefixAction":
        validate_joint_prefix(action, prof)
        return "both", None
    if kind == "WaitAction":
        steps = action.get("steps", 1)
        if type(steps) is not int or steps < 1:
            raise ValueError("invalid_wait_action_steps")
        return None, None
    if kind == "BatchAction":
        stages = action.get("stages")
        if not isinstance(stages, list) or not 1 <= len(stages) <= prof.max_stages:
            raise ValueError("batch_requires_one_to_thirty_two_stages")
        if action.get("frame_id") != prof.frame_id or action.get("tcp_config_id") != prof.tcp_config_id:
            raise ValueError("unsupported_batch_frame_or_tcp")
        if action.get("limits_profile") not in prof.limits_profiles:
            raise ValueError("unsupported_batch_limits")
        _number(action.get("timeout_s"), 0.0, prof.max_timeout_s, "timeout_s")
        for field in UNSUPPORTED_BATCH_FIELDS:
            if field in action or any(field in stage for stage in stages if isinstance(stage, dict)):
                raise ValueError(f"unsupported_capability: {field}")
        if action.get("max_upward_dz_m") is not None:
            _number(action["max_upward_dz_m"], 0.0, MAX_UPWARD_DZ_M, "max_upward_dz_m", low_open=False)
        if action.get("max_downward_dz_m") is not None:
            _number(action["max_downward_dz_m"], 0.0, MAX_DOWNWARD_DZ_M, "max_downward_dz_m", low_open=False)
        if "checkpoint_after_gripper" in action and not isinstance(action["checkpoint_after_gripper"], bool):
            raise ValueError("invalid_checkpoint_after_gripper")
        for bkey in ("allow_jaw_symmetry", "allow_approach_tilt"):
            if bkey in action and action[bkey] is not None and not isinstance(action[bkey], bool):
                raise ValueError(f"invalid_action: {bkey} must be a boolean")
        validate_grip_guard({k: action[k] for k in GRIP_GUARD_FIELDS if k in action}, prof)
        validate_batch_carry_slip_guard(action, **guard_parameters(prof))
        for stage in stages:
            if not isinstance(stage, dict):
                raise ValueError("invalid_batch_stage")
            if stage.get("kind") == "observe":
                if stage.get("arm") not in (None, *arms):
                    raise ValueError(f"unsupported_arm:{stage.get('arm')}")
                if any(
                    field in stage
                    for field in (*GRIP_GUARD_FIELDS, *CARRY_SLIP_GUARD_FIELDS, "checkpoint_after_gripper")
                ):
                    raise ValueError("batch_observe_requires_reason")
                continue
            if stage.get("arm") not in arms:
                raise ValueError(f"unsupported_arm:{stage.get('arm')}")
            leaf = stage.get("action")
            if not isinstance(leaf, dict):
                raise ValueError("batch_command_requires_arm_action")
            validate_leaf(leaf, prof)
            if stage.get("kind") == "move" and (
                leaf["path"]["kind"] != "backend_free" or len(leaf["path"]["waypoints"]) != 1
            ):
                raise ValueError("batch_move_requires_one_owned_target")
            if stage.get("kind") == "move" and any(
                event.get("phase") != "during_motion" for event in leaf.get("gripper_events", [])
            ):
                raise ValueError("batch_after_motion_jaw_requires_separate_stage")
            if stage.get("kind") == "gripper" and (
                leaf["path"]["kind"] != "hold" or len(leaf.get("gripper_events", [])) != 1
            ):
                raise ValueError("batch_gripper_requires_one_jaw_event")
            jaw_fields = [
                field
                for field in (*GRIP_GUARD_FIELDS, "checkpoint_after_gripper")
                if field in stage
            ]
            if jaw_fields and stage.get("kind") != "gripper" and not leaf.get("gripper_events"):
                raise ValueError(
                    f"unsupported_capability: {jaw_fields[0]} applies to jaw stages; this move stage has no jaw command"
                )
            if "checkpoint_after_gripper" in stage and not isinstance(stage["checkpoint_after_gripper"], bool):
                raise ValueError("invalid_checkpoint_after_gripper")
            for bkey in ("allow_jaw_symmetry", "allow_approach_tilt"):
                if bkey in stage and stage[bkey] is not None and not isinstance(stage[bkey], bool):
                    raise ValueError(f"invalid_action: {bkey} must be a boolean")
            validate_grip_guard({k: stage[k] for k in GRIP_GUARD_FIELDS if k in stage}, prof)
            validate_grip_squeeze(stage, profile=prof)
        return "both", None
    if kind != "EEAction":
        raise ValueError(f"unsupported_capability: {kind}")
    return validate_leaf(action, prof), None


def actor_motion_instructions(
    profile: EmbodimentProfile | None = None,
    *,
    table_z_m: float | None = None,
) -> str:
    """Simulation-only dual-arm motion and coordinate instructions for ``robotwin-aloha-agilex``."""
    prof = _profile(profile)
    full_m = float(prof.gripper.full_open_aperture_m)
    grasp_off = float(prof.gripper.grasp_reference_offset_m)
    z_line = (
        f"In this episode's scene, the measured tabletop support surface is at z={table_z_m:.3f} m in {prof.frame_id}."
        if table_z_m is not None
        else (
            f"The nominal tabletop surface sits near z=0.740 m (with per-episode table_z_bias) in {prof.frame_id}; "
            "read scene_manifest.prior_support_surfaces or object_table bottom_z rather than assuming a fixed height."
        )
    )
    return f"""## Motion planning
SIMULATION-ONLY EMBODIMENT: You control TWO simulated 6-DoF ALOHA-AgileX arms (`"left"` and `"right"`) with symmetric parallel-jaw grippers inside RoboTwin 2.0 (SAPIEN 3 / PhysX at {prof.control_hz:g} Hz).
Each arm's flange link is `"fl_link6"` (left) / `"fr_link6"` (right) with grasp pad center offset {grasp_off:.3f} m along flange `+X`, and symmetric finger aperture 0.000 m (closed) to {full_m:.4f} m (full open).
Simulation time advances ONLY during `robot_action` / `robot_wait` execution and pauses completely while you reason.
Combine clear multi-stage manipulation sequences (approach -> grasp -> lift -> transport -> place -> release -> retract) into one `robot_action` batch (1..{prof.max_stages} stages across `"left"` and `"right"`) and execute in a single turn via `mode='execute_if_clean'` (or `mode='direct'`), or inspect with `mode='preview'` -> `mode='execute'` using the returned `plan_id`.
Use `depends_on` only for cross-arm synchronization (same-arm stages are ordered automatically).

## Coordinates and timing
All 3D positions (`grasp_position_m`, `position_m`) and camera extrinsics are expressed in the RoboTwin `"{prof.frame_id}"` frame (metres, `+Z` up).
{z_line}
Three calibrated RGB-D cameras are available: fixed overview `"head_camera"` and wrist-mounted `"left_camera"` / `"right_camera"` (640x480, metric depth in metres).
`robot_wait` holds both arms stationary for 1..{MAX_WAIT_STEPS} native control steps ({1000.0 / prof.control_hz:g} ms simulated time per step).
"""


__all__ = [
    "ARMS",
    "CONTACT_FIELDS",
    "DEFAULT_CONTROL_HZ",
    "ENVIRONMENT",
    "FRAME_ID",
    "LIMITS_PROFILE",
    "MAX_WAIT_STEPS",
    "MAX_WAYPOINTS",
    "ROBOT_MODEL_ID",
    "STEP_DOMAIN",
    "TCP_CONFIG_ID",
    "WORKSPACE_MAX_M",
    "WORKSPACE_MIN_M",
    "actor_motion_instructions",
    "check_workspace",
    "compile_action",
    "effective_stage_path",
    "grip_guard_capability",
    "guard_parameters",
    "offered_stall_guard_presets",
    "robotwin_controller_capabilities",
    "robotwin_execution_spec",
    "validate_action",
    "validate_grip_guard",
    "validate_joint_prefix",
    "validate_leaf",
    "validate_preview_action",
]
