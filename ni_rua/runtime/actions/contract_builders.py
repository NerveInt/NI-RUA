"""Generic ``ResolvedRunContract`` synthesis from backend drivers or ``EmbodimentProfile`` + packaged facts.

Zero hardcoded concrete robot or environment ID strings live in this module: all geometry, limits,
modes, implemented fields, and timing facts are read from driver protocol hooks, ``EmbodimentProfile``,
runtime capability documents, and packaged ``robot_information_data`` manifests.
"""
from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import functools
import importlib
import inspect
import json
import math
from pathlib import Path
import re
from typing import Any

from ...core.config.thresholds import MOTION_THRESHOLD_FIELDS, _DEFAULT_MOTION_THRESHOLDS
from ...core.specs import (
    ActionRunMode,
    BackendExecutionSpec,
    ContactSectionSpec,
    ControllerCapabilities,
    EmbodimentSpec,
    EndEffectorSpec,
    IkCapabilitySpec,
    InteractionRegime,
    KinematicChainSpec,
    ResolvedRunContract,
    SceneArenaManifest,
    SupportSurface3D,
    TaskSupervisionSpec,
    ToolFrameBasis,
    resolve_run_contract,
)

_REPO_NI_RUA_ROOT = Path(__file__).resolve().parents[2]
_ROBOT_INFO_ROOT = _REPO_NI_RUA_ROOT / "robot" / "model" / "robot_information_data"
_EMBODIMENTS_ROOT = _REPO_NI_RUA_ROOT / "robot" / "embodiments"

_CANONICAL_MODES_ORDER: tuple[ActionRunMode, ...] = (
    "preview",
    "preflight",
    "execute",
    "execute_if_clean",
    "direct",
    "reach",
)

_COMPILE_TIME_STAGE_FIELDS: frozenset[str] = frozenset({
    "target_ref",
    "align_held_center_to_m",
    "preserve_held_yaw",
    "hover_dz_m",
    "lift_dz_m",
    "release_clearance_m",
    "standoff_m",
    "camera_id",
    "pose_alternatives",
})

_COMPILE_TIME_BATCH_FIELDS: frozenset[str] = frozenset({
    "stage_defaults",
    "post_measure",
    "reachability_probe",
})

# Baseline stage & batch fields implemented by every unified_actions / batch_motion backend.
_BASE_STAGE_FIELDS: frozenset[str] = frozenset({
    "id",
    "kind",
    "arm",
    "depends_on",
    "position_m",
    "quaternion_xyzw",
    "speed_scale",
    "speed_preset",
    "gripper_speed_scale",
    "gripper_speed_preset",
    "gripper_goal_normalized",
    "checkpoint_after_gripper",
    "min_aperture_m",
    "max_aperture_m",
    "carry_slip_guard",
    "carry_slip_scope",
    "slip_consecutive_steps",
    "tolerance_preset",
    "position_tolerance_m",
    "orientation_tolerance_rad",
    "goal_normalized",
    "continue_if",
    "reason",
    *_COMPILE_TIME_STAGE_FIELDS,
})

_BASE_BATCH_FIELDS: frozenset[str] = frozenset({
    "mode",
    "observation_id",
    "action_id",
    "stages",
    "plan_id",
    "source_plan_id",
    "start_from_stage_id",
    "skip_failed_stage",
    "expected_cursor",
    "expected_revision",
    "image_delivery",
    "camera_id",
    "detail",
    "checkpoint_after_gripper",
    "min_aperture_m",
    "max_aperture_m",
    "carry_slip_guard",
    "carry_slip_scope",
    "slip_consecutive_steps",
    "visual_guard",
    "tolerance_preset",
    "position_tolerance_m",
    "orientation_tolerance_rad",
    "timeout_s",
    *_COMPILE_TIME_BATCH_FIELDS,
})

_BASE_RECEIPT_FIELDS: frozenset[str] = frozenset({
    "status",
    "batch_status",
    "action_id",
    "batch_plan_id",
    "batch_cursor",
    "batch_revision",
    "completed_stage_ids",
    "failed_stage_id",
    "pending_stage_ids",
    "stage_results",
    "arm_results",
    "gripper_execution",
    "result_observation_id",
    "stop_confirmed",
    "physics_advanced",
    "checkpoint_reason",
    "checkpoint_reason_code",
    "actual_trace_ref",
})


@functools.lru_cache(maxsize=16)
def _load_packaged_robot_bundle(package_dir_name: str) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Return ``(physical_json, briefing_md, defaults_json)`` for ``package_dir_name`` when packaged."""
    info_dir = _ROBOT_INFO_ROOT / package_dir_name
    physical: dict[str, Any] = {}
    briefing = ""
    defaults: dict[str, Any] = {}
    if (info_dir / "physical.json").is_file():
        physical = json.loads((info_dir / "physical.json").read_text(encoding="utf-8"))
    for bname in ("briefing.txt", "briefing.md"):
        if (info_dir / bname).is_file():
            briefing = (info_dir / bname).read_text(encoding="utf-8")
            break
    emb_dir = _EMBODIMENTS_ROOT / package_dir_name
    if (emb_dir / "defaults.json").is_file():
        defaults = json.loads((emb_dir / "defaults.json").read_text(encoding="utf-8"))
    return physical, briefing, defaults


def _load_grasp_contact_bounds(package_dir_name: str, presets_dict: Mapping[str, float]) -> tuple[float, float]:
    try:
        mod = importlib.import_module(f"ni_rua.robot.embodiments.{package_dir_name}.grasp_contact")
        lo = getattr(mod, "MIN_CONTACT_DEPTH_M", None)
        hi = getattr(mod, "MAX_CONTACT_DEPTH_M", None)
        if type(lo) in (int, float) and type(hi) in (int, float):
            return float(lo), float(hi)
    except ModuleNotFoundError:
        pass
    vals = [float(v) for v in presets_dict.values()]
    return (min(vals), max(vals)) if vals else (0.0, 0.0)


def _derive_display_name(
    environment_id: str,
    *,
    capabilities: Mapping[str, Any] | None,
    physical: Mapping[str, Any],
    briefing: str,
    clock: str,
) -> str:
    if isinstance(capabilities, Mapping):
        explicit = capabilities.get("environment_display_name") or capabilities.get("display_name")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
    ident = physical.get("identity") if isinstance(physical.get("identity"), Mapping) else {}
    simulator = ident.get("simulator")
    if isinstance(simulator, str) and simulator.strip():
        head = simulator.split("(", 1)[0].strip()
        if head:
            return head
    if briefing and environment_id:
        cased = re.search(rf"\b({re.escape(environment_id)})\b", briefing, re.IGNORECASE)
        if cased:
            return cased.group(1)
    match = re.search(r"NI-RUA/([A-Za-z0-9_-]+)", briefing or "")
    if match:
        return match.group(1)
    if clock == "real_time" and isinstance(ident.get("name"), str) and ident["name"].strip():
        return str(ident["name"]).split()[0]
    cleaned = environment_id.replace("_real", "").replace("-", " ").replace("_", " ").strip()
    return cleaned.upper() if len(cleaned) <= 6 else cleaned.title()


def build_embodiment_spec_from_profile(
    profile: Any,
    *,
    robot: Any = None,
    config: Any = None,
) -> EmbodimentSpec:
    """Synthesize a validated ``EmbodimentSpec`` generically from ``EmbodimentProfile`` + packaged URDF metadata."""
    static_spec = inspect.getattr_static(robot, "embodiment_spec", None) if robot is not None else None
    if static_spec is not None:
        live_spec = getattr(robot, "embodiment_spec", None)
        if isinstance(live_spec, EmbodimentSpec):
            return live_spec
        if callable(live_spec):
            candidate = live_spec()
            if isinstance(candidate, EmbodimentSpec):
                return candidate

    pkg_dir = str(profile.robot_model_id).replace("-", "_")
    physical, _, defaults_doc = _load_packaged_robot_bundle(pkg_dir)
    ident = physical.get("identity") if isinstance(physical.get("identity"), Mapping) else {}
    kinematics = physical.get("kinematics") if isinstance(physical.get("kinematics"), Mapping) else {}
    geometry = physical.get("geometry") if isinstance(physical.get("geometry"), Mapping) else {}
    control = physical.get("control") if isinstance(physical.get("control"), Mapping) else {}
    native_model = geometry.get("native_model") if isinstance(geometry.get("native_model"), Mapping) else {}

    joints_by_name: dict[str, Mapping[str, Any]] = {}
    for entry in kinematics.get("joints", ()) or ():
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
            joints_by_name[entry["name"]] = entry

    spawn_map: dict[str, float] = {}
    for src_key in ("nominal_init_qpos_rad",):
        raw_init = kinematics.get(src_key)
        if isinstance(raw_init, (list, tuple)):
            order = kinematics.get("arm_joint_order") or ()
            for jname, val in zip(order, raw_init):
                if type(val) in (int, float):
                    spawn_map[str(jname)] = float(val)
    raw_spawn = control.get("default_spawn_joint_positions")
    if isinstance(raw_spawn, Mapping):
        for jname, val in raw_spawn.items():
            if type(val) in (int, float):
                spawn_map.setdefault(str(jname), float(val))

    runtime_limits_fn = inspect.getattr_static(robot, "joint_limits_rad", None) if robot is not None else None
    runtime_limits: dict[str, tuple[float, float]] = {}
    if runtime_limits_fn is not None:
        try:
            raw_lim = robot.joint_limits_rad()
            if isinstance(raw_lim, Mapping):
                for k, bounds in raw_lim.items():
                    if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
                        runtime_limits[str(k)] = (float(bounds[0]), float(bounds[1]))
        except Exception:
            runtime_limits = {}

    gripper = profile.gripper
    grasp_ref_mode = "tcp_offset" if gripper.grasp_reference == "tcp_offset" else "asymmetric_fixed_jaw"
    symmetry_order = 2 if grasp_ref_mode == "tcp_offset" else 1
    tool_basis = ToolFrameBasis(
        tcp_link=str(profile.tcp_link),
        tcp_config_id=str(profile.tcp_config_id),
        approach_axis_local=tuple(float(v) for v in gripper.approach_axis_local),
        closing_axis_local=tuple(float(v) for v in gripper.jaw_opening_axis_local),
        rotational_symmetry_order=symmetry_order,
        grasp_point_offset_m=float(gripper.grasp_reference_offset_m or 0.0),
    )

    contact_spec: ContactSectionSpec | None = None
    if gripper.contact_sections is not None:
        presets_dict = {str(k): float(v) for k, v in gripper.contact_sections.items()}
        min_d, max_d = _load_grasp_contact_bounds(pkg_dir, presets_dict)
        default_reg = "pad_center" if "pad_center" in presets_dict else next(iter(presets_dict))
        protrusion = float(
            gripper.fingertip_beyond_reference_m
            if gripper.fingertip_beyond_reference_m is not None
            else max(0.0, -min_d)
        )
        contact_spec = ContactSectionSpec(
            default_region=default_reg,
            presets_m=tuple((k, v) for k, v in presets_dict.items()),
            min_depth_m=min_d,
            max_depth_m=max_d,
            fingertip_protrusion_beyond_pad_m=protrusion,
        )

    jaw_grasp_cad: dict[str, Any] | None = None
    if getattr(gripper, "jaw_grasp", None) is not None:
        jg = gripper.jaw_grasp
        if dataclasses.is_dataclass(jg):
            jaw_grasp_cad = {f.name: getattr(jg, f.name) for f in dataclasses.fields(jg)}
        elif isinstance(jg, Mapping):
            jaw_grasp_cad = dict(jg)

    squeeze = getattr(gripper, "hold_squeeze", None)
    hold_squeeze_rad = (
        (float(squeeze.default_rad), float(squeeze.max_rad))
        if squeeze is not None
        else None
    )
    preset_margins_tuple = tuple(
        (
            str(name),
            (
                float(bounds[0]) if bounds[0] is not None else None,
                float(bounds[1]) if bounds[1] is not None else None,
            ),
        )
        for name, bounds in (gripper.preset_margins_m or {}).items()
    )

    link_names = tuple(
        str(entry["name"])
        for entry in (geometry.get("links") or ())
        if isinstance(entry, Mapping) and isinstance(entry.get("name"), str)
    ) or (str(profile.tcp_link),)

    chains: list[KinematicChainSpec] = []
    for arm_id in profile.arms:
        arm_joints = tuple(str(j) for j in profile.arm_joint_names[arm_id])
        jaw_joints = tuple(str(j) for j in profile.jaw_joint_names.get(arm_id, ()))

        if len(jaw_joints) == 0:
            ee_kind = "suction_cup"
        elif len(jaw_joints) == 1:
            ee_kind = "rotary_linkage_jaw"
        elif len(jaw_joints) == 2:
            second = joints_by_name.get(jaw_joints[1], {})
            decl = second.get("declared_limits") if isinstance(second.get("declared_limits"), Mapping) else {}
            lo_2 = float(decl.get("lower", 0.0))
            hi_2 = float(decl.get("upper", 0.04))
            ee_kind = "parallel_jaw_opposite_sign" if (lo_2 < 0.0 and hi_2 <= 1e-6) else "parallel_jaw_symmetric"
        else:
            ee_kind = "dexterous_hand"

        ee_closed: list[float] = []
        ee_open: list[float] = []
        for jj in jaw_joints:
            jmeta = joints_by_name.get(jj, {})
            if isinstance(jmeta.get("declared_limits"), Mapping):
                lo_j = float(jmeta["declared_limits"].get("lower", 0.0))
                hi_j = float(jmeta["declared_limits"].get("upper", 0.04))
            elif isinstance(jmeta.get("declared_limits_rad"), (list, tuple)) and len(jmeta["declared_limits_rad"]) == 2:
                lo_j = float(jmeta["declared_limits_rad"][0])
                hi_j = float(jmeta["declared_limits_rad"][1])
            else:
                lo_j, hi_j = 0.0, 0.04
            if lo_j < 0.0 and hi_j <= 1e-6:
                ee_closed.append(0.0)
                ee_open.append(lo_j)
            else:
                ee_closed.append(lo_j)
                ee_open.append(hi_j)

        ee_spec = EndEffectorSpec(
            ee_id=f"{arm_id}_ee",
            kind=ee_kind,
            tool_basis=tool_basis if ee_kind != "suction_cup" else dataclasses.replace(tool_basis, rotational_symmetry_order=0),
            actuator_joint_names=jaw_joints,
            grasp_reference_mode=grasp_ref_mode,
            empty_close_aperture_m=float(gripper.empty_close_aperture_m) if gripper.empty_close_aperture_m is not None else None,
            full_open_aperture_m=float(gripper.full_open_aperture_m) if gripper.full_open_aperture_m is not None else None,
            actuator_closed_rad_or_m=tuple(ee_closed),
            actuator_open_rad_or_m=tuple(ee_open),
            contact_sections=contact_spec,
            jaw_grasp_cad=jaw_grasp_cad,
            hold_squeeze_rad=hold_squeeze_rad,
            grip_guard_margins_m=preset_margins_tuple,
            collision_boxes_local=(),
            gripper_exclusion_links=(str(profile.tcp_link), *jaw_joints),
        )

        lowers: list[float] = []
        uppers: list[float] = []
        vels: list[float] = []
        homes: list[float] = []
        deployment = getattr(robot, "deployment", None)
        dep_home = (
            deployment.get("home", {}).get("q_rad")
            if isinstance(deployment, Mapping) and isinstance(deployment.get("home"), Mapping)
            else None
        )
        for idx, jname in enumerate(arm_joints):
            jmeta = joints_by_name.get(jname, {})
            if jname in runtime_limits:
                lo, hi = runtime_limits[jname]
            elif isinstance(jmeta.get("declared_limits"), Mapping):
                lo = float(jmeta["declared_limits"]["lower"])
                hi = float(jmeta["declared_limits"]["upper"])
            elif isinstance(jmeta.get("declared_limits_rad"), (list, tuple)) and len(jmeta["declared_limits_rad"]) == 2:
                lo = float(jmeta["declared_limits_rad"][0])
                hi = float(jmeta["declared_limits_rad"][1])
            else:
                lo, hi = -math.pi, math.pi

            vel = 3.0
            if isinstance(jmeta.get("declared_limits"), Mapping) and type(jmeta["declared_limits"].get("velocity")) in (int, float):
                vel = max(0.1, float(jmeta["declared_limits"]["velocity"]))
            elif isinstance(deployment, Mapping) and isinstance(deployment.get("motion"), Mapping):
                raw_v = deployment["motion"].get("max_joint_speed_rad_s")
                if type(raw_v) in (int, float) and raw_v > 0:
                    vel = float(raw_v)

            if isinstance(dep_home, (list, tuple)) and idx < len(dep_home):
                hq = float(dep_home[idx])
            elif jname in spawn_map:
                hq = float(spawn_map[jname])
            else:
                hq = min(max(0.0, lo + 0.05), hi - 0.05) if hi - lo > 0.1 else 0.5 * (lo + hi)

            lowers.append(lo)
            uppers.append(hi)
            vels.append(vel)
            homes.append(hq)

        chains.append(
            KinematicChainSpec(
                chain_id=str(arm_id),
                arm_joint_names=arm_joints,
                continuous_roll_joint_indices=(),
                home_q_rad=tuple(homes),
                joint_lower_rad=tuple(lowers),
                joint_upper_rad=tuple(uppers),
                velocity_limit_rad_s=tuple(vels),
                end_effector=ee_spec,
                collision_links=link_names,
            )
        )

    pose_forms: set[str] = set()
    for form in profile.pose_inputs:
        if form == "tcp_quaternion":
            pose_forms.add("cartesian_quat")
        else:
            pose_forms.add(str(form))

    tol_presets = tuple(
        (
            str(name),
            (
                float(tol.position_m),
                float(tol.orientation_rad),
                float(tol.upward_dz_m) if getattr(tol, "upward_dz_m", None) is not None else None,
            ),
        )
        for name, tol in profile.tolerance_presets.items()
    )
    stall_presets = tuple(
        (str(name), float(val) if val is not None else None)
        for name, val in profile.stall_guard_presets_m.items()
    )

    thr_base = dict(_DEFAULT_MOTION_THRESHOLDS)
    if isinstance(defaults_doc.get("thresholds"), Mapping):
        for k, v in defaults_doc["thresholds"].items():
            if k in MOTION_THRESHOLD_FIELDS and type(v) in (int, float):
                thr_base[k] = v
    if gripper.full_open_aperture_m is not None:
        thr_base["max_gripper_aperture_m"] = float(gripper.full_open_aperture_m)
    default_thr_tuple = tuple((k, float(thr_base[k])) for k in MOTION_THRESHOLD_FIELDS)

    occlusion_masks: list[tuple[str, tuple[int, int, int, int]]] = []
    if profile.overview_camera == "cam_head":
        raw_box = getattr(getattr(config, "features", None), "object_table_head_exclude_px", "200,405,440,480")
        if isinstance(raw_box, str) and raw_box.count(",") == 3:
            try:
                parts = tuple(int(p.strip()) for p in raw_box.split(","))
                if len(parts) == 4:
                    occlusion_masks.append(("cam_head", (parts[0], parts[1], parts[2], parts[3])))
            except ValueError:
                pass

    return EmbodimentSpec(
        robot_model_id=str(profile.robot_model_id),
        display_name=str(ident.get("name") or profile.robot_model_id),
        urdf_package_dir=pkg_dir,
        urdf_archive_member=str(native_model.get("assembly_member") or "robot.urdf"),
        base_mobility="fixed",
        chains=tuple(chains),
        max_simultaneous_chains=int(profile.max_simultaneous_arms),
        pose_input_forms=frozenset(pose_forms),
        speed_scale_bounds=(
            float(profile.speed_scale.min),
            float(profile.speed_scale.max),
            float(profile.speed_scale.default),
        ),
        gripper_speed_scale_bounds=(
            float(profile.gripper_speed_scale.min),
            float(profile.gripper_speed_scale.max),
            float(profile.gripper_speed_scale.default),
        ),
        tolerance_presets=tol_presets,
        default_tolerance_preset=str(profile.default_tolerance_preset),
        max_position_tolerance_m=float(profile.max_position_tolerance_m),
        max_orientation_tolerance_rad=float(profile.max_orientation_tolerance_rad),
        stall_guard_presets_m=stall_presets,
        tracking_divergence_range_m=(
            float(profile.tracking_divergence_range_m[0]),
            float(profile.tracking_divergence_range_m[1]),
        ),
        default_motion_thresholds=default_thr_tuple,
        self_occlusion_masks_px=tuple(occlusion_masks),
    )


def _derive_controller_capabilities(
    profile: Any,
    *,
    robot: Any = None,
    physical: Mapping[str, Any],
) -> ControllerCapabilities:
    static_ctrl = inspect.getattr_static(robot, "controller_capabilities", None) if robot is not None else None
    if static_ctrl is not None:
        live_ctrl = getattr(robot, "controller_capabilities", None)
        if isinstance(live_ctrl, ControllerCapabilities):
            return live_ctrl
        if callable(live_ctrl):
            cand = live_ctrl()
            if isinstance(cand, ControllerCapabilities):
                return cand

    control = physical.get("control") if isinstance(physical.get("control"), Mapping) else {}
    harness_meta = control.get("default_harness") if isinstance(control.get("default_harness"), Mapping) else {}
    cmd_sem = str(harness_meta.get("command_semantics") or "")
    is_osc = "OSC" in cmd_sem or "osc" in (profile.limits_profiles[0] if profile.limits_profiles else "")

    if is_osc:
        return ControllerCapabilities(
            control_mode="cartesian_impedance",
            execution_semantics="closed_loop_cartesian_servo",
            supports_variable_stiffness=True,
            nominal_translational_kp_n_per_m=150.0,
            max_step_pos_delta_m=0.05,
            max_step_ori_delta_rad=0.50,
            has_gravity_sag=False,
            native_action_hz=float(profile.control_hz),
        )
    if profile.clock == "real_time":
        return ControllerCapabilities(
            control_mode="joint_position",
            execution_semantics="direct_joint_servo",
            supports_variable_stiffness=False,
            nominal_translational_kp_n_per_m=None,
            max_step_pos_delta_m=None,
            max_step_ori_delta_rad=None,
            has_gravity_sag="arrival_correction" in profile.supports,
            native_action_hz=float(profile.control_hz),
        )
    return ControllerCapabilities(
        control_mode="joint_position",
        execution_semantics="cached_trajectory_replay",
        supports_variable_stiffness=False,
        nominal_translational_kp_n_per_m=None,
        max_step_pos_delta_m=None,
        max_step_ori_delta_rad=None,
        has_gravity_sag=False,
        native_action_hz=float(profile.control_hz),
    )


def _derive_scene_manifest(
    profile: Any,
    *,
    environment_id: str,
    display_name: str,
    robot: Any = None,
    capabilities: Mapping[str, Any] | None = None,
    config: Any = None,
    observation_profile: str | None = None,
) -> SceneArenaManifest:
    static_scene = inspect.getattr_static(robot, "scene_manifest", None) if robot is not None else None
    if static_scene is not None:
        try:
            cand = robot.scene_manifest() if callable(getattr(robot, "scene_manifest", None)) else getattr(robot, "scene_manifest", None)
            if isinstance(cand, SceneArenaManifest):
                return cand
        except Exception:
            pass

    deployment = getattr(robot, "deployment", None)
    if isinstance(deployment, Mapping) and isinstance(deployment.get("workspace"), Mapping):
        ws = deployment["workspace"]
        w_min = tuple(float(v) for v in ws.get("min_m", (-0.5, -0.5, -0.05)))
        w_max = tuple(float(v) for v in ws.get("max_m", (0.5, 0.5, 0.60)))
    elif profile.support_surface_z_m is not None:
        sz = float(profile.support_surface_z_m)
        w_min = (-0.80, -0.80, sz - 0.15)
        w_max = (0.80, 0.80, sz + 0.75)
    else:
        w_min = (-0.80, -0.80, -0.15)
        w_max = (0.80, 0.80, 1.10)

    surfaces: list[SupportSurface3D] = []
    if profile.support_surface_z_m is not None:
        surfaces.append(
            SupportSurface3D(
                surface_id="surf_primary_support",
                kind="horizontal",
                origin_m=(0.0, 0.0, float(profile.support_surface_z_m)),
                normal_world=(0.0, 0.0, 1.0),
                axis_u_world=(1.0, 0.0, 0.0),
                axis_v_world=(0.0, 1.0, 0.0),
                polygon_uv_m=None,
            )
        )

    from ...core.observation_policy import allows_depth
    eff_obs_prof = observation_profile or getattr(getattr(config, "features", None), "observation_profile", None)
    has_depth = bool(eff_obs_prof and allows_depth(eff_obs_prof))

    wrist_by_cam = {str(cam): str(arm) for arm, cam in (profile.wrist_cameras or {}).items()}
    cameras_dict: dict[str, dict[str, Any]] = {}
    for cam_id in profile.cameras:
        cid = str(cam_id)
        entry: dict[str, Any] = {"camera_id": cid, "has_metric_depth": has_depth}
        if cid in wrist_by_cam:
            entry["arm"] = wrist_by_cam[cid]
            entry["parent_link"] = str(profile.tcp_link)
        cameras_dict[cid] = entry

    horizon: int | None = None
    if isinstance(capabilities, Mapping):
        budget = capabilities.get("action_budget")
        if isinstance(budget, Mapping) and type(budget.get("native_step_limit")) is int and budget["native_step_limit"] > 0:
            horizon = int(budget["native_step_limit"])

    per_req_limit = profile.per_request_step_limit
    if per_req_limit is None and profile.clock == "simulated_steps" and str(profile.step_domain) == "adapter_control_step":
        per_req_limit = int(math.ceil(10.0 * float(profile.control_hz)))

    return SceneArenaManifest(
        environment_id=environment_id,
        display_name=display_name,
        planning_frame_id=str(profile.frame_id),
        workspace_min_m=(float(w_min[0]), float(w_min[1]), float(w_min[2])),
        workspace_max_m=(float(w_max[0]), float(w_max[1]), float(w_max[2])),
        prior_support_surfaces=tuple(surfaces),
        cameras=cameras_dict,
        clock=profile.clock,
        control_hz=float(profile.control_hz),
        step_domain=str(profile.step_domain),
        per_request_step_limit=per_req_limit,
        episode_horizon_steps=horizon,
    )


def _augment_compile_time_backend_fields(cand: BackendExecutionSpec) -> BackendExecutionSpec:
    extra_stage = set(_COMPILE_TIME_STAGE_FIELDS)
    extra_batch: set[str] = set(_COMPILE_TIME_BATCH_FIELDS)
    if "compliance" in cand.implemented_stage_fields:
        extra_stage.add("compliance_preset")
        extra_batch.add("compliance_preset")
    if extra_stage <= cand.implemented_stage_fields and extra_batch <= cand.implemented_batch_fields:
        return cand
    return dataclasses.replace(
        cand,
        implemented_stage_fields=frozenset(cand.implemented_stage_fields | extra_stage),
        implemented_batch_fields=frozenset(cand.implemented_batch_fields | extra_batch),
    )


def _derive_backend_execution_spec(
    profile: Any,
    embodiment: EmbodimentSpec,
    controller: ControllerCapabilities,
    *,
    environment_id: str,
    display_name: str,
    robot: Any = None,
    capabilities: Mapping[str, Any] | None = None,
    include_compliance: bool | None = None,
) -> BackendExecutionSpec:
    static_be = inspect.getattr_static(robot, "backend_execution_spec", None) if robot is not None else None
    if static_be is not None:
        live_be = getattr(robot, "backend_execution_spec", None)
        cand = live_be() if callable(live_be) else live_be
        if isinstance(cand, BackendExecutionSpec):
            return _augment_compile_time_backend_fields(cand)

    supports = set(profile.supports)
    # Determine supported modes: Harness always provides preflight & execute_if_clean (when supported) over preview+execute.
    raw_cap_modes: set[str] = set()
    if isinstance(capabilities, Mapping):
        ua = capabilities.get("unified_action")
        if isinstance(ua, Mapping) and isinstance(ua.get("modes"), (list, tuple)):
            raw_cap_modes.update(str(m) for m in ua["modes"])

    modes_list: list[ActionRunMode] = ["preview", "preflight", "execute"]
    if "execute_if_clean" in supports or "execute_if_clean" in raw_cap_modes:
        modes_list.append("execute_if_clean")
    modes_list.append("direct")
    if "reach" in supports or "reach" in raw_cap_modes:
        modes_list.append("reach")
    cap_modes: tuple[ActionRunMode, ...] = tuple(modes_list)

    any_sym = any(
        c.end_effector is not None
        and (
            c.end_effector.tool_basis.rotational_symmetry_order == 0
            or (
                c.end_effector.tool_basis.rotational_symmetry_order >= 2
                and c.end_effector.tool_basis.rotational_symmetry_order % 2 == 0
            )
        )
        for c in embodiment.chains
    )
    ik_spec = IkCapabilitySpec(
        solver_kind="pinocchio_pink_dls",
        supports_jaw_symmetry=any_sym,
        supports_approach_tilt="grasp_angles" in embodiment.pose_input_forms,
        reach_pose_forms=embodiment.pose_input_forms if "reach" in cap_modes else frozenset(),
    )

    stage_fields = set(_BASE_STAGE_FIELDS)
    batch_fields = set(_BASE_BATCH_FIELDS)
    receipt_fields = set(_BASE_RECEIPT_FIELDS)

    if any_sym:
        stage_fields.add("allow_jaw_symmetry")
        batch_fields.add("allow_jaw_symmetry")
    if "grasp_angles" in embodiment.pose_input_forms:
        stage_fields.update({"grasp_position_m", "angles_deg", "allow_jaw_symmetry", "allow_approach_tilt"})
        batch_fields.update({"allow_jaw_symmetry", "allow_approach_tilt"})
    if "jaw_grasp_centre" in embodiment.pose_input_forms:
        stage_fields.update({
            "grasp_centre_m",
            "object_width_m",
            "fixed_jaw_clearance_m",
            "grasp_depth_m",
            "fixed_jaw_yaw_deg",
        })
        receipt_fields.add("grasp_centre")
    if any(c.end_effector is not None and c.end_effector.contact_sections is not None for c in embodiment.chains):
        if "grasp_angles" in embodiment.pose_input_forms:
            stage_fields.update({"contact_region", "contact_depth_m"})
        receipt_fields.add("grasp_contact_feedback")
    if "gripper_motion" in supports:
        stage_fields.add("gripper_motion")
    if any(
        c.end_effector is not None
        and c.end_effector.empty_close_aperture_m is not None
        and bool(c.end_effector.grip_guard_margins_m)
        for c in embodiment.chains
    ):
        stage_fields.add("grip_guard_preset")
        batch_fields.add("grip_guard_preset")
    if any(c.end_effector is not None and c.end_effector.hold_squeeze_rad is not None for c in embodiment.chains):
        stage_fields.add("grip_squeeze_rad")
    if "joint_travel" in supports:
        jt = {"joint_travel_preset", "max_joint_travel_rad", "max_backtracking_rad"}
        stage_fields.update(jt)
        batch_fields.update(jt)
    if "approach_roll" in supports:
        ar = {"approach_tolerance_rad", "roll_tolerance_rad"}
        stage_fields.update(ar)
        batch_fields.update(ar)
    if "arrival_correction" in supports:
        ac = {"arrival_correction_rounds", "arrival_correction_max_offset_rad"}
        stage_fields.update(ac)
        batch_fields.update(ac)
    if "max_upward_dz" in supports:
        stage_fields.add("max_upward_dz_m")
        batch_fields.add("max_upward_dz_m")
        if any(c.end_effector is not None and c.end_effector.contact_sections is not None for c in embodiment.chains):
            stage_fields.add("max_downward_dz_m")
            batch_fields.add("max_downward_dz_m")
    if "stall_guard" in supports:
        stage_fields.update({"stall_guard_preset", "max_tracking_divergence_m"})
        batch_fields.update({"stall_guard_preset", "max_tracking_divergence_m"})
    if "clearance" in supports:
        stage_fields.update({"clearance_preset", "clearance_height_m"})
        batch_fields.update({"clearance_preset", "clearance_height_m", "target_exemption_preset", "target_exemption_radius_m"})
    if "execute_if_clean" in cap_modes:
        batch_fields.add("auto_execute_if_clean")
    if "settle" in supports:
        stage_fields.add("settle_steps")
        batch_fields.add("settle")
    if "review_proxies" in supports:
        batch_fields.update({
            "obstacles",
            "obstacle_object_ids",
            "obstacle_policy",
            "ignore_obstacle_ids",
            "held_object",
            "held_objects",
            "contact_entity_id",
            "initial_contact",
            "placement_contact",
        })
        receipt_fields.update({
            "endpoint_residual_m",
            "first_divergence",
            "contact_block_summary",
            "in_hand_tracking_error",
        })
    elif "collision_world" in supports:
        batch_fields.update({"obstacles", "obstacle_policy", "held_object"})
        if "obstacle_object_ids" in supports:
            batch_fields.add("obstacle_object_ids")
    elif "obstacle_object_ids" in supports:
        batch_fields.update({"obstacle_object_ids", "obstacle_policy", "ignore_obstacle_ids"})
    if "arrival_correction" in supports:
        receipt_fields.update({
            "endpoint_residual_m",
            "contact_block_summary",
            "in_hand_tracking_error",
        })
    if "path_check" in supports:
        receipt_fields.add("path_check")

    # 3D TaskComplianceSpec is enabled when explicitly requested for contract synthesis, declared in supports,
    # or exposed by an EnvironmentBackendDriver with controller_capabilities.
    driver_has_compliance = (
        include_compliance is True
        or "compliance" in supports
        or (robot is not None and inspect.getattr_static(robot, "controller_capabilities", None) is not None)
    )
    if driver_has_compliance and include_compliance is not False:
        stage_fields.update({"compliance", "compliance_preset"})
        batch_fields.update({"compliance", "compliance_preset"})

    return BackendExecutionSpec(
        environment_id=environment_id,
        display_name=display_name,
        controller=controller,
        ik_capabilities=ik_spec,
        supported_modes=cap_modes,
        implemented_batch_fields=frozenset(batch_fields),
        implemented_stage_fields=frozenset(stage_fields),
        emitted_receipt_fields=frozenset(receipt_fields),
    )


def _derive_supervision_spec(
    config: Any,
    *,
    scene: SceneArenaManifest,
    task_plan_required: bool = True,
    interaction_regime: InteractionRegime = "tabletop_prehensile",
    allow_shell: bool | None = None,
) -> TaskSupervisionSpec:
    if allow_shell is None:
        backend_kind = getattr(getattr(config, "agent", None), "backend", "codex")
        oc_cfg = getattr(getattr(config, "agent", None), "opencode", None)
        if backend_kind == "opencode" and oc_cfg is not None:
            allow_shell = bool(getattr(oc_cfg, "allow_shell", True))
        else:
            allow_shell = True
    metric = "physical_action_count" if scene.clock == "real_time" else "native_steps"
    return TaskSupervisionSpec(
        interaction_regime=interaction_regime,
        require_task_plan=bool(task_plan_required),
        progress_metric=metric,
        exploratory_contact_exempt=True,
        allow_shell=bool(allow_shell),
    )


def build_resolved_run_contract(
    *,
    profile: Any,
    robot: Any = None,
    config: Any = None,
    capabilities: Mapping[str, Any] | None = None,
    task_plan_required: bool = False,
    interaction_regime: InteractionRegime = "tabletop_prehensile",
    allow_shell: bool | None = None,
    include_compliance: bool | None = None,
    observation_profile: str | None = None,
    tools_sha256: str = "",
) -> ResolvedRunContract:
    """Synthesize and validate the immutable ``ResolvedRunContract`` for a run."""
    static_rc = inspect.getattr_static(robot, "resolved_run_contract", None) if robot is not None else None
    if static_rc is not None:
        live_rc = getattr(robot, "resolved_run_contract", None)
        cand = live_rc() if callable(live_rc) else live_rc
        if isinstance(cand, ResolvedRunContract):
            from ...core.observation_policy import allows_depth
            eff_obs_prof = observation_profile or getattr(getattr(config, "features", None), "observation_profile", None)
            want_depth = bool(eff_obs_prof and allows_depth(eff_obs_prof))
            cand_scene = cand.scene
            if want_depth and not cand.perception.allows_depth and cand_scene.cameras:
                patched_cams = {
                    cid: {**(dict(meta) if isinstance(meta, Mapping) else {}), "has_metric_depth": True}
                    for cid, meta in cand_scene.cameras.items()
                }
                cand_scene = dataclasses.replace(cand_scene, cameras=patched_cams)
            cand_backend = _augment_compile_time_backend_fields(cand.backend)
            sup = _derive_supervision_spec(
                config,
                scene=cand_scene,
                task_plan_required=task_plan_required,
                interaction_regime=interaction_regime,
                allow_shell=allow_shell,
            )
            eff_tools_sha = tools_sha256 or cand.tools_sha256
            if (
                sup == cand.supervision
                and cand_scene == cand.scene
                and cand_backend == cand.backend
                and eff_tools_sha == cand.tools_sha256
            ):
                return cand
            return resolve_run_contract(
                embodiment=cand.embodiment,
                backend=cand_backend,
                scene=cand_scene,
                supervision=sup,
                tools_sha256=eff_tools_sha,
            )

    pkg_dir = str(profile.robot_model_id).replace("-", "_")
    physical, briefing, _ = _load_packaged_robot_bundle(pkg_dir)

    raw_env = None
    if isinstance(capabilities, Mapping) and isinstance(capabilities.get("environment"), str):
        raw_env = capabilities["environment"]
    if not raw_env and robot is not None:
        raw_env = getattr(robot, "ENVIRONMENT", None) or getattr(robot, "environment_id", None)
    if not raw_env:
        cfg_env = getattr(getattr(config, "backend", None), "environment", None)
        # Use config.backend.environment when it matches the robot or when robot is None; otherwise derive from step_domain.
        cfg_robot = getattr(getattr(config, "backend", None), "robot_model_id", None)
        if isinstance(cfg_env, str) and cfg_env and (cfg_robot == profile.robot_model_id or robot is None):
            raw_env = cfg_env
        else:
            raw_env = str(profile.step_domain).split("_", 1)[0]
    environment_id = str(raw_env)

    display_name = _derive_display_name(
        environment_id,
        capabilities=capabilities,
        physical=physical,
        briefing=briefing,
        clock=profile.clock,
    )
    embodiment = build_embodiment_spec_from_profile(profile, robot=robot, config=config)
    controller = _derive_controller_capabilities(profile, robot=robot, physical=physical)
    scene = _derive_scene_manifest(
        profile,
        environment_id=environment_id,
        display_name=display_name,
        robot=robot,
        capabilities=capabilities,
        config=config,
        observation_profile=observation_profile,
    )
    if scene.environment_id != environment_id:
        environment_id = scene.environment_id
        display_name = scene.display_name
    backend = _derive_backend_execution_spec(
        profile,
        embodiment,
        controller,
        environment_id=environment_id,
        display_name=display_name,
        robot=robot,
        capabilities=capabilities,
        include_compliance=include_compliance,
    )
    supervision = _derive_supervision_spec(
        config,
        scene=scene,
        task_plan_required=task_plan_required,
        interaction_regime=interaction_regime,
        allow_shell=allow_shell,
    )
    return resolve_run_contract(
        embodiment=embodiment,
        backend=backend,
        scene=scene,
        supervision=supervision,
        tools_sha256=tools_sha256,
    )


def compute_grasp_contact_feedback(
    contract: ResolvedRunContract | None,
    action: Mapping[str, Any],
    robot_state: Mapping[str, Any],
    *,
    contact_target_feedback_fn: Any = None,
) -> dict[str, Any]:
    """Compute ``grasp_contact_feedback`` uniformly across ``EEAction`` and ``BatchAction`` for any ``contact_sections`` embodiment."""
    if not isinstance(action, Mapping) or not isinstance(robot_state, Mapping):
        return {}
    if action.get("input_grasp_pose"):
        if contact_target_feedback_fn is None:
            from ...robot.model.grasp_contact import contact_target_feedback as contact_target_feedback_fn

        legacy_action = dict(action)
        if "tcp_config_id" not in legacy_action and contract is not None and contract.embodiment.chains:
            c0_ee = contract.embodiment.chains[0].end_effector
            if c0_ee is not None and c0_ee.tool_basis is not None:
                legacy_action["tcp_config_id"] = c0_ee.tool_basis.tcp_config_id
        legacy = contact_target_feedback_fn(legacy_action, dict(robot_state))
        if legacy:
            return legacy

    if contract is None or not contract.embodiment.chains:
        return {}
    primary_chain = contract.embodiment.chains[0]
    primary_ee = primary_chain.end_effector
    if primary_ee is None or primary_ee.contact_sections is None or primary_ee.tool_basis is None:
        return {}

    from ...core.specs.embodiment_spec import quat_multiply_wxyz, quat_wxyz_to_rotmat, so3_geodesic_angle_rad
    import numpy as np

    tb = primary_ee.tool_basis
    cs = primary_ee.contact_sections
    tcp_link = tb.tcp_link
    frame_id = str(action.get("frame_id") or contract.scene.planning_frame_id)
    chains_by_id = {c.chain_id: c for c in contract.embodiment.chains}

    per_arm_grasp: dict[str, Mapping[str, Any]] = {}
    if isinstance(action.get("input_grasp_pose"), Mapping) and isinstance(action.get("path"), Mapping):
        meta = action["input_grasp_pose"]
        waypoints = action["path"].get("waypoints") or []
        for arm in dict.fromkeys(arm for pt in waypoints if isinstance(pt, Mapping) for arm in pt):
            g = meta.get(arm) if arm in meta else meta
            if isinstance(g, Mapping) and "position_m" in g and "angles_deg" in g:
                per_arm_grasp[str(arm)] = g
    elif action.get("type") == "BatchAction" and isinstance(action.get("stages"), (list, tuple)):
        for stage in action["stages"]:
            if not isinstance(stage, Mapping) or stage.get("kind") != "move":
                continue
            arm = stage.get("arm")
            own = stage.get("action")
            if not isinstance(arm, str) or not isinstance(own, Mapping):
                continue
            meta = own.get("input_grasp_pose")
            if isinstance(meta, Mapping):
                g = meta.get(arm) if arm in meta else meta
                if isinstance(g, Mapping) and "position_m" in g and "angles_deg" in g:
                    per_arm_grasp[arm] = g

    if not per_arm_grasp:
        return {}

    arms_state = robot_state.get("arms") if isinstance(robot_state.get("arms"), Mapping) else {}
    output: dict[str, Any] = {}

    for arm, grasp in per_arm_grasp.items():
        arm_chain = chains_by_id.get(arm, primary_chain)
        arm_ee = arm_chain.end_effector if arm_chain.end_effector is not None else primary_ee
        arm_tb = arm_ee.tool_basis if arm_ee.tool_basis is not None else tb
        arm_cs = arm_ee.contact_sections if arm_ee.contact_sections is not None else cs
        arm_presets = dict(arm_cs.presets_m)
        arm_approach_local = np.asarray(arm_tb.approach_axis_local, dtype=np.float64)

        frames = grasp.get("waypoint_contact_frames")
        if isinstance(frames, (list, tuple)) and frames and isinstance(frames[-1], Mapping):
            last_f = frames[-1]
            region = str(last_f.get("contact_region", "pad_center"))
            depth = float(last_f.get("contact_depth_m", 0.0))
        else:
            region = str(grasp.get("contact_region", "pad_center"))
            depth = float(grasp.get("contact_depth_m", arm_presets.get(region, 0.0)))
        offset_m = float(arm_tb.grasp_point_offset_m - depth)

        target = np.asarray(grasp["position_m"], dtype=np.float64)
        angles = np.asarray(grasp["angles_deg"], dtype=np.float64)
        wanted_q = arm_tb.angles_deg_to_quat_wxyz(float(angles[0]), float(angles[1]), float(angles[2]))
        wanted_rot = quat_wxyz_to_rotmat(wanted_q)
        target_axis = wanted_rot @ arm_approach_local

        entry: dict[str, Any] = {
            "contact_region": region,
            "contact_depth_m": depth,
            "offset_m": offset_m,
            "requested_contact_position_m": target.tolist(),
            "available": False,
        }
        arm_dict = arms_state.get(arm) if isinstance(arms_state, Mapping) else None
        pose = arm_dict.get("ee_pose", {}) if isinstance(arm_dict, Mapping) else {}
        if (
            not isinstance(pose, Mapping)
            or pose.get("source_kind") != "measurement"
            or pose.get("tcp_config_id") != arm_tb.tcp_config_id
            or pose.get("frame_id") != frame_id
        ):
            entry["unavailable_reason"] = f"terminal_measured_{arm_tb.tcp_link}_unavailable"
            output[arm] = entry
            continue

        ee_pos = np.asarray(pose["position_m"], dtype=np.float64)
        xyzw = np.asarray(pose["quaternion_xyzw"], dtype=np.float64)
        actual_q = (float(xyzw[3]), float(xyzw[0]), float(xyzw[1]), float(xyzw[2]))
        actual = np.asarray(
            arm_tb.contact_point_from_tcp_pose(ee_pos, actual_q, contact_depth_m=depth),
            dtype=np.float64,
        )
        error = actual - target
        ori_err_rad = min(
            so3_geodesic_angle_rad(actual_q, quat_multiply_wxyz(wanted_q, sym_q))
            for sym_q in arm_tb.symmetry_quats_local_wxyz()
        )
        entry.update(
            available=True,
            actual_contact_position_m=actual.tolist(),
            position_error_vector_m=error.tolist(),
            position_error_m=float(np.linalg.norm(error)),
            orientation_error_rad=float(ori_err_rad),
            approach_shortfall_m=float(np.dot(-error, target_axis)),
        )
        output[arm] = entry

    if not output:
        return {}
    return {
        "target_scope": "requested_final_pose_not_completion_claim",
        "source_kind": f"derived_from_terminal_measured_{tcp_link}",
        "frame_id": frame_id,
        "arms": output,
        "interpretation": (
            "Positive approach_shortfall_m means the selected reference remains behind its requested final target "
            "along the requested approach axis. The final target may not have been attempted after failure/stop. "
            "Robot geometry and pose feedback do not establish object contact or retention."
        ),
    }
