"""ARX-X5 dual-arm 6-DoF embodiment profile, asset binding, and kinematic helpers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import functools
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any
import xml.etree.ElementTree as ET

from ....core.embodiment import (
    EmbodimentProfile,
    FrozenDict,
    GRIPPER_SPEED_PRESETS,
    GripperProfile,
    HomeCheckProfile,
    LinkSegment,
    MAX_BATCH_STAGES,
    MAX_STAGES_PER_ARM,
    RobotDescription,
    SPEED_PRESETS,
    SUPPORT_TAGS,
    ScaleRange,
    grip_guard_preset_margins,
    presets_within,
    register_default_embodiment,
    register_embodiment_profile,
    register_embodiment_spec,
    register_v1_record_upward_dz_defaults,
    stall_guard_presets,
    tolerance_presets,
)

if TYPE_CHECKING:
    from ...model.kinematics import KinematicChainSpec

_DATA_ROOT = Path(__file__).resolve().parents[2] / "model" / "robot_information_data"


@dataclass(frozen=True)
class RoboDojoRobotBinding:
    """Paths are relative to RoboDojo root, except layout_directory (Assets root)."""

    robot: RobotDescription
    environment_config_path: Path
    urdf_path: Path
    robot_config_path: Path
    curobo_config_path: Path
    layout_directory: Path


ARX_X5 = RobotDescription(
    robot_model_id="arx-x5",
    frame_id="env_origin",
    tcp_config_id="arx-x5-link6-v1",
)

_ROBODOJO_ROBOTS = {
    ARX_X5.robot_model_id: RoboDojoRobotBinding(
        robot=ARX_X5,
        environment_config_path=Path("env_cfg/arx_x5.yml"),
        urdf_path=Path("Assets/Robots/x5/X5A.urdf"),
        robot_config_path=Path("Assets/Robots/x5/robot_config.yml"),
        curobo_config_path=Path("Assets/Robots/x5/curobo.yml"),
        layout_directory=Path("Eval_Layout/RoboDojo/arx_x5"),
    ),
}


def get_robodojo_robot(robot_model_id: str = ARX_X5.robot_model_id) -> RoboDojoRobotBinding:
    """Select an explicitly supported binding; never substitute another robot."""
    try:
        return _ROBODOJO_ROBOTS[robot_model_id]
    except (KeyError, TypeError):
        raise ValueError(f"unsupported_robodojo_robot: {robot_model_id!r}") from None


@functools.lru_cache(maxsize=None)
def physical_facts(directory: str = "arx_x5") -> dict:
    """Packaged ``robot_information_data/<directory>/physical.json`` (read-only; do not mutate)."""
    return json.loads((_DATA_ROOT / directory / "physical.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def arx_x5_defaults() -> dict:
    """Packaged ``arx_x5/defaults.json`` (thresholds and preset upward +Z compliance windows; read-only)."""
    return json.loads((Path(__file__).resolve().parent / "defaults.json").read_text(encoding="utf-8"))


ROBODOJO_REQUEST_DURATION_LIMIT_S = 10.0
X5_DEFAULT_ACTION_TIMEOUT_S = 120.0
X5_DEFAULT_WAIT_TIMEOUT_S = 30.0
X5_MAX_TIMEOUT_S = 300.0
X5_GRIPPER_SPEED_SCALE = (0.25, 1.0)
X5_OVERVIEW_CAMERA = "cam_head"
X5_WRIST_CAMERAS = (("left", "cam_left_wrist"), ("right", "cam_right_wrist"))
X5_CAMERA_EXAMPLES = ("cam_head", "cam_right_wrist")
X5_MASK_REACH_M = 0.19
X5_LIMITS_PROFILES = ("robodojo-native-v1", "simulation-slow-v1")
X5_STALL_GUARD_SEMANTICS = (
    "stops at first support/object contact when horizontal (dx, dy) is within tolerance and "
    "holds the contact pose so attached gripper stages execute"
)
X5_VERTICAL_WINDOW_SEMANTICS = (
    'Move only: optional upward +Z compliance window in metres [0, 0.15] when horizontal (dx, dy) and orientation '
    'are within tolerance and measured Z rests above target (+dz_m <= max_upward_dz_m). Defaults when omitted: '
    '0.040 m when tolerance_preset="compliant"/"seating", max(position_tolerance_m, 0.040 m) when '
    'stall_guard_preset="contact_stop", and 0 m on all other moves. Set an explicit positive value (e.g. 0.04-0.12 m) '
    'for deep support/seating stops, or 0 for strict 3D Z arrival. Resolved effective_tolerances are reported in '
    'preview and stage_results.'
)
X5_SUPPORTS = frozenset(SUPPORT_TAGS) - {
    "reach",
    "approach_roll",
    "cross_view",
    "path_check",
    "collision_world",
    "arrival_correction",
    "robot_occlusion",
    "contact_top",
    "cross_view_attach",
}
X5_FEEDBACK_UNSUPPORTED = frozenset({"dual_arm", "gripper_motion"})
X5_CAPSULE_RADII_M = (0.035, 0.032, 0.034, 0.029, 0.036, 0.020)

# ARX-X5 在 RoboDojo PhysX (ARX.usd + enabled_self_collisions=True) 下的单源真实规划关节限位（rad）。
# X5A.urdf / ARX.usd 将 joint1..5 写死为 ±10 rad，但实机网格自碰形成硬限位：
# - joint1: ±π（覆盖完整 360° 且消除 ±10 rad 多圈缠绕；Full-47 30 满分局实测 [-2.914, +1.508]）
# - joint2: [-0.25, +3.665]（base_link↔link2 凸包硬止档在 -0.25 rad，上限取 hardware.json 3.665；30 满分局 [-0.203, +2.845]）
# - joint3: [-0.05, +4.7124]（link2↔link4 凸包止档在 -0.05 rad，上限 3π/2 保留合法倒肘如 hang_mugs__l0 +4.479 rad）
# - joint4: [-2.20, +1.78]（link3 凹面分解网格↔link5 凸包真实 STL 接触界在 -2.21/+1.79 rad；全 47 局 PhysX 实测硬止档为 -2.216/+1.796 rad，+1.826/+1.846/+1.915/+1.974 与 -2.264/-2.324/-2.400 全卡死；保留 -2.20 以容纳 sweep_blocks__l0 -2.1939 等合法大俯仰位姿）
# - joint5: [-1.571, +1.571]（与 hardware.json 三版本完全一致，且 link4↔link6 真实 STL 接触界在 ±1.59 rad、PhysX 硬止档 ±1.55~1.58 rad；insert_key +1.88~+1.98 必卡死）
# - joint6: [-3.14, +3.14]（与 ARX.usd/X5A.urdf 一致；30 满分局 [-3.139, +3.038]）
ARX_X5_PLANNING_JOINT_LIMITS_RAD: tuple[tuple[str, tuple[float, float]], ...] = (
    ("joint1", (-3.1416, 3.1416)),
    ("joint2", (-0.25, 3.665)),
    ("joint3", (-0.05, 4.7124)),
    ("joint4", (-2.20, 1.78)),
    ("joint5", (-1.571, 1.571)),
    ("joint6", (-3.14, 3.14)),
)

# ARX-X5 cuRobo 自碰球缓冲（m）：与 ARX_X5_PLANNING_JOINT_LIMITS_RAD 联立标定，消除规划盒内“合法进得去、球自碰出不来”起始态死锁。
# - base_link / link1 / link2 / camera_base / camera 收紧至 0.0 m（严防折臂撞底座/大臂）；
# - link3 / link5 取 -0.008 m（成对 -16 mm，低于原 curobo.yml -20 mm 且小于粗球相对 STL 外凸 +16.1/+8.8 mm = +24.9 mm）：
#   在整个 joint4∈[-2.20,+1.78]、joint5∈[-1.571,+1.571] 规划盒内 link3↔link5 球穿透上界为 -4.00 mm，
#   计入 ±0.05 rad PhysX 跟踪/接触扰动（j4∈[-2.25,+1.83], j5∈[-1.621,+1.621]）后仍为 -1.28 mm（严格无误拦）；
#   彻底消除 sweep_blocks__l0 j4=-2.1939 在 -0.004/-0.004 下触发 +0.71 mm 起始态死锁，并由 URDF 硬限位拦截所有 j4<-2.20/>+1.78 越界；
# - link4 / link6 取 -0.004 m（成对 -8 mm，小于粗球相对 STL 外凸 +13.6/+9.7 mm = +23.3 mm）：
#   在整个 joint5∈[-1.571,+1.571] 规划盒内 link4↔link6 球穿透上界为 -2.07 mm，计入 ±0.05 rad 扰动后仍为 -0.34 mm（严格无误拦），
#   同时由 URDF 硬限位 100% 拦截 |j5|>1.571 越界。
ARX_X5_CUROBO_SELF_COLLISION_BUFFER_M: tuple[tuple[str, float], ...] = (
    ("base_link", 0.0),
    ("link1", 0.0),
    ("link2", 0.0),
    ("link3", -0.008),
    ("link4", -0.004),
    ("link5", -0.008),
    ("link6", -0.004),
    ("camera_base", 0.0),
    ("camera", 0.0),
)


def arx_x5_planning_joint_limits_rad() -> dict[str, tuple[float, float]]:
    """返回 ARX-X5 单源真实物理规划关节限位 ``{joint_name: (lower_rad, upper_rad)}``。"""
    return {name: (float(bounds[0]), float(bounds[1])) for name, bounds in ARX_X5_PLANNING_JOINT_LIMITS_RAD}


def arx_x5_curobo_self_collision_buffer_m() -> dict[str, float]:
    """返回 ARX-X5 经真实 STL 几何标定的 cuRobo ``self_collision_buffer`` 字典（单位 ``m``）。"""
    return {link: float(margin) for link, margin in ARX_X5_CUROBO_SELF_COLLISION_BUFFER_M}


def intersect_joint_limits(
    live_limits: Sequence[Sequence[float]],
    joint_names: Sequence[str],
    overrides: Mapping[str, tuple[float, float]],
) -> list[list[float]]:
    """按关节名对实时上下限与单源物理限位取交集 ``[max(lo), min(hi)]``，确保规划域严格落入真实可行域。"""
    out: list[list[float]] = []
    for bounds, name in zip(live_limits, joint_names):
        lo, hi = float(bounds[0]), float(bounds[1])
        if name in overrides:
            p_lo, p_hi = float(overrides[name][0]), float(overrides[name][1])
            lo = max(lo, p_lo)
            hi = min(hi, p_hi)
            if lo >= hi:
                raise ValueError(f"empty_joint_limit_intersection:{name}:[{lo},{hi}]")
        out.append([lo, hi])
    return out


def apply_joint_limits_to_manifest(
    manifest: Mapping[str, Any],
    limits_by_joint: Mapping[str, tuple[float, float]],
) -> dict[str, Any]:
    """返回 URDF manifest 浅拷贝，将匹配关节的 ``limits`` 与单源物理限位取交集。"""
    result = deepcopy(dict(manifest))
    for joint in result.get("joints") or ():
        if not isinstance(joint, dict):
            continue
        name = str(joint.get("name", ""))
        if name not in limits_by_joint:
            continue
        p_lo, p_hi = float(limits_by_joint[name][0]), float(limits_by_joint[name][1])
        raw = joint.get("limits")
        if isinstance(raw, dict) and "lower" in raw and "upper" in raw:
            lo = max(float(raw["lower"]), p_lo)
            hi = min(float(raw["upper"]), p_hi)
        else:
            lo, hi = p_lo, p_hi
        if lo >= hi:
            raise ValueError(f"empty_manifest_joint_limit_intersection:{name}:[{lo},{hi}]")
        joint["limits"] = {"lower": lo, "upper": hi}
    return result


def rewrite_urdf_joint_limits(
    urdf_xml: str,
    limits_by_joint: Mapping[str, tuple[float, float]],
) -> str:
    """在内存中改写 URDF XML 指定关节的 ``<limit lower upper>``（取与原限位交集），不触碰外部资产文件。"""
    root = ET.fromstring(urdf_xml)
    for node in root.findall("joint"):
        name = node.attrib.get("name", "")
        if name not in limits_by_joint:
            continue
        limit_el = node.find("limit")
        if limit_el is None:
            continue
        p_lo, p_hi = float(limits_by_joint[name][0]), float(limits_by_joint[name][1])
        lo = max(float(limit_el.attrib["lower"]), p_lo) if "lower" in limit_el.attrib else p_lo
        hi = min(float(limit_el.attrib["upper"]), p_hi) if "upper" in limit_el.attrib else p_hi
        if lo >= hi:
            raise ValueError(f"empty_urdf_joint_limit_intersection:{name}:[{lo},{hi}]")
        limit_el.attrib["lower"] = f"{lo:.6f}"
        limit_el.attrib["upper"] = f"{hi:.6f}"
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def arx_x5_profile(*, binding=None, thresholds=None, motion_execution_mode: str = "resampled") -> EmbodimentProfile:
    """Build the ARX-X5 ``EmbodimentProfile`` from packaged facts, optional RoboDojo binding, and run thresholds."""
    from ....core.config import motion_thresholds
    from . import grasp_contact, pose_convention as roboprobe_pose

    if motion_execution_mode not in ("resampled", "feedback"):
        raise ValueError("invalid_motion_execution_mode")
    if binding is not None and (not isinstance(binding, RoboDojoRobotBinding) or binding.robot != ARX_X5):
        raise ValueError("unsupported_embodiment_binding")
    defaults = arx_x5_defaults()
    t = motion_thresholds(thresholds, base_thresholds=defaults["thresholds"])
    facts = physical_facts("arx_x5")
    kinematics, harness = facts["kinematics"], facts["control"]["default_harness"]
    joints = {joint["name"]: joint for joint in kinematics["joints"]}
    arms = tuple(mount["arm"] for mount in kinematics["default_mounts"])
    jaw = tuple(kinematics["gripper_joint_order"])
    feedback = motion_execution_mode == "feedback"
    control_hz = float(harness["native_control_hz"])
    low, high = harness["speed_scale_range"]
    speed = ScaleRange(float(low), float(high), 1.0)
    gripper_speed = ScaleRange(*X5_GRIPPER_SPEED_SCALE, 1.0)
    presets = tolerance_presets(t, upward_dz_m=arx_x5_defaults()["preset_upward_dz_m"])
    gripper = GripperProfile(
        empty_close_aperture_m=float(sum(joints[name]["declared_limits"]["lower"] for name in jaw)),
        full_open_aperture_m=t["max_gripper_aperture_m"],
        full_open_source="run threshold max_gripper_aperture_m (ARX-X5 finger travel joint7 + joint8)",
        preset_margins_m=grip_guard_preset_margins(t),
        aperture_reading=(
            "measured normalized jaw opening (finger joint position over its 0..0.044 m travel, "
            "clipped to [0, 1]) times full_open_aperture_m; 0.0 m at full close. The distal pad "
            "surfaces are 0.8 mm further apart than this reading"
        ),
        fingertip_beyond_reference_m=-grasp_contact.CONTACT_DEPTH_PRESETS_M["fingertip"],
        grasp_reference="tcp_offset",
        grasp_reference_offset_m=roboprobe_pose.GRASP_POINT_OFFSET_M,
        approach_axis_local=tuple(float(v) for v in kinematics["pose_interface"]["tool_axis_link6"]),
        jaw_opening_axis_local=tuple(float(v) for v in joints[jaw[0]]["axis"]),
        mask_segment=LinkSegment(
            kinematics["end_effector_link"],
            tuple(float(v) for v in kinematics["pose_interface"]["tool_axis_link6"]),
            X5_MASK_REACH_M,
        ),
        contact_sections=FrozenDict(grasp_contact.CONTACT_DEPTH_PRESETS_M),
    )
    return EmbodimentProfile(
        robot=binding.robot if binding is not None else ARX_X5,
        tcp_link=kinematics["end_effector_link"],
        tcp_label="link6/flange",
        limits_profiles=X5_LIMITS_PROFILES,
        arms=arms,
        max_simultaneous_arms=1 if feedback else len(arms),
        arm_joint_names=FrozenDict((arm, tuple(kinematics["arm_joint_order"])) for arm in arms),
        jaw_joint_names=FrozenDict((arm, jaw) for arm in arms),
        stages_per_arm=MAX_STAGES_PER_ARM,
        max_stages=MAX_BATCH_STAGES,
        gripper=gripper,
        pose_inputs=frozenset({"tcp_quaternion", "grasp_angles"}),
        supports=X5_SUPPORTS - X5_FEEDBACK_UNSUPPORTED if feedback else X5_SUPPORTS,
        stall_guard_semantics=X5_STALL_GUARD_SEMANTICS,
        vertical_window_semantics=X5_VERTICAL_WINDOW_SEMANTICS,
        speed_scale=speed,
        gripper_speed_scale=gripper_speed,
        speed_presets=presets_within(SPEED_PRESETS, speed),
        gripper_speed_presets=presets_within(GRIPPER_SPEED_PRESETS, gripper_speed),
        tolerance_presets=presets,
        default_tolerance_preset="normal",
        default_tolerance=presets["normal"],
        max_position_tolerance_m=t["max_position_tolerance_m"],
        max_orientation_tolerance_rad=t["max_orientation_tolerance_rad"],
        stall_guard_presets_m=stall_guard_presets(t),
        tracking_divergence_range_m=(t["stall_guard_min_divergence_m"], t["stall_guard_max_divergence_m"]),
        clock="simulated_steps",
        control_hz=control_hz,
        step_domain="adapter_control_step",
        step_label="native step",
        per_request_step_limit=(
            math.ceil(ROBODOJO_REQUEST_DURATION_LIMIT_S * control_hz) if binding is not None else None
        ),
        default_action_timeout_s=X5_DEFAULT_ACTION_TIMEOUT_S,
        default_wait_timeout_s=X5_DEFAULT_WAIT_TIMEOUT_S,
        max_timeout_s=X5_MAX_TIMEOUT_S,
        cameras=(X5_OVERVIEW_CAMERA, *(camera for _, camera in X5_WRIST_CAMERAS)),
        overview_camera=X5_OVERVIEW_CAMERA,
        wrist_cameras=FrozenDict(X5_WRIST_CAMERAS),
        camera_examples=X5_CAMERA_EXAMPLES,
        support_surface_z_m=roboprobe_pose.TABLE_SURFACE_Z,
        handoff=True,
        home_check=HomeCheckProfile("measured-bimanual-link6-home-v1", ARX_X5.frame_id, ARX_X5.tcp_config_id, arms),
        policy_step=True,
    )


@functools.lru_cache(maxsize=1)
def arx_x5_chain() -> KinematicChainSpec:
    """Return the canonical 6-DoF ``KinematicChainSpec`` of one ARX-X5 arm with real PhysX planning limits."""
    from ...model.kinematics import chain_from_manifest

    kin = physical_facts("arx_x5")["kinematics"]
    arm_names = tuple(kin["arm_joint_order"])
    joints_by_name = {j["name"]: j for j in kin["joints"]}
    live_bounds = [
        (float(joints_by_name[n]["declared_limits"]["lower"]), float(joints_by_name[n]["declared_limits"]["upper"]))
        for n in arm_names
    ]
    tight = intersect_joint_limits(live_bounds, arm_names, arx_x5_planning_joint_limits_rad())
    return chain_from_manifest(
        {"base_link": "base_link", "joints": kin["joints"]},
        joint_names=arm_names,
        tip_link=kin["end_effector_link"],
        base_link="base_link",
        joint_limits={name: tuple(bounds) for name, bounds in zip(arm_names, tight)},
    )


@functools.lru_cache(maxsize=1)
def arx_x5_default_mounts() -> dict[str, "object"]:
    """Return ``{arm: 4x4 T_world_base}`` nominal dual-arm mounts from ``arx_x5/physical.json`` (``m``)."""
    import numpy as np
    from ...model.kinematics import quat_wxyz_to_matrix

    mounts = {}
    for item in physical_facts("arx_x5")["kinematics"]["default_mounts"]:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = quat_wxyz_to_matrix(item["quaternion_wxyz"])
        tf[:3, 3] = [float(v) for v in item["position_environment_m"]]
        mounts[str(item["arm"])] = tf
    return mounts


@functools.lru_cache(maxsize=1)
def arx_x5_spec():
    """Return the canonical intrinsic ``EmbodimentSpec`` for dual-arm 6-DoF ``arx-x5``."""
    from ....core.specs.embodiment_spec import (
        ContactSectionSpec,
        EmbodimentSpec,
        EndEffectorSpec as CoreEndEffectorSpec,
        KinematicChainSpec as CoreKinematicChainSpec,
        PrimitiveBoxLocal,
        ToolFrameBasis,
    )
    from . import grasp_contact

    defaults = arx_x5_defaults()
    t = defaults["thresholds"]
    facts = physical_facts("arx_x5")
    kin = facts["kinematics"]
    harness = facts["control"]["default_harness"]
    joints = {joint["name"]: joint for joint in kin["joints"]}
    arm_names = tuple(kin["arm_joint_order"])
    jaw_names = tuple(kin["gripper_joint_order"])
    low_scale, high_scale = harness["speed_scale_range"]

    tool_basis = ToolFrameBasis(
        tcp_link=str(kin["end_effector_link"]),
        tcp_config_id=ARX_X5.tcp_config_id,
        approach_axis_local=(1.0, 0.0, 0.0),
        closing_axis_local=(0.0, 1.0, 0.0),
        rotational_symmetry_order=2,
        grasp_point_offset_m=0.1501,
    )
    contact_sections = ContactSectionSpec(
        default_region="pad_center",
        presets_m=tuple((k, float(v)) for k, v in grasp_contact.CONTACT_DEPTH_PRESETS_M.items()),
        min_depth_m=float(grasp_contact.MIN_CONTACT_DEPTH_M),
        max_depth_m=float(grasp_contact.MAX_CONTACT_DEPTH_M),
        fingertip_protrusion_beyond_pad_m=float(-grasp_contact.CONTACT_DEPTH_PRESETS_M["fingertip"]),
    )
    collision_boxes = (
        PrimitiveBoxLocal(
            name="x5_palm",
            role="palm",
            center_at_zero_aperture_m=(0.044, 0.0, 0.0),
            extents_xyz_m=(0.088, 0.072, 0.044),
            aperture_shift_coeff=(0.0, 0.0, 0.0),
        ),
        PrimitiveBoxLocal(
            name="x5_finger_left",
            role="finger_left",
            center_at_zero_aperture_m=(0.122, 0.008, 0.0),
            extents_xyz_m=(0.071, 0.016, 0.022),
            aperture_shift_coeff=(0.0, 0.5, 0.0),
        ),
        PrimitiveBoxLocal(
            name="x5_finger_right",
            role="finger_right",
            center_at_zero_aperture_m=(0.122, -0.008, 0.0),
            extents_xyz_m=(0.071, 0.016, 0.022),
            aperture_shift_coeff=(0.0, -0.5, 0.0),
        ),
        PrimitiveBoxLocal(
            name="x5_wrist_camera",
            role="camera_mount",
            center_at_zero_aperture_m=(0.068, 0.0, 0.045),
            extents_xyz_m=(0.045, 0.036, 0.042),
            aperture_shift_coeff=(0.0, 0.0, 0.0),
        ),
    )
    ee_spec = CoreEndEffectorSpec(
        ee_id="arx-x5-parallel-jaw",
        kind="parallel_jaw_symmetric",
        tool_basis=tool_basis,
        actuator_joint_names=jaw_names,
        grasp_reference_mode="tcp_offset",
        empty_close_aperture_m=0.0,
        full_open_aperture_m=float(t["max_gripper_aperture_m"]),
        actuator_closed_rad_or_m=(0.0, 0.0),
        actuator_open_rad_or_m=(0.044, 0.044),
        contact_sections=contact_sections,
        grip_guard_margins_m=tuple(
            (str(k), (None if v[0] is None else float(v[0]), None if v[1] is None else float(v[1])))
            for k, v in grip_guard_preset_margins(t).items()
        ),
        collision_boxes_local=collision_boxes,
        gripper_exclusion_links=("link6", "link7", "link8", "camera_base", "camera"),
    )

    raw_bounds = [
        (float(joints[name]["declared_limits"]["lower"]), float(joints[name]["declared_limits"]["upper"]))
        for name in arm_names
    ]
    tight_bounds = intersect_joint_limits(raw_bounds, arm_names, arx_x5_planning_joint_limits_rad())
    lower_rad = tuple(bounds[0] for bounds in tight_bounds)
    upper_rad = tuple(bounds[1] for bounds in tight_bounds)
    vel_rad_s = tuple(float(joints[name]["declared_limits"]["velocity"]) for name in arm_names)
    col_links = ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "link7", "link8", "camera_base", "camera")
    chains = tuple(
        CoreKinematicChainSpec(
            chain_id=str(mount["arm"]),
            arm_joint_names=arm_names,
            continuous_roll_joint_indices=(),
            home_q_rad=(0.0,) * len(arm_names),
            joint_lower_rad=lower_rad,
            joint_upper_rad=upper_rad,
            velocity_limit_rad_s=vel_rad_s,
            end_effector=ee_spec,
            collision_links=col_links,
        )
        for mount in kin["default_mounts"]
    )
    tol_presets = tolerance_presets(t, upward_dz_m=defaults["preset_upward_dz_m"])
    return EmbodimentSpec(
        robot_model_id=ARX_X5.robot_model_id,
        display_name="ARX-X5",
        urdf_package_dir="arx_x5",
        urdf_archive_member="X5A.urdf",
        base_mobility="fixed",
        chains=chains,
        max_simultaneous_chains=len(chains),
        pose_input_forms=frozenset({"tcp_quaternion", "cartesian_quat", "grasp_angles", "joint_rad"}),
        speed_scale_bounds=(float(low_scale), float(high_scale), 1.0),
        gripper_speed_scale_bounds=(float(X5_GRIPPER_SPEED_SCALE[0]), float(X5_GRIPPER_SPEED_SCALE[1]), 1.0),
        tolerance_presets=tuple(
            (name, (float(val.position_m), float(val.orientation_rad), val.max_upward_dz_m))
            for name, val in tol_presets.items()
        ),
        default_tolerance_preset="normal",
        max_position_tolerance_m=float(t["max_position_tolerance_m"]),
        max_orientation_tolerance_rad=float(t["max_orientation_tolerance_rad"]),
        stall_guard_presets_m=tuple(
            (name, None if val is None else float(val))
            for name, val in stall_guard_presets(t).items()
        ),
        tracking_divergence_range_m=(
            float(t["stall_guard_min_divergence_m"]),
            float(t["stall_guard_max_divergence_m"]),
        ),
        default_motion_thresholds=tuple((str(k), float(v)) for k, v in t.items()),
    )


@functools.lru_cache(maxsize=None)
def _default_profile() -> EmbodimentProfile:
    return arx_x5_profile()


register_v1_record_upward_dz_defaults(ARX_X5.robot_model_id, arx_x5_defaults()["preset_upward_dz_m"])
register_embodiment_profile(ARX_X5.robot_model_id, _default_profile, is_fallback=True)
register_embodiment_spec(ARX_X5.robot_model_id, arx_x5_spec)
register_default_embodiment(_default_profile, robot_model_id=ARX_X5.robot_model_id)
