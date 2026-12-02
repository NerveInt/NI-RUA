"""RoboTwin 2.0 ALOHA-AgileX dual-arm 6-DoF embodiment profile, spec, and kinematic helpers."""
from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

from ....core.embodiment import (
    ArmProfile,
    EmbodimentProfile,
    EndEffectorSpec,
    FrozenDict,
    GRIPPER_SPEED_PRESETS,
    GripperProfile,
    HomeCheckProfile,
    KinematicGroupSpec,
    LinkSegment,
    MAX_BATCH_STAGES,
    MAX_STAGES_PER_ARM,
    RobotDescription,
    SPEED_PRESETS,
    SUPPORT_TAGS,
    ScaleRange,
    grip_guard_preset_margins,
    presets_within,
    register_embodiment_profile,
    register_embodiment_spec,
    register_v1_record_upward_dz_defaults,
    stall_guard_presets,
    tolerance_presets,
)

if TYPE_CHECKING:
    from ...model.kinematics import KinematicChainSpec

_DATA_ROOT = Path(__file__).resolve().parents[2] / "model" / "robot_information_data"

ROBOTWIN_ALOHA_AGILEX = RobotDescription(
    robot_model_id="robotwin-aloha-agilex",
    frame_id="world",
    tcp_config_id="robotwin-aloha-agilex-link6-v1",
)

ARMS = ("left", "right")
LEFT_ARM_JOINTS = ("fl_joint1", "fl_joint2", "fl_joint3", "fl_joint4", "fl_joint5", "fl_joint6")
RIGHT_ARM_JOINTS = ("fr_joint1", "fr_joint2", "fr_joint3", "fr_joint4", "fr_joint5", "fr_joint6")
ARM_JOINTS_BY_ARM = FrozenDict({"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS})
LEFT_GRIPPER_JOINTS = ("fl_joint7", "fl_joint8")
RIGHT_GRIPPER_JOINTS = ("fr_joint7", "fr_joint8")
GRIPPER_JOINTS_BY_ARM = FrozenDict({"left": LEFT_GRIPPER_JOINTS, "right": RIGHT_GRIPPER_JOINTS})
LEFT_BASE_LINK = "fl_base_link"
RIGHT_BASE_LINK = "fr_base_link"
BASE_LINKS_BY_ARM = FrozenDict({"left": LEFT_BASE_LINK, "right": RIGHT_BASE_LINK})
LEFT_TCP_LINK = "fl_link6"
RIGHT_TCP_LINK = "fr_link6"
TCP_LINKS_BY_ARM = FrozenDict({"left": LEFT_TCP_LINK, "right": RIGHT_TCP_LINK})

ROBOTWIN_REQUEST_DURATION_LIMIT_S = 10.0
ROBOTWIN_DEFAULT_ACTION_TIMEOUT_S = 120.0
ROBOTWIN_DEFAULT_WAIT_TIMEOUT_S = 30.0
ROBOTWIN_MAX_TIMEOUT_S = 300.0
ROBOTWIN_GRIPPER_SPEED_SCALE = (0.25, 1.0)
ROBOTWIN_OVERVIEW_CAMERA = "head_camera"
ROBOTWIN_WRIST_CAMERAS = (("left", "left_camera"), ("right", "right_camera"))
ROBOTWIN_CAMERA_EXAMPLES = ("head_camera", "left_camera", "right_camera")
ROBOTWIN_MASK_REACH_M = 0.16
ROBOTWIN_LIMITS_PROFILES = ("robotwin-native-v1", "simulation-slow-v1")
ROBOTWIN_STALL_GUARD_SEMANTICS = (
    "stops at first support/object contact when horizontal (dx, dy) is within tolerance and "
    "holds the contact pose so attached gripper stages execute"
)
ROBOTWIN_VERTICAL_WINDOW_SEMANTICS = (
    'Move only: optional upward +Z compliance window in metres [0, 0.15] when horizontal (dx, dy) and orientation '
    'are within tolerance and measured Z rests above target (+dz_m <= max_upward_dz_m). Defaults when omitted: '
    '0.040 m when tolerance_preset="compliant"/"seating", max(position_tolerance_m, 0.040 m) when '
    'stall_guard_preset="contact_stop", and 0 m on all other moves.'
)
ROBOTWIN_SUPPORTS = frozenset(SUPPORT_TAGS) - {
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
ROBOTWIN_FEEDBACK_UNSUPPORTED = frozenset({"dual_arm", "gripper_motion"})
ROBOTWIN_CAPSULE_RADII_M = (0.035, 0.032, 0.034, 0.029, 0.036, 0.020)


@functools.lru_cache(maxsize=None)
def robotwin_aloha_facts() -> dict:
    """Packaged ``robot_information_data/robotwin_aloha_agilex/physical.json`` (read-only)."""
    return json.loads((_DATA_ROOT / "robotwin_aloha_agilex" / "physical.json").read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def robotwin_aloha_defaults() -> dict:
    """Packaged ``robotwin_aloha_agilex/defaults.json`` (read-only)."""
    return json.loads((Path(__file__).resolve().parent / "defaults.json").read_text(encoding="utf-8"))


def _make_gripper_profile(
    *,
    arm: str,
    tcp_link: str,
    jaw_names: tuple[str, ...],
    joints: dict,
    kinematics: dict,
    thresholds: dict,
) -> GripperProfile:
    from . import grasp_contact, pose_convention

    return GripperProfile(
        empty_close_aperture_m=float(sum(joints[name]["declared_limits"]["lower"] for name in jaw_names)),
        full_open_aperture_m=float(thresholds["max_gripper_aperture_m"]),
        full_open_source=f"run threshold max_gripper_aperture_m (RoboTwin ALOHA-AgileX {arm} finger travel)",
        preset_margins_m=grip_guard_preset_margins(thresholds),
        aperture_reading=(
            "measured sum of symmetric prismatic finger joint displacements (0..0.04765 m per finger, "
            "total ~0.0953 m at full open; 0.0 m at full close)"
        ),
        fingertip_beyond_reference_m=-grasp_contact.CONTACT_DEPTH_PRESETS_M["fingertip"],
        grasp_reference="tcp_offset",
        grasp_reference_offset_m=pose_convention.GRASP_POINT_OFFSET_M,
        approach_axis_local=tuple(float(v) for v in kinematics["pose_interface"]["tool_axis_link6"]),
        jaw_opening_axis_local=tuple(float(v) for v in joints[jaw_names[0]]["axis"]),
        mask_segment=LinkSegment(
            tcp_link,
            tuple(float(v) for v in kinematics["pose_interface"]["tool_axis_link6"]),
            ROBOTWIN_MASK_REACH_M,
        ),
        contact_sections=FrozenDict(grasp_contact.CONTACT_DEPTH_PRESETS_M),
    )


def robotwin_aloha_agilex_profile(
    *,
    thresholds=None,
    motion_execution_mode: str = "resampled",
) -> EmbodimentProfile:
    """Build the RoboTwin 2.0 ALOHA-AgileX ``EmbodimentProfile`` (v2 dual-arm schema)."""
    from ....core.config import motion_thresholds
    from . import pose_convention

    if motion_execution_mode not in ("resampled", "feedback"):
        raise ValueError("invalid_motion_execution_mode")
    defaults = robotwin_aloha_defaults()
    t = motion_thresholds(thresholds, base_thresholds=defaults["thresholds"])
    facts = robotwin_aloha_facts()
    kinematics, harness = facts["kinematics"], facts["control"]["default_harness"]
    joints = {joint["name"]: joint for joint in kinematics["joints"]}
    feedback = motion_execution_mode == "feedback"
    control_hz = float(harness["native_control_hz"])
    low, high = harness["speed_scale_range"]
    speed = ScaleRange(float(low), float(high), 1.0)
    gripper_speed = ScaleRange(*ROBOTWIN_GRIPPER_SPEED_SCALE, 1.0)
    presets = tolerance_presets(t, upward_dz_m=defaults["preset_upward_dz_m"])
    wrist_map = FrozenDict(ROBOTWIN_WRIST_CAMERAS)

    left_gripper = _make_gripper_profile(
        arm="left",
        tcp_link=LEFT_TCP_LINK,
        jaw_names=LEFT_GRIPPER_JOINTS,
        joints=joints,
        kinematics=kinematics,
        thresholds=t,
    )
    right_gripper = _make_gripper_profile(
        arm="right",
        tcp_link=RIGHT_TCP_LINK,
        jaw_names=RIGHT_GRIPPER_JOINTS,
        joints=joints,
        kinematics=kinematics,
        thresholds=t,
    )
    arm_profiles = FrozenDict({
        "left": ArmProfile(
            arm="left",
            kinematics=KinematicGroupSpec(
                joint_names=LEFT_ARM_JOINTS,
                tip_link=LEFT_TCP_LINK,
                tip_label="fl_link6/flange",
                tcp_config_id=ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
                base_link=LEFT_BASE_LINK,
                rest_posture_rad=(0.0,) * 6,
            ),
            end_effector=EndEffectorSpec(
                jaw_joint_names=LEFT_GRIPPER_JOINTS,
                gripper=left_gripper,
                kind="parallel_jaw",
            ),
            wrist_camera=wrist_map["left"],
        ),
        "right": ArmProfile(
            arm="right",
            kinematics=KinematicGroupSpec(
                joint_names=RIGHT_ARM_JOINTS,
                tip_link=RIGHT_TCP_LINK,
                tip_label="fr_link6/flange",
                tcp_config_id=ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
                base_link=RIGHT_BASE_LINK,
                rest_posture_rad=(0.0,) * 6,
            ),
            end_effector=EndEffectorSpec(
                jaw_joint_names=RIGHT_GRIPPER_JOINTS,
                gripper=right_gripper,
                kind="parallel_jaw",
            ),
            wrist_camera=wrist_map["right"],
        ),
    })

    return EmbodimentProfile(
        robot=ROBOTWIN_ALOHA_AGILEX,
        tcp_link=LEFT_TCP_LINK,
        tcp_label="fl_link6/fr_link6 flange",
        limits_profiles=ROBOTWIN_LIMITS_PROFILES,
        arms=ARMS,
        max_simultaneous_arms=1 if feedback else len(ARMS),
        arm_joint_names=ARM_JOINTS_BY_ARM,
        jaw_joint_names=GRIPPER_JOINTS_BY_ARM,
        stages_per_arm=MAX_STAGES_PER_ARM,
        max_stages=MAX_BATCH_STAGES,
        gripper=left_gripper,
        pose_inputs=frozenset({"tcp_quaternion", "grasp_angles"}),
        supports=ROBOTWIN_SUPPORTS - ROBOTWIN_FEEDBACK_UNSUPPORTED if feedback else ROBOTWIN_SUPPORTS,
        stall_guard_semantics=ROBOTWIN_STALL_GUARD_SEMANTICS,
        vertical_window_semantics=ROBOTWIN_VERTICAL_WINDOW_SEMANTICS,
        speed_scale=speed,
        gripper_speed_scale=gripper_speed,
        speed_presets=presets_within(SPEED_PRESETS, speed),
        gripper_speed_presets=presets_within(GRIPPER_SPEED_PRESETS, gripper_speed),
        tolerance_presets=presets,
        default_tolerance_preset="normal",
        default_tolerance=presets["normal"],
        max_position_tolerance_m=float(t["max_position_tolerance_m"]),
        max_orientation_tolerance_rad=float(t["max_orientation_tolerance_rad"]),
        stall_guard_presets_m=stall_guard_presets(t),
        tracking_divergence_range_m=(
            float(t["stall_guard_min_divergence_m"]),
            float(t["stall_guard_max_divergence_m"]),
        ),
        clock="simulated_steps",
        control_hz=control_hz,
        step_domain="robotwin_control_step",
        step_label="native step",
        per_request_step_limit=math.ceil(ROBOTWIN_REQUEST_DURATION_LIMIT_S * control_hz),
        default_action_timeout_s=ROBOTWIN_DEFAULT_ACTION_TIMEOUT_S,
        default_wait_timeout_s=ROBOTWIN_DEFAULT_WAIT_TIMEOUT_S,
        max_timeout_s=ROBOTWIN_MAX_TIMEOUT_S,
        cameras=(ROBOTWIN_OVERVIEW_CAMERA, *(cam for _, cam in ROBOTWIN_WRIST_CAMERAS)),
        overview_camera=ROBOTWIN_OVERVIEW_CAMERA,
        wrist_cameras=wrist_map,
        camera_examples=ROBOTWIN_CAMERA_EXAMPLES,
        support_surface_z_m=pose_convention.TABLE_SURFACE_Z,
        handoff=True,
        home_check=HomeCheckProfile(
            "measured-bimanual-robotwin-aloha-home-v1",
            ROBOTWIN_ALOHA_AGILEX.frame_id,
            ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
            ARMS,
        ),
        policy_step=True,
        arm_profiles=arm_profiles,
    )


@functools.lru_cache(maxsize=1)
def _default_robotwin_profile() -> EmbodimentProfile:
    return robotwin_aloha_agilex_profile()


@functools.lru_cache(maxsize=1)
def robotwin_aloha_agilex_chains() -> dict[str, KinematicChainSpec]:
    """Return ``{"left": chain, "right": chain}`` 6-DoF ``KinematicChainSpec`` from ``physical.json``."""
    from ...model.kinematics import chain_from_manifest

    kin = robotwin_aloha_facts()["kinematics"]
    return {
        arm: chain_from_manifest(
            {"base_link": BASE_LINKS_BY_ARM[arm], "joints": kin["joints"]},
            joint_names=ARM_JOINTS_BY_ARM[arm],
            tip_link=TCP_LINKS_BY_ARM[arm],
            base_link=BASE_LINKS_BY_ARM[arm],
        )
        for arm in ARMS
    }


def robotwin_aloha_agilex_chain(arm: str = "left") -> KinematicChainSpec:
    """Return the 6-DoF ``KinematicChainSpec`` for ``arm`` (``"left"`` or ``"right"``)."""
    chains = robotwin_aloha_agilex_chains()
    if arm not in chains:
        raise ValueError(f"unknown_robotwin_arm:{arm!r}")
    return chains[arm]


@functools.lru_cache(maxsize=1)
def robotwin_aloha_agilex_default_mounts() -> dict[str, "object"]:
    """Return ``{arm: 4x4 T_world_base}`` nominal dual-arm mounts in SAPIEN world frame (``m``)."""
    import numpy as np
    from ...model.kinematics import quat_wxyz_to_matrix

    mounts = {}
    for item in robotwin_aloha_facts()["kinematics"]["default_mounts"]:
        tf = np.eye(4, dtype=np.float64)
        tf[:3, :3] = quat_wxyz_to_matrix(item["quaternion_wxyz"])
        tf[:3, 3] = [float(v) for v in item["position_environment_m"]]
        mounts[str(item["arm"])] = tf
    return mounts


@functools.lru_cache(maxsize=1)
def robotwin_aloha_agilex_spec():
    """Return the canonical intrinsic ``EmbodimentSpec`` for dual-arm 6-DoF ``robotwin-aloha-agilex``."""
    from ....core.config import motion_thresholds
    from ....core.specs.embodiment_spec import (
        ContactSectionSpec,
        EmbodimentSpec,
        EndEffectorSpec as CoreEndEffectorSpec,
        KinematicChainSpec as CoreKinematicChainSpec,
        PrimitiveBoxLocal,
        ToolFrameBasis,
    )
    from . import grasp_contact, pose_convention

    defaults = robotwin_aloha_defaults()
    t = motion_thresholds(None, base_thresholds=defaults["thresholds"])
    facts = robotwin_aloha_facts()
    kin = facts["kinematics"]
    harness = facts["control"]["default_harness"]
    joints = {joint["name"]: joint for joint in kin["joints"]}
    low_scale, high_scale = harness["speed_scale_range"]

    contact_sections = ContactSectionSpec(
        default_region="pad_center",
        presets_m=tuple((k, float(v)) for k, v in grasp_contact.CONTACT_DEPTH_PRESETS_M.items()),
        min_depth_m=float(grasp_contact.MIN_CONTACT_DEPTH_M),
        max_depth_m=float(grasp_contact.MAX_CONTACT_DEPTH_M),
        fingertip_protrusion_beyond_pad_m=float(-grasp_contact.CONTACT_DEPTH_PRESETS_M["fingertip"]),
    )

    def _build_chain(arm: str) -> CoreKinematicChainSpec:
        prefix = "fl" if arm == "left" else "fr"
        cam_link = "left_camera" if arm == "left" else "right_camera"
        arm_names = ARM_JOINTS_BY_ARM[arm]
        jaw_names = GRIPPER_JOINTS_BY_ARM[arm]
        tcp_link = TCP_LINKS_BY_ARM[arm]
        tool_basis = ToolFrameBasis(
            tcp_link=tcp_link,
            tcp_config_id=ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
            approach_axis_local=(1.0, 0.0, 0.0),
            closing_axis_local=(0.0, 1.0, 0.0),
            rotational_symmetry_order=2,
            grasp_point_offset_m=pose_convention.GRASP_POINT_OFFSET_M,
        )
        collision_boxes = (
            PrimitiveBoxLocal(
                name=f"{prefix}_palm",
                role="palm",
                center_at_zero_aperture_m=(0.044, 0.0, 0.0),
                extents_xyz_m=(0.088, 0.072, 0.044),
                aperture_shift_coeff=(0.0, 0.0, 0.0),
            ),
            PrimitiveBoxLocal(
                name=f"{prefix}_finger_left",
                role="finger_left",
                center_at_zero_aperture_m=(0.110, 0.010, 0.0),
                extents_xyz_m=(0.064, 0.016, 0.022),
                aperture_shift_coeff=(0.0, 0.5, 0.0),
            ),
            PrimitiveBoxLocal(
                name=f"{prefix}_finger_right",
                role="finger_right",
                center_at_zero_aperture_m=(0.110, -0.010, 0.0),
                extents_xyz_m=(0.064, 0.016, 0.022),
                aperture_shift_coeff=(0.0, -0.5, 0.0),
            ),
            PrimitiveBoxLocal(
                name=f"{prefix}_wrist_camera",
                role="camera_mount",
                center_at_zero_aperture_m=(0.070, 0.032, 0.065),
                extents_xyz_m=(0.045, 0.036, 0.042),
                aperture_shift_coeff=(0.0, 0.0, 0.0),
            ),
        )
        ee_spec = CoreEndEffectorSpec(
            ee_id=f"robotwin-aloha-{arm}-parallel-jaw",
            kind="parallel_jaw_symmetric",
            tool_basis=tool_basis,
            actuator_joint_names=jaw_names,
            grasp_reference_mode="tcp_offset",
            empty_close_aperture_m=0.0,
            full_open_aperture_m=float(t["max_gripper_aperture_m"]),
            actuator_closed_rad_or_m=(0.0, 0.0),
            actuator_open_rad_or_m=(0.04765, 0.04765),
            contact_sections=contact_sections,
            grip_guard_margins_m=tuple(
                (str(k), (None if v[0] is None else float(v[0]), None if v[1] is None else float(v[1])))
                for k, v in grip_guard_preset_margins(t).items()
            ),
            collision_boxes_local=collision_boxes,
            gripper_exclusion_links=(tcp_link, f"{prefix}_link7", f"{prefix}_link8", cam_link),
        )
        # Clamp declared +/-10 rad URDF bounds to safe ARX-5 kinematic envelope for planning specs.
        lower_rad = tuple(float(joints[name]["declared_limits"]["lower"]) for name in arm_names)
        upper_rad = tuple(float(joints[name]["declared_limits"]["upper"]) for name in arm_names)
        vel_rad_s = tuple(float(joints[name]["declared_limits"]["velocity"]) for name in arm_names)
        col_links = (
            f"{prefix}_base_link",
            f"{prefix}_link1",
            f"{prefix}_link2",
            f"{prefix}_link3",
            f"{prefix}_link4",
            f"{prefix}_link5",
            tcp_link,
            f"{prefix}_link7",
            f"{prefix}_link8",
            cam_link,
        )
        return CoreKinematicChainSpec(
            chain_id=arm,
            arm_joint_names=arm_names,
            continuous_roll_joint_indices=(),
            home_q_rad=(0.0,) * len(arm_names),
            joint_lower_rad=lower_rad,
            joint_upper_rad=upper_rad,
            velocity_limit_rad_s=vel_rad_s,
            end_effector=ee_spec,
            collision_links=col_links,
        )

    chains = tuple(_build_chain(arm) for arm in ARMS)
    tol_presets = tolerance_presets(t, upward_dz_m=defaults["preset_upward_dz_m"])
    return EmbodimentSpec(
        robot_model_id=ROBOTWIN_ALOHA_AGILEX.robot_model_id,
        display_name="RoboTwin ALOHA-AgileX",
        urdf_package_dir="robotwin_aloha_agilex",
        urdf_archive_member="arx5_description_isaac.urdf",
        base_mobility="fixed",
        chains=chains,
        max_simultaneous_chains=len(chains),
        pose_input_forms=frozenset({"tcp_quaternion", "cartesian_quat", "grasp_angles", "joint_rad"}),
        speed_scale_bounds=(float(low_scale), float(high_scale), 1.0),
        gripper_speed_scale_bounds=(float(ROBOTWIN_GRIPPER_SPEED_SCALE[0]), float(ROBOTWIN_GRIPPER_SPEED_SCALE[1]), 1.0),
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


def fk(
    q_arm_rad,
    *,
    arm: str = "left",
    link: str | None = None,
    base_transform=None,
):
    """4x4 ``T_world_link`` (or ``T_base_link`` when ``base_transform`` is identity) for ``arm``."""
    import numpy as np
    from ...model.kinematics import fk_links

    if arm not in ARMS:
        raise ValueError(f"unknown_robotwin_arm:{arm!r}")
    q = np.asarray(q_arm_rad, dtype=np.float64).reshape(-1)
    if q.shape != (6,) or not np.isfinite(q).all():
        raise ValueError("robotwin_aloha_q_must_be_finite_6")
    chain = robotwin_aloha_agilex_chain(arm)
    tcp_link = link or TCP_LINKS_BY_ARM[arm]
    T_world_base = (
        robotwin_aloha_agilex_default_mounts()[arm]
        if base_transform is None
        else np.asarray(base_transform, dtype=np.float64)
    )
    poses = fk_links(chain, q, T_world_base=T_world_base)
    if tcp_link not in poses:
        raise ValueError(f"robotwin_aloha_unknown_link:{tcp_link}")
    return poses[tcp_link]


def ik(
    target_T_world_tcp,
    q_seed_rad,
    *,
    arm: str = "left",
    base_transform=None,
    position_weight: float = 1.0,
    orientation_weight: float = 0.5,
    posture_weight: float = 1e-3,
    max_iterations: int = 200,
    position_tolerance_m: float = 1e-4,
    orientation_tolerance_rad: float = 1e-3,
    restarts: int = 8,
) -> dict:
    """6-DoF posture-regularized damped-LS IK in world frame (or arm base frame when ``base_transform=I``)."""
    import numpy as np
    from ...model.kinematics import IKOptions, IKTarget, solve_ik

    if arm not in ARMS:
        raise ValueError(f"unknown_robotwin_arm:{arm!r}")
    target = np.asarray(target_T_world_tcp, dtype=np.float64)
    if target.shape != (4, 4) or not np.isfinite(target).all():
        raise ValueError("robotwin_aloha_ik_target_must_be_finite_4x4")
    seed = np.asarray(q_seed_rad, dtype=np.float64).reshape(-1)
    if seed.shape != (6,) or not np.isfinite(seed).all():
        raise ValueError("robotwin_aloha_ik_seed_must_be_finite_6")
    T_world_base = (
        robotwin_aloha_agilex_default_mounts()[arm]
        if base_transform is None
        else np.asarray(base_transform, dtype=np.float64)
    )
    T_base_world = np.linalg.inv(T_world_base)
    T_base_tip = T_base_world @ target
    chain = robotwin_aloha_agilex_chain(arm)
    options = IKOptions(
        tasks=("pose", "posture") if posture_weight > 0 else ("pose",),
        position_weight=float(position_weight),
        orientation_weight=float(orientation_weight),
        posture_weight=float(posture_weight),
        max_iterations=int(max_iterations),
        position_tolerance_m=float(position_tolerance_m),
        orientation_tolerance_rad=float(orientation_tolerance_rad),
        restarts=int(restarts),
        damping="adaptive_lm",
    )
    result = solve_ik(chain, IKTarget(T_base_tip=T_base_tip, posture_rad=seed), seed, options).as_dict()
    result["ok"] = bool(result["converged"])
    return result


_ACTIVE_DUAL_ARM_URDF_JOINTS = frozenset({
    "fl_base_joint",
    "fr_base_joint",
    *LEFT_ARM_JOINTS,
    *RIGHT_ARM_JOINTS,
    *LEFT_GRIPPER_JOINTS,
    *RIGHT_GRIPPER_JOINTS,
    "left_camera_joint",
    "right_camera_joint",
})


@functools.lru_cache(maxsize=1)
def _packaged_model() -> dict:
    import tempfile
    import zipfile
    from ...model.robot_model import urdf_manifest

    archive_path = _DATA_ROOT / "robotwin_aloha_agilex" / "geometry_model.zip"
    with zipfile.ZipFile(archive_path) as zf:
        raw_urdf = zf.read("arx5_description_isaac.urdf")
    with tempfile.TemporaryDirectory() as tmp_dir:
        urdf_path = Path(tmp_dir) / "arx5_description_isaac.urdf"
        urdf_path.write_bytes(raw_urdf)
        manifest = urdf_manifest(urdf_path)
    filtered_joints = [j for j in manifest["joints"] if j["name"] in _ACTIVE_DUAL_ARM_URDF_JOINTS]
    manifest["joints"] = filtered_joints
    manifest["allow_partial_branches"] = True
    return manifest


def load_model(urdf_path: str | Path | None = None) -> dict:
    """Return ``urdf_manifest()`` of RoboTwin ALOHA-AgileX (filtered to active dual-arm chains)."""
    from copy import deepcopy
    from ...model.robot_model import urdf_manifest

    if urdf_path is not None:
        manifest = urdf_manifest(urdf_path)
        manifest["joints"] = [j for j in manifest["joints"] if j["name"] in _ACTIVE_DUAL_ARM_URDF_JOINTS]
        manifest["allow_partial_branches"] = True
        return manifest
    return deepcopy(_packaged_model())


def joint_limits_rad(arm: str | None = None) -> dict[str, tuple[float, float]]:
    """Return ``{joint_name: (lower_rad, upper_rad)}`` for both arms (or a specific arm)."""
    joints = {j["name"]: j for j in robotwin_aloha_facts()["kinematics"]["joints"]}
    if arm is not None:
        if arm not in ARMS:
            raise ValueError(f"unknown_robotwin_arm:{arm!r}")
        names = ARM_JOINTS_BY_ARM[arm]
    else:
        names = (*LEFT_ARM_JOINTS, *RIGHT_ARM_JOINTS)
    return {
        name: (float(joints[name]["declared_limits"]["lower"]), float(joints[name]["declared_limits"]["upper"]))
        for name in names
    }


register_v1_record_upward_dz_defaults(
    ROBOTWIN_ALOHA_AGILEX.robot_model_id,
    robotwin_aloha_defaults()["preset_upward_dz_m"],
)
register_embodiment_profile(ROBOTWIN_ALOHA_AGILEX.robot_model_id, _default_robotwin_profile)
register_embodiment_spec(ROBOTWIN_ALOHA_AGILEX.robot_model_id, robotwin_aloha_agilex_spec)
