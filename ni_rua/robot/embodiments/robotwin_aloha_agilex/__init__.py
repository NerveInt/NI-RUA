"""RoboTwin 2.0 ALOHA-AgileX dual-arm embodiment package."""
from .profile import (
    ARM_JOINTS_BY_ARM,
    ARMS,
    BASE_LINKS_BY_ARM,
    GRIPPER_JOINTS_BY_ARM,
    LEFT_ARM_JOINTS,
    LEFT_BASE_LINK,
    LEFT_GRIPPER_JOINTS,
    LEFT_TCP_LINK,
    RIGHT_ARM_JOINTS,
    RIGHT_BASE_LINK,
    RIGHT_GRIPPER_JOINTS,
    RIGHT_TCP_LINK,
    ROBOTWIN_ALOHA_AGILEX,
    ROBOTWIN_CAMERA_EXAMPLES,
    ROBOTWIN_CAPSULE_RADII_M,
    ROBOTWIN_DEFAULT_ACTION_TIMEOUT_S,
    ROBOTWIN_DEFAULT_WAIT_TIMEOUT_S,
    ROBOTWIN_FEEDBACK_UNSUPPORTED,
    ROBOTWIN_GRIPPER_SPEED_SCALE,
    ROBOTWIN_LIMITS_PROFILES,
    ROBOTWIN_MASK_REACH_M,
    ROBOTWIN_MAX_TIMEOUT_S,
    ROBOTWIN_OVERVIEW_CAMERA,
    ROBOTWIN_REQUEST_DURATION_LIMIT_S,
    ROBOTWIN_STALL_GUARD_SEMANTICS,
    ROBOTWIN_SUPPORTS,
    ROBOTWIN_VERTICAL_WINDOW_SEMANTICS,
    ROBOTWIN_WRIST_CAMERAS,
    TCP_LINKS_BY_ARM,
    _default_robotwin_profile,
    fk,
    ik,
    joint_limits_rad,
    load_model,
    robotwin_aloha_agilex_chain,
    robotwin_aloha_agilex_chains,
    robotwin_aloha_agilex_default_mounts,
    robotwin_aloha_agilex_profile,
    robotwin_aloha_agilex_spec,
    robotwin_aloha_defaults,
    robotwin_aloha_facts,
)


def _register_robotwin_aloha_end_effector() -> None:
    from ...model.end_effectors import register_packaged_tcp

    register_packaged_tcp(
        ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
        lambda: (_default_robotwin_profile().gripper, None),
    )


_register_robotwin_aloha_end_effector()


def __getattr__(name: str):
    if name == "ROBOTWIN_ALOHA_AGILEX_PROFILE":
        return _default_robotwin_profile()
    if name == "ROBOTWIN_ALOHA_AGILEX_SPEC":
        return robotwin_aloha_agilex_spec()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ARMS",
    "ARM_JOINTS_BY_ARM",
    "BASE_LINKS_BY_ARM",
    "GRIPPER_JOINTS_BY_ARM",
    "LEFT_ARM_JOINTS",
    "LEFT_BASE_LINK",
    "LEFT_GRIPPER_JOINTS",
    "LEFT_TCP_LINK",
    "RIGHT_ARM_JOINTS",
    "RIGHT_BASE_LINK",
    "RIGHT_GRIPPER_JOINTS",
    "RIGHT_TCP_LINK",
    "ROBOTWIN_ALOHA_AGILEX",
    "ROBOTWIN_CAMERA_EXAMPLES",
    "ROBOTWIN_CAPSULE_RADII_M",
    "ROBOTWIN_DEFAULT_ACTION_TIMEOUT_S",
    "ROBOTWIN_DEFAULT_WAIT_TIMEOUT_S",
    "ROBOTWIN_FEEDBACK_UNSUPPORTED",
    "ROBOTWIN_GRIPPER_SPEED_SCALE",
    "ROBOTWIN_LIMITS_PROFILES",
    "ROBOTWIN_MASK_REACH_M",
    "ROBOTWIN_MAX_TIMEOUT_S",
    "ROBOTWIN_OVERVIEW_CAMERA",
    "ROBOTWIN_REQUEST_DURATION_LIMIT_S",
    "ROBOTWIN_STALL_GUARD_SEMANTICS",
    "ROBOTWIN_SUPPORTS",
    "ROBOTWIN_VERTICAL_WINDOW_SEMANTICS",
    "ROBOTWIN_WRIST_CAMERAS",
    "TCP_LINKS_BY_ARM",
    "fk",
    "ik",
    "joint_limits_rad",
    "load_model",
    "robotwin_aloha_agilex_chain",
    "robotwin_aloha_agilex_chains",
    "robotwin_aloha_agilex_default_mounts",
    "robotwin_aloha_agilex_profile",
    "robotwin_aloha_agilex_spec",
    "robotwin_aloha_defaults",
    "robotwin_aloha_facts",
]
