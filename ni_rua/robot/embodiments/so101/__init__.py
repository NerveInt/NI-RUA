"""SO-101 embodiment package: 5-DoF kinematics, swinging-jaw CAD geometry, and scoped TCP hook registration."""
from __future__ import annotations

import importlib
from types import SimpleNamespace

from .profile import (
    ARM_JOINTS,
    BASE_LINK,
    GRIPPER_JOINT,
    SO101,
    TCP_LINK,
    WRIST_CAMERA_PARENT_LINK,
    _default_so101_profile,
    fk,
    fk_all,
    ik,
    ik_position_priority,
    joint_limits_rad,
    load_model,
    so101_chain,
    so101_spec,
)


def _register_so101_end_effector() -> None:
    from ...model.end_effectors import register_packaged_tcp, register_tcp_grasp_reference
    from ..arx_x5.profile import physical_facts

    class _LazySO101Hook:
        """Defers CAD STL parsing until SO-101's jaw reference is queried."""

        def locate(self, gripper, origin, rotation, jaw_rad=None):
            from .gripper_cad import SO101JawFingertipHook

            return SO101JawFingertipHook().locate(gripper, origin, rotation, jaw_rad=jaw_rad)

        def aperture_m(self, gripper, jaw_rad):
            from .gripper_cad import SO101JawFingertipHook

            return SO101JawFingertipHook().aperture_m(gripper, jaw_rad)

    hook = _LazySO101Hook()
    register_tcp_grasp_reference(SO101.tcp_config_id, hook, legacy_kind="jaw_fingertip_midpoint")
    register_packaged_tcp(
        SO101.tcp_config_id,
        lambda: (
            SimpleNamespace(grasp_reference="jaw_fingertip_midpoint", tcp_config_id=SO101.tcp_config_id),
            physical_facts("so101")["kinematics"]["gripper_joint_order"][0],
        ),
    )


_register_so101_end_effector()


def so101_profile(deployment=None):
    """Build the resolved ``EmbodimentProfile`` for a validated SO-101 deployment mapping (or default example)."""
    if deployment is None:
        return _default_so101_profile()
    from ...backends.so101.deployment import embodiment_profile

    return embodiment_profile(deployment)


__all__ = [
    "ARM_JOINTS",
    "BASE_LINK",
    "GRIPPER_JOINT",
    "SO101",
    "TCP_LINK",
    "WRIST_CAMERA_PARENT_LINK",
    "fk",
    "fk_all",
    "ik",
    "ik_position_priority",
    "joint_limits_rad",
    "load_model",
    "so101_chain",
    "so101_profile",
    "so101_spec",
]


def __getattr__(name: str):
    if name == "gravity":
        return importlib.import_module(".gravity", __name__)
    if name == "SO101_PROFILE":
        return _default_so101_profile()
    if name == "SO101_SPEC":
        return so101_spec()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
