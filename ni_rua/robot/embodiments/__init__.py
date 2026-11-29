"""Per-robot embodiment packages (1 self-contained package per robot arm model)."""
from __future__ import annotations

from . import arx_x5, libero_franka_panda, so101
from .arx_x5 import (
    ARX_X5,
    RoboDojoRobotBinding,
    arx_x5_chain,
    arx_x5_default_mounts,
    arx_x5_profile,
    arx_x5_spec,
    get_robodojo_robot,
    physical_facts,
)
from .libero_franka_panda import (
    LIBERO_FRANKA_PANDA,
    libero_franka_panda_profile,
    libero_franka_panda_spec,
    panda_chain,
)
from .so101 import SO101, so101_profile, so101_spec


def resolve_embodiment_spec(robot_model_id: str):
    """Look up any registered ``EmbodimentSpec`` strictly by ``robot_model_id``."""
    from ...core.embodiment import get_embodiment_spec

    return get_embodiment_spec(robot_model_id)


def __getattr__(name: str):
    if name == "ARX_X5_PROFILE":
        return arx_x5.ARX_X5_PROFILE
    if name == "ARX_X5_SPEC":
        return arx_x5.ARX_X5_SPEC
    if name == "LIBERO_FRANKA_PANDA_PROFILE":
        return libero_franka_panda.LIBERO_FRANKA_PANDA_PROFILE
    if name == "LIBERO_FRANKA_PANDA_SPEC":
        return libero_franka_panda.LIBERO_FRANKA_PANDA_SPEC
    if name == "SO101_PROFILE":
        return so101.SO101_PROFILE
    if name == "SO101_SPEC":
        return so101.SO101_SPEC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ARX_X5",
    "LIBERO_FRANKA_PANDA",
    "RoboDojoRobotBinding",
    "SO101",
    "arx_x5",
    "arx_x5_chain",
    "arx_x5_default_mounts",
    "arx_x5_profile",
    "arx_x5_spec",
    "get_robodojo_robot",
    "libero_franka_panda",
    "libero_franka_panda_profile",
    "libero_franka_panda_spec",
    "panda_chain",
    "physical_facts",
    "resolve_embodiment_spec",
    "so101",
    "so101_profile",
    "so101_spec",
]
