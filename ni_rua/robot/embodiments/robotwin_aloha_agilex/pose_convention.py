"""Table surface height, arm mounts, and grasp-pose angle convention for RoboTwin 2.0 ``aloha-agilex``."""
from __future__ import annotations

from ...model.roboprobe_pose import *  # noqa: F401,F403

ARM_BASE_ORIGIN: dict[str, tuple[float, float, float]] = {
    "left": (-0.297, -0.4195, 0.782),
    "right": (0.3063, -0.4185, 0.781),
}
TABLE_SURFACE_Z: float = 0.74
GRASP_POINT_OFFSET_M: float = 0.12
