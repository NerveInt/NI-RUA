"""Gripper contact-section offsets for RoboTwin 2.0 ``aloha-agilex`` (``gripper_bias = 0.12 m``)."""
from __future__ import annotations

GRASP_POINT_OFFSET_M = 0.12
MIN_CONTACT_DEPTH_M = -0.0075
MAX_CONTACT_DEPTH_M = 0.035

CONTACT_DEPTH_PRESETS_M: dict[str, float] = {
    "pad_center": 0.0,
    "finger_middle": 0.025,
    "fingertip": -0.0075,
}


def contact_offset_m(region: str = "pad_center", depth_m: float | None = None) -> float:
    """Return local ``+X`` offset from ``fl_link6``/``fr_link6`` to the selected grasp contact point."""
    if depth_m is not None:
        return GRASP_POINT_OFFSET_M - float(depth_m)
    if region not in CONTACT_DEPTH_PRESETS_M:
        raise ValueError(f"unsupported_contact_region:{region}")
    return GRASP_POINT_OFFSET_M - CONTACT_DEPTH_PRESETS_M[region]


def contact_capabilities() -> dict[str, object]:
    return {
        "default_region": "pad_center",
        "regions_m": {k: round(GRASP_POINT_OFFSET_M - v, 6) for k, v in CONTACT_DEPTH_PRESETS_M.items()},
        "depth_bounds_m": [MIN_CONTACT_DEPTH_M, MAX_CONTACT_DEPTH_M],
    }
