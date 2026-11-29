"""Runtime session obstacle registry binding ``pose_skill.attached_table`` into pure ``scene_obstacles`` math."""
from __future__ import annotations

from copy import deepcopy
import math

from ...core.episode_state import StateSlot
from ...perception.external import pose_skill as _pose_skill
from ...robot.motion.scene_obstacles import (
    CLEARANCE_PRESETS,
    DEFAULT_CLEARANCE_HEIGHT_M,
    DEFAULT_TARGET_EXEMPTION_RADIUS_M,
    MAX_PERSISTENT_OBSTACLES,
    OBSTACLE_CLEARANCE_FIELDS,
    STAGE_CLEARANCE_FIELDS,
    TARGET_EXEMPTION_PRESETS,
    merge_and_persist_obstacles as _merge_and_persist_obstacles,
    obstacles_from_object_table as _obstacles_from_object_table,
    record_placed_obstacles,
    resolve_stage_clearance,
    resolve_target_exemption_radius,
)

PERSISTENT_OBSTACLES_SLOT: StateSlot[dict] = StateSlot("persistent_obstacles", dict, scope="episode")
_UNSET = object()


def obstacles_from_object_table(
    harness,
    observation_id,
    object_ids=None,
    *,
    min_height_above_table_m=0.020,
    object_table=_UNSET,
    report=None,
):
    """Convert cached 3D ``object_table`` rows attached to ``observation_id`` into world-frame AABB obstacles (``m``)."""
    resolver = (lambda _h, _oid: object_table) if object_table is not _UNSET else _pose_skill.attached_table
    return _obstacles_from_object_table(
        harness,
        observation_id,
        object_ids=object_ids,
        min_height_above_table_m=min_height_above_table_m,
        table_resolver=resolver,
        report=report,
    )


def _extract_stage_grasp_xyz(stage) -> tuple[float, float, float] | None:
    """Extract 3D target `(tx, ty, tz)` from a raw or compiled move stage when present."""
    if not isinstance(stage, dict) or stage.get("kind") != "move":
        return None
    for key in ("grasp_position_m", "position_m", "grasp_centre_m"):
        pos = stage.get(key)
        if isinstance(pos, (list, tuple)) and len(pos) == 3 and all(isinstance(v, (int, float)) for v in pos):
            return float(pos[0]), float(pos[1]), float(pos[2])
    gp = stage.get("grasp_pose") or (stage.get("action") or {}).get("input_grasp_pose")
    if isinstance(gp, dict) and isinstance(gp.get("position_m"), (list, tuple)) and len(gp["position_m"]) == 3:
        pos = gp["position_m"]
        return float(pos[0]), float(pos[1]), float(pos[2])
    return None


def merge_and_persist_obstacles(harness, args, compiled_stages=None, *, object_table=_UNSET, report=None):
    """Manage per-episode persistent obstacles and merge ``obstacle_object_ids`` with 3D vertical exemption gating."""
    resolver = (lambda _h, _oid: object_table) if object_table is not _UNSET else _pose_skill.attached_table
    reg_before = dict(getattr(harness, "_persistent_obstacles", None) or {})
    merged_args = _merge_and_persist_obstacles(
        harness,
        args,
        compiled_stages=compiled_stages,
        table_resolver=resolver,
        report=report,
    )
    policy = args.get("obstacle_policy", "persist")
    if policy == "clear":
        return merged_args
    exemption_r = resolve_target_exemption_radius(args)
    if exemption_r <= 0.0:
        return merged_args
    stages = args.get("stages") or compiled_stages or []
    target_xyzs = [xyz for s in stages if (xyz := _extract_stage_grasp_xyz(s)) is not None]
    if not target_xyzs:
        return merged_args
    active_reg = dict(getattr(harness, "_persistent_obstacles", None) or reg_before)
    ignored = set(args.get("ignore_obstacle_ids") or [])
    existing_boxes = list(merged_args.get("obstacles") or [])
    existing_ids = {b.get("id") for b in existing_boxes if isinstance(b, dict)}
    z_margin_lo = max(exemption_r, 0.08)
    z_margin_hi = max(exemption_r, 0.12)
    restored = []
    for k, box in active_reg.items():
        if k in existing_ids or k in ignored or not isinstance(box, dict):
            continue
        is_auto = str(k).startswith("placed_") or str(k).startswith("vggt_auto_")
        if not is_auto:
            continue
        low, high = box.get("min_m", [0.0, 0.0, 0.0]), box.get("max_m", [0.0, 0.0, 0.0])
        if len(low) != 3 or len(high) != 3:
            continue
        # Restore auto-obstacles that only overlapped in 2D XY while separated in 3D Z (multi-tier shelves/cabinets)
        same_3d_target = all(
            (low[0] - exemption_r <= tx <= high[0] + exemption_r)
            and (low[1] - exemption_r <= ty <= high[1] + exemption_r)
            and (low[2] - z_margin_lo <= tz <= high[2] + z_margin_hi)
            for tx, ty, tz in target_xyzs
        )
        if not same_3d_target:
            restored.append(deepcopy(box))
    if restored:
        out = dict(merged_args)
        out["obstacles"] = (existing_boxes + restored)[-MAX_PERSISTENT_OBSTACLES:]
        return out
    return merged_args


__all__ = [
    "CLEARANCE_PRESETS",
    "DEFAULT_CLEARANCE_HEIGHT_M",
    "DEFAULT_TARGET_EXEMPTION_RADIUS_M",
    "MAX_PERSISTENT_OBSTACLES",
    "OBSTACLE_CLEARANCE_FIELDS",
    "STAGE_CLEARANCE_FIELDS",
    "TARGET_EXEMPTION_PRESETS",
    "merge_and_persist_obstacles",
    "obstacles_from_object_table",
    "record_placed_obstacles",
    "resolve_stage_clearance",
    "resolve_target_exemption_radius",
]
