"""Stationary-frame 3D persistent entity tracker preserving parent-part hierarchy & support hypotheses.

Pure Python 3.10+ + NumPy module operating in ``SceneArenaManifest.planning_frame_id``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import math
from typing import Any

import numpy as np

from ..core.specs.scene_spec import QueryIntent


@dataclass(frozen=True)
class SceneEntity3D:
    """Immutable 3D entity state in ``planning_frame_id`` with parent-part hierarchy and non-destructive support snap."""

    entity_id: str
    centre_m: tuple[float, float, float]
    top_z_m: float
    bottom_z_m: float
    length_m: float
    width_m: float
    yaw_deg: float
    role: str = QueryIntent.MANIPULAND.value
    parent_entity_id: str | None = None
    support_surface_id: str | None = None
    support_snapped_centre_m: tuple[float, float, float] | None = None
    cavity_depth_m: float = 0.0
    uncertainty_xyz_m: tuple[float, float, float] = (0.005, 0.005, 0.005)
    suppressed_until_queried: bool = False
    label: str | None = None
    track_conf: float = 1.0
    last_seen_step: int = 0
    missed_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.entity_id,
            "centre_m": list(self.centre_m),
            "top_z_m": self.top_z_m,
            "bottom_z_m": self.bottom_z_m,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "yaw_deg": self.yaw_deg,
            "role": self.role,
            "parent_entity_id": self.parent_entity_id,
            "support_surface_id": self.support_surface_id,
            "support_snapped_centre_m": list(self.support_snapped_centre_m) if self.support_snapped_centre_m is not None else None,
            "cavity_depth_m": self.cavity_depth_m,
            "uncertainty_xyz_m": list(self.uncertainty_xyz_m),
            "suppressed_until_queried": self.suppressed_until_queried,
            "label": self.label,
            "track_conf": self.track_conf,
            "last_seen_step": self.last_seen_step,
            "missed_frames": self.missed_frames,
        }
        return out


@dataclass
class PersistentTracker3D:
    """Episode-scoped 3D entity tracker in stationary ``planning_frame_id``."""

    planning_frame_id: str = "world"
    association_gate_m: float = 0.14
    max_missed_frames: int = 8
    _entities: dict[str, SceneEntity3D] = field(default_factory=dict)
    _next_num: int = 1

    def reset(self, *, planning_frame_id: str | None = None) -> None:
        if planning_frame_id:
            self.planning_frame_id = str(planning_frame_id)
        self._entities.clear()
        self._next_num = 1

    def _alloc_id(self) -> str:
        while f"o{self._next_num}" in self._entities:
            self._next_num += 1
        eid = f"o{self._next_num}"
        self._next_num += 1
        return eid

    def update(
        self,
        raw_objects: Sequence[dict[str, Any]],
        *,
        step: int = 0,
        occluded_ids: Sequence[str] = (),
    ) -> list[SceneEntity3D]:
        """Update persistent 3D entities from a service ``objects`` list without mutating raw coordinates."""
        occluded_set = {str(x) for x in occluded_ids}
        matched_existing: set[str] = set()
        raw_id_to_entity_id: dict[str, str] = {}
        staged: list[tuple[str, dict[str, Any]]] = []

        for idx, obj in enumerate(raw_objects):
            if not isinstance(obj, dict) or obj.get("centre_m") is None:
                continue
            c_arr = np.asarray(obj["centre_m"], dtype=np.float64).reshape(3)
            if not np.isfinite(c_arr).all():
                continue
            raw_tid = str(obj.get("track_id") or obj.get("id") or f"o{idx + 1}")
            chosen_id: str | None = None

            if raw_tid in self._entities and raw_tid not in matched_existing:
                chosen_id = raw_tid
            else:
                best_d = math.inf
                for eid, prev in self._entities.items():
                    if eid in matched_existing:
                        continue
                    if prev.role != str(obj.get("entity_role") or obj.get("role") or QueryIntent.MANIPULAND.value):
                        continue
                    d = float(np.linalg.norm(c_arr - np.asarray(prev.centre_m, dtype=np.float64)))
                    if d <= float(self.association_gate_m) and d < best_d:
                        best_d = d
                        chosen_id = eid

            if chosen_id is None:
                chosen_id = raw_tid if (raw_tid not in self._entities and raw_tid not in matched_existing) else self._alloc_id()
                if len(chosen_id) >= 2 and chosen_id[0] == "o" and chosen_id[1:].isdigit():
                    self._next_num = max(self._next_num, int(chosen_id[1:]) + 1)

            matched_existing.add(chosen_id)
            raw_id_to_entity_id[raw_tid] = chosen_id
            staged.append((chosen_id, obj))

        for chosen_id, obj in staged:
            c_tup = tuple(float(v) for v in obj["centre_m"])
            snap_raw = obj.get("support_snapped_centre_m")
            snap_tup = (
                (float(snap_raw[0]), float(snap_raw[1]), float(snap_raw[2]))
                if isinstance(snap_raw, (list, tuple)) and len(snap_raw) == 3
                else None
            )
            parent_raw = obj.get("parent_entity_id")
            parent_eid = raw_id_to_entity_id.get(str(parent_raw), str(parent_raw)) if parent_raw else None
            unc_raw = obj.get("uncertainty_xyz_m")
            unc_tup = (
                (float(unc_raw[0]), float(unc_raw[1]), float(unc_raw[2]))
                if isinstance(unc_raw, (list, tuple)) and len(unc_raw) == 3
                else (0.005, 0.005, 0.005)
            )
            self._entities[chosen_id] = SceneEntity3D(
                entity_id=chosen_id,
                centre_m=(c_tup[0], c_tup[1], c_tup[2]),
                top_z_m=float(obj.get("top_z_m", c_tup[2])),
                bottom_z_m=float(obj.get("bottom_z_m", obj.get("low_z_m", c_tup[2]))),
                length_m=float(obj.get("length_m", 0.02)),
                width_m=float(obj.get("width_m", 0.02)),
                yaw_deg=float(obj.get("yaw_deg", 0.0)),
                role=str(obj.get("entity_role") or obj.get("role") or QueryIntent.MANIPULAND.value),
                parent_entity_id=parent_eid,
                support_surface_id=(str(obj["support_surface_id"]) if obj.get("support_surface_id") else None),
                support_snapped_centre_m=snap_tup,
                cavity_depth_m=float(obj.get("cavity_depth_m") or 0.0),
                uncertainty_xyz_m=unc_tup,
                suppressed_until_queried=bool(obj.get("suppressed_until_queried", False)),
                label=(str(obj["label"]) if obj.get("label") else None),
                track_conf=float(obj.get("track_conf", 1.0)),
                last_seen_step=int(step),
                missed_frames=0,
            )

        stale_ids: list[str] = []
        for eid, ent in list(self._entities.items()):
            if eid in matched_existing:
                continue
            nxt_missed = ent.missed_frames + (0 if eid in occluded_set else 1)
            if nxt_missed > int(self.max_missed_frames):
                stale_ids.append(eid)
            else:
                self._entities[eid] = replace(ent, missed_frames=nxt_missed)
        for eid in stale_ids:
            self._entities.pop(eid, None)

        return self.active_entities(include_suppressed=False)

    def active_entities(self, *, include_suppressed: bool = False) -> list[SceneEntity3D]:
        out = [
            ent for ent in self._entities.values()
            if include_suppressed or not ent.suppressed_until_queried
        ]
        out.sort(key=lambda e: (int(e.entity_id[1:]) if len(e.entity_id) >= 2 and e.entity_id[0] == "o" and e.entity_id[1:].isdigit() else 999999, e.entity_id))
        return out
