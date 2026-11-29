"""Arena spatial manifest, multi-plane support surface graph, and semantic query intent contracts.

Pure Python 3.10+ leaf contract module in ``ni_rua.core.specs``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Literal

import numpy as np

DepthScaleSource = Literal[
    "calibrated_rgbd",
    "multiview_fk_anchored",
    "multi_surface_ransac",
    "cached_episode_scale",
    "unscaled_relative",
]
SupportSurfaceKind = Literal[
    "horizontal",
    "sloped",
    "recessed_bottom",
    "container_interior",
]

_VALID_SCALE_SOURCES = frozenset({
    "calibrated_rgbd",
    "multiview_fk_anchored",
    "multi_surface_ransac",
    "cached_episode_scale",
    "unscaled_relative",
})
_VALID_SURFACE_KINDS = frozenset({
    "horizontal",
    "sloped",
    "recessed_bottom",
    "container_interior",
})


class QueryIntent(str, Enum):
    """Semantic extraction intent governing contained sub-masks and control-element visibility."""

    MANIPULAND = "manipuland"
    FIXTURE_CONTAINER = "fixture_container"
    ARTICULATED_PART = "articulated_part"
    FULL_SCENE = "full_scene"


def _vec3_tuple(values: Any, name: str) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected 3 finite numbers")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _unit_vec3_tuple(values: Any, name: str) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected 3 finite numbers")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-9:
        raise ValueError(f"zero_norm_{name}")
    u = arr / norm
    u = np.where(np.abs(u) <= 1e-12, 0.0, u)
    return (float(u[0]) + 0.0, float(u[1]) + 0.0, float(u[2]) + 0.0)


def _point_in_or_near_polygon_2d(
    u: float,
    v: float,
    polygon_uv: tuple[tuple[float, float], ...],
    margin_m: float,
) -> bool:
    n = len(polygon_uv)
    if n < 3:
        return False
    inside = False
    px, py = polygon_uv[-1]
    for cx, cy in polygon_uv:
        if ((cy > v) != (py > v)) and (u < (px - cx) * (v - cy) / (py - cy) + cx):
            inside = not inside
        px, py = cx, cy
    if inside:
        return True
    if margin_m <= 0.0:
        return False
    margin_sq = margin_m * margin_m
    ax, ay = polygon_uv[-1]
    for bx, by in polygon_uv:
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq <= 1e-18:
            dist_sq = (u - ax) ** 2 + (v - ay) ** 2
        else:
            t = max(0.0, min(1.0, ((u - ax) * dx + (v - ay) * dy) / seg_len_sq))
            proj_x = ax + t * dx
            proj_y = ay + t * dy
            dist_sq = (u - proj_x) ** 2 + (v - proj_y) ** 2
        if dist_sq <= margin_sq + 1e-15:
            return True
        ax, ay = bx, by
    return False


@dataclass(frozen=True)
class SupportSurface3D:
    """Physical horizontal, sloped (<= 60 deg), or recessed 3D support surface in ``planning_frame_id``."""

    surface_id: str
    kind: SupportSurfaceKind
    origin_m: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    axis_u_world: tuple[float, float, float]
    axis_v_world: tuple[float, float, float]
    polygon_uv_m: tuple[tuple[float, float], ...] | None
    fit_rms_m: float = 0.0
    parent_entity_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.surface_id, str) or not self.surface_id:
            raise ValueError("invalid_surface_id")
        if self.kind not in _VALID_SURFACE_KINDS:
            raise ValueError(f"invalid_surface_kind:{self.kind}")
        object.__setattr__(self, "origin_m", _vec3_tuple(self.origin_m, "origin_m"))
        object.__setattr__(self, "normal_world", _unit_vec3_tuple(self.normal_world, "normal_world"))
        object.__setattr__(self, "axis_u_world", _unit_vec3_tuple(self.axis_u_world, "axis_u_world"))
        object.__setattr__(self, "axis_v_world", _unit_vec3_tuple(self.axis_v_world, "axis_v_world"))
        if type(self.fit_rms_m) not in (int, float) or not math.isfinite(self.fit_rms_m) or self.fit_rms_m < 0.0:
            raise ValueError("invalid_fit_rms_m")
        object.__setattr__(self, "fit_rms_m", float(self.fit_rms_m))
        if self.polygon_uv_m is not None:
            if len(self.polygon_uv_m) < 3:
                raise ValueError("polygon_uv_m_requires_at_least_3_vertices")
            cleaned_poly: list[tuple[float, float]] = []
            for pt in self.polygon_uv_m:
                if len(pt) != 2 or not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
                    raise ValueError("invalid_polygon_uv_vertex")
                cleaned_poly.append((float(pt[0]), float(pt[1])))
            object.__setattr__(self, "polygon_uv_m", tuple(cleaned_poly))

    def plane_z_at_xy(self, x_m: float, y_m: float) -> float | None:
        """Exact elevation ``Z`` on ``(p - origin) . n == 0`` when ``|n_z| > 0.25``, else ``None``."""
        if not (math.isfinite(x_m) and math.isfinite(y_m)):
            raise ValueError("non_finite_xy_query")
        nx, ny, nz = self.normal_world
        if abs(nz) <= 0.25:
            return None
        ox, oy, oz = self.origin_m
        return float(oz - (nx * (float(x_m) - ox) + ny * (float(y_m) - oy)) / nz)

    def contains_xy(self, x_m: float, y_m: float, *, max_xy_margin_m: float = 0.0) -> bool:
        """Return ``True`` if ``(x_m, y_m)`` projects inside ``polygon_uv_m`` within ``max_xy_margin_m``."""
        z_plane = self.plane_z_at_xy(x_m, y_m)
        if z_plane is None:
            return False
        if self.polygon_uv_m is None:
            return True
        ox, oy, oz = self.origin_m
        dx, dy, dz = float(x_m) - ox, float(y_m) - oy, z_plane - oz
        ux, uy, uz = self.axis_u_world
        vx, vy, vz = self.axis_v_world
        u = dx * ux + dy * uy + dz * uz
        v = dx * vx + dy * vy + dz * vz
        return _point_in_or_near_polygon_2d(u, v, self.polygon_uv_m, max(0.0, float(max_xy_margin_m)))


@dataclass(frozen=True)
class SupportSurfaceGraph:
    """Multi-surface support graph replacing single-scalar ``table_z_m`` assumptions."""

    surfaces: tuple[SupportSurface3D, ...]
    scale_source: DepthScaleSource = "multi_surface_ransac"
    scale_uncertainty_rel: float = 0.0

    def __post_init__(self) -> None:
        if self.scale_source not in _VALID_SCALE_SOURCES:
            raise ValueError(f"invalid_scale_source:{self.scale_source}")
        if (
            type(self.scale_uncertainty_rel) not in (int, float)
            or not math.isfinite(self.scale_uncertainty_rel)
            or self.scale_uncertainty_rel < 0.0
        ):
            raise ValueError("invalid_scale_uncertainty_rel")
        object.__setattr__(self, "scale_uncertainty_rel", float(self.scale_uncertainty_rel))
        ids = [s.surface_id for s in self.surfaces]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate_surface_ids_in_graph")

    def local_support_under(
        self,
        point_xyz_m: np.ndarray | Sequence[float],
        *,
        max_xy_margin_m: float = 0.025,
        z_clearance_tol_m: float = 0.015,
    ) -> SupportSurface3D | None:
        """Return the highest surface containing ``(x, y)`` whose elevation is ``<= z + z_clearance_tol_m``."""
        pt = np.asarray(point_xyz_m, dtype=np.float64).reshape(-1)
        if pt.size != 3 or not np.isfinite(pt).all():
            raise ValueError("invalid_point_xyz_m")
        x_m, y_m, z_m = float(pt[0]), float(pt[1]), float(pt[2])
        best_surf: SupportSurface3D | None = None
        best_z = -math.inf
        max_allowed_z = z_m + float(z_clearance_tol_m)
        for surf in self.surfaces:
            surf_z = surf.plane_z_at_xy(x_m, y_m)
            if surf_z is None or surf_z > max_allowed_z:
                continue
            if not surf.contains_xy(x_m, y_m, max_xy_margin_m=max_xy_margin_m):
                continue
            if surf_z > best_z:
                best_z = surf_z
                best_surf = surf
        return best_surf


@dataclass(frozen=True)
class SceneArenaManifest:
    """Episode-stationary arena frame, workspace AABB, camera layout, and timing contract."""

    environment_id: str
    display_name: str
    planning_frame_id: str
    workspace_min_m: tuple[float, float, float]
    workspace_max_m: tuple[float, float, float]
    prior_support_surfaces: tuple[SupportSurface3D, ...]
    cameras: dict[str, dict[str, Any]]
    clock: Literal["simulated_steps", "real_time"]
    control_hz: float
    step_domain: str
    per_request_step_limit: int | None
    episode_horizon_steps: int | None

    def __post_init__(self) -> None:
        for attr in ("environment_id", "display_name", "planning_frame_id", "step_domain"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val:
                raise ValueError(f"invalid_{attr}")
        w_min = _vec3_tuple(self.workspace_min_m, "workspace_min_m")
        w_max = _vec3_tuple(self.workspace_max_m, "workspace_max_m")
        if any(lo >= hi for lo, hi in zip(w_min, w_max)):
            raise ValueError("workspace_min_m_must_be_strictly_below_workspace_max_m")
        object.__setattr__(self, "workspace_min_m", w_min)
        object.__setattr__(self, "workspace_max_m", w_max)
        if self.clock not in ("simulated_steps", "real_time"):
            raise ValueError(f"invalid_clock:{self.clock}")
        if type(self.control_hz) not in (int, float) or not math.isfinite(self.control_hz) or self.control_hz <= 0.0:
            raise ValueError("invalid_control_hz")
        object.__setattr__(self, "control_hz", float(self.control_hz))
        for limit_attr in ("per_request_step_limit", "episode_horizon_steps"):
            limit_val = getattr(self, limit_attr)
            if limit_val is not None and (type(limit_val) is not int or limit_val <= 0):
                raise ValueError(f"invalid_{limit_attr}")
