"""Sequential multi-plane RANSAC (tilt <= 60 deg), joint prior surface scoring, and non-destructive local support snap.

Pure Python 3.10+ + NumPy + OpenCV geometry module shared by ``services/vggt_height/vggt_height_service.py``
and ``ni_rua/perception/depth_and_scale.py``. Zero robot-ID hardcoding and zero in-place point-cloud ray stretching.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

_K3 = np.ones((3, 3), dtype=np.uint8)
_K7 = np.ones((7, 7), dtype=np.uint8)


def _unit_vec3(v: Any) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.isfinite(norm):
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def _tangent_basis_from_normal(normal_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct right-handed tangent basis ``(u, v)`` orthogonal to upward ``normal_world``."""
    n = _unit_vec3(normal_world)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(n, ref))) > 0.90:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(np.dot(ref, n)) * n
    u = _unit_vec3(u)
    v = _unit_vec3(np.cross(n, u))
    return u, v


def _simplify_polygon_2d(uv_pts: np.ndarray, max_vertices: int = 16) -> tuple[tuple[float, float], ...] | None:
    if len(uv_pts) < 3:
        return None
    hull = cv2.convexHull(uv_pts.astype(np.float32)).reshape(-1, 2)
    if len(hull) < 3:
        return None
    if len(hull) > max_vertices:
        perim = float(cv2.arcLength(hull.reshape(-1, 1, 2), True))
        if perim > 1e-6:
            approx = cv2.approxPolyDP(hull.reshape(-1, 1, 2), 0.015 * perim, True).reshape(-1, 2)
            if 3 <= len(approx) <= max_vertices:
                hull = approx
            elif len(hull) > max_vertices:
                idx = np.linspace(0, len(hull) - 1, max_vertices, endpoint=False).round().astype(int)
                hull = hull[idx]
    area = float(cv2.contourArea(hull.astype(np.float32)))
    if area <= 1e-6:
        return None
    return tuple((round(float(x), 5), round(float(y), 5)) for x, y in hull)


def _point_in_or_near_polygon_batch(
    uv_pts: np.ndarray,
    polygon_uv: Sequence[Sequence[float]] | None,
    margin_m: float = 0.0,
) -> np.ndarray:
    if polygon_uv is None or len(polygon_uv) < 3:
        return np.ones(len(uv_pts), dtype=bool)
    poly = np.asarray(polygon_uv, dtype=np.float64).reshape(-1, 2)
    u = uv_pts[:, 0]
    v = uv_pts[:, 1]
    inside = np.zeros(len(uv_pts), dtype=bool)
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        crosses = (y1 > v) != (y2 > v)
        with np.errstate(divide="ignore", invalid="ignore"):
            xc = x1 + (v - y1) * (x2 - x1) / (y2 - y1)
        inside ^= crosses & (u < xc)
    if margin_m <= 0.0 or inside.all():
        return inside
    rem = np.flatnonzero(~inside)
    rem_uv = uv_pts[rem]
    margin_sq = float(margin_m) ** 2
    near = np.zeros(len(rem), dtype=bool)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        seg_sq = float(np.dot(ab, ab))
        if seg_sq <= 1e-18:
            d_sq = np.sum((rem_uv - a[None, :]) ** 2, axis=1)
        else:
            t = np.clip(((rem_uv - a[None, :]) @ ab) / seg_sq, 0.0, 1.0)
            proj = a[None, :] + t[:, None] * ab[None, :]
            d_sq = np.sum((rem_uv - proj) ** 2, axis=1)
        near |= d_sq <= margin_sq + 1e-15
    inside[rem] = near
    return inside


@dataclass(frozen=True)
class DetectedSupportPlane:
    """Detected 3D support surface with optional 2D pixel inlier mask for boundary-contact gating."""

    surface_id: str
    kind: str
    origin_m: tuple[float, float, float]
    normal_world: tuple[float, float, float]
    axis_u_world: tuple[float, float, float]
    axis_v_world: tuple[float, float, float]
    polygon_uv_m: tuple[tuple[float, float], ...] | None
    fit_rms_m: float
    inlier_count: int
    inlier_frac: float
    tilt_deg: float
    inlier_mask_hw: np.ndarray | None = None
    parent_entity_id: str | None = None

    def plane_z_at_xy(self, x_m: float, y_m: float) -> float | None:
        nx, ny, nz = self.normal_world
        if abs(nz) <= 0.25:
            return None
        ox, oy, oz = self.origin_m
        return float(oz - (nx * (float(x_m) - ox) + ny * (float(y_m) - oy)) / nz)

    def contains_xy(self, x_m: float, y_m: float, *, max_xy_margin_m: float = 0.0) -> bool:
        z_p = self.plane_z_at_xy(x_m, y_m)
        if z_p is None:
            return False
        if self.polygon_uv_m is None:
            return True
        d = np.array([float(x_m) - self.origin_m[0], float(y_m) - self.origin_m[1], z_p - self.origin_m[2]], dtype=np.float64)
        u_ax = np.asarray(self.axis_u_world, dtype=np.float64)
        v_ax = np.asarray(self.axis_v_world, dtype=np.float64)
        uv = np.array([[float(d @ u_ax), float(d @ v_ax)]], dtype=np.float64)
        return bool(_point_in_or_near_polygon_batch(uv, self.polygon_uv_m, margin_m=max(0.0, float(max_xy_margin_m)))[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_id": self.surface_id,
            "kind": self.kind,
            "origin_m": list(self.origin_m),
            "normal_world": list(self.normal_world),
            "axis_u_world": list(self.axis_u_world),
            "axis_v_world": list(self.axis_v_world),
            "polygon_uv_m": [list(pt) for pt in self.polygon_uv_m] if self.polygon_uv_m is not None else None,
            "fit_rms_m": round(float(self.fit_rms_m), 5),
            "parent_entity_id": self.parent_entity_id,
            "tilt_deg": round(float(self.tilt_deg), 2),
            "inlier_count": int(self.inlier_count),
            "inlier_frac": round(float(self.inlier_frac), 4),
        }


def _coerce_prior_surface_dict(item: Any, idx: int) -> dict[str, Any] | None:
    if item is None:
        return None
    if hasattr(item, "origin_m") and hasattr(item, "normal_world"):
        origin = tuple(float(v) for v in item.origin_m)
        normal = _unit_vec3(item.normal_world)
        sid = str(getattr(item, "surface_id", f"prior_{idx}"))
        kind = str(getattr(item, "kind", "horizontal"))
        poly = getattr(item, "polygon_uv_m", None)
        u_ax = getattr(item, "axis_u_world", None)
        v_ax = getattr(item, "axis_v_world", None)
    elif isinstance(item, dict) and "origin_m" in item and "normal_world" in item:
        origin = tuple(float(v) for v in item["origin_m"])
        normal = _unit_vec3(item["normal_world"])
        sid = str(item.get("surface_id") or f"prior_{idx}")
        kind = str(item.get("kind") or "horizontal")
        poly = item.get("polygon_uv_m")
        u_ax = item.get("axis_u_world")
        v_ax = item.get("axis_v_world")
    else:
        return None
    if normal[2] < 0.0:
        normal = -normal
    if u_ax is None or v_ax is None:
        u_np, v_np = _tangent_basis_from_normal(normal)
    else:
        u_np, v_np = _unit_vec3(u_ax), _unit_vec3(v_ax)
    return {
        "surface_id": sid,
        "kind": kind,
        "origin_m": np.asarray(origin, dtype=np.float64),
        "normal_world": normal,
        "axis_u_world": u_np,
        "axis_v_world": v_np,
        "polygon_uv_m": poly,
    }


def extract_sequential_planes_ransac(
    points_3d: np.ndarray,
    valid_mask: np.ndarray,
    *,
    max_planes: int = 4,
    max_tilt_deg: float = 60.0,
    thr_rel: float = 0.005,
    abs_thr_m: float | None = None,
    min_inliers: int = 80,
    iters: int = 320,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Extract up to ``max_planes`` planar surfaces (``tilt <= max_tilt_deg``) sequentially via RANSAC + PCA polish."""
    pts = np.asarray(points_3d, dtype=np.float64)
    hw_shape = pts.shape[:2] if pts.ndim == 3 else None
    pts_flat = pts.reshape(-1, 3)
    rem = np.asarray(valid_mask, dtype=bool).reshape(-1) & np.isfinite(pts_flat).all(axis=1)
    total_valid = max(int(rem.sum()), 1)
    if int(rem.sum()) < max(3, min_inliers):
        return []

    rng = np.random.default_rng(seed)
    cos_lim = math.cos(math.radians(float(max_tilt_deg)))
    med_norm = float(np.median(np.linalg.norm(pts_flat[rem], axis=1)))
    thr = float(abs_thr_m) if abs_thr_m is not None else max(1e-4, float(thr_rel) * max(med_norm, 0.1))

    planes: list[dict[str, Any]] = []
    for p_idx in range(int(max_planes)):
        idx = np.flatnonzero(rem)
        if len(idx) < max(3, min_inliers):
            break
        sub = rng.choice(idx, size=min(len(idx), 16000), replace=False)
        pts_sub = np.ascontiguousarray(pts_flat[sub], dtype=np.float64)

        # Vectorized 3-point minimal sample generation
        tri = rng.integers(0, len(pts_sub), size=(int(iters), 3))
        valid_tri = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
        tri = tri[valid_tri]
        if len(tri) == 0:
            break
        a = pts_sub[tri[:, 0]]
        b = pts_sub[tri[:, 1]]
        c = pts_sub[tri[:, 2]]
        raw_n = np.cross(b - a, c - a)
        nn = np.linalg.norm(raw_n, axis=1)
        ok_n = nn > 1e-12
        if not ok_n.any():
            break
        n_mat = raw_n[ok_n] / nn[ok_n, None]
        a_ok = a[ok_n]
        flip = n_mat[:, 2] < 0.0
        n_mat[flip] = -n_mat[flip]
        tilt_ok = n_mat[:, 2] >= cos_lim
        if not tilt_ok.any():
            break
        n_mat = n_mat[tilt_ok]
        a_ok = a_ok[tilt_ok]
        d_vec = -np.einsum("ij,ij->i", n_mat, a_ok)

        best_idx = -1
        best_cnt = -1
        for st in range(0, len(n_mat), 64):
            n_blk = n_mat[st : st + 64]
            d_blk = d_vec[st : st + 64]
            cnts = (np.abs(pts_sub @ n_blk.T + d_blk[None, :]) < thr).sum(axis=0)
            loc_i = int(np.argmax(cnts))
            loc_c = int(cnts[loc_i])
            if loc_c > best_cnt:
                best_cnt = loc_c
                best_idx = st + loc_i

        if best_idx < 0:
            break
        n = n_mat[best_idx]
        d = float(d_vec[best_idx])
        inl = rem & (np.abs(pts_flat @ n + d) < thr)
        if int(inl.sum()) < min_inliers:
            break

        # Total-least-squares PCA refinement on inliers
        q_pts = pts_flat[inl]
        cen = q_pts.mean(axis=0)
        qc = q_pts - cen[None, :]
        _, vecs = np.linalg.eigh(qc.T @ qc)
        n = vecs[:, 0]
        if n[2] < 0.0:
            n = -n
        if n[2] < cos_lim:
            # Remove degenerate cluster and continue
            rem[inl] = False
            continue
        d = float(-n @ cen)
        inl = rem & (np.abs(pts_flat @ n + d) < thr)
        n_inl = int(inl.sum())
        if n_inl < min_inliers:
            break

        q_pts = pts_flat[inl]
        cen = q_pts.mean(axis=0)
        resid = (q_pts - cen[None, :]) @ n
        rms = float(np.sqrt(np.mean(resid * resid)))
        tilt_deg = float(math.degrees(math.acos(min(1.0, max(-1.0, abs(float(n[2])))))))
        inl_mask_hw = inl.reshape(hw_shape) if hw_shape is not None else None

        planes.append(
            {
                "index": p_idx,
                "normal": n,
                "centroid": cen,
                "d": float(-n @ cen),
                "rms": rms,
                "tilt_deg": tilt_deg,
                "inlier_count": n_inl,
                "inlier_frac": float(n_inl) / float(total_valid),
                "inliers_flat": inl,
                "inlier_mask_hw": inl_mask_hw,
            }
        )
        rem = rem & ~inl

    return planes


_TABLE_PRIOR_IDS = frozenset({"table", "surf_main_table", "main_table"})


def is_table_prior_id(surface_id: Any) -> bool:
    """Return True iff ``surface_id`` designates the workspace main table prior (never a simulator body/geom name)."""
    return str(surface_id or "").strip().lower() in _TABLE_PRIOR_IDS


def _is_public_entity_id(entity_id: Any) -> bool:
    if not isinstance(entity_id, str):
        return False
    s = entity_id.strip()
    return len(s) >= 2 and s[0] == "o" and s[1:].isdigit()


def sanitize_detected_surfaces(
    surfaces: Sequence[DetectedSupportPlane],
    *,
    min_inliers: int = 12,
    support_z_m: float | None = None,
) -> tuple[list[DetectedSupportPlane], dict[str, str]]:
    """Enforce benchmark-legal surface anonymization and visual RANSAC verification.

    1. Filters strictly to visually verified planes with ``inlier_count >= min_inliers``.
    2. Sorts deterministically by ``(-z_m, x_m, y_m)`` so ordering never leaks simulator geom iteration order.
    3. Re-indexes ``surface_id`` strictly to ``"table"`` (main table) and ``"surf_1"``, ``"surf_2"``, ...
       with zero MuJoCo body/geom identifier leakage.
    """
    from dataclasses import replace as _dc_replace

    eff_min = max(1, int(min_inliers))
    kept = [
        s for s in surfaces
        if int(s.inlier_count) >= eff_min and np.isfinite(np.asarray(s.origin_m, dtype=np.float64)).all()
    ]
    if not kept:
        return [], {}

    table_idx: int | None = None
    explicit_tables = [
        idx for idx, s in enumerate(kept)
        if is_table_prior_id(s.surface_id) or s.surface_id == "__main_table__"
    ]
    if explicit_tables:
        table_idx = max(explicit_tables, key=lambda idx: int(kept[idx].inlier_count))
    elif support_z_m is not None and math.isfinite(float(support_z_m)):
        z_ref = float(support_z_m)
        near_sup = [
            idx for idx, s in enumerate(kept)
            if float(s.tilt_deg) <= 12.0 and abs(float(s.origin_m[2]) - z_ref) <= 0.035
        ]
        if near_sup:
            table_idx = max(near_sup, key=lambda idx: int(kept[idx].inlier_count))
    if table_idx is None:
        horiz = [idx for idx, s in enumerate(kept) if float(s.tilt_deg) <= 10.0]
        if horiz:
            table_idx = min(
                horiz,
                key=lambda idx: (round(float(kept[idx].origin_m[2]), 3), -int(kept[idx].inlier_count)),
            )

    order = sorted(
        range(len(kept)),
        key=lambda idx: (
            round(-float(kept[idx].origin_m[2]), 5),
            round(float(kept[idx].origin_m[0]), 5),
            round(float(kept[idx].origin_m[1]), 5),
            -int(kept[idx].inlier_count),
            round(float(kept[idx].tilt_deg), 4),
        ),
    )

    out: list[DetectedSupportPlane] = []
    id_map: dict[str, str] = {}
    surf_seq = 0
    for idx in order:
        s = kept[idx]
        if idx == table_idx:
            new_id = "table"
        else:
            surf_seq += 1
            new_id = f"surf_{surf_seq}"
        if s.surface_id:
            id_map[s.surface_id] = new_id
        clean_parent = s.parent_entity_id.strip() if _is_public_entity_id(s.parent_entity_id) else None
        out.append(_dc_replace(s, surface_id=new_id, parent_entity_id=clean_parent))
    return out, id_map


def build_detected_surfaces_from_metric_planes(
    planes: Sequence[dict[str, Any]],
    points_world: np.ndarray,
    *,
    prior_surfaces: Sequence[Any] | None = None,
    min_inliers: int = 12,
    support_z_m: float | None = None,
) -> list[DetectedSupportPlane]:
    """Convert metric world-frame RANSAC plane dicts into anonymized ``DetectedSupportPlane`` instances."""
    pts_flat = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    priors = [
        p for idx, raw in enumerate(prior_surfaces or ())
        if (p := _coerce_prior_surface_dict(raw, idx)) is not None
    ]
    eff_min = max(3, int(min_inliers))
    used_prior_indices: set[int] = set()
    raw_surfaces: list[DetectedSupportPlane] = []

    for idx, pl in enumerate(planes):
        inl = pl["inliers_flat"]
        q_pts = pts_flat[inl]
        n_inl = int(pl.get("inlier_count", len(q_pts)))
        if len(q_pts) < 3 or n_inl < eff_min:
            continue
        n = _unit_vec3(pl["normal"])
        if n[2] < 0.0:
            n = -n
        cen = q_pts.mean(axis=0)
        resid = (q_pts - cen[None, :]) @ n
        rms = float(np.sqrt(np.mean(resid * resid)))
        tilt_deg = float(math.degrees(math.acos(min(1.0, abs(float(n[2]))))))
        u_ax, v_ax = _tangent_basis_from_normal(n)
        rel = q_pts - cen[None, :]
        uv = np.column_stack([rel @ u_ax, rel @ v_ax])
        poly = _simplify_polygon_2d(uv, max_vertices=16)
        kind = "horizontal" if tilt_deg <= 10.0 else "sloped"

        temp_id = f"__raw_{idx}"
        for p_i, pr in enumerate(priors):
            if p_i in used_prior_indices:
                continue
            cos_ang = float(np.clip(np.dot(n, pr["normal_world"]), -1.0, 1.0))
            ang_deg = math.degrees(math.acos(cos_ang))
            plane_gap = abs(float((cen - pr["origin_m"]) @ pr["normal_world"]))
            if ang_deg <= 15.0 and plane_gap <= 0.035:
                used_prior_indices.add(p_i)
                if is_table_prior_id(pr["surface_id"]):
                    temp_id = "__main_table__"
                if pr["kind"] in ("recessed_bottom", "container_interior", "sloped", "horizontal"):
                    kind = pr["kind"]
                break

        raw_surfaces.append(
            DetectedSupportPlane(
                surface_id=temp_id,
                kind=kind,
                origin_m=(float(cen[0]), float(cen[1]), float(cen[2])),
                normal_world=(float(n[0]), float(n[1]), float(n[2])),
                axis_u_world=(float(u_ax[0]), float(u_ax[1]), float(u_ax[2])),
                axis_v_world=(float(v_ax[0]), float(v_ax[1]), float(v_ax[2])),
                polygon_uv_m=poly,
                fit_rms_m=rms,
                inlier_count=n_inl,
                inlier_frac=float(pl["inlier_frac"]),
                tilt_deg=tilt_deg,
                inlier_mask_hw=pl.get("inlier_mask_hw"),
            )
        )
    surfaces, _ = sanitize_detected_surfaces(
        raw_surfaces,
        min_inliers=eff_min,
        support_z_m=support_z_m,
    )
    return surfaces


def solve_multi_surface_scale_and_graph(
    X1: np.ndarray,
    conf: np.ndarray,
    cam_pos: np.ndarray,
    *,
    support_z_m: float | None = None,
    prior_support_surfaces: Sequence[Any] | None = None,
    workspace_min_m: Sequence[float] | None = None,
    workspace_max_m: Sequence[float] | None = None,
    min_plane_pixels: int = 80,
    max_planes: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    """Tier-3 sequential multi-plane RANSAC (``tilt <= 60 deg``) scored jointly against priors + workspace AABB.

    Returns dict with ``ok``, ``scale``, ``scale_uncertainty_rel``, ``surfaces`` (``list[DetectedSupportPlane]``),
    and backward-compatible ``table_fit`` summary dict.
    """
    cam = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    conf_f = np.asarray(conf, dtype=np.float64)
    finite_c = conf_f[np.isfinite(conf_f)]
    if finite_c.size == 0 or float(finite_c.max()) <= 0.0:
        return {"ok": False, "reason": "no_support_plane_inliers", "surfaces": []}
    conf_thr = float(np.percentile(finite_c, 10))
    if float(finite_c.max()) <= conf_thr + 1e-9:
        valid = (conf_f >= conf_thr) & (conf_f > 0.0) & np.isfinite(X1).all(axis=-1)
    else:
        valid = (conf_f > conf_thr) & np.isfinite(X1).all(axis=-1)

    priors = [
        p for idx, raw in enumerate(prior_support_surfaces or ())
        if (p := _coerce_prior_surface_dict(raw, idx)) is not None
    ]
    if not priors and support_z_m is not None and math.isfinite(float(support_z_m)):
        priors = [
            {
                "surface_id": "surf_main_table",
                "kind": "horizontal",
                "origin_m": np.array([cam[0], cam[1], float(support_z_m)], dtype=np.float64),
                "normal_world": np.array([0.0, 0.0, 1.0], dtype=np.float64),
                "axis_u_world": np.array([1.0, 0.0, 0.0], dtype=np.float64),
                "axis_v_world": np.array([0.0, 1.0, 0.0], dtype=np.float64),
                "polygon_uv_m": None,
            }
        ]

    # Restrict ray half-space only when a single horizontal support_z_m is the sole prior
    if len(priors) == 1 and abs(float(priors[0]["normal_world"][2]) - 1.0) < 1e-4:
        dz_sup = float(priors[0]["origin_m"][2] - cam[2])
        if abs(dz_sup) > 1e-6:
            valid = valid & ((X1[..., 2] * dz_sup) > 0.0)

    max_tilt = 60.0
    eff_min_inl = min(int(min_plane_pixels), max(12, int(0.01 * valid.size))) if valid.size < 4096 else int(min_plane_pixels)
    unit_planes = extract_sequential_planes_ransac(
        X1,
        valid,
        max_planes=max_planes,
        max_tilt_deg=max_tilt,
        thr_rel=0.004,
        min_inliers=eff_min_inl,
        iters=360,
        seed=seed,
    )
    if not unit_planes:
        return {"ok": False, "reason": "no_support_plane_inliers", "surfaces": []}

    w_min = np.asarray(workspace_min_m, dtype=np.float64).reshape(3) if workspace_min_m is not None else None
    w_max = np.asarray(workspace_max_m, dtype=np.float64).reshape(3) if workspace_max_m is not None else None
    X1_flat = X1.reshape(-1, 3).astype(np.float64)
    valid_flat = valid.reshape(-1)
    sample_idx = np.flatnonzero(valid_flat)
    if len(sample_idx) > 4000:
        sample_idx = np.random.default_rng(seed).choice(sample_idx, size=4000, replace=False)
    X1_sample = X1_flat[sample_idx]

    candidates: list[tuple[float, float, int, dict[str, Any]]] = []
    for pl in unit_planes:
        inl = pl["inliers_flat"]
        pts_u = X1_flat[inl]
        n_u = _unit_vec3(pl["normal"])
        for pr in priors:
            n_p = pr["normal_world"]
            cos_ang = float(np.clip(np.dot(n_u, n_p), -1.0, 1.0))
            if math.degrees(math.acos(cos_ang)) > 18.0:
                continue
            denom = pts_u @ n_p
            num = float((pr["origin_m"] - cam) @ n_p)
            good = np.abs(denom) > 1e-6
            if int(good.sum()) < max(10, eff_min_inl // 2):
                continue
            s_ratios = num / denom[good]
            pos_ratios = s_ratios[np.isfinite(s_ratios) & (s_ratios > 1e-4)]
            if len(pos_ratios) < max(10, eff_min_inl // 2):
                continue
            s_cand = float(np.median(pos_ratios))
            if not (1e-4 < s_cand < 1e4):
                continue

            # Joint score across all detected planes + workspace AABB bounds
            joint_score = 0.0
            for pl_j in unit_planes:
                cen_j_w = cam + s_cand * pl_j["centroid"]
                n_j = _unit_vec3(pl_j["normal"])
                best_pr_match = 0.0
                for pr_q in priors:
                    ang_jq = math.degrees(math.acos(float(np.clip(np.dot(n_j, pr_q["normal_world"]), -1.0, 1.0))))
                    if ang_jq > 20.0:
                        continue
                    dist_jq = abs(float((cen_j_w - pr_q["origin_m"]) @ pr_q["normal_world"]))
                    xy_ok = 1.0
                    if pr_q["polygon_uv_m"] is not None:
                        rel_q = cen_j_w - pr_q["origin_m"]
                        uv_q = np.array([[float(rel_q @ pr_q["axis_u_world"]), float(rel_q @ pr_q["axis_v_world"])]])
                        if not _point_in_or_near_polygon_batch(uv_q, pr_q["polygon_uv_m"], margin_m=0.08)[0]:
                            xy_ok = 0.25
                    w_jq = float(pl_j["inlier_count"]) * math.exp(-0.5 * (dist_jq / 0.025) ** 2) * xy_ok
                    if w_jq > best_pr_match:
                        best_pr_match = w_jq
                joint_score += best_pr_match

            if w_min is not None and w_max is not None and len(X1_sample) > 0:
                Xw_sub = cam[None, :] + s_cand * X1_sample
                in_aabb = np.all((Xw_sub >= (w_min - 0.05)[None, :]) & (Xw_sub <= (w_max + 0.05)[None, :]), axis=1)
                aabb_frac = float(in_aabb.mean())
                if aabb_frac < 0.15:
                    continue
                joint_score *= (0.5 + 0.5 * aabb_frac)

            mad_rel = float(np.median(np.abs(pos_ratios - s_cand))) / max(s_cand, 1e-6)
            candidates.append((joint_score, -mad_rel, int(pl["inlier_count"]), {"s": s_cand, "plane": pl, "prior": pr, "mad_rel": mad_rel}))

    if not candidates:
        return {"ok": False, "reason": "no_horizontal_support_plane", "surfaces": []}

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    best = candidates[0][3]
    s_best = float(best["s"])
    scale_unc_rel = float(1.4826 * best["mad_rel"])

    X_world = cam[None, None, :] + s_best * np.asarray(X1, dtype=np.float64)
    surfaces = build_detected_surfaces_from_metric_planes(
        unit_planes,
        X_world,
        prior_surfaces=priors,
        min_inliers=eff_min_inl,
        support_z_m=support_z_m,
    )

    anchor_pl = best["plane"]
    anchor_pr = best["prior"]
    anchor_pts_w = X_world.reshape(-1, 3)[anchor_pl["inliers_flat"]]
    anchor_cen_w = anchor_pts_w.mean(axis=0)
    resid = np.abs((anchor_pts_w - anchor_pr["origin_m"][None, :]) @ anchor_pr["normal_world"])
    matched_anon_id = "table" if is_table_prior_id(anchor_pr["surface_id"]) else "surf_1"
    if surfaces:
        closest_surf = min(
            surfaces,
            key=lambda sf: float(np.linalg.norm(np.asarray(sf.origin_m, dtype=np.float64) - anchor_cen_w)),
        )
        matched_anon_id = closest_surf.surface_id
    table_fit = {
        "tilt_deg": float(anchor_pl["tilt_deg"]),
        "residual_p50_m": float(np.median(resid)),
        "residual_p90_m": float(np.percentile(resid, 90)),
        "inlier_frac": float(anchor_pl["inlier_frac"]),
        "matched_surface_id": matched_anon_id,
        "n_surfaces": len(surfaces),
    }
    return {
        "ok": True,
        "scale": s_best,
        "scale_uncertainty_rel": scale_unc_rel,
        "surfaces": surfaces,
        "table_fit": table_fit,
    }


def compute_local_support_snap(
    *,
    clean_points_world: np.ndarray,
    centre_m: Sequence[float],
    object_mask_hw: np.ndarray,
    cam_origin_world: Sequence[float],
    surfaces: Sequence[DetectedSupportPlane],
    sigma_z_m: float = 0.005,
    other_points_world: np.ndarray | None = None,
) -> dict[str, Any]:
    """Non-destructive local support contact hypothesis (§1.4.2).

    NEVER modifies ``centre_m`` or ``clean_points_world``. Populates ``support_snapped_centre_m = centre_m - g * n``
    iff ALL 3 conditions hold:
      1. ``g = q10(n_k . (P - c_k)) in [-0.005, min(0.030, max(3*sigma_z, 0.025*Z))]``;
      2. Object XY footprint overlaps ``SupportSurface3D`` polygon by ``>= 60%`` AND lower mask boundary touches
         plane inliers (``>= 50%`` within ``3 px``);
      3. Segment ``[p, p - g * n_k]`` intersects no intermediate surface or occupied voxels.
    """
    P = np.asarray(clean_points_world, dtype=np.float64).reshape(-1, 3)
    cen = np.asarray(centre_m, dtype=np.float64).reshape(3)
    cam = np.asarray(cam_origin_world, dtype=np.float64).reshape(3)
    mask_bool = np.asarray(object_mask_hw, dtype=bool)
    if len(P) < 3 or not surfaces or not mask_bool.any():
        return {"support_snapped_centre_m": None, "support_surface_id": None, "support_gap_m": None}

    Z_dist = float(np.median(np.linalg.norm(P - cam[None, :], axis=1)))
    max_gap = min(0.030, max(3.0 * float(sigma_z_m), 0.025 * max(Z_dist, 0.05)))

    # Extract lower pixel boundary of object mask (bottom-most pixels per column + eroded lower contour)
    ys, xs = np.nonzero(mask_bool)
    H, W = mask_bool.shape
    col_max_y = np.full(W, -1, dtype=np.int32)
    np.maximum.at(col_max_y, xs, ys)
    valid_cols = np.flatnonzero(col_max_y >= 0)
    lower_ys = col_max_y[valid_cols]
    lower_xs = valid_cols

    best_choice: tuple[float, DetectedSupportPlane, float, np.ndarray] | None = None
    for surf in surfaces:
        n_k = np.asarray(surf.normal_world, dtype=np.float64)
        c_k = np.asarray(surf.origin_m, dtype=np.float64)
        signed_dists = (P - c_k[None, :]) @ n_k
        g_k = float(np.percentile(signed_dists, 10))
        if not (-0.005 <= g_k <= max_gap):
            continue

        # Condition 2a: >= 60% XY footprint overlap with SupportSurface3D polygon
        if surf.polygon_uv_m is not None:
            u_ax = np.asarray(surf.axis_u_world, dtype=np.float64)
            v_ax = np.asarray(surf.axis_v_world, dtype=np.float64)
            rel_p = P - c_k[None, :]
            uv_p = np.column_stack([rel_p @ u_ax, rel_p @ v_ax])
            in_poly = _point_in_or_near_polygon_batch(uv_p, surf.polygon_uv_m, margin_m=0.010)
            if float(in_poly.mean()) < 0.60:
                continue

        # Condition 2b: Lower mask boundary touches plane inliers (>= 50% within 3 px -> 7x7 kernel dilation)
        if surf.inlier_mask_hw is not None and surf.inlier_mask_hw.shape == (H, W):
            dilated_plane = cv2.dilate(surf.inlier_mask_hw.astype(np.uint8), _K7, iterations=1).astype(bool)
            touch_frac = float(dilated_plane[lower_ys, lower_xs].mean()) if len(lower_xs) > 0 else 0.0
            if touch_frac < 0.50:
                continue

        # Condition 3: Segment [p_bot, p_bot - g_k * n_k] intersects no intermediate surface or occupied voxels
        if g_k > 0.002:
            p_bot = cen - max(0.0, float(cen @ n_k - (c_k @ n_k + g_k))) * n_k
            blocked = False
            for other in surfaces:
                if other.surface_id == surf.surface_id:
                    continue
                z_other = other.plane_z_at_xy(float(cen[0]), float(cen[1]))
                z_surf = surf.plane_z_at_xy(float(cen[0]), float(cen[1]))
                if z_other is not None and z_surf is not None:
                    if z_surf + 0.004 < z_other < float(cen[2]) - 0.002 and other.contains_xy(float(cen[0]), float(cen[1]), max_xy_margin_m=0.01):
                        blocked = True
                        break
            if blocked:
                continue
            if other_points_world is not None and len(other_points_world) > 0 and g_k > 0.006:
                obs_pts = np.asarray(other_points_world, dtype=np.float64).reshape(-1, 3)
                # Check cylinder of radius 0.025m along the snap gap strictly between object bottom and surface
                rel_obs = obs_pts - c_k[None, :]
                h_obs = rel_obs @ n_k
                in_gap = (h_obs > 0.004) & (h_obs < g_k - 0.002)
                if in_gap.any():
                    lat_obs = np.linalg.norm(obs_pts[in_gap, :2] - cen[None, :2], axis=1)
                    if int((lat_obs <= 0.025).sum()) >= 5:
                        continue
            _ = p_bot

        snapped = cen - g_k * n_k
        surf_elev = surf.plane_z_at_xy(float(cen[0]), float(cen[1])) or float(c_k[2])
        cand_key = (surf_elev, -abs(g_k))
        if best_choice is None or cand_key > (best_choice[0], -abs(best_choice[2])):
            best_choice = (surf_elev, surf, g_k, snapped)

    if best_choice is None:
        return {"support_snapped_centre_m": None, "support_surface_id": None, "support_gap_m": None}
    _, chosen_surf, chosen_gap, snapped_cen = best_choice
    return {
        "support_snapped_centre_m": [round(float(v), 5) for v in snapped_cen],
        "support_surface_id": chosen_surf.surface_id,
        "support_gap_m": round(float(chosen_gap), 5),
    }
