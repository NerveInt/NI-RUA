"""4-tier metric depth & monocular scale hierarchy and SupportSurfaceGraph builder (§1.4.1).

Hierarchy:
  1. ``calibrated_rgbd``: Native metric optical-Z depth when ``allows_depth`` (``s=1, b=0``).
  2. ``multiview_fk_anchored``: Affine ``Z_FK(p) = s * D_vggt(p) + b`` via Huber-RANSAC over visible
     robot silhouette pixels after ``6 px`` erosion and ``3%`` local 8-neighbor depth-jump rejection
     (requiring ``>= 200`` pixels, depth span ``>= 0.15 m``, inlier ratio ``>= 0.70``, ``MAD <= 8 mm``).
  3. ``multi_surface_ransac``: Sequential multi-plane RANSAC (``tilt <= 60 deg``) scored jointly against
     ``SceneArenaManifest.prior_support_surfaces`` + workspace AABB bounds.
  4. ``cached_episode_scale`` -> ``unscaled_relative``: Propagates verified overview scale within the same
     episode when ``< 80`` plane pixels are visible.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from ..core.observation_policy import allows_metric_rgbd_perception
from ..core.specs.scene_spec import DepthScaleSource, SupportSurface3D, SupportSurfaceGraph
from services.vggt_height.support_surfaces import (
    DetectedSupportPlane,
    build_detected_surfaces_from_metric_planes,
    extract_sequential_planes_ransac,
    solve_multi_surface_scale_and_graph,
)

_K3 = np.ones((3, 3), dtype=np.uint8)
_OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0])
_IMAGE_FLIP_180 = np.diag([-1.0, -1.0, 1.0])


def compute_mujoco_camera_extrinsics_opencv(
    cam_xpos: Sequence[float] | np.ndarray,
    cam_xmat: Sequence[float] | np.ndarray,
    *,
    image_flipped_180: bool = True,
) -> np.ndarray:
    """Compute OpenCV camera-to-world ``T_world_camera`` (4x4) from post-``sim.forward()`` MuJoCo state (§1.4.1 A-7).

    Uses row-major ``np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)`` composed with OpenGL->OpenCV
    (``diag(1, -1, -1)``) and optional ``[::-1, ::-1]`` 180-deg image-flip ``diag(-1, -1, 1)``.
    """
    pos = np.asarray(cam_xpos, dtype=np.float64).reshape(3)
    rot_gl = np.asarray(cam_xmat, dtype=np.float64).reshape(3, 3)
    rot_cv = rot_gl @ _OPENGL_TO_OPENCV
    if image_flipped_180:
        rot_cv = rot_cv @ _IMAGE_FLIP_180
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot_cv
    T[:3, 3] = pos
    return T


def max_8neighbor_rel_depth_jump(depth_map: np.ndarray) -> np.ndarray:
    """Exact local 8-neighbor relative depth jump ``max_{q in N_8(p)} |D(p)-D(q)| / max(|D(p)|, 1e-3)`` (§1.4.1 A-8)."""
    D = np.asarray(depth_map, dtype=np.float64)
    H, W = D.shape[:2]
    pad = np.pad(D, ((1, 1), (1, 1)), mode="edge")
    max_diff = np.zeros((H, W), dtype=np.float64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nb = pad[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
            diff = np.abs(D - nb)
            diff = np.where(np.isfinite(diff), diff, np.inf)
            max_diff = np.maximum(max_diff, diff)
    denom = np.maximum(np.abs(D), 1e-3)
    return max_diff / denom


def fit_fk_silhouette_affine_scale(
    vggt_depth: np.ndarray,
    fk_depth_m: np.ndarray,
    silhouette_mask: np.ndarray | None = None,
    *,
    erosion_px: int = 6,
    max_rel_jump: float = 0.03,
    min_pixels: int = 200,
    min_span_m: float = 0.15,
    min_inlier_ratio: float = 0.70,
    max_mad_m: float = 0.008,
    inlier_thr_m: float = 0.015,
    huber_delta_m: float = 0.008,
    iters: int = 240,
    seed: int = 0,
) -> dict[str, Any]:
    """Tier-2 Huber-RANSAC fit of ``Z_FK(p) = s * D_vggt(p) + b`` over eroded, jump-filtered robot silhouette pixels."""
    D = np.asarray(vggt_depth, dtype=np.float64)
    Z = np.asarray(fk_depth_m, dtype=np.float64)
    if D.shape != Z.shape or D.ndim != 2:
        raise ValueError("vggt_depth_and_fk_depth_shape_mismatch")

    if silhouette_mask is None:
        sil = np.isfinite(Z) & (Z > 1e-3)
    else:
        sil = np.asarray(silhouette_mask, dtype=bool) & np.isfinite(Z) & (Z > 1e-3)

    if int(erosion_px) > 0:
        eroded = cv2.erode(sil.astype(np.uint8), _K3, iterations=int(erosion_px)).astype(bool)
    else:
        eroded = sil

    jump_d = max_8neighbor_rel_depth_jump(D)
    jump_z = max_8neighbor_rel_depth_jump(Z)
    surviving = (
        eroded
        & np.isfinite(D)
        & (D > 1e-5)
        & (jump_d <= float(max_rel_jump))
        & (jump_z <= float(max_rel_jump))
    )
    n_surv = int(surviving.sum())
    if n_surv < int(min_pixels):
        return {"ok": False, "reason": "insufficient_fk_silhouette_pixels", "n_surviving": n_surv}

    d_vec = D[surviving]
    z_vec = Z[surviving]
    span_m = float(np.percentile(z_vec, 98) - np.percentile(z_vec, 2))
    if span_m < float(min_span_m):
        return {"ok": False, "reason": "insufficient_fk_depth_span", "n_surviving": n_surv, "span_m": span_m}

    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, n_surv, size=int(iters))
    idx_b = rng.integers(0, n_surv, size=int(iters))
    dd = d_vec[idx_b] - d_vec[idx_a]
    valid_pairs = np.abs(dd) > max(1e-4, 0.05 * float(np.ptp(d_vec)))
    if not valid_pairs.any():
        return {"ok": False, "reason": "degenerate_vggt_depth_on_fk", "n_surviving": n_surv}

    ia = idx_a[valid_pairs]
    ib = idx_b[valid_pairs]
    s_cands = (z_vec[ib] - z_vec[ia]) / (d_vec[ib] - d_vec[ia])
    b_cands = z_vec[ia] - s_cands * d_vec[ia]
    pos_mask = np.isfinite(s_cands) & (s_cands > 1e-4) & np.isfinite(b_cands)
    if not pos_mask.any():
        return {"ok": False, "reason": "non_positive_fk_affine_scale", "n_surviving": n_surv}
    s_cands = s_cands[pos_mask]
    b_cands = b_cands[pos_mask]

    best_score = -math.inf
    best_s = 1.0
    best_b = 0.0
    delta = float(huber_delta_m)
    for st in range(0, len(s_cands), 64):
        sb = s_cands[st : st + 64]
        bb = b_cands[st : st + 64]
        res = np.abs(d_vec[:, None] * sb[None, :] + bb[None, :] - z_vec[:, None])
        inliers_blk = res <= float(inlier_thr_m)
        huber_loss = np.where(res <= delta, 0.5 * res * res, delta * (res - 0.5 * delta))
        # Maximize inlier count first, break ties by lowest Huber loss
        scores = inliers_blk.sum(axis=0).astype(np.float64) - 1e-3 * huber_loss.mean(axis=0) / max(delta * delta, 1e-9)
        loc = int(np.argmax(scores))
        if float(scores[loc]) > best_score:
            best_score = float(scores[loc])
            best_s = float(sb[loc])
            best_b = float(bb[loc])

    inl_mask = np.abs(best_s * d_vec + best_b - z_vec) <= float(inlier_thr_m)
    inlier_ratio = float(inl_mask.mean())
    if inlier_ratio < float(min_inlier_ratio):
        return {
            "ok": False,
            "reason": "low_fk_inlier_ratio",
            "n_surviving": n_surv,
            "inlier_ratio": inlier_ratio,
        }

    # IRLS Huber polish on RANSAC inliers
    di = d_vec[inl_mask]
    zi = z_vec[inl_mask]
    s_fit, b_fit = best_s, best_b
    A = np.column_stack([di, np.ones_like(di)])
    for _ in range(8):
        r = zi - (s_fit * di + b_fit)
        abs_r = np.abs(r)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        Aw = A * w[:, None]
        lhs = A.T @ Aw + 1e-12 * np.eye(2)
        rhs = A.T @ (w * zi)
        sol = np.linalg.solve(lhs, rhs)
        s_fit, b_fit = float(sol[0]), float(sol[1])

    if not (math.isfinite(s_fit) and s_fit > 1e-4 and math.isfinite(b_fit)):
        return {"ok": False, "reason": "invalid_polished_fk_scale", "n_surviving": n_surv}

    resid_all = z_vec - (s_fit * d_vec + b_fit)
    inl_final = np.abs(resid_all) <= float(inlier_thr_m)
    inlier_ratio = float(inl_final.mean())
    if inlier_ratio < float(min_inlier_ratio):
        return {
            "ok": False,
            "reason": "low_fk_inlier_ratio",
            "n_surviving": n_surv,
            "inlier_ratio": inlier_ratio,
        }

    resid_inl = resid_all[inl_final]
    mad_m = float(np.median(np.abs(resid_inl - np.median(resid_inl))))
    if mad_m > float(max_mad_m):
        return {
            "ok": False,
            "reason": "fk_mad_exceeded",
            "n_surviving": n_surv,
            "inlier_ratio": inlier_ratio,
            "mad_m": mad_m,
        }

    sigma_fit_m = float(1.4826 * mad_m)
    d_centered = d_vec[inl_final] - float(np.mean(d_vec[inl_final]))
    denom_var = float(np.sum(d_centered * d_centered))
    sigma_s_abs = sigma_fit_m / math.sqrt(max(denom_var, 1e-9))
    sigma_scale_rel = float(sigma_s_abs / max(s_fit, 1e-6))

    return {
        "ok": True,
        "scale": s_fit,
        "shift_m": b_fit,
        "n_surviving": n_surv,
        "span_m": span_m,
        "inlier_ratio": inlier_ratio,
        "mad_m": mad_m,
        "sigma_fit_m": sigma_fit_m,
        "scale_uncertainty_rel": sigma_scale_rel,
    }


def unproject_depth_to_world(
    depth_z_m: np.ndarray,
    K: np.ndarray,
    T_world_camera: np.ndarray,
) -> np.ndarray:
    """Back-project optical-axis metric depth ``(H, W)`` into ``(H, W, 3)`` world coordinates."""
    D = np.asarray(depth_z_m, dtype=np.float64)
    H, W = D.shape[:2]
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T_arr = np.asarray(T_world_camera, dtype=np.float64).reshape(4, 4)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
    Pc = np.stack(
        [
            (uu - K_arr[0, 2]) / K_arr[0, 0] * D,
            (vv - K_arr[1, 2]) / K_arr[1, 1] * D,
            D,
        ],
        axis=-1,
    )
    return T_arr[:3, 3][None, None, :] + (Pc @ T_arr[:3, :3].T)


def to_core_support_surface_graph(
    detected_surfaces: Sequence[DetectedSupportPlane],
    *,
    scale_source: DepthScaleSource,
    scale_uncertainty_rel: float = 0.0,
) -> SupportSurfaceGraph:
    """Convert ``DetectedSupportPlane`` list into frozen ``ni_rua.core.specs.SupportSurfaceGraph``."""
    core_surfs: list[SupportSurface3D] = []
    for s in detected_surfaces:
        core_surfs.append(
            SupportSurface3D(
                surface_id=s.surface_id,
                kind=s.kind,  # type: ignore[arg-type]
                origin_m=s.origin_m,
                normal_world=s.normal_world,
                axis_u_world=s.axis_u_world,
                axis_v_world=s.axis_v_world,
                polygon_uv_m=s.polygon_uv_m,
                fit_rms_m=s.fit_rms_m,
                parent_entity_id=s.parent_entity_id,
            )
        )
    return SupportSurfaceGraph(
        surfaces=tuple(core_surfs),
        scale_source=scale_source,
        scale_uncertainty_rel=max(0.0, float(scale_uncertainty_rel)),
    )


@dataclass
class ResolvedDepthAndScale:
    """Unified output of the 4-tier depth & scale hierarchy."""

    X_world: np.ndarray
    depth_z_m: np.ndarray
    sigma_z_m: np.ndarray
    scale_source: DepthScaleSource
    scale: float
    shift_m: float
    scale_uncertainty_rel: float
    support_graph: SupportSurfaceGraph
    detected_surfaces: list[DetectedSupportPlane]
    diagnostics: dict[str, Any]


class DepthAndScaleProvider:
    """Stateful-per-episode (optional cached scale) 4-tier depth & SupportSurfaceGraph resolver."""

    def __init__(self) -> None:
        self._episode_scales: dict[str, tuple[float, float, float]] = {}

    def clear_episode(self, episode_id: str) -> None:
        self._episode_scales.pop(str(episode_id), None)

    def resolve(
        self,
        *,
        K: np.ndarray,
        T_world_camera: np.ndarray,
        vggt_depth: np.ndarray | None = None,
        vggt_conf: np.ndarray | None = None,
        metric_depth_m: np.ndarray | None = None,
        metric_valid_mask: np.ndarray | None = None,
        observation_profile: str | None = None,
        sensor_sigma_z_m: float = 0.002,
        fk_depth_m: np.ndarray | None = None,
        fk_silhouette_mask: np.ndarray | None = None,
        support_z_m: float | None = None,
        prior_support_surfaces: Sequence[Any] | None = None,
        workspace_min_m: Sequence[float] | None = None,
        workspace_max_m: Sequence[float] | None = None,
        episode_id: str | None = None,
        cached_scale_hint: tuple[float, float] | float | None = None,
    ) -> ResolvedDepthAndScale:
        K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
        T_arr = np.asarray(T_world_camera, dtype=np.float64).reshape(4, 4)

        # Tier 1: Calibrated / simulated metric RGB-D
        can_use_metric = metric_depth_m is not None and (
            observation_profile is None or allows_metric_rgbd_perception(observation_profile)
        )
        if can_use_metric:
            D_m = np.asarray(metric_depth_m, dtype=np.float64)
            valid_m = (
                np.asarray(metric_valid_mask, dtype=bool)
                if metric_valid_mask is not None
                else (np.isfinite(D_m) & (D_m > 1e-4))
            )
            X_w = unproject_depth_to_world(D_m, K_arr, T_arr)
            sigma_map = np.full(D_m.shape, float(sensor_sigma_z_m), dtype=np.float64)
            planes = extract_sequential_planes_ransac(
                X_w,
                valid_m,
                max_planes=4,
                max_tilt_deg=60.0,
                abs_thr_m=0.008,
                min_inliers=max(20, min(80, int(0.01 * valid_m.size))),
            )
            det_surfs = build_detected_surfaces_from_metric_planes(planes, X_w, prior_surfaces=prior_support_surfaces)
            graph = to_core_support_surface_graph(det_surfs, scale_source="calibrated_rgbd", scale_uncertainty_rel=0.0)
            return ResolvedDepthAndScale(
                X_world=X_w,
                depth_z_m=D_m,
                sigma_z_m=sigma_map,
                scale_source="calibrated_rgbd",
                scale=1.0,
                shift_m=0.0,
                scale_uncertainty_rel=0.0,
                support_graph=graph,
                detected_surfaces=det_surfs,
                diagnostics={"tier": 1, "n_surfaces": len(det_surfs)},
            )

        if vggt_depth is None:
            raise ValueError("either_metric_depth_or_vggt_depth_required")
        D_rel = np.asarray(vggt_depth, dtype=np.float64)
        conf = np.asarray(vggt_conf, dtype=np.float64) if vggt_conf is not None else np.ones_like(D_rel)

        # Tier 2: Multi-view / FK-anchored affine (s, b) Huber-RANSAC
        fk_diag: dict[str, Any] | None = None
        if fk_depth_m is not None:
            fk_res = fit_fk_silhouette_affine_scale(D_rel, fk_depth_m, fk_silhouette_mask)
            fk_diag = fk_res
            if fk_res.get("ok"):
                s_fk = float(fk_res["scale"])
                b_fk = float(fk_res["shift_m"])
                unc_rel = float(fk_res["scale_uncertainty_rel"])
                sigma_fit = float(fk_res["sigma_fit_m"])
                D_m = np.maximum(1e-4, s_fk * D_rel + b_fk)
                sigma_map = np.sqrt(sigma_fit * sigma_fit + (D_m * unc_rel) ** 2)
                X_w = unproject_depth_to_world(D_m, K_arr, T_arr)
                valid_c = conf > float(np.percentile(conf, 10))
                planes = extract_sequential_planes_ransac(
                    X_w,
                    valid_c,
                    max_planes=4,
                    max_tilt_deg=60.0,
                    abs_thr_m=0.010,
                    min_inliers=max(20, min(80, int(0.01 * valid_c.size))),
                )
                det_surfs = build_detected_surfaces_from_metric_planes(planes, X_w, prior_surfaces=prior_support_surfaces)
                if episode_id:
                    self._episode_scales[str(episode_id)] = (s_fk, b_fk, unc_rel)
                graph = to_core_support_surface_graph(
                    det_surfs,
                    scale_source="multiview_fk_anchored",
                    scale_uncertainty_rel=unc_rel,
                )
                return ResolvedDepthAndScale(
                    X_world=X_w,
                    depth_z_m=D_m,
                    sigma_z_m=sigma_map,
                    scale_source="multiview_fk_anchored",
                    scale=s_fk,
                    shift_m=b_fk,
                    scale_uncertainty_rel=unc_rel,
                    support_graph=graph,
                    detected_surfaces=det_surfs,
                    diagnostics={"tier": 2, "fk_fit": fk_res, "n_surfaces": len(det_surfs)},
                )

        # Tier 3: Sequential multi-plane RANSAC (tilt <= 60 deg) jointly scored against priors + workspace AABB
        H, W = D_rel.shape[:2]
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
        Pc_rel = np.stack(
            [(uu - K_arr[0, 2]) / K_arr[0, 0] * D_rel, (vv - K_arr[1, 2]) / K_arr[1, 1] * D_rel, D_rel],
            axis=-1,
        )
        X1 = Pc_rel @ T_arr[:3, :3].T
        ms_res = solve_multi_surface_scale_and_graph(
            X1,
            conf,
            T_arr[:3, 3],
            support_z_m=support_z_m,
            prior_support_surfaces=prior_support_surfaces,
            workspace_min_m=workspace_min_m,
            workspace_max_m=workspace_max_m,
            min_plane_pixels=80,
            max_planes=4,
        )
        if ms_res.get("ok"):
            s_ms = float(ms_res["scale"])
            unc_rel = float(ms_res["scale_uncertainty_rel"])
            D_m = s_ms * D_rel
            X_w = T_arr[:3, 3][None, None, :] + s_ms * X1
            p50 = float(ms_res["table_fit"].get("residual_p50_m", 0.004))
            sigma_fit = max(0.002, 1.4826 * p50)
            sigma_map = np.sqrt(sigma_fit * sigma_fit + (D_m * unc_rel) ** 2)
            det_surfs = ms_res["surfaces"]
            if episode_id:
                self._episode_scales[str(episode_id)] = (s_ms, 0.0, unc_rel)
            graph = to_core_support_surface_graph(
                det_surfs,
                scale_source="multi_surface_ransac",
                scale_uncertainty_rel=unc_rel,
            )
            return ResolvedDepthAndScale(
                X_world=X_w,
                depth_z_m=D_m,
                sigma_z_m=sigma_map,
                scale_source="multi_surface_ransac",
                scale=s_ms,
                shift_m=0.0,
                scale_uncertainty_rel=unc_rel,
                support_graph=graph,
                detected_surfaces=det_surfs,
                diagnostics={"tier": 3, "table_fit": ms_res["table_fit"], "fk_fallback": fk_diag},
            )

        # Tier 4: Cached episode scale -> unscaled_relative
        cached_tuple: tuple[float, float, float] | None = None
        if isinstance(cached_scale_hint, (int, float)) and math.isfinite(float(cached_scale_hint)) and float(cached_scale_hint) > 0:
            cached_tuple = (float(cached_scale_hint), 0.0, 0.05)
        elif isinstance(cached_scale_hint, (tuple, list)) and len(cached_scale_hint) >= 2:
            cached_tuple = (float(cached_scale_hint[0]), float(cached_scale_hint[1]), 0.05)
        elif episode_id and str(episode_id) in self._episode_scales:
            cached_tuple = self._episode_scales[str(episode_id)]

        if cached_tuple is not None:
            s_c, b_c, unc_c = cached_tuple
            D_m = np.maximum(1e-4, s_c * D_rel + b_c)
            X_w = unproject_depth_to_world(D_m, K_arr, T_arr)
            sigma_map = np.sqrt(0.008**2 + (D_m * max(unc_c, 0.03)) ** 2)
            graph = SupportSurfaceGraph(surfaces=(), scale_source="cached_episode_scale", scale_uncertainty_rel=unc_c)
            return ResolvedDepthAndScale(
                X_world=X_w,
                depth_z_m=D_m,
                sigma_z_m=sigma_map,
                scale_source="cached_episode_scale",
                scale=s_c,
                shift_m=b_c,
                scale_uncertainty_rel=unc_c,
                support_graph=graph,
                detected_surfaces=[],
                diagnostics={"tier": 4, "mode": "cached_episode_scale", "fk_fallback": fk_diag, "ms_fallback": ms_res.get("reason")},
            )

        D_m = D_rel.copy()
        X_w = T_arr[:3, 3][None, None, :] + X1
        sigma_map = np.maximum(0.05, 0.25 * np.abs(D_m))
        graph = SupportSurfaceGraph(surfaces=(), scale_source="unscaled_relative", scale_uncertainty_rel=1.0)
        return ResolvedDepthAndScale(
            X_world=X_w,
            depth_z_m=D_m,
            sigma_z_m=sigma_map,
            scale_source="unscaled_relative",
            scale=1.0,
            shift_m=0.0,
            scale_uncertainty_rel=1.0,
            support_graph=graph,
            detected_surfaces=[],
            diagnostics={"tier": 4, "mode": "unscaled_relative", "fk_fallback": fk_diag, "ms_fallback": ms_res.get("reason")},
        )
