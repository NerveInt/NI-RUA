"""QueryIntent semantic extraction, shape-preserving erosion, and quadratic-collar sub-mask hierarchy (§1.4.3).

Pure Python 3.10+ + NumPy + OpenCV module (safe for import in host perception AND ``services/vggt_height``):
  1. ``QueryIntent`` (``MANIPULAND``, ``FIXTURE_CONTAINER``, ``ARTICULATED_PART``, ``FULL_SCENE``) — preserves
     cabinets, stoves, and wine racks (``area > 0.08``, ``2px`` border, ``top_z > 0.30 m``).
  2. ``shape_preserving_erode`` — ``3x3`` step applied iff ``|erode(M)| / |M| >= 0.60``, up to
     ``max_iters = max(1, round(0.003 * fx))`` (``0 px`` erosion on ``5x5 px`` knobs & ``5x30 px`` handles!).
  3. ``quadratic_collar_step_m`` & ``evaluate_contained_submask`` — replaces unconditional ``part_frac = 0.50``
     sub-mask deletion with ``parent_entity_id`` hierarchy gated on explicit semantic match, 2nd-order polynomial
     ``5 px`` outer collar step (``>= max(3.5 mm, 2*sigma_z)``, rejecting ``R=3.3 cm`` soup-can printed labels
     while keeping stove knobs/handles), concave ``cavity_depth_m >= 15 mm``, or CIE76 Lab ``Delta E >= 10.0``
     small control elements (``suppressed_until_queried`` when ``labels=None``).
  4. ``assess_roi_legibility_and_wrist_zoom`` — benchmark-legal 1:1 native pixel ROI crop + active wrist-camera
     optical zoom recommendation (never re-rendering simulator cameras above benchmark resolution).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any

import cv2
import numpy as np

try:
    from ..core.specs.scene_spec import QueryIntent
except ImportError:
    class QueryIntent(str, Enum):  # type: ignore[no-redef]
        MANIPULAND = "manipuland"
        FIXTURE_CONTAINER = "fixture_container"
        ARTICULATED_PART = "articulated_part"
        FULL_SCENE = "full_scene"


_K3 = np.ones((3, 3), dtype=np.uint8)
_ARTICULATED_KEYWORDS = frozenset({
    "knob",
    "knobs",
    "handle",
    "handles",
    "button",
    "buttons",
    "switch",
    "dial",
    "slider",
    "lever",
    "latch",
    "hinge",
    "burner",
    "door",
    "drawer",
    "lid",
})
_FIXTURE_KEYWORDS = frozenset({
    "cabinet",
    "stove",
    "cooktop",
    "oven",
    "microwave",
    "rack",
    "wine rack",
    "shelf",
    "bookshelf",
    "sink",
    "counter",
    "caddy",
    "basket",
    "tray",
    "stand",
    "holder",
    "box",
    "container",
    "bowl",
})


def _tokenize_phrase(phrase: str) -> set[str]:
    clean = "".join(ch.lower() if ch.isalnum() else " " for ch in str(phrase))
    tokens = set(clean.split())
    if clean.strip():
        tokens.add(" ".join(clean.split()))
    return tokens


def infer_phrase_role(phrase: str) -> str:
    """Classify a caller phrase into ``'articulated_part'``, ``'fixture_container'``, or ``'manipuland'``."""
    toks = _tokenize_phrase(phrase)
    if toks & _ARTICULATED_KEYWORDS:
        return QueryIntent.ARTICULATED_PART.value
    if toks & _FIXTURE_KEYWORDS:
        return QueryIntent.FIXTURE_CONTAINER.value
    return QueryIntent.MANIPULAND.value


def infer_query_intent(
    labels: Sequence[str] | None = None,
    explicit_intent: str | QueryIntent | None = None,
) -> QueryIntent:
    """Resolve effective ``QueryIntent`` from explicit request parameter or caller phrases."""
    if isinstance(explicit_intent, QueryIntent):
        return explicit_intent
    if isinstance(explicit_intent, str) and explicit_intent.strip():
        val = explicit_intent.strip().lower()
        for item in QueryIntent:
            if item.value == val:
                return item
        raise ValueError(f"invalid_query_intent:{explicit_intent}")

    cleaned = [str(p).strip() for p in (labels or ()) if str(p).strip()]
    if not cleaned:
        return QueryIntent.MANIPULAND

    roles = {infer_phrase_role(p) for p in cleaned}
    if len(roles) > 1:
        return QueryIntent.FULL_SCENE
    only = next(iter(roles))
    return QueryIntent(only)


def shape_preserving_erode(
    mask: np.ndarray,
    fx: float,
    *,
    min_survival_ratio: float = 0.60,
) -> tuple[np.ndarray, int]:
    """Shape-preserving 3x3 morphological erosion (§1.4.3, Fable Round 2 + Astra A-11).

    Applies up to ``max_iters = max(1, round(0.003 * fx))`` iterations of 3x3 erosion, keeping a step iff
    ``|erode(M)| / |M| >= 0.60`` (automatically doing ``0 px`` erosion on ``5x5 px`` knobs & ``5x30 px`` handles).
    """
    m_orig = np.asarray(mask, dtype=bool)
    orig_count = int(m_orig.sum())
    if orig_count == 0:
        return m_orig.copy(), 0
    fx_val = float(fx) if (isinstance(fx, (int, float)) and math.isfinite(float(fx)) and float(fx) > 0.0) else 300.0
    max_iters = max(1, int(round(0.003 * fx_val)))

    cur = m_orig
    applied = 0
    for _ in range(max_iters):
        cur_count = int(cur.sum())
        if cur_count == 0:
            break
        nxt = cv2.erode(cur.astype(np.uint8), _K3, iterations=1).astype(bool)
        nxt_count = int(nxt.sum())
        if (
            float(nxt_count) / float(cur_count) >= float(min_survival_ratio)
            and float(nxt_count) / float(orig_count) >= float(min_survival_ratio)
        ):
            cur = nxt
            applied += 1
        else:
            break
    return cur, applied


def containment_fraction(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Exact containment ratio ``|A ∩ B| / max(|A|, 1)`` (§1.4.3 Astra A-12)."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    denom = max(int(a.sum()), 1)
    return float(np.logical_and(a, b).sum()) / float(denom)


def outer_collar_in_parent(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    *,
    collar_px: int = 5,
) -> np.ndarray:
    """Compute ``dA_out ∩ B`` where ``dA_out`` is the ``collar_px`` morphological outer ring around ``A``."""
    a_u8 = np.asarray(mask_a, dtype=np.uint8)
    dilated = cv2.dilate(a_u8, _K3, iterations=max(1, int(collar_px))).astype(bool)
    return dilated & (~np.asarray(mask_a, dtype=bool)) & np.asarray(mask_b, dtype=bool)


def compute_cie76_lab_delta_e(
    img_rgb: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    *,
    collar_px: int = 5,
) -> float:
    """Compute CIE76 Lab ``Delta E*_ab`` between ``A`` and its parent collar ``dA_out ∩ B`` via ``cv2.COLOR_RGB2Lab`` (§1.4.3 A-12)."""
    rgb = np.asarray(img_rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return 0.0
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if not a.any():
        return 0.0
    collar = outer_collar_in_parent(a, b, collar_px=collar_px)
    if int(collar.sum()) < 5:
        collar = b & (~a)
    if not collar.any():
        return 0.0

    # True CIE 1976 L* in [0, 100], a*, b* in [-127, 127] via float32 [0, 1] conversion in OpenCV
    rgb_f32 = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lab = cv2.cvtColor(rgb_f32, cv2.COLOR_RGB2Lab)
    med_a = np.median(lab[a], axis=0)
    med_c = np.median(lab[collar], axis=0)
    return float(np.linalg.norm(med_a - med_c))


def _quad_design_matrix(u_norm: np.ndarray, v_norm: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            np.ones_like(u_norm),
            u_norm,
            v_norm,
            u_norm * u_norm,
            u_norm * v_norm,
            v_norm * v_norm,
        ]
    )


def quadratic_collar_step_m(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    surface_or_points: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    cam_origin_world: Sequence[float] | np.ndarray | None = None,
    collar_px: int = 5,
    min_collar_px: int = 30,
) -> dict[str, Any]:
    """Fit a local 2nd-order polynomial surface ``z_quad(u, v)`` on ``dA_out ∩ B`` and measure relief step (§1.4.3).

    Accepts either:
      - ``(H, W)`` scalar height/depth map ``z(u, v)``, OR
      - ``(H, W, 3)`` 3D world points ``X(u, v)``, projected onto the local outward collar surface normal
        so 3D relief is measured perpendicular to horizontal stoves, angled panels, AND vertical ``R=3.3 cm`` cans!

    Returns ``step_m = q85(|z_A - z_quad|) - q85(|z_collar - z_quad|)``, along with ``q85_a_m`` and ``q85_collar_m``.
    """
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    H, W = a.shape[:2]
    arr = np.asarray(surface_or_points, dtype=np.float64)
    if arr.ndim == 3:
        finite_m = np.isfinite(arr).all(axis=-1)
    elif arr.ndim == 2:
        finite_m = np.isfinite(arr)
    else:
        raise ValueError("surface_or_points_must_be_2d_or_3d")

    val = finite_m if valid_mask is None else (finite_m & np.asarray(valid_mask, dtype=bool))
    a_val = a & val
    if int(a_val.sum()) < 3:
        return {"step_m": 0.0, "q85_a_m": 0.0, "q85_collar_m": 0.0, "n_collar": 0, "used_full_parent": False}

    collar = outer_collar_in_parent(a, b, collar_px=collar_px) & val
    used_full_parent = False
    if int(collar.sum()) < int(min_collar_px):
        fallback_collar = (b & (~a)) & val
        if int(fallback_collar.sum()) > int(collar.sum()):
            collar = fallback_collar
            used_full_parent = True
    n_col = int(collar.sum())
    if n_col < 6:
        return {"step_m": 0.0, "q85_a_m": 0.0, "q85_collar_m": 0.0, "n_collar": n_col, "used_full_parent": used_full_parent}

    vc, uc = np.nonzero(collar)
    va, ua = np.nonzero(a_val)

    # If collar on a narrow vertical cylinder only spans top/bottom bands with narrow u support vs B \ A,
    # ensure full horizontal curvature support by augmenting from B \ A if needed.
    u_span_col = float(uc.max() - uc.min()) if len(uc) else 0.0
    u_span_a = float(ua.max() - ua.min()) if len(ua) else 0.0
    if not used_full_parent and u_span_col < 0.85 * u_span_a:
        full_b = (b & (~a)) & val
        if int(full_b.sum()) >= n_col:
            collar = full_b
            vc, uc = np.nonzero(collar)
            n_col = len(uc)
            used_full_parent = True

    if arr.ndim == 3:
        pts_col = arr[vc, uc]
        cen_col = pts_col.mean(axis=0)
        centered = pts_col - cen_col[None, :]
        _, vecs = np.linalg.eigh(centered.T @ centered + 1e-12 * np.eye(3))
        normal = vecs[:, 0]
        if cam_origin_world is not None:
            to_cam = np.asarray(cam_origin_world, dtype=np.float64).reshape(3) - cen_col
            if float(np.dot(normal, to_cam)) < 0.0:
                normal = -normal
        elif normal[2] < 0.0:
            normal = -normal
        z_col = (pts_col - cen_col[None, :]) @ normal
        z_a = (arr[va, ua] - cen_col[None, :]) @ normal
    else:
        z_col = arr[vc, uc]
        z_a = arr[va, ua]

    # Normalize pixel coordinates around union centroid for well-conditioned 2nd-order least squares
    u0 = float(np.mean(uc))
    v0 = float(np.mean(vc))
    scale_uv = max(float(np.max(np.hypot(uc - u0, vc - v0))), float(np.max(np.hypot(ua - u0, va - v0))), 1.0)
    uc_n = (uc.astype(np.float64) - u0) / scale_uv
    vc_n = (vc.astype(np.float64) - v0) / scale_uv
    ua_n = (ua.astype(np.float64) - u0) / scale_uv
    va_n = (va.astype(np.float64) - v0) / scale_uv

    X_col = _quad_design_matrix(uc_n, vc_n)
    X_a = _quad_design_matrix(ua_n, va_n)

    # IRLS Huber-stabilized 2nd-order polynomial fit with tiny ridge on quadratic terms
    reg = np.diag([0.0, 1e-8, 1e-8, 1e-6, 1e-6, 1e-6])
    lhs = X_col.T @ X_col + reg
    coeffs = np.linalg.solve(lhs, X_col.T @ z_col)
    for _ in range(4):
        res_c = z_col - (X_col @ coeffs)
        abs_rc = np.abs(res_c)
        w = np.where(abs_rc <= 0.006, 1.0, 0.006 / np.maximum(abs_rc, 1e-12))
        Xw = X_col * w[:, None]
        coeffs = np.linalg.solve(X_col.T @ Xw + reg, X_col.T @ (w * z_col))

    resid_col = np.abs(z_col - (X_col @ coeffs))
    resid_a = np.abs(z_a - (X_a @ coeffs))
    q85_col = float(np.percentile(resid_col, 85))
    q85_a = float(np.percentile(resid_a, 85))
    step_m = q85_a - q85_col
    return {
        "step_m": float(step_m),
        "q85_a_m": q85_a,
        "q85_collar_m": q85_col,
        "n_collar": n_col,
        "used_full_parent": used_full_parent,
    }


@dataclass(frozen=True)
class SubMaskDecision:
    """Outcome of the §1.4.3 curved-surface-safe contained sub-mask hierarchy gate."""

    keep: bool
    reason: str
    entity_role: str = "manipuland"
    suppressed_until_queried: bool = False
    collar_step_m: float = 0.0
    delta_e_lab: float = 0.0
    area_ratio: float = 0.0


def evaluate_contained_submask(
    *,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    surface_or_points: np.ndarray,
    valid_depth_mask: np.ndarray | None = None,
    cam_origin_world: Sequence[float] | np.ndarray | None = None,
    img_rgb: np.ndarray | None = None,
    sigma_z_m: float = 0.0015,
    has_explicit_semantic_match: bool = False,
    parent_cavity_depth_m: float = 0.0,
    parent_is_fixture_or_panel: bool = True,
    parent_entity_role: str | None = None,
    parent_touches_image_border: bool = False,
    suppress_non_fixture_color_submasks: bool = True,
    control_element_min_collar_step_m: float = 0.0015,
    query_intent: QueryIntent = QueryIntent.MANIPULAND,
    has_explicit_labels: bool = False,
) -> SubMaskDecision:
    """Decide whether contained sub-mask ``A`` inside ``B`` (``containment(A, B) > 0.50``) is retained with ``parent_entity_id``."""
    area_a = float(np.asarray(mask_a, dtype=bool).sum())
    area_b = float(max(int(np.asarray(mask_b, dtype=bool).sum()), 1))
    area_ratio = area_a / area_b

    # 1) Explicit caller semantic match on A
    if has_explicit_semantic_match:
        return SubMaskDecision(
            keep=True,
            reason="explicit_semantic_match",
            entity_role="articulated_part" if query_intent == QueryIntent.ARTICULATED_PART else "manipuland",
            suppressed_until_queried=False,
            area_ratio=area_ratio,
        )

    # 2) Quadratic 5px outer collar 3D step: >= max(3.5 mm, 2 * sigma_z)
    collar_info = quadratic_collar_step_m(
        mask_a,
        mask_b,
        surface_or_points,
        valid_mask=valid_depth_mask,
        cam_origin_world=cam_origin_world,
        collar_px=5,
        min_collar_px=30,
    )
    step_m = float(collar_info["step_m"])
    step_thr_m = max(0.0035, 2.0 * float(sigma_z_m))
    if step_m >= step_thr_m:
        return SubMaskDecision(
            keep=True,
            reason="quadratic_collar_step",
            entity_role=QueryIntent.ARTICULATED_PART.value,
            suppressed_until_queried=False,
            collar_step_m=step_m,
            area_ratio=area_ratio,
        )

    # 3) Concave containment inside open container / bowl / drawer (B.cavity_depth_m >= 15 mm)
    if float(parent_cavity_depth_m) >= 0.015:
        b_core = cv2.erode(np.asarray(mask_b, dtype=np.uint8), _K3, iterations=2).astype(bool)
        inside_interior = containment_fraction(mask_a, b_core if b_core.any() else mask_b) >= 0.50
        if inside_interior:
            return SubMaskDecision(
                keep=True,
                reason="concave_containment",
                entity_role=QueryIntent.MANIPULAND.value,
                suppressed_until_queried=False,
                collar_step_m=step_m,
                area_ratio=area_ratio,
            )

    # 4) Distinct small control element (0.002 <= |A|/|B| <= 0.30 & CIE76 Lab Delta E >= 10.0 on fixture/panel or part query)
    delta_e = compute_cie76_lab_delta_e(img_rgb, mask_a, mask_b, collar_px=5) if img_rgb is not None else 0.0
    allow_flush_control = bool(parent_is_fixture_or_panel or query_intent in (QueryIntent.ARTICULATED_PART, QueryIntent.FULL_SCENE))
    if allow_flush_control and 0.002 <= area_ratio <= 0.30 and delta_e >= 10.0:
        is_true_fixture = (
            parent_entity_role == QueryIntent.FIXTURE_CONTAINER.value
            if parent_entity_role is not None
            else bool(parent_is_fixture_or_panel)
        )
        expose_control = (
            is_true_fixture
            or bool(parent_touches_image_border)
            or step_m >= float(control_element_min_collar_step_m)
            or (not suppress_non_fixture_color_submasks)
            or bool(has_explicit_labels)
            or query_intent in (QueryIntent.ARTICULATED_PART, QueryIntent.FULL_SCENE)
        )
        suppress = not expose_control
        return SubMaskDecision(
            keep=True,
            reason="control_element_lab_contrast",
            entity_role=QueryIntent.ARTICULATED_PART.value,
            suppressed_until_queried=suppress,
            collar_step_m=step_m,
            delta_e_lab=delta_e,
            area_ratio=area_ratio,
        )

    return SubMaskDecision(
        keep=False,
        reason="flat_printed_or_part_of_parent",
        collar_step_m=step_m,
        delta_e_lab=delta_e,
        area_ratio=area_ratio,
    )


def should_retain_fixture_candidate(
    *,
    area_px: float,
    image_hw: tuple[int, int],
    touches_image_border: bool,
    touches_excluded_box: bool,
    above_support_frac: float,
    query_intent: QueryIntent,
    explicit_label: bool = False,
    legacy_max_area_frac: float = 0.08,
    legacy_above_frac: float = 0.30,
) -> tuple[bool, str | None, str]:
    """Determine whether a candidate mask passes size/border/support screening under ``QueryIntent``.

    Stops deleting cabinets, stoves, and wine racks (``0.08 < area_frac <= 0.55``, touching ``2 px`` border,
    or ``top_z > 0.30 m``) while still rejecting excluded camera-mount boxes and full-frame backgrounds.
    Returns ``(accepted, reject_reason, inferred_role)``.
    """
    H, W = int(image_hw[0]), int(image_hw[1])
    total_px = float(max(H * W, 1))
    area_frac = float(area_px) / total_px

    if touches_excluded_box:
        return False, "border_or_excluded", QueryIntent.MANIPULAND.value

    max_fixture_frac = 0.65 if (explicit_label or query_intent in (QueryIntent.FIXTURE_CONTAINER, QueryIntent.FULL_SCENE)) else 0.55
    if area_frac > max_fixture_frac:
        return False, "large", QueryIntent.FIXTURE_CONTAINER.value

    is_fixture_sized = area_frac > float(legacy_max_area_frac) or touches_image_border
    min_req_above = 0.25 if (is_fixture_sized or explicit_label) else float(legacy_above_frac)
    if not explicit_label and above_support_frac < min_req_above:
        return False, "not_above_support", QueryIntent.MANIPULAND.value

    role = QueryIntent.FIXTURE_CONTAINER.value if area_frac > float(legacy_max_area_frac) else QueryIntent.MANIPULAND.value
    return True, None, role


def assess_roi_legibility_and_wrist_zoom(
    img_rgb: np.ndarray,
    bbox_xyxy_px: Sequence[int | float],
    *,
    fx_px: float,
    estimated_depth_m: float,
    min_feature_size_m: float = 0.008,
    max_crop_upscale: int = 4,
) -> dict[str, Any]:
    """Benchmark-legal 1:1 native pixel ROI crop + Nyquist optical wrist-zoom check (§1.4.3).

    Never re-renders simulator cameras above benchmark resolution. Extracts a native 1:1 crop (with optional
    nearest/lanczos display upscale ``<= 4x``) and recommends an ``eye_in_hand`` active wrist approach to
    ``15–20 cm`` (``0.9–1.2 mm/px``, ``~3x`` optical gain) when ground sample distance is Nyquist-limited.
    """
    rgb = np.asarray(img_rgb)
    H, W = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(float(v))) for v in bbox_xyxy_px]
    pad = 6
    cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
    cx1, cy1 = min(W, max(cx0 + 1, x1 + pad + 1)), min(H, max(cy0 + 1, y1 + pad + 1))
    native_crop = rgb[cy0:cy1, cx0:cx1].copy()

    fx_safe = max(float(fx_px), 1.0)
    z_safe = max(float(estimated_depth_m), 0.05)
    gsd_m_per_px = z_safe / fx_safe
    px_across_feature = float(min_feature_size_m) / max(gsd_m_per_px, 1e-9)
    nyquist_limited = px_across_feature < 4.0

    scale = max(1, min(int(max_crop_upscale), int(round(64.0 / max(cx1 - cx0, cy1 - cy0, 1)))))
    display_crop = (
        cv2.resize(native_crop, ((cx1 - cx0) * scale, (cy1 - cy0) * scale), interpolation=cv2.INTER_CUBIC)
        if scale > 1
        else native_crop
    )
    return {
        "crop_bbox_xyxy_px": [cx0, cy0, cx1, cy1],
        "native_crop_rgb": native_crop,
        "display_crop_rgb": display_crop,
        "display_upscale": scale,
        "gsd_mm_per_px": round(gsd_m_per_px * 1000.0, 3),
        "nyquist_limited": bool(nyquist_limited),
        "recommend_wrist_approach": bool(nyquist_limited),
        "recommended_wrist_standoff_m": [0.15, 0.20] if nyquist_limited else None,
    }
