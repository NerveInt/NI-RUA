"""VGGT-Omega object-height service (binds 127.0.0.1 by default; packaging and install: services/vggt_height/README.md).

Input per request: one RGB image (PNG/JPEG bytes, base64), the camera's calibrated intrinsics K (3x3),
camera-to-world T_world_camera (4x4, OpenCV optical axes right/down/forward) and the support (table)
height in the same world frame, plus the pixels of interest. Nothing else (no object names, no truth).

Method (see docs/vggt_height.md):
  1. one VGGT-Omega forward pass on the native image -> relative depth + confidence;
  2. back-project the depth with the CALIBRATED K and the known camera rotation ("unit-scale" points),
     RANSAC a near-horizontal plane (the table), scale s so the plane sits at support_z (per image);
  3. per pixel: object mask = SAM 2.1 point prompt at the pixel (default; fallback window), VGGT points in the
     mask (eroded 2 px, conf > p10, above support + 4 mm, DBSCAN 1 cm largest cluster) -> top = p98 z,
     center = (top + support) / 2.  method="window": 21x21 px window around the pixel, p98 z as top.
v2 (2026-10-20, object_table line): POST /object_table (automatic SAM 2.1 masks -> per-object VGGT geometry, see
object_table()) and plausibility flags on /height pixels (height above max, low depth confidence, contact
mismatch); /height values are unchanged.
v3 (2026-10-20, scene3d line): POST /points (voxel-downsampled VGGT point cloud of the image in the world frame, per point
confidence rank, source pixel and a near-robot flag, as a compressed npz) for NI-RUA features.scene3d; /height and
/object_table code and numerics are unchanged.
One shared process; requests are served FIFO by a single GPU worker thread; results per image are cached.
"""
import argparse
import atexit
import base64
import binascii
import collections
import concurrent.futures
import contextlib
import gc
import hashlib
import http.client
import io
import itertools
import json
import math
import os
import queue
import socket
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
import sys
from pathlib import Path

_SERVICE_THREAD_ENV_DEFAULTS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OPENCV_FOR_THREADS_NUM": "1",
    "RAYON_NUM_THREADS": "2",
}
if __name__ == "__main__":
    for _env_k, _env_v in _SERVICE_THREAD_ENV_DEFAULTS.items():
        os.environ.setdefault(_env_k, _env_v)

_SVC_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _SVC_REPO_ROOT not in sys.path:
    sys.path.insert(0, _SVC_REPO_ROOT)

from ni_rua.perception.intent_extraction import (  # noqa: E402
    QueryIntent,
    containment_fraction,
    evaluate_contained_submask,
    infer_query_intent,
    shape_preserving_erode,
    should_retain_fixture_candidate,
)

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    import torch
except ImportError:  # 允许在无 PyTorch 的纯 CPU 单测环境中导入与桩测试
    torch = None

try:
    from .multiview_cluster import (
        align_and_gate_extra_view,
        build_instance_id_map,
        compute_cavity_depth,
        compute_conf_rank,
        compute_surface_slices,
        voxel_connected_cluster,
        voxel_downsample_multiview,
    )
    from .support_surfaces import (
        DetectedSupportPlane,
        build_detected_surfaces_from_metric_planes,
        compute_local_support_snap,
        extract_sequential_planes_ransac,
        is_table_prior_id,
        sanitize_detected_surfaces,
        solve_multi_surface_scale_and_graph,
    )
except ImportError:
    from multiview_cluster import (  # type: ignore[no-redef]
        align_and_gate_extra_view,
        build_instance_id_map,
        compute_cavity_depth,
        compute_conf_rank,
        compute_surface_slices,
        voxel_connected_cluster,
        voxel_downsample_multiview,
    )
    from support_surfaces import (  # type: ignore[no-redef]
        DetectedSupportPlane,
        build_detected_surfaces_from_metric_planes,
        compute_local_support_snap,
        extract_sequential_planes_ransac,
        is_table_prior_id,
        sanitize_detected_surfaces,
        solve_multi_surface_scale_and_graph,
    )


def _env_nonneg_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    try:
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return val
    except (TypeError, ValueError):
        pass
    return float(default)


def _env_pos_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        val = int(str(raw).strip())
        if val >= 1:
            return val
    except (TypeError, ValueError):
        pass
    return int(default)


def _configure_cpu_thread_limits() -> dict[str, int]:
    """限制 VGGT 服务进程的 OpenMP/BLAS/PyTorch/OpenCV 线程数，防止高核宿主机线程风暴与 GIL 争抢。"""
    for env_k, env_v in _SERVICE_THREAD_ENV_DEFAULTS.items():
        os.environ.setdefault(env_k, env_v)
    torch_threads = _env_pos_int("TORCH_NUM_THREADS", 1)
    cv2_threads = _env_pos_int("OPENCV_FOR_THREADS_NUM", 1)
    if torch is not None:
        torch.set_num_threads(torch_threads)
        if hasattr(torch, "set_num_interop_threads"):
            with contextlib.suppress(RuntimeError):
                torch.set_num_interop_threads(1)
    cv2.setNumThreads(cv2_threads)
    return {"torch_num_threads": torch_threads, "cv2_num_threads": cv2_threads}


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("VGGT_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("VGGT_PORT", "8331")))
    ap.add_argument("--ckpt", default=os.environ.get("VGGT_CKPT", "weights/vggt_omega_1b_512.pt"))
    ap.add_argument("--sam", default=os.environ.get("SAM2_MODEL", "facebook/sam2.1-hiera-large"))
    ap.add_argument("--cache", type=int, default=48, help="images kept (reconstruction + SAM embedding)")
    ap.add_argument("--max_queue", type=int, default=64)
    ap.add_argument("--status", default="")
    ap.add_argument("--sam31", default=os.environ.get("SAM31_ENDPOINT", "http://127.0.0.1:8333"), help="SAM 3.1 text-prompt service (sam31/sam31_service.py)")
    ap.add_argument(
        "--min_exec_s",
        type=float,
        default=_env_nonneg_float("VGGT_MIN_EXEC_S", 1.5),
        help="minimum remaining timeout budget (s) required before starting GPU inference (capped at 25%% of request timeout_s)",
    )
    return ap


args = build_arg_parser().parse_args([])
DEV = "cuda"
DEBUG_DIR = os.environ.get("OT_DEBUG_DIR", "")   # dev only: dump the object masks of each /object_table call
VERSION = "vggt-height-v2"
SERVICE_CAPS = ["points_image_sha256", "priority_queue", "stage_timing_v1", "feature_cache_domain_v1", "single_writer_boundary_v1"]
MAX_REQUEST_BYTES = 64 * 1024 * 1024
CUDA_FATAL_ERROR: str | None = None
WIN = 10                    # window half width (px), fixed a priori in section 9


class UpstreamServiceError(RuntimeError):
    """SAM 3.1 等上游依赖服务不可达、超时或返回 5xx 时抛出的显式基础设施错误。"""


def _is_valid_sha256_hex(val) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in val)


def _parse_cam_inputs(req):
    """校验并解码请求中的 `image_b64`、`K`、`T_world_camera` 与 `support_z_m`，非法入参统一抛出 `ValueError`。"""
    if not isinstance(req, dict):
        raise ValueError("request_must_be_object")
    for field in ("image_b64", "K", "T_world_camera", "support_z_m"):
        if field not in req:
            raise ValueError(f"missing_required_field:{field}")
    if not isinstance(req["image_b64"], str) or not req["image_b64"]:
        raise ValueError("invalid_image_b64")
    data = base64.b64decode(req["image_b64"])
    try:
        K = np.asarray(req["K"], np.float64).reshape(3, 3)
        T = np.asarray(req["T_world_camera"], np.float64).reshape(4, 4)
        support_z = float(req["support_z_m"])
    except TypeError as exc:
        raise ValueError("invalid_camera_geometry") from exc
    if not (np.isfinite(K).all() and np.isfinite(T).all() and math.isfinite(support_z)):
        raise ValueError("nonfinite_camera_geometry")
    return data, K, T, support_z


def _parse_points_inputs(req):
    """校验 `/points` 入参：支持传 `image_b64`（字节优先）或仅传 64 位十六进制 `image_sha256` 命中 `CACHE`。"""
    if not isinstance(req, dict):
        raise ValueError("request_must_be_object")
    for field in ("K", "T_world_camera", "support_z_m"):
        if field not in req:
            raise ValueError(f"missing_required_field:{field}")
    has_sha = "image_sha256" in req and req["image_sha256"] is not None
    if has_sha and not _is_valid_sha256_hex(req["image_sha256"]):
        raise ValueError("invalid_image_sha256")
    if "image_b64" in req and req["image_b64"] is not None:
        if not isinstance(req["image_b64"], str) or not req["image_b64"]:
            raise ValueError("invalid_image_b64")
        data = base64.b64decode(req["image_b64"])
        img_sha = hashlib.sha256(data).hexdigest()
    else:
        if not has_sha:
            raise ValueError("missing_required_field:image_b64")
        data = None
        img_sha = str(req["image_sha256"]).lower()
    try:
        K = np.asarray(req["K"], np.float64).reshape(3, 3)
        T = np.asarray(req["T_world_camera"], np.float64).reshape(4, 4)
        support_z = float(req["support_z_m"])
    except TypeError as exc:
        raise ValueError("invalid_camera_geometry") from exc
    if not (np.isfinite(K).all() and np.isfinite(T).all() and math.isfinite(support_z)):
        raise ValueError("nonfinite_camera_geometry")
    return data, img_sha, K, T, support_z
ABOVE = 0.004               # points above the support plane (m)
MAX_MASK_FRAC = 0.15        # SAM masks larger than this fraction of the image are support/background
VGGT = None
load_and_preprocess_images = None
LOAD_S = 0.0
MEM_LOADED_MB = 0.0


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def _cuda_ready() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def _inference_ctx():
    return torch.inference_mode() if torch is not None else contextlib.nullcontext()


def _sync_cuda():
    if _cuda_ready():
        torch.cuda.synchronize()


def _reset_peak_mem():
    if _cuda_ready():
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mb() -> float:
    return float(torch.cuda.max_memory_allocated() / 2**20) if _cuda_ready() else 0.0


def _to_numpy_f32(val) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "float"):
        val = val.float()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    return np.asarray(val, dtype=np.float32)


def load_runtime_model(parsed_args):
    """加载 VGGT-Omega 模型权重并记录显存指标。"""
    global VGGT, load_and_preprocess_images, LOAD_S, MEM_LOADED_MB
    from vggt_omega.models import VGGTOmega  # noqa: E402
    from vggt_omega.utils.load_fn import load_and_preprocess_images as _load_fn  # noqa: E402

    load_and_preprocess_images = _load_fn
    t0 = time.time()
    VGGT = VGGTOmega().to(DEV).eval()
    log("vggt load_state_dict", VGGT.load_state_dict(torch.load(parsed_args.ckpt, map_location="cpu", weights_only=True)))
    torch.cuda.synchronize()
    LOAD_S = time.time() - t0
    MEM_LOADED_MB = torch.cuda.memory_allocated() / 2**20
    log(f"models loaded in {LOAD_S:.1f}s, allocated {MEM_LOADED_MB:.0f} MB (VGGT-Omega only; segmentation via SAM 3.1)")


# ------------------------------------------------------------------ geometry (analyze.py, generalized to any T)
def fit_table(X1, conf, cam_z, support_z, rng, thr_rel=0.004, iters=400, *, conf_p10=None, max_sub=20000, _plane_out=None):
    """RANSAC near-horizontal plane on unit-scale world-oriented points X1 (origin at the camera centre).

    Only rays pointing into the half-space of ``z = support_z`` relative to ``cam_z`` (``(support_z - cam_z) * dz > 0``)
    can intersect ``z = support_z`` at a positive metric scale ``s > 0``; restricting candidates to that half-space
    prevents an upward-tilted wrist camera (e.g. at a ``clear_view`` pose) from fitting a horizontal ceiling in the
    upper image instead of the table in the lower image.
    """
    dz_support = float(support_z - cam_z)
    if not math.isfinite(dz_support) or abs(dz_support) <= 1e-6:
        raise ValueError("invalid_support_scale")
    p10 = float(np.percentile(conf, 10)) if conf_p10 is None else float(conf_p10)
    conf_ok = ((conf >= p10) & (conf > 0)) if float(np.max(conf)) <= p10 + 1e-6 else (conf > p10)
    valid_flat = (conf_ok & ((X1[..., 2] * dz_support) > 0)).reshape(-1)
    idx = np.flatnonzero(valid_flat)
    if len(idx) < 3:
        raise ValueError("no_horizontal_support_plane")
    pts = X1.reshape(-1, 3)
    is_f32 = pts.dtype == np.float32
    pts_valid = np.ascontiguousarray(pts[idx], dtype=np.float32 if is_f32 else np.float64)
    n_sub = min(len(idx), int(max_sub))
    sub_local = rng.choice(len(idx), size=n_sub, replace=False)
    pts_sub = np.ascontiguousarray(pts_valid[sub_local])
    if is_f32 and len(pts_valid) > 32768:
        norms_sq = pts_sub[:, 0] ** 2 + pts_sub[:, 1] ** 2 + pts_sub[:, 2] ** 2
    else:
        norms_sq = pts_valid[:, 0] ** 2 + pts_valid[:, 1] ** 2 + pts_valid[:, 2] ** 2
    thr = thr_rel * float(np.sqrt(np.median(norms_sq)))
    cos_lim = math.cos(math.radians(25))
    if is_f32:
        tri_local = rng.integers(0, n_sub, size=(iters, 3))
        tri_local = tri_local[
            (tri_local[:, 0] != tri_local[:, 1])
            & (tri_local[:, 1] != tri_local[:, 2])
            & (tri_local[:, 0] != tri_local[:, 2])
        ]
        if len(tri_local) == 0:
            raise ValueError("no_horizontal_support_plane")
    else:
        # float64 路径保持与历史 rng.choice(sub, 3, replace=False) 完全同序的随机数消费
        tri_local = np.empty((iters, 3), dtype=np.int64)
        for k in range(iters):
            tri_local[k] = rng.choice(n_sub, 3, replace=False)
    a = pts_sub[tri_local[:, 0]].astype(np.float64, copy=False)
    b = pts_sub[tri_local[:, 1]].astype(np.float64, copy=False)
    c = pts_sub[tri_local[:, 2]].astype(np.float64, copy=False)
    raw_n = np.cross(b - a, c - a)
    nn = np.sqrt(raw_n[:, 0] ** 2 + raw_n[:, 1] ** 2 + raw_n[:, 2] ** 2)
    ok_n = nn >= 1e-12
    if not ok_n.any():
        raise ValueError("no_horizontal_support_plane")
    n_mat = raw_n[ok_n] / nn[ok_n, None]
    a_ok = a[ok_n]
    flip = n_mat[:, 2] < 0.0
    n_mat[flip] = -n_mat[flip]
    tilt_ok = n_mat[:, 2] >= cos_lim
    if not tilt_ok.any():
        raise ValueError("no_horizontal_support_plane")
    n_mat = np.ascontiguousarray(n_mat[tilt_ok], dtype=np.float64)
    d_vec = -np.einsum("ij,ij->i", n_mat, a_ok[tilt_ok])

    # float32 向量化评分（与 AVX-512 SGEMM 对齐），再在完整内点上以 float64 精炼法向与尺度
    pts_sub_s = pts_sub if is_f32 else pts_sub.astype(np.float32)
    n_mat_s = n_mat.astype(np.float32)
    d_vec_s = d_vec.astype(np.float32)
    thr_s = np.float32(thr)
    best_idx, best_n = -1, -1
    for st in range(0, len(n_mat_s), 64):
        dist = pts_sub_s @ n_mat_s[st : st + 64].T
        dist += d_vec_s[st : st + 64]
        np.abs(dist, out=dist)
        cnts = (dist < thr_s).sum(axis=0)
        loc_i = int(np.argmax(cnts))
        loc_c = int(cnts[loc_i])
        if loc_c > best_n:
            best_n = loc_c
            best_idx = st + loc_i
    n = n_mat[best_idx]
    d = float(d_vec[best_idx])
    dist_v = pts_valid @ n.astype(pts_valid.dtype, copy=False)
    dist_v += pts_valid.dtype.type(d)
    np.abs(dist_v, out=dist_v)
    inl_v = dist_v < thr
    Q = pts_valid[inl_v]
    if is_f32 and len(Q) > 16384:
        Q_pca = Q[:: max(1, len(Q) // 16384)].astype(np.float64)
    else:
        Q_pca = Q.astype(np.float64, copy=False)
    cen = Q_pca.mean(0)
    qc = Q_pca - cen
    _, vecs = np.linalg.eigh(qc.T @ qc)
    v = vecs[:, 0]
    n = v if v[2] > 0 else -v
    d = float(-n @ cen)
    dist_v2 = pts_valid @ n.astype(pts_valid.dtype, copy=False)
    dist_v2 += pts_valid.dtype.type(d)
    np.abs(dist_v2, out=dist_v2)
    inl_v2 = dist_v2 < thr
    zs = pts_valid[inl_v2, 2].astype(np.float64, copy=False)
    if is_f32 and len(zs) > 32768:
        q_step = max(1, len(zs) // 16384)
        zs_q = zs[::q_step]
        plane_d_q = dist_v2[inl_v2][::q_step].astype(np.float64, copy=False)
    else:
        zs_q = zs
        plane_d_q = dist_v2[inl_v2].astype(np.float64, copy=False)
    s = float(np.median((support_z - cam_z) / zs_q))
    if not (math.isfinite(s) and s > 0):
        raise ValueError("invalid_support_scale")
    if isinstance(_plane_out, dict):
        _plane_out["normal"] = n
        _plane_out["centroid"] = cen
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    resid = np.abs(cam_z + s * zs_q - support_z)
    p50_r, p90_r = np.percentile(resid, [50, 90])
    plane_resid = s * plane_d_q
    return s, dict(
        tilt_deg=tilt,
        residual_p50_m=float(p50_r),
        residual_p90_m=float(p90_r),
        plane_residual_p50_m=float(np.median(plane_resid)),
        inlier_frac=float(inl_v2.sum()) / float(valid_flat.size),
    )


_DEFAULT_FIT_TABLE = fit_table


def _vggt_preprocess_tag(H0: int, W0: int, *, s_views: int = 1) -> str:
    """确定性计算与 `_run_vggt_batch` 完全一致的预处理标签，供特征缓存键索引。"""
    if s_views == 1 and (H0 % 16 != 0 or W0 % 16 != 0) and load_and_preprocess_images is not None and torch is not None:
        return "balanced_512"
    h_net = H0 if H0 % 16 == 0 else max(16, int(round(H0 / 16.0)) * 16)
    w_net = W0 if W0 % 16 == 0 else max(16, int(round(W0 / 16.0)) * 16)
    mode = "native" if (h_net == H0 and w_net == W0) else "resized"
    return f"{mode}_{h_net}x{w_net}"


def _run_vggt_batch(imgs_rgb):
    """将单视角或多视角 RGB 图像组装为 `[S, 3, H, W]` Batch 一次送入 `VGGTOmega` 前向并还原至各自原始分辨率。"""
    s_views = len(imgs_rgb)
    H0, W0 = imgs_rgb[0].shape[:2]
    with GPU_LOCK:
        t = time.time()
        if s_views == 1 and (H0 % 16 != 0 or W0 % 16 != 0) and load_and_preprocess_images is not None and torch is not None:
            with tempfile.NamedTemporaryFile(prefix="vggt_svc_", suffix=".png", delete=True) as tmp:
                Image.fromarray(imgs_rgb[0]).save(tmp.name)
                ims = load_and_preprocess_images([tmp.name], mode="balanced", image_resolution=512).to(DEV)
            mode = "balanced"
        else:
            h_net = H0 if H0 % 16 == 0 else max(16, int(round(H0 / 16.0)) * 16)
            w_net = W0 if W0 % 16 == 0 else max(16, int(round(W0 / 16.0)) * 16)
            mode = "native" if (h_net == H0 and w_net == W0) else "resized"
            aligned = [
                im if im.shape[:2] == (h_net, w_net) else cv2.resize(im, (w_net, h_net), interpolation=cv2.INTER_LINEAR)
                for im in imgs_rgb
            ]
            batch_np = np.stack(aligned, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
            if torch is not None:
                ims = torch.from_numpy(batch_np).to(DEV if _cuda_ready() else "cpu")
            else:
                ims = batch_np

        with _inference_ctx():
            pr = VGGT(ims)
        _sync_cuda()
        dt = time.time() - t
    h_out, w_out = int(ims.shape[-2]), int(ims.shape[-1])
    depths_raw = _to_numpy_f32(pr["depth"]).reshape(s_views, h_out, w_out)
    confs_raw = _to_numpy_f32(pr["depth_conf"]).reshape(s_views, h_out, w_out)
    depths, confs = [], []
    for idx_v, im in enumerate(imgs_rgb):
        Hi, Wi = im.shape[:2]
        d_i, c_i = depths_raw[idx_v], confs_raw[idx_v]
        if (h_out, w_out) != (Hi, Wi):
            d_i = cv2.resize(d_i, (Wi, Hi), interpolation=cv2.INTER_LINEAR)
            c_i = cv2.resize(c_i, (Wi, Hi), interpolation=cv2.INTER_LINEAR)
        depths.append(d_i)
        confs.append(c_i)
    return depths, confs, mode, dt


def _parse_workspace_bounds(req):
    w_min_raw = req.get("workspace_min_m")
    w_max_raw = req.get("workspace_max_m")
    if w_min_raw is None or w_max_raw is None:
        return None, None
    w_min = np.asarray(w_min_raw, dtype=np.float64).reshape(3)
    w_max = np.asarray(w_max_raw, dtype=np.float64).reshape(3)
    if not (np.isfinite(w_min).all() and np.isfinite(w_max).all()) or np.any(w_min >= w_max):
        raise ValueError("invalid_workspace_bounds")
    return w_min, w_max


def _parse_optional_metric_depth(req, H: int | None = None, W: int | None = None) -> np.ndarray | None:
    raw_b64 = req.get("metric_depth_f32_b64")
    if not raw_b64:
        return None
    shape_raw = req.get("metric_depth_shape")
    if not isinstance(shape_raw, (list, tuple)) or len(shape_raw) != 2:
        raise ValueError("invalid_metric_depth_shape")
    dh, dw = int(shape_raw[0]), int(shape_raw[1])
    if H is not None and W is not None and (dh, dw) != (H, W):
        raise ValueError("metric_depth_shape_mismatch")
    buf = base64.b64decode(raw_b64)
    arr = np.frombuffer(buf, dtype=np.float32)
    if arr.size != dh * dw:
        raise ValueError("metric_depth_byte_size_mismatch")
    return arr.reshape(dh, dw).astype(np.float64)


def _local_plane_noise_m(
    surfaces,
    table: dict,
    *,
    default_m: float,
    matched_surface_id: str | None = None,
) -> float:
    """Estimate orthogonal plane-fit noise (m) without global monocular plane tilt inflation."""
    if surfaces:
        chosen = None
        if matched_surface_id:
            chosen = next((sf for sf in surfaces if sf.surface_id == matched_surface_id), None)
        if chosen is None:
            chosen = next((sf for sf in surfaces if is_table_prior_id(sf.surface_id)), None)
        if chosen is None:
            chosen = max(surfaces, key=lambda sf: int(sf.inlier_count))
        return max(0.0, float(chosen.fit_rms_m))
    if "plane_residual_p50_m" in table:
        return max(0.0, 1.4826 * float(table["plane_residual_p50_m"]))
    if "residual_p50_m" in table:
        return max(0.0, 1.4826 * float(table["residual_p50_m"]))
    return float(default_m)


def _reconstruct_from_depth(
    depth,
    conf,
    K,
    T,
    support_z,
    dt,
    mode,
    allow_no_table=False,
    *,
    prior_support_surfaces=None,
    workspace_min_m=None,
    workspace_max_m=None,
    metric_depth_m=None,
    cached_scale_hint=None,
):
    H, W = depth.shape[:2]
    if metric_depth_m is not None:
        u_ray = (np.arange(W, dtype=np.float64) + 0.5 - K[0, 2]) / K[0, 0]
        v_ray = (np.arange(H, dtype=np.float64) + 0.5 - K[1, 2]) / K[1, 1]
        d_m = np.asarray(metric_depth_m, dtype=np.float64).reshape(H, W)
        Pc_m = np.empty((H, W, 3), dtype=np.float64)
        Pc_m[..., 0] = u_ray[None, :] * d_m
        Pc_m[..., 1] = v_ray[:, None] * d_m
        Pc_m[..., 2] = d_m
        X = T[:3, 3] + (Pc_m @ T[:3, :3].T)
        valid_m = np.isfinite(d_m) & (d_m > 1e-4)
        min_inl_rgbd = max(20, min(80, int(0.01 * H * W)))
        planes = extract_sequential_planes_ransac(
            X,
            valid_m,
            max_planes=4,
            max_tilt_deg=60.0,
            abs_thr_m=0.008,
            min_inliers=min_inl_rgbd,
        )
        surfaces = build_detected_surfaces_from_metric_planes(
            planes,
            X,
            prior_surfaces=prior_support_surfaces,
            min_inliers=min_inl_rgbd,
            support_z_m=support_z,
        )
        table = dict(
            scale_source="calibrated_rgbd",
            tilt_deg=float(surfaces[0].tilt_deg) if surfaces else 0.0,
            residual_p50_m=float(surfaces[0].fit_rms_m) if surfaces else 0.0,
            residual_p90_m=float(surfaces[0].fit_rms_m) * 1.6 if surfaces else 0.0,
            inlier_frac=float(surfaces[0].inlier_frac) if surfaces else 0.0,
            n_surfaces=len(surfaces),
        )
        raw_sigma_rgbd = _local_plane_noise_m(surfaces, {}, default_m=0.0003)
        return dict(
            X=X.astype(np.float32),
            conf=conf.astype(np.float32),
            conf_p10=float(np.percentile(conf, 10)),
            s=1.0,
            scale_source="calibrated_rgbd",
            scale_uncertainty_rel=0.0,
            sigma_fit_m=max(0.002, raw_sigma_rgbd),
            raw_sigma_fit_m=raw_sigma_rgbd,
            surfaces=surfaces,
            table=table,
            vggt_s=dt,
            mode=mode,
            hw=(H, W),
        )

    # VGGT 深度本身为 float32，采用 1D 射线广播 + float32 反投影减少 50% 内存流量并免去 meshgrid 分配
    u_r32 = ((np.arange(W, dtype=np.float32) + np.float32(0.5) - np.float32(K[0, 2])) / np.float32(K[0, 0]))
    v_r32 = ((np.arange(H, dtype=np.float32) + np.float32(0.5) - np.float32(K[1, 2])) / np.float32(K[1, 1]))
    d32 = np.asarray(depth, dtype=np.float32)
    Pc = np.empty((H, W, 3), dtype=np.float32)
    Pc[..., 0] = u_r32[None, :] * d32
    Pc[..., 1] = v_r32[:, None] * d32
    Pc[..., 2] = d32
    X1 = (Pc.reshape(-1, 3) @ np.ascontiguousarray(T[:3, :3].T, dtype=np.float32)).reshape(H, W, 3)
    p10_raw = float(np.percentile(conf, 10))
    conf_max = float(np.max(conf))
    rng = np.random.default_rng(0)
    surfaces: list[DetectedSupportPlane] = []
    scale_source = "multi_surface_ransac"
    scale_unc_rel = 0.0
    sigma_fit_m = 0.005
    raw_sigma_fit_m = 0.0
    X_f32 = None

    has_multi_priors = bool(prior_support_surfaces)
    if has_multi_priors:
        ms = solve_multi_surface_scale_and_graph(
            X1,
            conf,
            T[:3, 3],
            support_z_m=support_z,
            prior_support_surfaces=prior_support_surfaces,
            workspace_min_m=workspace_min_m,
            workspace_max_m=workspace_max_m,
            min_plane_pixels=80,
            max_planes=4,
            seed=0,
        )
        if ms.get("ok"):
            s = float(ms["scale"])
            table = dict(ms["table_fit"], scale_source="multi_surface_ransac")
            surfaces = list(ms["surfaces"])
            scale_unc_rel = float(ms["scale_uncertainty_rel"])
            raw_sigma_fit_m = _local_plane_noise_m(
                surfaces,
                table,
                default_m=0.004,
                matched_surface_id=table.get("matched_surface_id"),
            )
            sigma_fit_m = max(0.002, raw_sigma_fit_m)
        elif cached_scale_hint is not None and float(cached_scale_hint) > 0:
            s = float(cached_scale_hint)
            scale_source = "cached_episode_scale"
            scale_unc_rel = 0.05
            table = dict(scale_source=scale_source, warning=ms.get("reason", "cached_fallback"))
        elif allow_no_table:
            s = 1.0
            scale_source = "unscaled_relative"
            scale_unc_rel = 1.0
            table = dict(error=str(ms.get("reason", "no_support_plane")), scale_source=scale_source)
        else:
            raise ValueError(str(ms.get("reason") or "no_horizontal_support_plane"))
    else:
        try:
            tbl_plane: dict = {}
            if fit_table is _DEFAULT_FIT_TABLE:
                s, table = fit_table(
                    X1, conf, T[2, 3], support_z, rng,
                    conf_p10=p10_raw, max_sub=6000, _plane_out=tbl_plane,
                )
            else:
                s, table = fit_table(X1, conf, T[2, 3], support_z, rng)
            # 原地缩放到世界坐标 float32，避免重复计算 Xw_tmp 与 X 的双份 7.4MB 分配
            X_f32 = X1 * np.float32(s)
            X_f32 += T[:3, 3].astype(np.float32)
            conf_ok_c = ((conf >= p10_raw) & (conf > 0)) if conf_max <= p10_raw + 1e-6 else (conf > p10_raw)
            valid_c = conf_ok_c & np.isfinite(d32)
            min_inl_mono = max(20, min(80, int(0.01 * H * W)))
            seed_planes = None
            if "normal" in tbl_plane and "centroid" in tbl_plane:
                n_tbl = tbl_plane["normal"]
                cen_w = T[:3, 3] + s * tbl_plane["centroid"]
                seed_planes = [(n_tbl, float(-n_tbl @ cen_w))]
            planes = extract_sequential_planes_ransac(
                X_f32,
                valid_c,
                max_planes=4,
                max_tilt_deg=60.0,
                abs_thr_m=0.010,
                min_inliers=min_inl_mono,
                seed_planes=seed_planes,
            )
            surfaces = build_detected_surfaces_from_metric_planes(
                planes,
                X_f32,
                prior_surfaces=[{"surface_id": "table", "kind": "horizontal", "origin_m": [T[0, 3], T[1, 3], support_z], "normal_world": [0.0, 0.0, 1.0]}],
                min_inliers=min_inl_mono,
                support_z_m=support_z,
            )
            p50 = float(table.get("residual_p50_m", 0.004))
            raw_sigma_fit_m = _local_plane_noise_m(surfaces, table, default_m=0.0)
            sigma_fit_m = max(0.002, raw_sigma_fit_m)
            scale_unc_rel = p50 / max(abs(float(support_z - T[2, 3])), 0.1)
        except ValueError as ex:
            X_f32 = None
            if cached_scale_hint is not None and math.isfinite(float(cached_scale_hint)) and float(cached_scale_hint) > 0:
                s = float(cached_scale_hint)
                scale_source = "cached_episode_scale"
                scale_unc_rel = 0.05
                table = dict(scale_source=scale_source, warning=str(ex))
            elif allow_no_table:
                s, table = 1.0, dict(error=str(ex), scale_source="unscaled_relative")
                scale_source = "unscaled_relative"
                scale_unc_rel = 1.0
            else:
                raise
    if X_f32 is None:
        X_f32 = X1 * np.float32(s)
        X_f32 += T[:3, 3].astype(np.float32)
    eff_p10 = min(p10_raw, conf_max - 1e-6) if conf_max > 0.0 else p10_raw
    return dict(
        X=X_f32,
        conf=conf.astype(np.float32),
        conf_p10=eff_p10,
        s=s,
        scale_source=scale_source,
        scale_uncertainty_rel=scale_unc_rel,
        sigma_fit_m=sigma_fit_m,
        raw_sigma_fit_m=raw_sigma_fit_m,
        surfaces=surfaces,
        table=table,
        vggt_s=dt,
        mode=mode,
        hw=(H, W),
    )


def reconstruct(img_rgb, K, T, support_z, allow_no_table=False, **recon_kwargs):
    depths, confs, mode, dt = _run_vggt_batch([img_rgb])
    return _reconstruct_from_depth(
        depths[0],
        confs[0],
        K,
        T,
        support_z,
        dt,
        mode,
        allow_no_table=allow_no_table,
        **recon_kwargs,
    )


def reconstruct_multiview(main_img_rgb, K, T, support_z, extra_imgs_rgb, fallback_rec=None, **recon_kwargs):
    """将主视角与附加腕部视角拼成 `[S, 3, H, W]` Batch 一次送入 `VGGTOmega` 前向重建。"""
    depths, confs, mode, dt = _run_vggt_batch([main_img_rgb, *extra_imgs_rgb])
    try:
        rec_0 = _reconstruct_from_depth(
            depths[0],
            confs[0],
            K,
            T,
            support_z,
            dt,
            mode,
            allow_no_table=False,
            **recon_kwargs,
        )
    except ValueError:
        if fallback_rec is None:
            raise
        rec_0 = dict(fallback_rec, vggt_s=dt)
    extra_preds = list(zip(depths[1:], confs[1:]))
    return rec_0, extra_preds


K3 = np.ones((3, 3), np.uint8)


def estimate(rec, mask, support_z, *, fx=None):
    """analyze.py estimate(): VGGT points of a mask -> top (p98 z) and centre height."""
    m2, _ = shape_preserving_erode(mask, fx=float(fx) if fx is not None else 300.0)
    sel = m2 & (rec["conf"] > rec["conf_p10"])
    if sel.sum() < 5:
        sel = m2
    P = rec["X"][sel].astype(np.float64)
    if len(P) < 3:
        return None
    above = P[:, 2] > support_z + ABOVE
    if above.sum() >= 10:
        P = P[above]
    rng = np.random.default_rng(0)
    if len(P) > 4000:
        P = P[rng.choice(len(P), 4000, replace=False)]
    P_main, c_frac, _ = voxel_connected_cluster(P, voxel_m=0.01, min_samples=5)
    if c_frac > 0.0:
        P = P_main
    z98 = float(np.percentile(P[:, 2], 98))
    lo, hi = np.percentile(P[:, :2], 2, axis=0), np.percentile(P[:, :2], 98, axis=0)
    return dict(top_z_m=z98, n_points=int(len(P)), xy_extent_m=[float(v) for v in (hi - lo)],
                xy_center_m=[float(v) for v in (lo + hi) / 2])


def window(rec, u, v, support_z):
    H, W = rec["hw"]
    ui, vi = int(u), int(v)
    sl = (slice(max(0, vi - WIN), vi + WIN + 1), slice(max(0, ui - WIN), ui + WIN + 1))
    Pw = rec["X"][sl].reshape(-1, 3)
    cw = rec["conf"][sl].reshape(-1) > rec["conf_p10"]
    Pw = Pw[cw & (Pw[:, 2] > support_z + ABOVE)]
    if len(Pw) < 10:
        return None
    return dict(top_z_m=float(np.percentile(Pw[:, 2], 98)), n_points=int(len(Pw)))


_SAM31_CONN_LOCK = threading.Lock()
_SAM31_CONN_POOL: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
_SAM31_CONN_IDLE_TTL_S = 60.0


def _sam31_close_all_conns() -> None:
    with _SAM31_CONN_LOCK:
        buckets = list(_SAM31_CONN_POOL.values())
        _SAM31_CONN_POOL.clear()
    for bucket in buckets:
        for conn, _ in bucket:
            with contextlib.suppress(Exception):
                conn.close()


atexit.register(_sam31_close_all_conns)


def _sam31_acquire_conn(scheme: str, host: str, port: int, timeout_s: float) -> tuple[http.client.HTTPConnection, bool]:
    key = (scheme, host, port)
    now = time.monotonic()
    stale: list[http.client.HTTPConnection] = []
    chosen: http.client.HTTPConnection | None = None
    with _SAM31_CONN_LOCK:
        bucket = _SAM31_CONN_POOL.get(key)
        while bucket:
            conn, ts = bucket.pop()
            if (now - ts) > _SAM31_CONN_IDLE_TTL_S:
                stale.append(conn)
                continue
            chosen = conn
            break
    for old_conn in stale:
        with contextlib.suppress(Exception):
            old_conn.close()
    if chosen is not None:
        chosen.timeout = timeout_s
        if chosen.sock is not None:
            with contextlib.suppress(OSError):
                chosen.sock.settimeout(timeout_s)
        return chosen, True
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout_s)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    return conn, False


def _sam31_release_conn(scheme: str, host: str, port: int, conn: http.client.HTTPConnection) -> None:
    key = (scheme, host, port)
    evicted: list[http.client.HTTPConnection] = []
    with _SAM31_CONN_LOCK:
        if key not in _SAM31_CONN_POOL and len(_SAM31_CONN_POOL) >= 8:
            oldest_key = next(iter(_SAM31_CONN_POOL))
            evicted.extend(c for c, _ in _SAM31_CONN_POOL.pop(oldest_key, ()))
        bucket = _SAM31_CONN_POOL.setdefault(key, [])
        if len(bucket) < 4:
            bucket.append((conn, time.monotonic()))
            conn = None  # type: ignore[assignment]
    for old_conn in evicted:
        with contextlib.suppress(Exception):
            old_conn.close()
    if conn is not None:
        with contextlib.suppress(Exception):
            conn.close()


def _sam31_post_json(path: str, body: dict, timeout_s: float, *, return_status: bool = False):
    """调用 SAM 3.1 服务 JSON 接口，复用 HTTP/1.1 Keep-Alive 连接；`return_status=True` 时原样返回 `(status, json)` 保留 4xx。"""
    base = args.sam31.rstrip("/")
    parsed = urlsplit(base)
    scheme = (parsed.scheme or "http").lower()
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    req_path = (parsed.path.rstrip("/") + path) if parsed.path else path
    payload = json.dumps(body).encode()
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(payload)),
        "Connection": "keep-alive",
    }

    for attempt in range(2):
        conn, reused = _sam31_acquire_conn(scheme, host, port, float(timeout_s))
        try:
            conn.request("POST", req_path, body=payload, headers=headers)
            if conn.sock is not None:
                with contextlib.suppress(OSError):
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            resp = conn.getresponse()
            raw = resp.read()
            status = int(resp.status)
            close_hdr = str(resp.getheader("Connection") or "").lower()
            if resp.will_close or close_hdr == "close" or status >= 400:
                with contextlib.suppress(Exception):
                    conn.close()
            else:
                _sam31_release_conn(scheme, host, port, conn)
        except (http.client.RemoteDisconnected, http.client.CannotSendRequest, BrokenPipeError, ConnectionResetError) as err:
            with contextlib.suppress(Exception):
                conn.close()
            if reused and attempt == 0:
                continue
            raise UpstreamServiceError(f"sam31_unreachable: {type(err).__name__}: {err}"[:200]) from err
        except (http.client.HTTPException, TimeoutError, OSError) as err:
            with contextlib.suppress(Exception):
                conn.close()
            raise UpstreamServiceError(f"sam31_unreachable: {type(err).__name__}: {err}"[:200]) from err

        if status >= 400:
            try:
                ans = json.loads(raw or b"{}")
                if not isinstance(ans, dict):
                    ans = {"status": "error", "error": f"http_{status}"}
            except ValueError:
                ans = {"status": "error", "error": f"http_{status}"}
            if status >= 500:
                raise UpstreamServiceError(f"sam31_http_{status}: {ans.get('error', '')}"[:200]) from None
            return (status, ans) if return_status else ans

        ans = json.loads(raw)
        if not isinstance(ans, dict):
            raise UpstreamServiceError(f"sam31_non_object_response:{path}")
        return (status, ans) if return_status else ans

    raise UpstreamServiceError("sam31_unreachable: keepalive_retry_exhausted")


def sam31_points(image_b64, points, H, W, timeout_s=60.0, *, pixel_domain=None, priority=None):
    """SAM 3.1 interactive point prompts on the SAM 3.1 service -> [(masks (3,H,W) bool, ious (3,))]."""
    if not len(points):
        return []
    body = dict(image_b64=image_b64, points=[[float(u), float(v)] for u, v in points], phrases=[])
    if pixel_domain:
        body["pixel_domain"] = str(pixel_domain)
    if priority:
        body["priority"] = "progress" if str(priority).strip().lower() == "low" else str(priority)
    ans = _sam31_post_json("/segment", body, timeout_s)
    if ans.get("status") != "ok":
        raise RuntimeError(str(ans.get("error", "sam31_error"))[:200])
    if list(ans["image_size"]) != [W, H]:
        raise RuntimeError(f"sam31_image_size {ans['image_size']} != {[W, H]}")
    out = []
    for pt_res in ans.get("points") or []:
        ms = [np.unpackbits(np.frombuffer(base64.b64decode(m["mask_b64"]), np.uint8))[:H * W].reshape(H, W).astype(bool)
              for m in pt_res["masks"]]
        masks = np.stack(ms, axis=0) if ms else np.zeros((0, H, W), bool)
        ious = np.asarray([float(m["iou"]) for m in pt_res["masks"]], np.float32)
        out.append((masks, ious))
    return out


_DEFAULT_SAM31_POINTS = sam31_points


def pick_mask(masks, iou, u, v):
    """Highest predicted IoU among masks that contain the pixel and are not support/background-sized."""
    H, W = masks.shape[-2:]
    ui, vi = min(int(u), W - 1), min(int(v), H - 1)
    cand = [(float(q), i) for i, q in enumerate(iou) if masks[i][vi, ui] and masks[i].sum() <= MAX_MASK_FRAC * H * W]
    if not cand:
        return None, None
    q, i = max(cand)
    return masks[i], q


# ------------------------------------------------------------------ object table (NI-RUA features.object_table)
# POST /object_table {image_b64, K, T_world_camera, support_z_m, pixels?, robot_segments_m?, max_objects?,
#                     max_object_height_m?, allow_geom_fallback?, params?, timeout_s?}
# Automatic SAM 2.1 masks (point-prompt grid restricted to pixels whose VGGT point lies above the support plane)
# -> drop support / background / robot masks -> per mask VGGT points -> centre, top, bottom, footprint (PCA yaw,
# length, width), principal-axis tilt, support relation, depth confidence, plausibility flags. No names, no truth.
OT_VERSION = "object-table-v5-hp1"
OT = dict(stride=8, min_above=0.002, bg_height=0.45, max_area_frac=0.08, min_area=40, iou=0.50, stab=0.80, min_relief=0.002,
          relief_sigma_multiplier=1.75, suppress_non_fixture_color_submasks=True,
          control_element_min_collar_step_m=0.0015,
          above_frac=0.30, overlap=0.3, batch=64, robot_radius=0.05, robot_frac=0.5, cluster_frac=0.6,
          contact_margin=0.03, max_object_height=0.30, low_conf_rank=0.25, support_gap=0.02, order="area",
          floating=0.03, reanchor=1, reanchor_mode="thickness", reanchor_margin=0.0, reuse_iou=0.5, mask_core=0,
          seg_backend="sam31", label_thr=0.4, label_max=20, label_iou=0.5, text_max_area_frac=0.08, auto_with_labels=0,
          auto_phrase="object", part_frac=0.5, geom_fallback=True)
# object-table-v5 (2026-10-20): optional request field labels:[str] (phrases chosen by the CALLER, never by this service).
# seg_backend "sam31" (default): each phrase -> SAM 3.1 text-prompted instance masks (sam31_service.py, label_thr) -> the
# same filters and geometry as the automatic masks; an instance overlapping an already chosen object (IoU >= label_iou)
# adds its phrase to that object. With labels the automatic SAM 2.1 grid is skipped (auto_with_labels=1 keeps it).
# Every object carries label / label_score / labels; the response lists per phrase the object indices and a status.
# With seg_backend "sam31" the class-agnostic auto_phrase below is always sent, so the automatic SAM 2.1 grid runs only
# with seg_backend "sam21" or auto_phrase "" and no labels; a failing SAM 3.1 service raises sam31_unavailable (no grid
# fallback, and a VGGT-only deployment does not load SAM 2.1).
# Requested pixels always use the SAM 2.1 point prompt with the v4 reuse rule.
# Automatic part (seg_backend sam31): the class-agnostic prompt auto_phrase ("object"; a fixed generic word, not an
# object name) runs with the caller's phrases; its instances are added after the labelled ones, unlabelled, unless they
# repeat a chosen object (IoU >= label_iou) or lie mostly (> part_frac of their area) inside one. auto_phrase "" = labels only.
# Response field generic {phrase, threshold, n_instances, max_score} (when auto_phrase ran on SAM 3.1): instances of the
# generic phrase at or above label_thr and the highest score of any of its candidates (also below label_thr; null when the
# sidecar does not report it). A small max_score with n_instances 0 means the detector found nothing it calls an
# "object" at this threshold, not that the table is empty: detector confidence for the generic word depends on the image
# domain (measured 2026-12-04: about 0.55-0.62 on the RoboDojo reference frame, 0.24-0.43 on real SO-101 overhead frames),
# while caller phrases naming the objects score 0.7-0.96 on the same real frames.
# reanchor_mode: "always" = rescale every floating object (lowest visible point > floating above the support plane,
# no supporting object) onto the table (object-table-v1); "thickness" = rescale only when the floating height
# (low_z - support_z) also exceeds the visible thickness of the raw point set (top_z - low_z) + reanchor_margin.
# Objects whose bottom is hidden (spheres, drawers) are then kept as measured and flagged "floating".
# object-table-v4 (2026-10-20): a requested pixel reuses an automatic object only when the pixel lies in that mask's core (its largest
# connected component; a SAM mask can contain detached parts, e.g. the rack mask also covering a separate white tube)
# AND the point-prompt mask at the pixel overlaps the object's mask by IoU >= reuse_iou; otherwise the point-prompt
# mask becomes a new object. Requested pixels that resolve to the same object are marked (same_object_as, status
# "ok_same_object"). mask_core=1 (default off) also cuts every automatic mask to its core before the greedy selection.


def _span_px(mask):
    ys, xs = np.nonzero(mask)
    return float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())) if len(xs) else 0.0


def _erode(mask, *, thin=False, fx=None):
    _ = thin
    eroded, _ = shape_preserving_erode(mask, fx=float(fx) if fx is not None else 300.0)
    return eroded


def _seg_dist(P, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((P - a) @ d) / max(float(d @ d), 1e-12), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * d), axis=1)


def _shape(P):
    """Geometry of a cleaned point set (world, metres): footprint centre/extent/yaw, top/low, 3D axis tilt."""
    top, low = float(np.percentile(P[:, 2], 98)), float(np.percentile(P[:, 2], 2))
    xy = P[:, :2]
    c0 = xy.mean(0)
    w, v = np.linalg.eigh(np.cov((xy - c0).T) + 1e-12 * np.eye(2))
    major, minor = v[:, 1], v[:, 0]
    yaw = math.degrees(math.atan2(major[1], major[0]))
    yaw = (yaw + 90.0) % 180.0 - 90.0
    a1, a2 = (xy - c0) @ major, (xy - c0) @ minor
    l_lo, l_hi = np.percentile(a1, [2, 98])
    w_lo, w_hi = np.percentile(a2, [2, 98])
    centre_xy = c0 + major * (l_lo + l_hi) / 2 + minor * (w_lo + w_hi) / 2
    w3, v3 = np.linalg.eigh(np.cov((P - P.mean(0)).T) + 1e-12 * np.eye(3))
    return dict(centre_xy=[float(x) for x in centre_xy], top_z_m=top, low_z_m=low, yaw_deg=float(yaw),
                length_m=float(l_hi - l_lo), width_m=float(w_hi - w_lo),
                axis_tilt_deg=float(math.degrees(math.acos(min(1.0, abs(v3[2, 2]))))),
                elongation=float(math.sqrt(max(w3[2], 0) / max(w3[1], 1e-12))))


def object_stats(rec, mask, support_z, T, K, floating=None, *, explicit=False, return_points=False):
    """VGGT points of one mask -> geometry + quality (no names)."""
    cols = np.flatnonzero(mask.any(axis=0))
    if cols.size == 0:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    H, W = mask.shape
    fx_val = float(K[0, 0])
    pad = max(2, int(round(0.003 * (fx_val if math.isfinite(fx_val) and fx_val > 0.0 else 300.0))) + 1)
    r0, r1 = max(0, int(rows[0]) - pad), min(H, int(rows[-1]) + pad + 1)
    c0, c1 = max(0, int(cols[0]) - pad), min(W, int(cols[-1]) + pad + 1)
    m_crop = mask[r0:r1, c0:c1]
    conf = rec["conf"]
    conf_crop = conf[r0:r1, c0:c1]
    X_crop = rec["X"][r0:r1, c0:c1]

    m2 = _erode(m_crop, fx=fx_val)
    sel = m2 & (conf_crop > rec["conf_p10"])
    if int(sel.sum()) < 5:
        sel = m2
    if int(sel.sum()) < 5:
        sel = m_crop
    P = X_crop[sel].astype(np.float64)
    if len(P) < 5:
        return None
    above = P[:, 2] > support_z + ABOVE
    if explicit and len(P) < 45:
        if above.mean() >= 0.5 and above.sum() >= 20:
            P = P[above]
    elif above.sum() >= 10:
        P = P[above]
    rng = np.random.default_rng(0)
    if len(P) > 4000:
        P = P[rng.choice(len(P), 4000, replace=False)]
    min_samp = min(5, max(3, len(P) // 2))
    P_main, cluster_frac, _ = voxel_connected_cluster(P, voxel_m=0.01, min_samples=min_samp)
    if cluster_frac > 0.0 and (not explicit or len(P_main) >= 5):
        P = P_main
    if len(P) < 5:
        return None
    shape = _shape(P)
    # In-place camera-ray stretching to the support plane is permanently abolished (§1.4.2):
    # raw measured coordinates are always preserved; local support contact hypotheses are computed non-destructively.
    _ = floating
    reanchored = None
    # depth confidence of the mask pixels as a rank within this image (0 = least confident pixel of the image)
    cm = conf_crop[m2]
    flat = rec.get("_conf_sorted")
    if flat is None:
        flat = np.sort(conf.reshape(-1))
        rec["_conf_sorted"] = flat
    rank = np.searchsorted(flat, cm) / flat.size
    ys_c, xs_c = np.nonzero(m_crop)
    vmax_c = ys_c.max()
    bot_c = xs_c[ys_c >= vmax_c - 2]
    ub, vb = float(np.median(bot_c)) + float(c0) + 0.5, float(vmax_c + r0) + 0.5
    d = T[:3, :3] @ np.array([(ub - K[0, 2]) / K[0, 0], (vb - K[1, 2]) / K[1, 1], 1.0])
    contact = None
    if d[2] < -1e-6:
        s = (support_z - T[2, 3]) / d[2]
        contact = (T[:3, 3] + s * d)[:2]
    fwd = T[:3, 2][:2]
    fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
    gap = (lambda xy: float(fwd @ (np.asarray(xy) - contact)) if contact is not None else None)
    out = dict(shape, contact_gap_m=gap(shape["centre_xy"]), reanchored=reanchored,
               n_points=int(len(P)), cluster_frac=cluster_frac, conf_rank_p50=float(np.median(rank)),
               conf_rank_p10=float(np.percentile(rank, 10)), conf_p50=float(np.median(cm)), mask_px=int(m_crop.sum()))
    if return_points:
        out["_clean_points"] = P
    return out


def relief(rec, mask, support_z, *, fx=None):
    """p75 height of the mask minus the median height of a ring around it (both VGGT, metres)."""
    cols = np.flatnonzero(mask.any(axis=0))
    if cols.size == 0:
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    H, W = mask.shape
    # 裁剪至包围盒外扩 6px（对齐 6 次 3x3 膨胀半径），避免每个物体做全图膨胀与高度差
    r0, r1 = max(0, int(rows[0]) - 6), min(H, int(rows[-1]) + 7)
    c0, c1 = max(0, int(cols[0]) - 6), min(W, int(cols[-1]) + 7)
    m_crop = mask[r0:r1, c0:c1]
    m_u8 = m_crop.astype(np.uint8)
    ring = (cv2.dilate(m_u8, K3, iterations=6) > 0) & ~(cv2.dilate(m_u8, K3, iterations=2) > 0)
    if int(ring.sum()) < 10:
        return None
    h_crop = rec["X"][r0:r1, c0:c1, 2] - support_z
    return float(np.percentile(h_crop[_erode(m_crop, fx=fx)], 75) - np.median(h_crop[ring]))


def _contour(mask):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return []
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
    if len(c) > 40:
        c = c[np.linspace(0, len(c) - 1, 40).astype(int)]
    return c.astype(int).tolist()


def _core(mask):
    """Largest 8-connected component of a mask (the part that carries the object's points)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def _label_px(mask):
    cols = np.flatnonzero(mask.any(axis=0))
    if cols.size == 0:
        return [0, 0]
    rows = np.flatnonzero(mask.any(axis=1))
    r0, r1 = int(rows[0]), int(rows[-1]) + 1
    c0, c1 = int(cols[0]), int(cols[-1]) + 1
    crop = mask[r0:r1, c0:c1].astype(np.uint8)
    dt = cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    v, u = np.unravel_index(int(dt.argmax()), dt.shape)
    return [int(u + c0), int(v + r0)]


def sam31_segment(image_b64, phrases, cfg, H, W, timeout_s=60.0, *, pixel_domain=None, priority=None):
    """SAM 3.1 text prompts on the second process -> [(mask HxW bool, phrase index, score)], per-phrase counts, timing,
    GPU peak, per-phrase max_score (highest score also below the threshold; None when unknown)."""
    body = dict(image_b64=image_b64, phrases=phrases, threshold=float(cfg["label_thr"]), max_per_phrase=int(cfg["label_max"]))
    if pixel_domain:
        body["pixel_domain"] = str(pixel_domain)
    if priority:
        body["priority"] = "progress" if str(priority).strip().lower() == "low" else str(priority)
    ans = _sam31_post_json("/segment", body, timeout_s)
    if ans.get("status") != "ok":
        raise RuntimeError(str(ans.get("error", "sam31_error"))[:200])
    if list(ans["image_size"]) != [W, H]:
        raise RuntimeError(f"sam31_image_size {ans['image_size']} != {[W, H]}")
    out, counts, max_scores = [], [], []
    for li, ph in enumerate(ans["phrases"]):
        counts.append(len(ph["instances"]))
        max_scores.append(ph.get("max_score"))   # None from a sidecar older than max_score: unknown, not 0
        for inst in ph["instances"]:
            m = np.unpackbits(np.frombuffer(base64.b64decode(inst["mask_b64"]), np.uint8))[:H * W].reshape(H, W).astype(bool)
            out.append((m, li, float(inst["score"])))
    return out, counts, ans.get("timing"), ans.get("gpu_peak_allocated_mb"), max_scores


_DEFAULT_SAM31_SEGMENT = sam31_segment


def sam31_track(
    session_id,
    image_b64,
    phrases,
    generic_phrases,
    points,
    reanchor,
    cfg,
    H,
    W,
    min_next_track_num=None,
    timeout_s=60.0,
    *,
    camera_id=None,
    pixel_domain=None,
    epoch=None,
    capture_seq=None,
    priority=None,
):
    """调用 `:8333/track` 获取跨帧持久身份掩码、短语统计与可选点提示分割结果。"""
    has_explicit = bool(len(phrases) > len(generic_phrases) or reanchor)
    eff_min_area = max(12, int(round(float(cfg["min_area"]) * min(1.0, float(H * W) / (640.0 * 480.0)))))
    body = dict(
        session_id=session_id,
        image_b64=image_b64,
        phrases=phrases,
        generic_phrases=generic_phrases,
        points=[[float(u), float(v)] for u, v in points],
        threshold=float(cfg["label_thr"]),
        max_per_phrase=int(cfg["label_max"]),
        dedup_iou=float(cfg["label_iou"]),
        min_area=int(min(eff_min_area, 8)) if has_explicit else int(eff_min_area),
        max_area_frac=0.65 if has_explicit else 0.55,
    )
    if camera_id:
        body["camera_id"] = str(camera_id)
    if pixel_domain:
        body["pixel_domain"] = str(pixel_domain)
    if priority:
        body["priority"] = "progress" if str(priority).strip().lower() == "low" else str(priority)
    if isinstance(epoch, int) and not isinstance(epoch, bool):
        body["epoch"] = int(epoch)
    if isinstance(capture_seq, int) and not isinstance(capture_seq, bool):
        body["capture_seq"] = int(capture_seq)
    if reanchor is not None:
        body["reanchor"] = reanchor
    if min_next_track_num is not None:
        body["min_next_track_num"] = int(min_next_track_num)
    ans = _sam31_post_json("/track", body, timeout_s)
    if ans.get("status") != "ok":
        raise RuntimeError(str(ans.get("error", "sam31_track_error"))[:200])
    if list(ans["image_size"]) != [W, H]:
        raise RuntimeError(f"sam31_image_size {ans['image_size']} != {[W, H]}")

    tracked_insts = []
    for inst in ans.get("instances") or []:
        m = np.unpackbits(np.frombuffer(base64.b64decode(inst["mask_b64"]), np.uint8))[: H * W].reshape(H, W).astype(bool)
        tnum = int(inst["track_num"])
        tracked_insts.append(
            dict(
                mask=m,
                track_num=tnum,
                track_id=str(inst.get("track_id") or f"o{tnum}"),
                track_conf=float(inst.get("track_conf", inst.get("score", 0.8))),
                track_status=str(inst.get("track_status") or "tracked"),
                score=float(inst.get("score", inst.get("track_conf", 0.8))),
                labels=[[str(x[0]), float(x[1])] for x in (inst.get("labels") or [])],
            )
        )

    ph_map = {str(ph.get("phrase")): int(ph.get("n_instances", 0)) for ph in (ans.get("phrases") or [])}
    counts = [ph_map.get(p, 0) for p in phrases]
    ph_max = {str(ph.get("phrase")): ph.get("max_score") for ph in (ans.get("phrases") or [])}
    max_scores = [ph_max.get(p) for p in phrases]

    pt_out = []
    for pt_res in ans.get("points") or []:
        ms = [
            np.unpackbits(np.frombuffer(base64.b64decode(m["mask_b64"]), np.uint8))[: H * W].reshape(H, W).astype(bool)
            for m in pt_res["masks"]
        ]
        masks = np.stack(ms, axis=0) if ms else np.zeros((0, H, W), bool)
        ious = np.asarray([float(m["iou"]) for m in pt_res["masks"]], np.float32)
        pt_out.append((masks, ious))

    return (tracked_insts, counts, pt_out, ans.get("tracking") or {}, ans.get("timing"), ans.get("gpu_peak_allocated_mb"),
            max_scores)


_DEFAULT_SAM31_TRACK = sam31_track


def object_table(req, *, _gpu_scheduler=None):
    """POST /object_table: 单帧 VGGT + SAM 3.1 物体表（并发解阻塞，确保 inflight 掩码守卫零泄漏）。"""
    inflight_box: list = [None]
    try:
        return _object_table_impl(req, _gpu_scheduler=_gpu_scheduler, _inflight_box=inflight_box)
    finally:
        if inflight_box[0] is not None:
            _finish_inflight_masks(inflight_box[0])


def _support_plane_height_grid(rec: dict, support_z: float) -> np.ndarray:
    """计算每个像素 3D 点相对拟合主支撑平面的正交高度（单位 m）；无有效拟合平面时回退 `z - support_z`。

    单目 VGGT 桌面重建存在约 1-2 deg 缓倾角，直接比较全局 `z - support_z` 会把倾斜远端桌面误判为前景；
    采用已拟合主支撑平面的正交投影 `(X - origin) @ normal` 可零魔法阈值消除桌面倾斜漂移。
    """
    X = rec["X"].astype(np.float64)
    surfaces = list(rec.get("surfaces") or [])
    chosen = None
    for sf in surfaces:
        sid = getattr(sf, "surface_id", None) if not isinstance(sf, dict) else sf.get("surface_id")
        kind = getattr(sf, "kind", "horizontal") if not isinstance(sf, dict) else sf.get("kind", "horizontal")
        if kind != "horizontal":
            continue
        if sid is not None and is_table_prior_id(str(sid)):
            chosen = sf
            break
    if chosen is None and surfaces:
        horiz = [
            sf for sf in surfaces
            if (getattr(sf, "kind", "horizontal") if not isinstance(sf, dict) else sf.get("kind", "horizontal")) == "horizontal"
        ]
        if horiz:
            chosen = max(
                horiz,
                key=lambda sf: int(getattr(sf, "inlier_count", 0) if not isinstance(sf, dict) else sf.get("inlier_count", 0)),
            )
    if chosen is not None:
        raw_o = getattr(chosen, "origin_m", None) if not isinstance(chosen, dict) else chosen.get("origin_m")
        raw_n = getattr(chosen, "normal_world", None) if not isinstance(chosen, dict) else chosen.get("normal_world")
        if raw_o is not None and raw_n is not None:
            o_w = np.asarray(raw_o, dtype=np.float64).reshape(-1)
            n_w = np.asarray(raw_n, dtype=np.float64).reshape(-1)
            if o_w.size == 3 and n_w.size == 3 and np.isfinite(o_w).all() and np.isfinite(n_w).all():
                norm = float(np.linalg.norm(n_w))
                if norm > 1e-6:
                    n_w = n_w / norm
                    if n_w[2] < 0.0:
                        n_w = -n_w
                    if n_w[2] >= 0.85 and abs(float(o_w[2]) - float(support_z)) <= 0.08:
                        return np.einsum("hwk,k->hw", X - o_w, n_w)
    return X[..., 2] - float(support_z)


def _geom_3d_foreground_fallback(
    rec: dict,
    *,
    support_z: float,
    cfg: dict,
    eff_min_above: float,
    z_ceil_rel: float,
    eff_min_area: int,
    img_border_np: np.ndarray,
    exclude_np: np.ndarray,
    pix_mask: np.ndarray | None,
    robot_img: np.ndarray,
    rejected_robot_mask: np.ndarray | None,
    segments: list,
    radius: float,
    query_intent,
    screen_fn,
    dropped: collections.Counter,
    persistent_ids: bool = False,
    session_id: str | None = None,
) -> tuple[list[dict], dict]:
    """SAM 3.1 零检出时的纯 3D 几何前景连通域兜底（零降低 SAM 阈值、无单题启发式）。

    利用当前帧已重建的 VGGT 3D 点云相对主支撑平面的正交高度、置信度掩码与机械臂 3D 胶囊扣除，
    经 3x3 形态学开运算与 8-连通域分割产出候选掩码，并完整复用既有夹具保留与 `screen()` 质检流程；
    所有产出候选透明标注 `source="geom_3d_fallback"` 与低置信 `track_conf`，绝不伪装成高置信 SAM 掩码。
    """
    H, W = rec["hw"]
    h_plane = _support_plane_height_grid(rec, support_z)
    above_plane = (h_plane > eff_min_above) & (h_plane < z_ceil_rel) & (rec["conf"] > rec["conf_p10"])
    fg_pre = above_plane & (~exclude_np)
    if pix_mask is not None:
        fg_pre &= ~pix_mask
    if rejected_robot_mask is not None:
        fg_pre &= ~rejected_robot_mask

    if int(fg_pre.sum()) < eff_min_area:
        return [], dict(triggered=True, source="geom_3d_fallback", n_candidates=0, n_accepted=0)

    # 仅扣除 3D 机械臂胶囊而非 2D 投影，避免悬停机械臂的 2D 轮廓遮蔽下方桌面上的真实物体
    min_seg_d = None
    if segments:
        fg_pts = rec["X"][fg_pre].astype(np.float64)
        d_fg = np.min([_seg_dist(fg_pts, a, b) for a, b in segments], axis=0)
        min_seg_d = np.full((H, W), np.inf, dtype=np.float64)
        min_seg_d[fg_pre] = d_fg
        fg = fg_pre & (min_seg_d >= radius)
    else:
        fg = fg_pre

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_clean = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(fg_clean.astype(np.uint8), connectivity=8)
    comp_ids = [
        cid for cid in range(1, int(n_cc))
        if int(cc_stats[cid, cv2.CC_STAT_AREA]) >= eff_min_area
    ]
    comp_ids.sort(key=lambda cid: -int(cc_stats[cid, cv2.CC_STAT_AREA]))
    comp_ids = comp_ids[:64]

    accepted: list[dict] = []
    robot_frac = float(cfg["robot_frac"])
    floating_thr = float(cfg["floating"])
    has_conf_spread = float(np.max(rec["conf"]) - np.min(rec["conf"])) > 1e-6
    for cid in comp_ids:
        m_np = cc_labels == cid
        area = float(cc_stats[cid, cv2.CC_STAT_AREA])
        ok_fix, why_fix, inferred_role = should_retain_fixture_candidate(
            area_px=area,
            image_hw=(H, W),
            touches_image_border=bool((m_np & img_border_np).any()),
            touches_excluded_box=bool((m_np & exclude_np).any()),
            above_support_frac=float((m_np & above_plane).sum()) / max(area, 1.0),
            query_intent=query_intent,
            explicit_label=False,
            legacy_max_area_frac=float(cfg["text_max_area_frac"]),
            legacy_above_frac=float(cfg["above_frac"]),
        )
        if not ok_fix:
            dropped["geom_" + str(why_fix)] += 1
            continue
        st, why, _ = screen_fn(m_np, explicit=False)
        if st is None:
            dropped["geom_" + str(why)] += 1
            continue
        if has_conf_spread and float(st["conf_rank_p50"]) < float(cfg["low_conf_rank"]):
            dropped["geom_low_conf"] += 1
            continue
        if min_seg_d is not None and segments:
            # 过滤紧邻机械臂骨架且位于机械臂 2D 轮廓内的底座/连杆边缘残片，以及半空无支撑的近臂光晕
            if float((min_seg_d[m_np] < 1.5 * radius).mean()) >= robot_frac and float(robot_img[m_np].mean()) >= robot_frac:
                dropped["geom_robot"] += 1
                continue
            if (st["low_z_m"] - float(support_z)) > floating_thr and float(np.median(min_seg_d[m_np])) < 3.0 * radius:
                dropped["geom_robot_halo"] += 1
                continue
        conf_val = round(min(0.45, float(np.clip(st["conf_rank_p50"], 0.0, 1.0))), 4)
        extra = {}
        if persistent_ids and session_id:
            with CLOCK:
                new_tid = max([SESSION_MAX_TRACK_NUM.get(session_id, 0)] + [int(c.get("track_num", 0)) for c in accepted]) + 1
                SESSION_MAX_TRACK_NUM[session_id] = new_tid
            extra = dict(
                track_num=new_tid,
                track_id=f"o{new_tid}",
                track_conf=conf_val,
                track_status="geom_fallback",
            )
        accepted.append(
            dict(
                mask=m_np,
                iou_pred=None,
                stability=None,
                auto=False,
                text=False,
                source="geom_3d_fallback",
                entity_role=inferred_role,
                labels=[],
                **extra,
                **st,
            )
        )
    meta = dict(
        triggered=True,
        source="geom_3d_fallback",
        n_candidates=len(comp_ids),
        n_accepted=len(accepted),
    )
    return accepted, meta


def _object_table_impl(req, *, _gpu_scheduler=None, _inflight_box=None):
    t_all = time.time()
    t_dec0 = time.monotonic()
    data, K, T, support_z = _parse_cam_inputs(req)
    cfg = dict(OT, **{k: v for k, v in (req.get("params") or {}).items() if k in OT})
    max_objects = int(req.get("max_objects", 20))
    max_h = float(req.get("max_object_height_m", cfg["max_object_height"]))
    raw_allow_gfb = req.get("allow_geom_fallback")
    allow_geom_fallback = True if raw_allow_gfb is None else bool(raw_allow_gfb)
    segments = [np.asarray(s, float).reshape(2, 3) for s in req.get("robot_segments_m") or []]
    radius = float(req.get("robot_radius_m", cfg["robot_radius"]))
    exclude = [[int(v) for v in b] for b in req.get("exclude_boxes_px") or []]
    raw_session_id = str(req.get("session_id") or "").strip() or None
    stateless_req = bool(req.get("stateless", False))
    camera_id = str(req.get("camera_id") or "").strip() or None
    raw_pixel_domain = req.get("pixel_domain")
    pixel_domain = (
        str(raw_pixel_domain).strip().lower()
        if isinstance(raw_pixel_domain, str) and raw_pixel_domain.strip()
        else None
    )
    eff_pixel_domain = pixel_domain or "raw"
    writer_seq = _parse_writer_seq(req)
    track_reanchor = req.get("reanchor") if isinstance(req.get("reanchor"), dict) else None
    is_full_reset = bool(
        raw_session_id
        and not stateless_req
        and track_reanchor
        and bool(track_reanchor.get("reset"))
        and not track_reanchor.get("target_track_id")
    )
    stale_frame_stateless = False
    if stateless_req:
        session_id = None
    elif is_full_reset:
        session_id = raw_session_id
        with CLOCK:
            SESSION_MAX_TRACK_NUM.pop(session_id, None)
            SESSION_KNOWN_TRACKS.pop(session_id, None)
            _clear_session_writer_watermarks(session_id, camera_id)
    elif raw_session_id and writer_seq is not None and _is_stale_writer_seq(raw_session_id, camera_id, writer_seq):
        # 迟到/历史帧严禁改写当前持久 /track 会话与对象身份，强制退回无状态路径
        session_id = None
        stale_frame_stateless = True
    else:
        session_id = raw_session_id

    w_min, w_max = _parse_workspace_bounds(req)
    prior_surfaces = req.get("prior_support_surfaces")
    metric_depth_m = _parse_optional_metric_depth(req)
    cached_scale_hint = req.get("cached_scale_hint")
    entry_key = image_key(data, K)
    # 预先读取图像尺寸（已命中缓存时复用缓存数组，未命中时仅解码一次），用于并发派发 SAM 3.1
    img_rgb_decoded = None
    with CLOCK:
        cached_probe = _lookup_domain_entry(CACHE.get(entry_key), pixel_domain)
    if cached_probe is not None:
        H, W = cached_probe["hw"]
    else:
        img_rgb_decoded = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        H, W = int(img_rgb_decoded.shape[0]), int(img_rgb_decoded.shape[1])
    decode_preprocess_s = max(0.0, time.monotonic() - t_dec0)

    labels = [str(x).strip()[:80] for x in (req.get("labels") or []) if str(x).strip()][:16]
    auto_phrase = str(cfg["auto_phrase"] or "").strip()
    phrases = labels + ([auto_phrase] if auto_phrase and auto_phrase not in labels else [])
    generic_phrases = [auto_phrase] if auto_phrase else []
    req_pixels = np.asarray(req.get("pixels") or [], np.float64).reshape(-1, 2)
    valid_req_pts = [(float(u), float(v)) for u, v in req_pixels if 0 <= u < W and 0 <= v < H]
    timeout_s = float(req.get("timeout_s", 60))

    inflight_token = _register_inflight_masks(entry_key, session_id)
    if _inflight_box is not None:
        _inflight_box[0] = inflight_token
    sam31_future: concurrent.futures.Future | None = None

    def _run_sam31_remote(eff_timeout_s: float | None):
        nonlocal stale_frame_stateless
        rem_t = float(timeout_s if eff_timeout_s is None else max(0.05, eff_timeout_s))
        t_s0 = time.monotonic()
        p_ids = False
        tr_insts, tr_meta, tr_fb_err = [], None, None
        pt_list = None
        txt_cands, txt_counts, txt_err, txt_timing, txt_peak = [], [], None, None, None
        txt_max_scores = []

        use_track = bool(session_id and cfg["seg_backend"] == "sam31" and bool(phrases or track_reanchor))
        if use_track:
            w_lock = _get_session_writer_lock(session_id, camera_id)
            with w_lock:
                if (not is_full_reset) and writer_seq is not None and _is_stale_writer_seq(session_id, camera_id, writer_seq):
                    # 等待同流写锁期间若更新帧已提交，同样退回无状态路径避免覆写当前身份
                    stale_frame_stateless = True
                    use_track = False
                if use_track:
                    with CLOCK:
                        min_next = SESSION_MAX_TRACK_NUM.get(session_id, 0) + 1 if session_id in SESSION_MAX_TRACK_NUM else None
                        has_known_tracks = bool(SESSION_KNOWN_TRACKS.get(session_id))
                    try:
                        if sam31_track is _DEFAULT_SAM31_TRACK:
                            tr_insts, txt_counts, pt_list, tr_meta, txt_timing, txt_peak, txt_max_scores = sam31_track(
                                session_id,
                                req["image_b64"],
                                phrases,
                                generic_phrases,
                                valid_req_pts,
                                track_reanchor,
                                cfg,
                                H,
                                W,
                                min_next_track_num=min_next,
                                timeout_s=rem_t,
                                camera_id=camera_id,
                                pixel_domain=eff_pixel_domain,
                                epoch=writer_seq[0] if writer_seq is not None else None,
                                capture_seq=writer_seq[1] if writer_seq is not None else None,
                                priority=req.get("priority"),
                            )
                        else:
                            tr_insts, txt_counts, pt_list, tr_meta, txt_timing, txt_peak, txt_max_scores = sam31_track(
                                session_id,
                                req["image_b64"],
                                phrases,
                                generic_phrases,
                                valid_req_pts,
                                track_reanchor,
                                cfg,
                                H,
                                W,
                                min_next,
                                rem_t,
                            )
                        p_ids = True
                        next_from_svc = int(tr_meta.get("next_track_num", 1)) - 1
                        if next_from_svc > 0:
                            with CLOCK:
                                SESSION_MAX_TRACK_NUM[session_id] = max(SESSION_MAX_TRACK_NUM.get(session_id, 0), next_from_svc)
                        _advance_session_writer_seq(session_id, camera_id, writer_seq, force=is_full_reset)
                    except Exception as ex:
                        tr_fb_err = f"{type(ex).__name__}: {ex}"[:200]
                        # 会话已有持久轨迹或 SAM 3.1 服务不可达/5xx 时严禁静默降级为无状态 o1..oN 洗牌
                        if has_known_tracks or isinstance(ex, UpstreamServiceError):
                            raise UpstreamServiceError(f"sam31_track_failed: {tr_fb_err}") from ex
                        p_ids = False
                        pt_list = None

        use_txt = bool(phrases) and cfg["seg_backend"] == "sam31"
        if not p_ids and use_txt:
            try:
                if sam31_segment is _DEFAULT_SAM31_SEGMENT:
                    txt_cands, txt_counts, txt_timing, txt_peak, txt_max_scores = sam31_segment(
                        req["image_b64"],
                        phrases,
                        cfg,
                        H,
                        W,
                        rem_t,
                        pixel_domain=eff_pixel_domain,
                        priority=req.get("priority"),
                    )
                else:
                    txt_cands, txt_counts, txt_timing, txt_peak, txt_max_scores = sam31_segment(
                        req["image_b64"], phrases, cfg, H, W, rem_t
                    )
            except Exception as ex:
                txt_err = f"{type(ex).__name__}: {ex}"[:200]
                use_txt = False
        if cfg["seg_backend"] == "sam31" and not p_ids and not use_txt and (tr_fb_err or txt_err):
            raise UpstreamServiceError(f"sam31_unavailable: {txt_err or tr_fb_err}")
        return (
            p_ids,
            use_txt,
            tr_insts,
            tr_meta,
            tr_fb_err,
            pt_list,
            txt_cands,
            txt_counts,
            txt_err,
            txt_timing,
            txt_peak,
            txt_max_scores,
            max(0.0, time.monotonic() - t_s0),
        )

    def _launch_sam31_async(rem_s: float | None = None):
        nonlocal sam31_future
        if sam31_future is None and cfg["seg_backend"] == "sam31" and bool(phrases or track_reanchor):
            sam31_future = _io_cpu_pool().submit(_run_sam31_remote, rem_s)

    entry_timing: dict[str, float] = {}
    try:
        # 缓存命中或 metric_depth 时无需入 GPU 队列，立即并发派发远程 SAM 3.1 与本地 CPU 重建；
        # 缓存未命中时由 GPU 队列出队瞬间回调 _launch_sam31_async，实现 VGGT GPU || SAM 3.1 HTTP 真正并发且取消任务零污染。
        if cached_probe is not None or metric_depth_m is not None:
            _launch_sam31_async(timeout_s)
        entry, hit, rec = _entry_with_rec(
            data,
            K,
            T,
            support_z,
            prior_support_surfaces=prior_surfaces,
            workspace_min_m=w_min,
            workspace_max_m=w_max,
            metric_depth_m=metric_depth_m,
            cached_scale_hint=cached_scale_hint,
            pixel_domain=pixel_domain,
            img_rgb=img_rgb_decoded,
            gpu_scheduler=_gpu_scheduler,
            on_gpu_start=_launch_sam31_async,
            timing_out=entry_timing,
        )
        H, W = rec["hw"]
        t_cpu_pre0 = time.monotonic()
        # robot links drawn into the image (capsules of the same radius projected with the calibration): a mask counts as
        # robot only when it is near the links both in 3D (VGGT points) and in the image, so a depth error under an object
        # cannot move it onto a link
        robot_img = np.zeros((H, W), np.uint8)
        Ti = np.linalg.inv(T)
        for a, b in segments:
            for q in np.linspace(0.0, 1.0, 12):
                pc = Ti[:3, :3] @ (a + q * (b - a)) + Ti[:3, 3]
                if pc[2] <= 0.05:
                    continue
                u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
                rad = int(np.ceil(K[0, 0] * radius / pc[2]))
                if -rad <= u < W + rad and -rad <= v < H + rad:
                    cv2.circle(robot_img, (int(u), int(v)), rad, 1, -1)
        robot_img = robot_img.astype(bool)
        # hp: a caller-supplied robot pixel mask (FK render of the robot meshes, already dilated) is used by held_estimate
        # to strip gripper fingers from held objects; table objects keep the 3D+2D segment check when segments are supplied
        pix_mask = _robot_mask(req, H, W)
        if pix_mask is not None and not segments:
            robot_img = pix_mask
        cpu_pre_s = max(0.0, time.monotonic() - t_cpu_pre0)

        if sam31_future is not None:
            (
                persistent_ids,
                use_text,
                tracked_insts,
                track_meta,
                track_fallback_err,
                pt_masks_list,
                text_cands,
                text_counts,
                text_err,
                text_timing,
                text_peak,
                text_max_scores,
                sam31_http_s,
            ) = sam31_future.result()
        else:
            (
                persistent_ids,
                use_text,
                tracked_insts,
                track_meta,
                track_fallback_err,
                pt_masks_list,
                text_cands,
                text_counts,
                text_err,
                text_timing,
                text_peak,
                text_max_scores,
                sam31_http_s,
            ) = _run_sam31_remote(timeout_s)
    except BaseException:
        _finish_inflight_masks(inflight_token)
        raise

    t_text = sam31_http_s
    if persistent_ids:
        backend = "sam31_track" + (":labels" if labels else "") + (f":{auto_phrase}" if auto_phrase else "")
    else:
        backend = ("sam31_text" + (":labels" if labels else "") + (f":{auto_phrase}" if auto_phrase else "")) if use_text else "sam31_points"
    t_embed = 0.0
    query_intent = infer_query_intent(labels, explicit_intent=req.get("query_intent"))
    fx_val = float(K[0, 0])
    eff_min_area = max(12, int(round(float(cfg["min_area"]) * min(1.0, float(H * W) / (640.0 * 480.0)))))
    h = rec["X"][..., 2] - support_z
    default_z_ceil = max(float(cfg["bg_height"]), 1.20)
    z_ceil_rel = (float(w_max[2]) - support_z) if w_max is not None else default_z_ceil
    sigma_noise_m = float(rec["raw_sigma_fit_m"] if "raw_sigma_fit_m" in rec else rec.get("sigma_fit_m", 0.002))
    sigma_mult = float(cfg["relief_sigma_multiplier"])
    eff_min_above = max(float(cfg["min_above"]), sigma_mult * sigma_noise_m)
    eff_min_relief = max(float(cfg["min_relief"]), sigma_mult * sigma_noise_m)
    above = (h > eff_min_above) & (h < z_ceil_rel) & (rec["conf"] > rec["conf_p10"])
    grid = []
    img_border_np = np.zeros((H, W), dtype=bool)
    img_border_np[:2, :] = True; img_border_np[-2:, :] = True; img_border_np[:, :2] = True; img_border_np[:, -2:] = True
    exclude_np = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in exclude:      # a mask reaching into an excluded box (e.g. camera mount) is rejected
        exclude_np[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    border_np = img_border_np | exclude_np
    reject = collections.Counter()
    t_sam = 0.0
    chosen, dropped = [], collections.Counter()
    suppressed_parts: list[dict] = []
    n_cands = 0
    t = time.time()

    def screen(mask, *, explicit=False):
        """Object geometry of one mask, or (None, reason, occupy) for support / background / fragmented / robot masks."""
        if pix_mask is not None and not segments:
            if pix_mask[mask].mean() >= cfg["robot_frac"]:
                return None, "robot", True
        rel = relief(rec, mask, support_z, fx=fx_val)          # cheap test first: plain table texture has no relief
        screen_flags = []
        if rel is not None and rel < eff_min_relief:
            if not explicit:
                return None, "no_relief", False
            screen_flags.append("low_relief")
        st = object_stats(rec, mask, support_z, T, K, cfg["floating"], explicit=explicit, return_points=True)
        if st is None:
            return None, "no_points", False
        if st["top_z_m"] - support_z > z_ceil_rel:
            return None, "background_height", True
        if st["cluster_frac"] < cfg["cluster_frac"]:
            if not explicit:
                return None, "fragmented", False
            screen_flags.append("fragmented")
        st["relief_m"] = rel
        if screen_flags:
            st["screen_flags"] = screen_flags
        if segments:
            Pm = rec["X"][_erode(mask, fx=fx_val)].astype(np.float64)
            near = np.min([_seg_dist(Pm, a, b) for a, b in segments], axis=0) < radius
            if near.mean() >= cfg["robot_frac"] and robot_img[mask].mean() >= cfg["robot_frac"]:
                return None, "robot", True
        return st, None, True

    label_drop = [collections.Counter() for _ in labels]
    label_idx_map = {lab_name: idx_l for idx_l, lab_name in enumerate(labels)}
    rejected_robot_mask: np.ndarray | None = None

    if persistent_ids:
        ordered_tracked = sorted(
            tracked_insts,
            key=lambda it: (it["track_status"] != "reanchored" and not bool(it["labels"]), it["track_num"]),
        )
        for inst in ordered_tracked:
            m_np = inst["mask"]
            inst_labs = [[nm, round(float(sc), 3)] for nm, sc in inst["labels"] if nm in label_idx_map]
            is_reanchored = inst["track_status"] == "reanchored"
            generic = (not inst_labs) and (not is_reanchored)
            area = float(m_np.sum())
            min_a = eff_min_area if generic else min(eff_min_area, 8)
            why = "small" if area < min_a else None
            inferred_role = QueryIntent.MANIPULAND.value
            if why is None:
                ok_fix, why_fix, inferred_role = should_retain_fixture_candidate(
                    area_px=area,
                    image_hw=(H, W),
                    touches_image_border=bool((m_np & img_border_np).any()),
                    touches_excluded_box=bool((m_np & exclude_np).any()),
                    above_support_frac=float((m_np & above).sum()) / max(area, 1.0),
                    query_intent=query_intent,
                    explicit_label=not generic,
                    legacy_max_area_frac=float(cfg["text_max_area_frac"]),
                    legacy_above_frac=float(cfg["above_frac"]),
                )
                if not ok_fix:
                    why = why_fix
            if why is None:
                dup, best_j = None, 0.0
                for i, c in enumerate(chosen):
                    inter = float((m_np & c["mask"]).sum())
                    if inter:
                        j = inter / float((m_np | c["mask"]).sum())
                        if j >= cfg["label_iou"] and j > best_j:
                            dup, best_j = i, j
                if dup is not None:
                    if not generic:
                        lab = chosen[dup].setdefault("labels", [])
                        for nm, sc in inst_labs:
                            if nm not in [x[0] for x in lab]:
                                lab.append([nm, sc])
                    continue
                st, why, _ = screen(m_np, explicit=not generic)
                if st is not None:
                    if not generic and (m_np & above).sum() / max(area, 1.0) < cfg["above_frac"]:
                        st.setdefault("screen_flags", []).append("thin_or_on_support")
                    if not generic and (m_np & img_border_np).any():
                        st.setdefault("screen_flags", []).append("touches_border")
                    chosen.append(
                        dict(
                            mask=m_np,
                            iou_pred=inst["score"],
                            stability=None,
                            auto=False,
                            text=True,
                            labels=inst_labs,
                            entity_role=inferred_role,
                            track_num=int(inst["track_num"]),
                            track_id=inst["track_id"],
                            track_conf=round(float(np.clip(inst["track_conf"], 0.0, 1.0)), 4),
                            track_status=inst["track_status"],
                            **st,
                        )
                    )
                    continue
                if why == "robot":
                    rejected_robot_mask = m_np.copy() if rejected_robot_mask is None else (rejected_robot_mask | m_np)
            for nm, _ in inst_labs:
                label_drop[label_idx_map[nm]][why] += 1
            dropped["text_" + str(why)] += 1
    else:
        for m_np, li, score in sorted(text_cands, key=lambda c: (c[1] >= len(labels), -c[2])):   # labelled first
            generic = li >= len(labels)
            area = float(m_np.sum())
            min_a = eff_min_area if generic else min(eff_min_area, 8)
            why = "small" if area < min_a else None
            inferred_role = QueryIntent.MANIPULAND.value
            if why is None:
                ok_fix, why_fix, inferred_role = should_retain_fixture_candidate(
                    area_px=area,
                    image_hw=(H, W),
                    touches_image_border=bool((m_np & img_border_np).any()),
                    touches_excluded_box=bool((m_np & exclude_np).any()),
                    above_support_frac=float((m_np & above).sum()) / max(area, 1.0),
                    query_intent=query_intent,
                    explicit_label=not generic,
                    legacy_max_area_frac=float(cfg["text_max_area_frac"]),
                    legacy_above_frac=float(cfg["above_frac"]),
                )
                if not ok_fix:
                    why = why_fix
            if why is None:
                dup, best_j = None, 0.0
                for i, c in enumerate(chosen):
                    inter = float((m_np & c["mask"]).sum())
                    if inter:
                        j = inter / float((m_np | c["mask"]).sum())
                        if j >= cfg["label_iou"] and j > best_j:
                            dup, best_j = i, j
                if dup is not None:
                    if generic:
                        continue
                    lab = chosen[dup].setdefault("labels", [])
                    if labels[li] not in [x[0] for x in lab]:
                        lab.append([labels[li], round(score, 3)])
                    continue
                st, why, _ = screen(m_np, explicit=not generic)
                if st is not None:
                    if not generic and (m_np & above).sum() / max(area, 1.0) < cfg["above_frac"]:
                        st.setdefault("screen_flags", []).append("thin_or_on_support")
                    if not generic and (m_np & img_border_np).any():
                        st.setdefault("screen_flags", []).append("touches_border")
                    chosen.append(dict(mask=m_np, iou_pred=score, stability=None, auto=False, text=True,
                                       entity_role=inferred_role,
                                       labels=[] if generic else [[labels[li], round(score, 3)]], **st))
                    continue
                if why == "robot":
                    rejected_robot_mask = m_np.copy() if rejected_robot_mask is None else (rejected_robot_mask | m_np)
            if not generic:
                label_drop[li][str(why)] += 1
            dropped["text_" + str(why)] += 1

    # Curved-surface-safe Parent-Part Contained Sub-Mask Pass (§1.4.3):
    # Replaces unconditional `part_frac = 0.50` deletion with quadratic collar step, cavity containment,
    # explicit label match, or CIE76 Lab Delta E >= 10.0 control-element retention with `parent_entity_id`.
    if len(chosen) > 1:
        cam_origin_sub = T[:3, 3]
        sigma_sub_m = float(rec.get("sigma_fit_m", 0.002))
        valid_sub_depth = rec["conf"] > rec["conf_p10"]
        img_rgb_arr = entry.get("img")
        for c in chosen:
            c["_pre_cavity_m"] = compute_cavity_depth(
                rec["X"],
                rec["conf"],
                rec["conf_p10"],
                c["mask"],
                cam_origin=cam_origin_sub,
                depth_scale=1.0,
            )
        areas = [int(c["mask"].sum()) for c in chosen]
        filtered_chosen = []
        for idx_a, cand_a in enumerate(chosen):
            area_a = areas[idx_a]
            parent_idx = None
            parent_area = None
            for idx_b, cand_b in enumerate(chosen):
                if idx_a == idx_b or areas[idx_b] <= area_a:
                    continue
                if containment_fraction(cand_a["mask"], cand_b["mask"]) > float(cfg["part_frac"]):
                    if parent_area is None or areas[idx_b] < parent_area:
                        parent_idx = idx_b
                        parent_area = areas[idx_b]
            if parent_idx is None:
                filtered_chosen.append(cand_a)
                continue
            parent_b = chosen[parent_idx]
            parent_is_fixture = bool(
                parent_b.get("entity_role") == QueryIntent.FIXTURE_CONTAINER.value
                or areas[parent_idx] >= int(0.04 * H * W)
                or float(parent_b.get("length_m", 0.0)) >= 0.12
            )
            dec = evaluate_contained_submask(
                mask_a=cand_a["mask"],
                mask_b=parent_b["mask"],
                surface_or_points=rec["X"],
                valid_depth_mask=valid_sub_depth,
                cam_origin_world=cam_origin_sub,
                img_rgb=img_rgb_arr,
                sigma_z_m=sigma_sub_m,
                has_explicit_semantic_match=bool(cand_a.get("labels")),
                parent_cavity_depth_m=float(parent_b.get("_pre_cavity_m", 0.0)),
                parent_is_fixture_or_panel=parent_is_fixture,
                query_intent=query_intent,
                has_explicit_labels=bool(labels),
                parent_entity_role=parent_b.get("entity_role"),
                parent_touches_image_border=bool((parent_b["mask"] & img_border_np).any()),
                suppress_non_fixture_color_submasks=bool(cfg["suppress_non_fixture_color_submasks"]),
                control_element_min_collar_step_m=float(cfg["control_element_min_collar_step_m"]),
            )
            if not dec.keep:
                dropped["text_part_of_chosen"] += 1
                continue
            cand_a["_parent_cand_obj"] = parent_b
            cand_a["entity_role"] = dec.entity_role
            cand_a["submask_reason"] = dec.reason
            cand_a["collar_step_m"] = round(dec.collar_step_m, 5)
            cand_a["suppressed_until_queried"] = bool(dec.suppressed_until_queried)
            if dec.suppressed_until_queried:
                sp_mask = cand_a["mask"]
                sp_cols, sp_rows = np.nonzero(sp_mask.any(0))[0], np.nonzero(sp_mask.any(1))[0]
                # 被抑制子部件移出 chosen 后不进入下方支撑关系计算，直接采用其自身实测底部高度 low_z_m
                sp_top_z = float(cand_a["top_z_m"])
                sp_bottom_z = float(cand_a["low_z_m"])
                suppressed_parts.append(
                    dict(
                        centre_m=[*cand_a["centre_xy"], (sp_top_z + sp_bottom_z) / 2.0],
                        top_z_m=sp_top_z,
                        bottom_z_m=sp_bottom_z,
                        length_m=float(cand_a["length_m"]),
                        width_m=float(cand_a["width_m"]),
                        yaw_deg=float(cand_a["yaw_deg"]),
                        label_px=_label_px(sp_mask),
                        bbox_px=(
                            [int(sp_cols[0]), int(sp_rows[0]), int(sp_cols[-1]), int(sp_rows[-1])]
                            if len(sp_cols) and len(sp_rows)
                            else None
                        ),
                        entity_role=dec.entity_role,
                        submask_reason=dec.reason,
                        delta_e_lab=round(dec.delta_e_lab, 2),
                        suppressed_until_queried=True,
                        _parent_cand_obj=parent_b,
                    )
                )
                continue
            filtered_chosen.append(cand_a)
        chosen = filtered_chosen

    # 仅当显式允许兜底（allow_geom_fallback=True）且常规 SAM 3.1 最终产生 0 个有效物体时触发纯 3D 几何前景兜底（已有 >=1 个有效物体或动作后回执零触发、零开销）
    geom_fallback_meta = None
    if (
        len(chosen) == 0
        and allow_geom_fallback
        and bool(auto_phrase)
        and cfg["seg_backend"] == "sam31"
        and bool(cfg.get("geom_fallback", True))
    ):
        geom_cands, geom_meta = _geom_3d_foreground_fallback(
            rec,
            support_z=support_z,
            cfg=cfg,
            eff_min_above=eff_min_above,
            z_ceil_rel=z_ceil_rel,
            eff_min_area=eff_min_area,
            img_border_np=img_border_np,
            exclude_np=exclude_np,
            pix_mask=pix_mask,
            robot_img=robot_img,
            rejected_robot_mask=rejected_robot_mask,
            segments=segments,
            radius=radius,
            query_intent=query_intent,
            screen_fn=screen,
            dropped=dropped,
            persistent_ids=persistent_ids,
            session_id=session_id,
        )
        if geom_cands:
            chosen.extend(geom_cands)
            geom_fallback_meta = geom_meta
            backend = f"{backend}+geom_3d_fallback"

    # model-requested pixels: SAM 3.1 point prompt each; reuse an existing object only when the pixel lies in its mask core and
    # the point-prompt mask is the same object (IoU >= reuse_iou); otherwise the point-prompt mask is a new object
    requested = []
    if pt_masks_list is None:
        t_pt0 = time.time()
        if valid_req_pts:
            if sam31_points is _DEFAULT_SAM31_POINTS:
                pt_masks_list = sam31_points(
                    req["image_b64"],
                    valid_req_pts,
                    H,
                    W,
                    timeout_s,
                    pixel_domain=eff_pixel_domain,
                    priority=req.get("priority"),
                )
            else:
                pt_masks_list = sam31_points(req["image_b64"], valid_req_pts, H, W, timeout_s)
        else:
            pt_masks_list = []
        t_sam += time.time() - t_pt0
    pt_idx = 0
    for u, v in req_pixels:
        if not (0 <= u < W and 0 <= v < H):
            requested.append(dict(pixel=[float(u), float(v)], status="pixel_out_of_bounds"))
            continue
        ui, vi = int(u), int(v)
        masks, iou = pt_masks_list[pt_idx]
        pt_idx += 1
        pmask, q = pick_mask(masks, iou, u, v)
        found, best, why = None, 0.0, None
        for i, c in enumerate(chosen):
            if not c["mask"][vi, ui]:
                continue
            if "core" not in c:
                c["core"] = _core(c["mask"])
            if not c["core"][vi, ui]:
                why = "pixel_in_detached_part"
                continue
            if pmask is None:        # no usable point mask: the core containment alone decides
                found, best = i, None
                break
            j = float((pmask & c["mask"]).sum()) / max(float((pmask | c["mask"]).sum()), 1.0)
            if j >= cfg["reuse_iou"] and j > best:
                found, best = i, j
            elif found is None:
                why = "low_iou"
        if found is not None:
            chosen[found].setdefault("requested", []).append([float(u), float(v)])
            requested.append(dict(pixel=[float(u), float(v)], status="ok", index=found, match="reused",
                                  reuse_iou=None if best is None else round(best, 3)))
            continue
        if pmask is not None and pix_mask is not None and not segments:
            if pix_mask[pmask].mean() >= cfg["robot_frac"]:
                pmask = None
        st = object_stats(rec, pmask, support_z, T, K, cfg["floating"], explicit=True, return_points=True) if pmask is not None else None
        if st is None:
            requested.append(dict(pixel=[float(u), float(v)], status="no_object_mask"))
            continue
        st["relief_m"] = relief(rec, pmask, support_z)
        pt_extra = {}
        if persistent_ids and session_id:
            with CLOCK:
                new_tid = max([SESSION_MAX_TRACK_NUM.get(session_id, 0)] + [int(c.get("track_num", 0)) for c in chosen]) + 1
                SESSION_MAX_TRACK_NUM[session_id] = new_tid
            pt_extra = dict(
                track_num=new_tid,
                track_id=f"o{new_tid}",
                track_conf=round(float(np.clip(q if q is not None else 0.8, 0.0, 1.0)), 4),
                track_status="new",
            )
        chosen.append(dict(mask=pmask, iou_pred=q, stability=None, auto=False, point_only=True,
                           requested=[[float(u), float(v)]], **pt_extra, **st))
        requested.append(dict(pixel=[float(u), float(v)], status="ok", index=len(chosen) - 1, match="new_point_mask",
                              **({"not_reused": why} if why else {})))
    if DEBUG_DIR:
        np.savez_compressed(os.path.join(DEBUG_DIR, f"ot_{hashlib.sha256(data).hexdigest()[:12]}_{int(time.time()*1000)}.npz"),
                            masks=np.stack([c["mask"] for c in chosen]) if chosen else np.zeros((0, H, W), bool),
                            auto=np.array([c["auto"] for c in chosen]), requested=json.dumps(requested))
    # cap: requested objects always kept; then by predicted mask quality (fallback candidates tie-break by mask area)
    order = sorted(
        range(len(chosen)),
        key=lambda i: (
            not chosen[i].get("requested"),
            chosen[i].get("track_status") != "reanchored",
            not chosen[i].get("labels"),
            -(chosen[i]["iou_pred"] or 0),
            -int(chosen[i]["mask"].sum()),
        ),
    )
    cap_n = max(max_objects, sum(1 for c in chosen if c.get("requested")))
    if persistent_ids:
        keep = sorted(order[:cap_n], key=lambda i: int(chosen[i]["track_num"]))
    else:
        keep = sorted(order[:cap_n])
    omitted = len(chosen) - len(keep)
    remap = {old: new for new, old in enumerate(keep)}
    chosen = [chosen[i] for i in keep]
    for r in requested:
        if "index" in r:
            r["index"] = remap.get(r["index"])
    by_index = collections.defaultdict(list)
    for k, r in enumerate(requested):
        if r.get("index") is not None:
            by_index[r["index"]].append(k)
    for ks in by_index.values():
        if len(ks) > 1:
            for k in ks:
                requested[k]["status"] = "ok_same_object"
                requested[k]["same_object_as"] = [j for j in ks if j != k]   # positions in the request's pixels list
    # support relation and bottom height
    for i, c in enumerate(chosen):
        c["support"], c["bottom_z_m"] = "unknown", c["low_z_m"]
        if c["low_z_m"] - support_z <= cfg["support_gap"]:
            c["support"], c["bottom_z_m"] = "table", support_z
            continue
        best = None
        c_area = c["length_m"] * c["width_m"]
        for j, d in enumerate(chosen):
            if j == i or d["top_z_m"] <= support_z + 0.01:
                continue
            on_top = (d["top_z_m"] < c["low_z_m"] + cfg["support_gap"]
                      and d["top_z_m"] < c["top_z_m"] - 0.004
                      and d["low_z_m"] < c["low_z_m"])
            in_container = (c["low_z_m"] <= d["top_z_m"] + cfg["support_gap"]
                            and c["top_z_m"] >= d["low_z_m"] - 0.01
                            and d["length_m"] * d["width_m"] > c_area * 1.25)
            if not (on_top or in_container):
                continue
            rel = np.asarray(c["centre_xy"]) - np.asarray(d["centre_xy"])
            ax = np.array([math.cos(math.radians(d["yaw_deg"])), math.sin(math.radians(d["yaw_deg"]))])
            inside = (abs(rel @ ax) <= d["length_m"] / 2 + 0.015 and abs(rel @ np.array([-ax[1], ax[0]])) <= d["width_m"] / 2 + 0.015)
            if inside and (best is None or d["top_z_m"] > chosen[best]["top_z_m"]):
                best = j
        if best is not None:
            c["support"] = best
            c["bottom_z_m"] = chosen[best]["top_z_m"] if (
                chosen[best]["top_z_m"] < c["low_z_m"] + cfg["support_gap"]
                and chosen[best]["top_z_m"] < c["top_z_m"] - 0.004
            ) else c["low_z_m"]
    det_surfaces, _ = sanitize_detected_surfaces(
        list(rec.get("surfaces") or []),
        min_inliers=12,
        support_z_m=support_z,
    )
    sigma_fit_m = float(rec.get("sigma_fit_m", 0.005))
    scale_unc_rel = float(rec.get("scale_uncertainty_rel", 0.0))
    cam_origin = T[:3, 3]
    for c in chosen:
        c["floating"] = c["support"] == "unknown" and c["low_z_m"] - support_z > cfg["floating"]
    t_held = time.time()
    if req.get("held"):
        held_reuse_cands = _build_held_reuse_candidates(
            chosen,
            persistent_ids=persistent_ids,
            tracked_insts=tracked_insts,
            text_cands=text_cands,
            labels=labels,
            auto_phrase=auto_phrase,
        )
        held_priority = req.get("priority") or "terminal"
        chosen_masks_for_held = [c["mask"] for c in chosen]
        held_out = [
            held_estimate(
                dict(entry, rec=rec),
                req["image_b64"],
                K,
                T,
                support_z,
                pix_mask,
                item,
                chosen_masks_for_held,
                reuse_cands=held_reuse_cands,
                pixel_domain=eff_pixel_domain,
                priority=held_priority,
            )
            for item in (req.get("held") or [])[:2]
        ]
    else:
        held_out = None
    t_held = time.time() - t_held
    objects = []
    instance_masks_list = []
    sorted_labs = [sorted(c.get("labels") or [], key=lambda x: -x[1]) for c in chosen]
    primary_counts = collections.Counter(lab[0][0] for lab in sorted_labs if lab)
    for idx_c, lab in enumerate(sorted_labs):
        if len(lab) > 1 and primary_counts[lab[0][0]] > 1:
            for alt_idx in range(1, len(lab)):
                alt_p, _ = lab[alt_idx]
                if primary_counts[alt_p] == 0:
                    primary_counts[lab[0][0]] -= 1
                    primary_counts[alt_p] += 1
                    sorted_labs[idx_c] = [lab[alt_idx], *lab[:alt_idx], *lab[alt_idx + 1:]]
                    break
    all_clean_pts_by_idx = [c.get("_clean_points") for c in chosen]
    cand_id_to_tid: dict[int, str] = {}
    pending_parent_links: list[tuple[int, int]] = []
    for idx_c, c in enumerate(chosen):
        cand_obj_id = id(c)
        parent_cand_obj = c.pop("_parent_cand_obj", None)
        pre_cav = c.pop("_pre_cavity_m", None)
        flags = list(c.pop("screen_flags", None) or [])
        mask = c.pop("mask")
        c.pop("reanchored", None)
        clean_pts = c.pop("_clean_points", None)
        c.pop("core", None)
        centre_raw = [*c["centre_xy"], (c["top_z_m"] + c["bottom_z_m"]) / 2]

        snap_info = {"support_snapped_centre_m": None, "support_surface_id": None, "support_gap_m": None}
        if clean_pts is not None and det_surfaces:
            z_dist = float(np.median(np.linalg.norm(clean_pts - cam_origin[None, :], axis=1)))
            obj_sigma_z = math.sqrt(sigma_fit_m * sigma_fit_m + (z_dist * scale_unc_rel) ** 2)
            other_pts_list = [pts for j, pts in enumerate(all_clean_pts_by_idx) if j != idx_c and pts is not None]
            other_pts = np.vstack(other_pts_list) if other_pts_list else None
            snap_info = compute_local_support_snap(
                clean_points_world=clean_pts,
                centre_m=centre_raw,
                object_mask_hw=mask,
                cam_origin_world=cam_origin,
                surfaces=det_surfaces,
                sigma_z_m=obj_sigma_z,
                other_points_world=other_pts,
            )
            if snap_info["support_snapped_centre_m"] is not None and c["support"] == "unknown":
                sid = str(snap_info["support_surface_id"] or "table")
                c["support"] = "table" if is_table_prior_id(sid) else sid
                c["floating"] = False

        is_fixture_role = c.get("entity_role") == QueryIntent.FIXTURE_CONTAINER.value
        if c["floating"]:
            flags.append("floating")
        if w_max is None and not is_fixture_role and (c["top_z_m"] - support_z > max_h):
            flags.append("height_above_max")
        if c["conf_rank_p50"] < cfg["low_conf_rank"]:
            flags.append("low_depth_confidence")
        if (not c["floating"] and c["contact_gap_m"] is not None and not isinstance(c["support"], int)
                and c["contact_gap_m"] < -cfg["contact_margin"]):
            flags.append("contact_mismatch")

        is_geom_fallback = c.get("source") == "geom_3d_fallback"
        if is_geom_fallback:
            # 低置信纯几何兜底块仅提供精简 3D 定位，跳过凹腔与凸包切片展开（下游同步跳过 grasp_hints）
            cavity_depth_m = 0.0
            surface_slices_m = []
        else:
            cavity_depth_m = (
                float(pre_cav)
                if pre_cav is not None
                else compute_cavity_depth(
                    rec["X"],
                    rec["conf"],
                    rec["conf_p10"],
                    mask,
                    cam_origin=cam_origin,
                    depth_scale=1.0,
                )
            )
            surface_slices_m = compute_surface_slices(clean_pts, max_slices=3, max_vertices=12) if clean_pts is not None else []
        if persistent_ids:
            t_num = int(c.pop("track_num"))
            t_id = str(c.pop("track_id"))
            t_conf = round(float(np.clip(c.pop("track_conf"), 0.0, 1.0)), 4)
            t_status = str(c.pop("track_status"))
        else:
            c.pop("track_num", None)
            c.pop("track_id", None)
            c.pop("track_conf", None)
            c.pop("track_status", None)
            t_num = idx_c + 1
            t_id = f"o{t_num}"
            if is_geom_fallback:
                t_conf = round(min(0.45, float(np.clip(c["conf_rank_p50"], 0.0, 1.0))), 4)
                t_status = "geom_fallback"
            else:
                raw_q = c.get("iou_pred")
                t_conf = round(float(np.clip(raw_q if raw_q is not None else 0.8, 0.0, 1.0)), 4)
                t_status = "stateless"

        if is_geom_fallback:
            if flags:
                flags = ["geom_3d_fallback", *flags]
                obj_quality = "low"
            else:
                obj_quality = "geom_3d_fallback"
        else:
            obj_quality = "low" if flags else "ok"

        cand_id_to_tid[cand_obj_id] = t_id
        if parent_cand_obj is not None:
            pending_parent_links.append((len(objects), id(parent_cand_obj)))

        instance_masks_list.append((int(t_num), mask))
        cols, rows = np.nonzero(mask.any(0))[0], np.nonzero(mask.any(1))[0]
        lab = sorted_labs[idx_c]
        objects.append(
            dict(
                c,
                track_id=t_id,
                track_conf=t_conf,
                track_status=t_status,
                parent_entity_id=None,
                cavity_depth_m=cavity_depth_m,
                surface_slices_m=surface_slices_m,
                centre_m=centre_raw,
                support_snapped_centre_m=snap_info["support_snapped_centre_m"],
                **({"support_surface_id": snap_info["support_surface_id"], "support_gap_m": snap_info["support_gap_m"]}
                   if snap_info["support_snapped_centre_m"] is not None else {}),
                height_m=c["top_z_m"] - c["bottom_z_m"],
                flags=flags,
                quality=obj_quality,
                label_px=_label_px(mask),
                contour_px=_contour(mask),
                labels=lab,
                label=lab[0][0] if lab else None,
                label_score=lab[0][1] if lab else None,
                bbox_px=[int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])],
            )
        )

    for child_idx, parent_mem_id in pending_parent_links:
        p_tid = cand_id_to_tid.get(parent_mem_id)
        if p_tid is not None:
            objects[child_idx]["parent_entity_id"] = p_tid
            if objects[child_idx].get("support") in ("unknown", None):
                objects[child_idx]["support"] = p_tid
    for sp in suppressed_parts:
        p_obj = sp.pop("_parent_cand_obj", None)
        sp["parent_entity_id"] = cand_id_to_tid.get(id(p_obj)) if p_obj is not None else None

    # 在当前图像缓存 entry["instance_masks"] 保存持久物体掩码列表，供紧随其后的同图 /points 复用
    try:
        with CLOCK:
            entry["instance_masks"] = instance_masks_list
            if session_id:
                _record_session_masks(session_id, entry_key, entry, instance_masks_list, persistent_ids=persistent_ids)
            active_tracks = len(SESSION_KNOWN_TRACKS.get(session_id, ())) if (persistent_ids and session_id) else len(objects)
    finally:
        _finish_inflight_masks(inflight_token)

    obj_confs = [float(o["track_conf"]) for o in objects]
    low_conf_ids = [o["track_id"] for o in objects if o["track_conf"] < 0.55]
    tracking_out = dict(
        session_id=session_id,
        persistent_ids=bool(persistent_ids),
        min_track_conf=round(min(obj_confs), 4) if obj_confs else None,
        low_conf_ids=low_conf_ids,
        active_tracks=max(active_tracks, len(objects)),
        **({"stale_frame_stateless": True} if stale_frame_stateless else {}),
        **({"fallback_error": track_fallback_err} if track_fallback_err else {}),
    )

    # per phrase: which returned objects carry it (an object can carry several phrases; a phrase can match several objects)
    label_report = []
    for li, p in enumerate(labels):
        idx = [i for i, o in enumerate(objects) if p in [x[0] for x in o["labels"]]]
        n_inst = text_counts[li] if li < len(text_counts) else 0
        status = ("backend_unavailable" if text_err else "unsupported_backend" if cfg["seg_backend"] != "sam31"
                  else "ok" if idx else "no_match" if n_inst == 0 else "filtered")
        label_report.append(dict(label=p, status=status, indices=idx, n_instances=n_inst,
                                 **({"filtered": dict(label_drop[li])} if label_drop and label_drop[li] else {})))
    generic_report = None
    if auto_phrase and cfg["seg_backend"] == "sam31" and (persistent_ids or use_text):
        gi = phrases.index(auto_phrase)
        generic_report = dict(phrase=auto_phrase, threshold=float(cfg["label_thr"]),
                              n_instances=int(text_counts[gi]) if gi < len(text_counts) else 0,
                              max_score=text_max_scores[gi] if gi < len(text_max_scores) else None)
    t_obj = time.time() - t
    total = time.time() - t_all
    queue_wait_s = float(entry_timing.get("queue_wait_s", 0.0))
    vggt_gpu_s = 0.0 if hit else float(entry_timing.get("vggt_gpu_s", rec["vggt_s"] or 0.0))
    recon_cpu_s = float(entry_timing.get("recon_cpu_s", 0.0))
    eff_sam31_http_s = float(sam31_http_s + t_sam)
    objects_cpu_s = max(0.0, recon_cpu_s + cpu_pre_s + max(0.0, t_obj - t_sam - t_held))
    peak = _peak_mem_mb()
    STATS["peak_mb"] = max(STATS["peak_mb"], peak)
    STATS["total_s"].append(total)
    diag_err = text_err or track_fallback_err
    return dict(status="ok", version=OT_VERSION, source="vggt_estimate", image_sha256=hashlib.sha256(data).hexdigest(),
                caps=list(SERVICE_CAPS),
                cache_hit=hit, pixel_domain=eff_pixel_domain, image_size=[W, H], scale=rec["s"],
                scale_source=rec.get("scale_source", "multi_surface_ransac"),
                support_fit=rec["table"], support_z_m=support_z,
                support_surfaces=[s.to_dict() for s in det_surfaces],
                query_intent=query_intent.value,
                objects=objects, suppressed_parts=suppressed_parts,
                tracking=tracking_out, requested=requested, omitted=omitted,
                **({"truncated_count": int(omitted)} if omitted > 0 else {}),
                dropped=dict(dropped),
                rejected=dict(reject), n_prompts=len(grid), n_candidates=n_cands,
                params=dict(cfg, max_objects=max_objects, max_object_height=max_h, allow_geom_fallback=allow_geom_fallback),
                backend=backend, labels=label_report, **({"generic": generic_report} if generic_report else {}),
                **({"geom_fallback": geom_fallback_meta} if geom_fallback_meta else {}),
                **({"backend_error": diag_err} if diag_err else {}),
                **({"held": held_out, "held_s": t_held} if held_out is not None else {}),
                **({"robot_mask": "pixels"} if pix_mask is not None else {}),
                queue_wait_s=round(queue_wait_s, 6),
                timing=dict(
                    queue_wait_s=round(queue_wait_s, 6),
                    decode_preprocess_s=round(decode_preprocess_s, 6),
                    vggt_gpu_s=round(vggt_gpu_s, 6),
                    sam31_http_s=round(eff_sam31_http_s, 6),
                    held_s=round(t_held, 6),
                    objects_cpu_s=round(objects_cpu_s, 6),
                    points_serialize_s=0.0,
                    vggt_s=None if hit else rec["vggt_s"],
                    embed_s=t_embed,
                    sam_s=t_sam,
                    text_s=t_text,
                    sam31=text_timing,
                    objects_s=t_obj,
                    total_s=total,
                ),
                gpu_peak_allocated_mb=peak, sam31_gpu_peak_allocated_mb=text_peak)


def plausibility(rec, mask, support_z, T, K, top_z, max_h):
    """Flags for /height (pixel_plane plane_source vggt): the same checks as the object table."""
    flags, info = [], {}
    if mask is not None:
        st = object_stats(rec, mask, support_z, T, K)
        if st is not None:
            info = dict(conf_rank_p50=st["conf_rank_p50"], contact_gap_m=st["contact_gap_m"], low_z_m=st["low_z_m"])
            if st["low_z_m"] - support_z > OT["floating"]:
                flags.append("floating")
            if st["conf_rank_p50"] < OT["low_conf_rank"]:
                flags.append("low_depth_confidence")
            if st["contact_gap_m"] is not None and st["contact_gap_m"] < -OT["contact_margin"]:
                flags.append("contact_mismatch")
    if top_z - support_z > max_h:
        flags.append("height_above_max")
    return flags, info


# ------------------------------------------------------------------ hp: held objects (NI-RUA features.held_perception)
# The robot's own kinematics give the grasp centre from measured FK + ToolFrameBasis; camera model and FK are exact in sim,
# VGGT depth of a held object is not (pick_anatomy/cal_grip). Per held item {arm, grasp_centre_m, phrases?}:
#   mask  = SAM 3.1 text instance (caller phrases + "object", threshold text_thr) whose mask contains the projected grasp
#           centre, else the nearest within max_dist_px, minus the robot pixel mask; fallback: SAM 3.1 point prompt at the
#           nearest non-robot pixel to the projected grasp centre;
#   centre (Kfk) = ray through the median mask pixel at the FK grasp-centre camera depth;
#   shape (GK)   = VGGT points of the mask rescaled along the camera rays so that the points imaged within near_px of the
#           grasp centre sit at the FK depth; cleaned (1 cm DBSCAN largest cluster, z99 trim); footprint as _shape.
# Never the floating -> table rescale. No names, no truth.
HELD = dict(text_thr=0.2, max_per_phrase=10, max_dist_px=40.0, min_px=20, max_area_frac=0.25, near_px=25.0,
            min_points=20, point_fallback=1, max_phrases=3, generic="object")


def _robot_mask(req, H, W):
    b64 = req.get("robot_mask_b64")
    if not b64:
        return None
    shape = [int(v) for v in req.get("robot_mask_shape") or [H, W]]
    if shape != [H, W]:
        raise ValueError(f"robot_mask_shape {shape} != {[H, W]}")
    bits = np.unpackbits(np.frombuffer(base64.b64decode(b64), np.uint8))
    if bits.size < H * W:
        raise ValueError("robot_mask_too_short")
    return bits[:H * W].reshape(H, W).astype(bool)


def _held_pick(cands, robot, pu, pv, H, W, cfg):
    best = None
    ui, vi = int(math.floor(pu)), int(math.floor(pv))
    for m, src, phrase, score in cands:
        mm = m & ~robot if robot is not None else m
        n = int(mm.sum())
        if n < cfg["min_px"] or n > cfg["max_area_frac"] * H * W:
            continue
        inside = 0 <= vi < H and 0 <= ui < W and bool(m[vi, ui])
        if inside:
            dd = 0.0
        else:
            yy, xx = np.nonzero(mm)
            dd = float(np.min(np.hypot(xx + 0.5 - pu, yy + 0.5 - pv)))
        key = (dd, -score)
        if dd <= cfg["max_dist_px"] and (best is None or key < best[0]):
            best = (key, mm, src, phrase, score, dd)
    return best


def _build_held_reuse_candidates(
    chosen,
    *,
    persistent_ids: bool,
    tracked_insts,
    text_cands,
    labels,
    auto_phrase: str,
) -> list[tuple[np.ndarray, str, str | None, float]]:
    """汇总当前同图同域已算出的候选掩码（含被机器人掩码过滤前的原始追踪/文本掩码），供 `held_estimate` 零 RPC 复用。"""
    cands: list[tuple[np.ndarray, str, str | None, float]] = []
    seen_ids: set[int] = set()
    default_phrase = auto_phrase or HELD["generic"]
    if persistent_ids and tracked_insts:
        for inst in tracked_insts:
            m = inst.get("mask")
            if m is None:
                continue
            seen_ids.add(id(m))
            inst_labs = inst.get("labels") or []
            phrase = str(inst_labs[0][0]) if inst_labs else default_phrase
            score = float(inst.get("score", inst.get("track_conf", 0.8)))
            cands.append((m, "sam31_track_reuse", phrase, score))
    elif text_cands:
        for m, li, score in text_cands:
            seen_ids.add(id(m))
            phrase = labels[li] if li < len(labels) else default_phrase
            cands.append((m, "sam31_text_reuse", phrase, float(score)))
    for c in chosen:
        m = c.get("mask")
        if m is None or id(m) in seen_ids:
            continue
        seen_ids.add(id(m))
        c_labs = c.get("labels") or []
        phrase = str(c_labs[0][0]) if c_labs else default_phrase
        raw_q = c.get("iou_pred")
        score = float(raw_q) if raw_q is not None else 0.8
        cands.append((m, "chosen_mask_reuse", phrase, score))
    return cands


def _held_item_phrases(item: dict, cfg: dict) -> list[str]:
    phrases = [str(p).strip()[:80] for p in (item.get("phrases") or []) if str(p).strip()][: cfg["max_phrases"]]
    if cfg["generic"] and cfg["generic"] not in phrases:
        phrases.append(cfg["generic"])
    return phrases


def _held_fetch_text_cands(
    image_b64: str,
    phrases: list[str],
    cfg: dict,
    H: int,
    W: int,
    timeout_s: float,
    *,
    pixel_domain=None,
    priority=None,
) -> tuple[list[tuple[np.ndarray, str, str, float]], str | None]:
    """远程调用 SAM 3.1 文本分割获取持物候选掩码（透传优先级，异常归并至 `err` 由上层兜底）。"""
    try:
        if sam31_segment is _DEFAULT_SAM31_SEGMENT:
            tc, _, _, _, _ = sam31_segment(
                image_b64,
                phrases,
                dict(OT, label_thr=cfg["text_thr"], label_max=cfg["max_per_phrase"]),
                H,
                W,
                float(timeout_s),
                pixel_domain=pixel_domain,
                priority=priority,
            )
        else:
            tc, _, _, _, _ = sam31_segment(
                image_b64,
                phrases,
                dict(OT, label_thr=cfg["text_thr"], label_max=cfg["max_per_phrase"]),
                H,
                W,
                float(timeout_s),
            )
        return [(m, "sam31_text", phrases[li], s) for m, li, s in tc], None
    except Exception as ex:
        return [], f"{type(ex).__name__}: {ex}"[:160]


def held_estimate(
    entry,
    image_b64,
    K,
    T,
    support_z,
    robot,
    item,
    chosen_masks=(),
    *,
    reuse_cands=None,
    prefetched_text=None,
    pixel_domain=None,
    priority=None,
):
    cfg = dict(HELD, **{k: v for k, v in (item.get("params") or {}).items() if k in HELD})
    rec = entry["rec"]
    H, W = rec["hw"]
    out = dict(arm=item.get("arm"), status="no_mask")
    G = np.asarray(item["grasp_centre_m"], float).reshape(3)
    Ti = np.linalg.inv(T)
    pc = Ti[:3, :3] @ G + Ti[:3, 3]
    if pc[2] <= 0.02:
        out["status"] = "grasp_centre_behind_camera"
        return out
    zg = float(pc[2])
    pu, pv = K[0, 0] * pc[0] / zg + K[0, 2], K[1, 1] * pc[1] / zg + K[1, 2]
    out.update(grasp_px=[float(pu), float(pv)], grasp_depth_m=zg)
    t = time.time()
    eff_priority = priority or "terminal"
    err = None
    # 优先从本次同域原始追踪/文本/物体表掩码集合按指垫邻近度匹配，零额外 :8333/segment 请求
    local_cands = reuse_cands
    if local_cands is None and chosen_masks:
        local_cands = [(cm, "chosen_mask_reuse", cfg["generic"], 0.8) for cm in chosen_masks]
    best = _held_pick(local_cands, robot, pu, pv, H, W, cfg) if local_cands else None
    if best is None:
        if prefetched_text is not None:
            cands, err = prefetched_text
        else:
            phrases = _held_item_phrases(item, cfg)
            cands, err = _held_fetch_text_cands(
                image_b64,
                phrases,
                cfg,
                H,
                W,
                float(item.get("timeout_s", 30)),
                pixel_domain=pixel_domain,
                priority=eff_priority,
            )
        best = _held_pick(cands, robot, pu, pv, H, W, cfg)
    out["text_s"] = time.time() - t
    if best is None and cfg["point_fallback"]:
        # nearest non-robot pixel to the projected grasp centre (within max_dist_px) as a SAM 3.1 point prompt
        # (main has no SAM 2.1 predictor; PR #35 used a SAM 2.1 point prompt here)
        free = ~robot if robot is not None else np.ones((H, W), bool)
        r = int(cfg["max_dist_px"])
        u0, v0 = int(math.floor(pu)), int(math.floor(pv))
        win = free[max(0, v0 - r):max(0, v0 + r + 1), max(0, u0 - r):max(0, u0 + r + 1)]
        if win.any():
            yy, xx = np.nonzero(win)
            xx, yy = xx + max(0, u0 - r), yy + max(0, v0 - r)
            k = int(np.argmin(np.hypot(xx + 0.5 - pu, yy + 0.5 - pv)))
            qu, qv = float(xx[k]) + 0.5, float(yy[k]) + 0.5
            try:
                if sam31_points is _DEFAULT_SAM31_POINTS:
                    answers = sam31_points(
                        image_b64,
                        [(qu, qv)],
                        H,
                        W,
                        float(item.get("timeout_s", 30)),
                        pixel_domain=pixel_domain,
                        priority=eff_priority,
                    )
                else:
                    answers = sam31_points(image_b64, [(qu, qv)], H, W, float(item.get("timeout_s", 30)))
            except Exception as ex:
                answers, err = [], err or f"{type(ex).__name__}: {ex}"[:160]
            pm, q = pick_mask(*answers[0], qu, qv) if answers and len(answers[0][0]) else (None, None)
            if pm is not None:
                best = _held_pick([(pm, "sam31_point", None, float(q))], robot, pu, pv, H, W, cfg)
                out["point_prompt_px"] = [qu, qv]
    if best is None:
        if err:
            out["text_error"] = err
        return out
    _, mm, src, phrase, score, dd = best
    yy, xx = np.nonzero(mm)
    cu, cv_ = float(np.median(xx)) + 0.5, float(np.median(yy)) + 0.5
    C, R = T[:3, 3], T[:3, :3]
    d = np.array([(cu - K[0, 2]) / K[0, 0], (cv_ - K[1, 2]) / K[1, 1], 1.0])
    centre = C + zg * (R @ d)
    cols, rows = np.nonzero(mm.any(0))[0], np.nonzero(mm.any(1))[0]
    out.update(status="ok", mask_source=src, phrase=phrase, score=float(score), mask_px=int(mm.sum()), dist_px=dd,
               centroid_px=[cu, cv_], centre_m=[float(v) for v in centre], contour_px=_contour(mm), label_px=_label_px(mm),
               bbox_px=[int(cols[0]), int(rows[0]), int(cols[-1]), int(rows[-1])],
               border=bool(mm[:2].any() or mm[-2:].any() or mm[:, :2].any() or mm[:, -2:].any()),
               table_fit=bool(isinstance(rec.get("table"), dict) and "error" not in rec["table"]))
    # GK shape
    sel = _erode(mm) & (rec["conf"] > rec["conf_p10"])
    if sel.sum() < cfg["min_points"]:
        sel = mm & (rec["conf"] > rec["conf_p10"])
    vs, us = np.nonzero(sel)
    X = rec["X"][sel].astype(np.float64)
    gk = None
    if len(X) >= cfg["min_points"]:
        zc = (X - C) @ R[:, 2]
        dpx = np.hypot(us + 0.5 - pu, vs + 0.5 - pv)
        near = dpx < cfg["near_px"]
        if near.sum() < 5:
            near = dpx <= np.percentile(dpx, 20)
        kk = zg / float(np.median(zc[near]))
        P = C + kk * (X - C)
        P = P[P[:, 2] > support_z + 0.003] if (P[:, 2] > support_z + 0.003).sum() >= cfg["min_points"] else P
        if len(P) > 4000:
            P = P[np.random.default_rng(0).choice(len(P), 4000, replace=False)]
        P_main, c_frac, _ = voxel_connected_cluster(P, voxel_m=0.01, min_samples=5)
        if c_frac > 0.0:
            P = P_main
        if len(P) >= 5:
            P = P[P[:, 2] <= np.percentile(P[:, 2], 99) + 0.002]
        if len(P) >= cfg["min_points"]:
            sh = _shape(P)
            gk = dict(sh, k=float(kk), n_points=int(len(P)), centre_m=[*sh["centre_xy"], (sh["top_z_m"] + sh["low_z_m"]) / 2])
    out["gk"] = gk
    # the chosen object masks of the same call that are this held mask (IoU >= 0.3 or mostly inside it)
    match, best_j = None, 0.0
    for i, cm in enumerate(chosen_masks):
        inter = float((cm & mm).sum())
        if not inter:
            continue
        j = inter / float((cm | mm).sum())
        if (j >= 0.3 or inter >= 0.5 * float(cm.sum())) and j > best_j:
            match, best_j = i, j
    out["object_index"], out["object_iou"] = match, best_j if match is not None else None
    return out


_DEFAULT_HELD_ESTIMATE = held_estimate


def held(req, *, _gpu_scheduler=None):
    """POST /held {image_b64, K, T_world_camera, support_z_m, robot_mask_b64?, robot_mask_shape?, held:[{arm,
    grasp_centre_m, phrases?}]}: 非阻塞处理单图持物估计，仅 VGGT GPU 前向经 `_gpu_scheduler` 短持 `GPU_LOCK`。"""
    t_all = time.time()
    t_dec0 = time.monotonic()
    data, K, T, support_z = _parse_cam_inputs(req)
    raw_pixel_domain = req.get("pixel_domain")
    pixel_domain = (
        str(raw_pixel_domain).strip().lower()
        if isinstance(raw_pixel_domain, str) and raw_pixel_domain.strip()
        else None
    )
    eff_pixel_domain = pixel_domain or "raw"
    eff_priority = req.get("priority") or "terminal"
    timeout_s = float(req.get("timeout_s", 60))
    items = list((req.get("held") or [])[:2])

    entry_key = image_key(data, K)
    img_rgb_decoded = None
    with CLOCK:
        cached_probe = _lookup_domain_entry(CACHE.get(entry_key), pixel_domain)
    if cached_probe is not None:
        H0, W0 = cached_probe["hw"]
    else:
        img_rgb_decoded = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        H0, W0 = int(img_rgb_decoded.shape[0]), int(img_rgb_decoded.shape[1])
    decode_preprocess_s = max(0.0, time.monotonic() - t_dec0)

    # 通过 _IO_CPU_POOL 与 VGGT GPU 前向并发执行远程 SAM 3.1 分割，绝不阻塞共享 GPU worker()
    Ti = np.linalg.inv(T)
    prefetch_futures: list[concurrent.futures.Future | None] | None = None

    def _launch_held_sam31_async(rem_s: float | None = None):
        nonlocal prefetch_futures
        if prefetch_futures is not None or not items or held_estimate is not _DEFAULT_HELD_ESTIMATE:
            return
        rem_t = float(timeout_s if rem_s is None else max(0.05, rem_s))
        futs: list[concurrent.futures.Future | None] = []
        pool = _io_cpu_pool()
        for item in items:
            G = np.asarray(item["grasp_centre_m"], float).reshape(3)
            pc = Ti[:3, :3] @ G + Ti[:3, 3]
            if pc[2] <= 0.02:
                futs.append(None)
                continue
            cfg_i = dict(HELD, **{k: v for k, v in (item.get("params") or {}).items() if k in HELD})
            phrases_i = _held_item_phrases(item, cfg_i)
            item_t = min(rem_t, float(item.get("timeout_s", rem_t)))
            futs.append(
                pool.submit(
                    _held_fetch_text_cands,
                    req["image_b64"],
                    phrases_i,
                    cfg_i,
                    H0,
                    W0,
                    item_t,
                    pixel_domain=eff_pixel_domain,
                    priority=eff_priority,
                )
            )
        prefetch_futures = futs

    entry_timing: dict[str, float] = {}
    if cached_probe is not None:
        _launch_held_sam31_async(timeout_s)
    entry, hit, rec = _entry_with_rec(
        data,
        K,
        T,
        support_z,
        allow_no_table=True,
        pixel_domain=pixel_domain,
        img_rgb=img_rgb_decoded,
        gpu_scheduler=_gpu_scheduler,
        on_gpu_start=_launch_held_sam31_async,
        timing_out=entry_timing,
    )
    H, W = rec["hw"]
    robot = _robot_mask(req, H, W)
    t_held0 = time.monotonic()
    prefetched_list = [
        (fut.result() if fut is not None else None) for fut in prefetch_futures
    ] if prefetch_futures is not None else [None] * len(items)
    entry_view = dict(entry, rec=rec)
    res = []
    for item, pf in zip(items, prefetched_list):
        if held_estimate is _DEFAULT_HELD_ESTIMATE:
            res.append(
                held_estimate(
                    entry_view,
                    req["image_b64"],
                    K,
                    T,
                    support_z,
                    robot,
                    item,
                    prefetched_text=pf,
                    pixel_domain=eff_pixel_domain,
                    priority=eff_priority,
                )
            )
        else:
            res.append(held_estimate(entry_view, req["image_b64"], K, T, support_z, robot, item))
    held_s = max(0.0, time.monotonic() - t_held0)
    queue_wait_s = float(entry_timing.get("queue_wait_s", 0.0))
    vggt_gpu_s = 0.0 if hit else float(entry_timing.get("vggt_gpu_s", rec["vggt_s"] or 0.0))
    recon_cpu_s = float(entry_timing.get("recon_cpu_s", 0.0))
    total = time.time() - t_all
    STATS["total_s"].append(total)
    return dict(
        status="ok",
        version=OT_VERSION,
        cache_hit=hit,
        image_size=[W, H],
        scale=rec["s"],
        held=res,
        queue_wait_s=round(queue_wait_s, 6),
        timing=dict(
            queue_wait_s=round(queue_wait_s, 6),
            decode_preprocess_s=round(decode_preprocess_s, 6),
            vggt_gpu_s=round(vggt_gpu_s, 6),
            held_s=round(held_s, 6),
            objects_cpu_s=round(recon_cpu_s, 6),
            vggt_s=None if hit else rec["vggt_s"],
            total_s=total,
        ),
    )


# ------------------------------------------------------------------ scene3d points (NI-RUA features.scene3d)
# POST /points {image_b64, K, T_world_camera, support_z_m, voxel_m?, robot_segments_m?, robot_radius_m?, params?, timeout_s?}
# Same reconstruction and cache as /height: every pixel's VGGT point (calibrated K + T, scaled to the support plane),
# kept within [support_z - z_below, support_z + z_above] and max_range of the camera, one point per voxel (the most
# confident pixel of that voxel). Returned as npz (base64): xyz float32 (N,3) world frame, conf uint8 (depth-confidence
# rank of that pixel in the image, 0..255 = 0..1), uv uint16 (N,2) source pixel (column, row), count uint16 pixels in
# the voxel, robot bool (within robot_radius of the robot link segments in 3D). No per-object correction.
PTS_VERSION = "scene3d-points-v1"
PTS = dict(voxel=0.01, z_below=0.05, z_above=0.60, max_range=3.0, robot_radius=0.06)


def points(req, *, _gpu_scheduler=None):
    t_all = time.time()
    t_dec0 = time.monotonic()
    data, img_sha, K, T, support_z = _parse_points_inputs(req)
    cfg = dict(PTS, **{k: float(v) for k, v in (req.get("params") or {}).items() if k in PTS})
    voxel = float(req.get("voxel_m", cfg["voxel"]))
    if not (0.002 <= voxel <= 0.05):
        raise ValueError("voxel_m_out_of_range")
    radius = float(req.get("robot_radius_m", cfg["robot_radius"]))
    segments = [np.asarray(s, float).reshape(2, 3) for s in req.get("robot_segments_m") or []]
    session_id = str(req.get("session_id") or "").strip() or None
    raw_pixel_domain = req.get("pixel_domain")
    pixel_domain = (
        str(raw_pixel_domain).strip().lower()
        if isinstance(raw_pixel_domain, str) and raw_pixel_domain.strip()
        else None
    )
    extra_views = [ev for ev in (req.get("extra_views") or []) if isinstance(ev, dict)][:6]
    w_min, w_max = _parse_workspace_bounds(req)
    prior_surfaces = req.get("prior_support_surfaces")
    metric_depth_m = _parse_optional_metric_depth(req)
    cached_scale_hint = req.get("cached_scale_hint")
    recon_kw = dict(
        prior_support_surfaces=prior_surfaces,
        workspace_min_m=w_min,
        workspace_max_m=w_max,
        metric_depth_m=metric_depth_m,
        cached_scale_hint=cached_scale_hint,
    )
    c_key = image_key_from_sha(img_sha, K)
    decode_preprocess_s = max(0.0, time.monotonic() - t_dec0)
    queue_wait_s = 0.0
    vggt_gpu_s = 0.0
    objects_cpu_s = 0.0

    # 若同图同会话的 /object_table 正在执行（如 obs3d 并发扇出），仅等该同图掩码落库而不阻塞任何其他请求或 GPU 队列
    if data is None:
        _wait_inflight_masks(c_key, session_id, timeout_s=float(req.get("timeout_s", 10.0)))
        with CLOCK:
            root_entry = CACHE.get(c_key)
            if root_entry is not None:
                CACHE.move_to_end(c_key)
            cached_entry = _lookup_domain_entry(root_entry, pixel_domain)
        if cached_entry is None:
            return dict(
                status="error",
                reason="image_cache_miss",
                error="image_cache_miss",
                http_status=404,
                caps=list(SERVICE_CAPS),
            )
        if extra_views:
            t_ev0 = time.monotonic()
            ev_bytes_list = [base64.b64decode(ev["image_b64"]) for ev in extra_views]
            mv_key = multiview_key(c_key, extra_views, ev_bytes_list=ev_bytes_list)
            decode_preprocess_s += max(0.0, time.monotonic() - t_ev0)
            with CLOCK:
                cached_mv = MULTIVIEW_CACHE.get(mv_key)
                if cached_mv is not None:
                    MULTIVIEW_CACHE.move_to_end(mv_key)
            if cached_mv is not None:
                mv_depths, mv_confs, mv_mode, mv_dt = cached_mv
                t_r0 = time.monotonic()
                rec = _reconstruct_from_depth(mv_depths[0], mv_confs[0], K, T, support_z, mv_dt, mv_mode, **recon_kw)
                objects_cpu_s += max(0.0, time.monotonic() - t_r0)
                extra_preds = list(zip(mv_depths[1:], mv_confs[1:]))
                entry = cached_entry
                hit = True
                STATS["cache_hits"] += 1
            else:
                t_ev1 = time.monotonic()
                main_img = cached_entry["img"]
                extra_imgs = [
                    np.asarray(Image.open(io.BytesIO(ev_b)).convert("RGB"))
                    for ev_b in ev_bytes_list
                ]
                decode_preprocess_s += max(0.0, time.monotonic() - t_ev1)
                if _gpu_scheduler is not None:
                    (mv_depths, mv_confs, mv_mode, mv_dt), q_wait = _gpu_scheduler(
                        lambda: _run_vggt_batch([main_img, *extra_imgs])
                    )
                    queue_wait_s += float(q_wait)
                else:
                    mv_depths, mv_confs, mv_mode, mv_dt = _run_vggt_batch([main_img, *extra_imgs])
                vggt_gpu_s += float(mv_dt)
                t_r0 = time.monotonic()
                try:
                    rec = _reconstruct_from_depth(mv_depths[0], mv_confs[0], K, T, support_z, mv_dt, mv_mode, **recon_kw)
                except ValueError:
                    rec = _reconstruct_from_depth(
                        cached_entry["depth"],
                        cached_entry["conf"],
                        K,
                        T,
                        support_z,
                        mv_dt,
                        cached_entry["mode"],
                        **recon_kw,
                    )
                objects_cpu_s += max(0.0, time.monotonic() - t_r0)
                extra_preds = list(zip(mv_depths[1:], mv_confs[1:]))
                with CLOCK:
                    MULTIVIEW_CACHE[mv_key] = (mv_depths, mv_confs, mv_mode, mv_dt)
                    while len(MULTIVIEW_CACHE) > args.cache:
                        MULTIVIEW_CACHE.popitem(last=False)
                entry = cached_entry
                hit = False
                STATS["images"] += len(extra_imgs)
                STATS["vggt_s"].append(rec["vggt_s"])
        else:
            entry = cached_entry
            t_r0 = time.monotonic()
            rec, rec_hit = _get_or_reconstruct(entry, K, T, support_z, **recon_kw)
            if not rec_hit:
                objects_cpu_s += max(0.0, time.monotonic() - t_r0)
            extra_preds = []
            hit = True
            with CLOCK:
                STATS["cache_hits"] += 1
    elif extra_views:
        t_ev0 = time.monotonic()
        ev_bytes_list = [base64.b64decode(ev["image_b64"]) for ev in extra_views]
        mv_key = multiview_key(c_key, extra_views, ev_bytes_list=ev_bytes_list)
        decode_preprocess_s += max(0.0, time.monotonic() - t_ev0)
        with CLOCK:
            root_entry = CACHE.get(c_key)
            if root_entry is not None:
                CACHE.move_to_end(c_key)
            cached_entry = _lookup_domain_entry(root_entry, pixel_domain)
            cached_mv = MULTIVIEW_CACHE.get(mv_key)
            if cached_mv is not None:
                MULTIVIEW_CACHE.move_to_end(mv_key)
        if cached_mv is not None:
            mv_depths, mv_confs, mv_mode, mv_dt = cached_mv
            t_r0 = time.monotonic()
            rec = _reconstruct_from_depth(mv_depths[0], mv_confs[0], K, T, support_z, mv_dt, mv_mode, **recon_kw)
            objects_cpu_s += max(0.0, time.monotonic() - t_r0)
            extra_preds = list(zip(mv_depths[1:], mv_confs[1:]))
            if cached_entry is None:
                main_img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
                entry = _store_domain_entry(
                    c_key,
                    pixel_domain=pixel_domain,
                    depth_0=mv_depths[0],
                    conf_0=mv_confs[0],
                    dt=mv_dt,
                    mode=mv_mode,
                    img=main_img,
                    rec=rec,
                    r_key=_recon_cache_key(T, support_z, False, **recon_kw),
                )
            else:
                entry = cached_entry
            hit = True
            STATS["cache_hits"] += 1
        else:
            t_ev1 = time.monotonic()
            main_img = (
                cached_entry["img"]
                if cached_entry is not None
                else np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            )
            extra_imgs = [
                np.asarray(Image.open(io.BytesIO(ev_b)).convert("RGB"))
                for ev_b in ev_bytes_list
            ]
            decode_preprocess_s += max(0.0, time.monotonic() - t_ev1)
            if _gpu_scheduler is not None:
                (mv_depths, mv_confs, mv_mode, mv_dt), q_wait = _gpu_scheduler(
                    lambda: _run_vggt_batch([main_img, *extra_imgs])
                )
                queue_wait_s += float(q_wait)
            else:
                mv_depths, mv_confs, mv_mode, mv_dt = _run_vggt_batch([main_img, *extra_imgs])
            vggt_gpu_s += float(mv_dt)
            t_r0 = time.monotonic()
            try:
                rec = _reconstruct_from_depth(mv_depths[0], mv_confs[0], K, T, support_z, mv_dt, mv_mode, **recon_kw)
            except ValueError:
                if cached_entry is None:
                    raise
                rec = _reconstruct_from_depth(
                    cached_entry["depth"],
                    cached_entry["conf"],
                    K,
                    T,
                    support_z,
                    mv_dt,
                    cached_entry["mode"],
                    **recon_kw,
                )
            objects_cpu_s += max(0.0, time.monotonic() - t_r0)
            extra_preds = list(zip(mv_depths[1:], mv_confs[1:]))
            with CLOCK:
                MULTIVIEW_CACHE[mv_key] = (mv_depths, mv_confs, mv_mode, mv_dt)
                while len(MULTIVIEW_CACHE) > args.cache:
                    MULTIVIEW_CACHE.popitem(last=False)
            if cached_entry is None:
                entry = _store_domain_entry(
                    c_key,
                    pixel_domain=pixel_domain,
                    depth_0=mv_depths[0],
                    conf_0=mv_confs[0],
                    dt=mv_dt,
                    mode=mv_mode,
                    img=main_img,
                    rec=rec,
                    r_key=_recon_cache_key(T, support_z, False, **recon_kw),
                )
            else:
                entry = cached_entry
            hit = False
            STATS["images"] += 1 + len(extra_imgs)
            STATS["vggt_s"].append(rec["vggt_s"])
    else:
        entry_timing: dict[str, float] = {}
        entry, hit, rec = _entry_with_rec(
            data,
            K,
            T,
            support_z,
            pixel_domain=pixel_domain,
            gpu_scheduler=_gpu_scheduler,
            timing_out=entry_timing,
            **recon_kw,
        )
        queue_wait_s += float(entry_timing.get("queue_wait_s", 0.0))
        decode_preprocess_s += float(entry_timing.get("decode_preprocess_s", 0.0))
        vggt_gpu_s += 0.0 if hit else float(entry_timing.get("vggt_gpu_s", 0.0))
        objects_cpu_s += float(entry_timing.get("recon_cpu_s", 0.0))
        extra_preds = []

    H, W = rec["hw"]
    t = time.time()
    with CLOCK:
        sess_masks_map = dict(entry.get("session_instance_masks") or {})
        fallback_masks = entry.get("instance_masks")
    # 显式传入 session_id 时严禁回退使用其他会话写入的 entry["instance_masks"]，仅匿名调用允许读取 fallback_masks
    inst_masks = sess_masks_map.get(session_id) if session_id else fallback_masks
    inst_map = build_instance_id_map(inst_masks, H, W)

    X = rec["X"].reshape(-1, 3).astype(np.float64)
    conf = rec["conf"].reshape(-1)
    n_pix = len(conf)
    rank = compute_conf_rank(conf)
    cam = T[:3, 3]
    if w_min is not None and w_max is not None:
        in_ws = np.all((X >= w_min[None, :]) & (X <= w_max[None, :]), axis=1)
        z_range_out = [float(w_min[2]), float(w_max[2])]
    else:
        in_ws = (X[:, 2] >= support_z - cfg["z_below"]) & (X[:, 2] <= support_z + cfg["z_above"])
        z_range_out = [support_z - cfg["z_below"], support_z + cfg["z_above"]]
    keep = np.isfinite(X).all(1) & in_ws & (np.linalg.norm(X - cam, axis=1) <= cfg["max_range"])
    idx = np.flatnonzero(keep)

    xyz_parts = [X[idx]]
    rank_parts = [rank[idx]]
    uv_parts = [np.stack([idx % W, idx // W], axis=1).astype(np.uint16)]
    obj_parts = [inst_map.reshape(-1)[idx].astype(np.int16)]
    vbit_parts = [np.ones(len(idx), dtype=np.uint8)]

    fused_views = []
    accepted_residuals = []
    rejected_residuals = []
    extra_views_report = []

    for vi_idx, (ev, (ex_depth, ex_conf)) in enumerate(zip(extra_views, extra_preds)):
        cam_id = str(ev.get("camera_id") or f"extra_{vi_idx + 1}")
        ex_K = np.asarray(ev["K"], np.float64).reshape(3, 3)
        ex_T = np.asarray(ev["T_world_camera"], np.float64).reshape(4, 4)
        ex_max_range = float(ev.get("max_range_m", 0.40))
        gate = align_and_gate_extra_view(
            main_X=rec["X"],
            main_conf=rec["conf"],
            main_K=K,
            main_T=T,
            main_inst_map=inst_map,
            extra_depth=ex_depth,
            extra_conf=ex_conf,
            extra_K=ex_K,
            extra_T=ex_T,
            support_z=support_z,
            z_below=cfg["z_below"],
            z_above=cfg["z_above"],
            workspace_min_m=w_min,
            workspace_max_m=w_max,
            max_range_m=ex_max_range,
            max_residual_m=0.025,
        )
        extra_views_report.append(
            dict(
                camera_id=cam_id,
                accepted=bool(gate["accepted"]),
                residual_m=gate["residual_m"],
                scale=gate["scale"],
                n_overlap=int(gate["n_overlap"]),
                reason=str(gate["reason"]),
            )
        )
        if gate["accepted"]:
            fused_views.append(cam_id)
            if gate["residual_m"] is not None:
                accepted_residuals.append(float(gate["residual_m"]))
            bit_val = np.uint8(1 << (vi_idx + 1))
            xyz_parts.append(gate["xyz"])
            rank_parts.append(gate["rank"])
            uv_parts.append(gate["uv"])
            obj_parts.append(gate["obj_id"])
            vbit_parts.append(np.full(len(gate["xyz"]), bit_val, dtype=np.uint8))
        elif gate["residual_m"] is not None:
            rejected_residuals.append(float(gate["residual_m"]))

    ds = voxel_downsample_multiview(
        xyz=np.concatenate(xyz_parts, axis=0) if len(xyz_parts) > 1 else xyz_parts[0],
        rank=np.concatenate(rank_parts, axis=0) if len(rank_parts) > 1 else rank_parts[0],
        uv=np.concatenate(uv_parts, axis=0) if len(uv_parts) > 1 else uv_parts[0],
        obj_id=np.concatenate(obj_parts, axis=0) if len(obj_parts) > 1 else obj_parts[0],
        view_bit=np.concatenate(vbit_parts, axis=0) if len(vbit_parts) > 1 else vbit_parts[0],
        voxel_m=voxel,
    )
    P = ds["xyz"].astype(np.float64)
    robot = np.zeros(len(P), bool)
    for a, b in segments:
        robot |= _seg_dist(P, a, b) < radius

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        xyz=ds["xyz"],
        conf=ds["conf"],
        uv=ds["uv"],
        count=ds["count"],
        robot=robot,
        obj_id=ds["obj_id"],
        view_mask=ds["view_mask"],
        support_z=np.float64(support_z),
        voxel_m=np.float64(voxel),
        image_size=np.asarray([W, H], np.int32),
    )
    raw = buf.getvalue()
    above = P[(P[:, 2] > support_z + ABOVE) & ~robot]
    bbox = [P.min(0).round(4).tolist(), P.max(0).round(4).tolist()] if len(P) else None
    bbox_above = [above.min(0).round(4).tolist(), above.max(0).round(4).tolist()] if len(above) else None

    if accepted_residuals:
        multiview_residual_m = round(float(max(accepted_residuals)), 5)
    elif rejected_residuals:
        multiview_residual_m = round(float(min(rejected_residuals)), 5)
    else:
        multiview_residual_m = None

    t_pts = time.time() - t
    total = time.time() - t_all
    STATS["total_s"].append(total)
    return dict(
        status="ok",
        version=PTS_VERSION,
        source="vggt_estimate",
        image_sha256=img_sha,
        caps=list(SERVICE_CAPS),
        cache_hit=hit,
        image_size=[W, H],
        scale=rec["s"],
        support_fit=rec["table"],
        support_z_m=support_z,
        voxel_m=voxel,
        z_range_m=z_range_out,
        max_range_m=cfg["max_range"],
        n_points=int(len(P)),
        n_pixels_kept=int(len(idx)),
        n_pixels=int(n_pix),
        n_robot=int(robot.sum()),
        n_above_support=int(len(above)),
        bbox_m=bbox,
        bbox_above_support_m=bbox_above,
        fused_views=fused_views,
        multiview_residual_m=multiview_residual_m,
        **({"extra_views_report": extra_views_report} if extra_views_report else {}),
        npz_bytes=len(raw),
        npz_b64=base64.b64encode(raw).decode("ascii"),
        queue_wait_s=round(queue_wait_s, 6),
        timing=dict(
            queue_wait_s=round(queue_wait_s, 6),
            decode_preprocess_s=round(decode_preprocess_s, 6),
            vggt_gpu_s=round(vggt_gpu_s, 6),
            sam31_http_s=0.0,
            held_s=0.0,
            objects_cpu_s=round(objects_cpu_s, 6),
            points_serialize_s=round(t_pts, 6),
            vggt_s=None if hit else rec["vggt_s"],
            points_s=t_pts,
            total_s=total,
        ),
    )


MAX_SESSION_META = 24


def _evict_local_session(session_id: str) -> bool:
    """释放单个 `session_id` 在本进程图像缓存中的全部掩码与编号元数据。"""
    local_closed = False
    if SESSION_MAX_TRACK_NUM.pop(session_id, None) is not None:
        local_closed = True
    if SESSION_KNOWN_TRACKS.pop(session_id, None) is not None:
        local_closed = True
    if _clear_session_writer_watermarks(session_id):
        local_closed = True
    keys = SESSION_CACHE_KEYS.pop(session_id, None)
    if keys is not None:
        local_closed = True
        for ck in keys:
            ent = CACHE.get(ck)
            if ent is not None:
                buckets = [ent]
                domains = ent.get("feature_domains")
                if isinstance(domains, dict):
                    buckets.extend(domains.values())
                for bucket in buckets:
                    s_map = bucket.get("session_instance_masks")
                    if isinstance(s_map, dict):
                        s_map.pop(session_id, None)
                    if bucket.get("last_session_id") == session_id:
                        bucket.pop("instance_masks", None)
                        bucket.pop("last_session_id", None)
    return local_closed


def _record_session_masks(session_id: str, entry_key: tuple[str, str] | str, entry: dict, instance_masks_list: list, *, persistent_ids: bool):
    if session_id in SESSION_CACHE_KEYS:
        SESSION_CACHE_KEYS.move_to_end(session_id)
    else:
        while len(SESSION_CACHE_KEYS) >= MAX_SESSION_META:
            oldest_sid = next(iter(SESSION_CACHE_KEYS))
            _evict_local_session(oldest_sid)
        SESSION_CACHE_KEYS[session_id] = set()
    SESSION_CACHE_KEYS[session_id].add(entry_key)
    entry.setdefault("session_instance_masks", {})[session_id] = instance_masks_list
    entry["last_session_id"] = session_id
    if persistent_ids:
        known = SESSION_KNOWN_TRACKS.setdefault(session_id, set())
        for t_num, _ in instance_masks_list:
            known.add(int(t_num))


def session_close(req):
    """清理本服务缓存中的会话实例掩码状态并级联转发至 `:8333/session_close`。"""
    session_id = str((req or {}).get("session_id") or "").strip()
    if not session_id:
        raise ValueError("missing_session_id")

    with CLOCK:
        local_closed = _evict_local_session(session_id)
    remote_closed = False
    remote_err = None
    body = json.dumps({"session_id": session_id}).encode()
    rq = urllib.request.Request(
        args.sam31.rstrip("/") + "/session_close",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(rq, timeout=float((req or {}).get("timeout_s", 10.0))) as r:
            ans = json.loads(r.read())
            remote_closed = bool(ans.get("closed", False))
    except urllib.error.HTTPError as err:
        with contextlib.closing(err):
            raw_err = err.read()
        remote_err = f"HTTPError {err.code}: {raw_err[:120]!r}"[:160]
    except Exception as ex:
        remote_err = f"{type(ex).__name__}: {ex}"[:160]

    return dict(
        status="ok",
        closed=bool(local_closed or remote_closed),
        **({"sam31_error": remote_err} if remote_err else {}),
    )


# ------------------------------------------------------------------ cache + worker
CACHE = collections.OrderedDict()
MULTIVIEW_CACHE = collections.OrderedDict()
SESSION_CACHE_KEYS = collections.OrderedDict()
SESSION_MAX_TRACK_NUM = collections.OrderedDict()
SESSION_KNOWN_TRACKS = collections.OrderedDict()
SESSION_WRITER_WATERMARK: collections.OrderedDict[tuple[str, str], tuple[int, int]] = collections.OrderedDict()
_SESSION_WRITER_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_INFLIGHT_OT_MASKS: dict[tuple[tuple[str, str], str], list[threading.Event]] = {}
CLOCK = threading.Lock()
GPU_LOCK = threading.Lock()
_IO_CPU_POOL_LOCK = threading.Lock()
_IO_CPU_POOL: concurrent.futures.ThreadPoolExecutor | None = None
STATS = dict(requests=0, images=0, cache_hits=0, rec_cache_hits=0, errors=0, abandoned=0,
             skipped_insufficient_budget=0, client_disconnects=0, busy_s=0.0, vggt_s=[], total_s=[], peak_mb=0.0,
             started=time.strftime("%F %T %Z"))

_DEFAULT_OBJECT_TABLE = object_table
_DEFAULT_POINTS = points
_DEFAULT_HELD = held


def _io_cpu_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _IO_CPU_POOL
    if _IO_CPU_POOL is None:
        with _IO_CPU_POOL_LOCK:
            if _IO_CPU_POOL is None:
                workers = max(8, min(32, (os.cpu_count() or 8)))
                _IO_CPU_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="vggt-io-cpu"
                )
    return _IO_CPU_POOL


def _shutdown_io_cpu_pool() -> None:
    global _IO_CPU_POOL
    with _IO_CPU_POOL_LOCK:
        pool = _IO_CPU_POOL
        _IO_CPU_POOL = None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


atexit.register(_shutdown_io_cpu_pool)


class _QueueDispatchError(RuntimeError):
    """GPU 队列拒绝、超时或预算不足时向 HTTP 层传递结构化响应。"""

    def __init__(self, http_status: int, payload: dict) -> None:
        super().__init__(str(payload.get("error") or payload.get("reason") or f"http_{http_status}"))
        self.http_status = int(http_status)
        self.payload = dict(payload)


def feature_cache_key(
    content_sha256: str,
    *,
    preprocess: str,
    pixel_domain: str = "raw",
    model: str | None = None,
    head: str = "vggt_depth",
) -> tuple[str, str, str, str, str]:
    """严格按 `(content_sha256, preprocess, pixel_domain, model, head)` 构造同图同域特征缓存键。"""
    model_id = str(model or os.path.basename(str(getattr(args, "ckpt", "") or VERSION)))
    return (
        str(content_sha256).strip().lower(),
        str(preprocess).strip(),
        str(pixel_domain or "raw").strip().lower(),
        model_id,
        str(head).strip(),
    )


def _parse_writer_seq(req: dict | None) -> tuple[int, int] | None:
    if not isinstance(req, dict):
        return None
    raw_seq = req.get("capture_seq")
    if not isinstance(raw_seq, int) or isinstance(raw_seq, bool):
        return None
    raw_epoch = req.get("epoch", 0)
    epoch = int(raw_epoch) if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) else 0
    return (epoch, int(raw_seq))


def _writer_key(session_id: str, camera_id: str | None) -> tuple[str, str]:
    return (str(session_id).strip(), str(camera_id or "default").strip())


def _is_stale_writer_seq(session_id: str, camera_id: str | None, seq_key: tuple[int, int] | None) -> bool:
    if seq_key is None:
        return False
    w_key = _writer_key(session_id, camera_id)
    with CLOCK:
        prev = SESSION_WRITER_WATERMARK.get(w_key)
    return prev is not None and seq_key < prev


SESSION_WRITER_WATERMARK_CAP = max(512, MAX_SESSION_META * 4)


def _advance_session_writer_seq(
    session_id: str,
    camera_id: str | None,
    seq_key: tuple[int, int] | None,
    *,
    force: bool = False,
) -> None:
    if seq_key is None:
        return
    w_key = _writer_key(session_id, camera_id)
    with CLOCK:
        prev = SESSION_WRITER_WATERMARK.get(w_key)
        if force or prev is None or seq_key >= prev:
            SESSION_WRITER_WATERMARK[w_key] = seq_key
            SESSION_WRITER_WATERMARK.move_to_end(w_key)
            while len(SESSION_WRITER_WATERMARK) > SESSION_WRITER_WATERMARK_CAP:
                old_k, _ = SESSION_WRITER_WATERMARK.popitem(last=False)
                _SESSION_WRITER_LOCKS.pop(old_k, None)


def _clear_session_writer_watermarks(session_id: str, camera_id: str | None = None) -> bool:
    sid = str(session_id).strip()
    removed = False
    if camera_id is not None:
        w_key = _writer_key(sid, camera_id)
        if SESSION_WRITER_WATERMARK.pop(w_key, None) is not None:
            removed = True
        _SESSION_WRITER_LOCKS.pop(w_key, None)
    else:
        for k in [k for k in SESSION_WRITER_WATERMARK if k[0] == sid]:
            SESSION_WRITER_WATERMARK.pop(k, None)
            removed = True
        for k in [k for k in _SESSION_WRITER_LOCKS if k[0] == sid]:
            _SESSION_WRITER_LOCKS.pop(k, None)
    return removed


def _get_session_writer_lock(session_id: str, camera_id: str | None) -> threading.Lock:
    w_key = _writer_key(session_id, camera_id)
    with CLOCK:
        lock = _SESSION_WRITER_LOCKS.get(w_key)
        if lock is None:
            lock = threading.Lock()
            _SESSION_WRITER_LOCKS[w_key] = lock
        return lock


def _register_inflight_masks(entry_key: tuple[str, str], session_id: str | None) -> tuple[tuple[tuple[str, str], str], threading.Event]:
    key = (entry_key, str(session_id or ""))
    ev = threading.Event()
    with CLOCK:
        _INFLIGHT_OT_MASKS.setdefault(key, []).append(ev)
    return key, ev


def _finish_inflight_masks(token: tuple[tuple[tuple[str, str], str], threading.Event]) -> None:
    key, ev = token
    ev.set()
    with CLOCK:
        lst = _INFLIGHT_OT_MASKS.get(key)
        if lst and ev in lst:
            lst.remove(ev)
            if not lst:
                _INFLIGHT_OT_MASKS.pop(key, None)


def _wait_inflight_masks(entry_key: tuple[str, str], session_id: str | None, *, timeout_s: float) -> None:
    key = (entry_key, str(session_id or ""))
    with CLOCK:
        events = list(_INFLIGHT_OT_MASKS.get(key) or ())
    if not events:
        return
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    for ev in events:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        ev.wait(timeout=rem)


def _lookup_domain_entry(root_entry: dict | None, pixel_domain: str | None) -> dict | None:
    """按显式 `pixel_domain` 严格隔离原图/去畸变图特征与掩码；未指定域（兼容旧 `/points` 调用）回退根条目。"""
    if root_entry is None:
        return None
    if pixel_domain is None:
        return root_entry
    domains = root_entry.get("feature_domains")
    if isinstance(domains, dict) and pixel_domain in domains:
        return domains[pixel_domain]
    if root_entry.get("pixel_domain") == pixel_domain:
        return root_entry
    return None


def _store_domain_entry(
    key: tuple[str, str],
    *,
    pixel_domain: str | None,
    depth_0,
    conf_0,
    dt: float,
    mode: str,
    img: np.ndarray,
    rec: dict,
    r_key: tuple,
    f_key: tuple[str, str, str, str, str] | None = None,
) -> dict:
    eff_domain = pixel_domain or "raw"
    with CLOCK:
        existing = CACHE.get(key)
        if existing is not None:
            CACHE.move_to_end(key)
            if existing.get("pixel_domain", "raw") == eff_domain:
                existing["rec"] = rec
                if f_key is not None:
                    existing["feature_key"] = f_key
                recs = existing.setdefault("recs", collections.OrderedDict())
                recs[r_key] = rec
                recs.move_to_end(r_key)
                while len(recs) > 4:
                    recs.popitem(last=False)
                existing.setdefault("feature_domains", {})[eff_domain] = existing
                return existing
            domains = existing.setdefault("feature_domains", {existing.get("pixel_domain", "raw"): existing})
            sub = domains.get(eff_domain)
            if sub is None:
                sub = dict(
                    depth=depth_0,
                    conf=conf_0,
                    vggt_s=dt,
                    mode=mode,
                    hw=depth_0.shape[:2],
                    rec=rec,
                    recs=collections.OrderedDict([(r_key, rec)]),
                    img=img,
                    pixel_domain=eff_domain,
                    feature_key=f_key,
                )
                domains[eff_domain] = sub
            else:
                sub["rec"] = rec
                recs = sub.setdefault("recs", collections.OrderedDict())
                recs[r_key] = rec
                recs.move_to_end(r_key)
                while len(recs) > 4:
                    recs.popitem(last=False)
            return sub
        recs = collections.OrderedDict([(r_key, rec)])
        entry = dict(
            depth=depth_0,
            conf=conf_0,
            vggt_s=dt,
            mode=mode,
            hw=depth_0.shape[:2],
            rec=rec,
            recs=recs,
            img=img,
            pixel_domain=eff_domain,
            feature_key=f_key,
        )
        entry["feature_domains"] = {eff_domain: entry}
        CACHE[key] = entry
        while len(CACHE) > args.cache:
            CACHE.popitem(last=False)
        return entry

_PRIORITY_RANKS = {"terminal": 10, "high": 10, "normal": 0, "low": -10, "background": -10}


def parse_priority_rank(val) -> int:
    """解析请求体 ``priority`` 为整数排序分（越大越先出队；缺省或 ``"normal"`` 为 0）。"""
    if val is None or isinstance(val, bool):
        return 10 if val is True else 0
    if isinstance(val, int):
        return val
    text = str(val).strip().lower()
    if text in _PRIORITY_RANKS:
        return _PRIORITY_RANKS[text]
    try:
        return int(text)
    except ValueError:
        return 0


class _PriorityJobQueue(queue.PriorityQueue):
    """按优先级出队、同优先级按单调序号严格 FIFO 的任务队列，兼容直接 ``put_nowait(job_dict)``。"""

    def __init__(self, maxsize: int = 0):
        super().__init__(maxsize=maxsize)
        self._seq = itertools.count()

    def _put(self, item):
        if isinstance(item, dict):
            rank = int(item.get("priority_rank", parse_priority_rank((item.get("req") or {}).get("priority"))))
            item = (-rank, next(self._seq), item)
        super()._put(item)

    def _get(self):
        entry = super()._get()
        return entry[2] if isinstance(entry, tuple) and len(entry) == 3 and isinstance(entry[2], dict) else entry


Q = _PriorityJobQueue(maxsize=args.max_queue)
_WORKER_STARTED = False
_WORKER_LOCK = threading.Lock()


def k_digest(K) -> str:
    return hashlib.sha256(np.asarray(K, dtype=np.float64).reshape(3, 3).tobytes()).hexdigest()


def image_key_from_sha(image_sha256: str, K, T=None, support_z=None) -> tuple[str, str]:
    """Scale-free neural LRU cache key: strictly ``(image_sha256, K_digest)`` (decoupled from ``T`` & ``support_z``)."""
    _ = T, support_z
    return (str(image_sha256).lower(), k_digest(K))


def image_key(data, K, T=None, support_z=None) -> tuple[str, str]:
    return image_key_from_sha(hashlib.sha256(data).hexdigest(), K, T, support_z)


def multiview_key(c_key: tuple[str, str] | str, extra_views: list[dict], *, ev_bytes_list: list[bytes] | None = None) -> tuple:
    """构建主视角与附加视角神经网络前向缓存键 ``(c_key, ((ev_sha256, ev_K_digest), ...))``。"""
    decoded = ev_bytes_list if ev_bytes_list is not None else [base64.b64decode(ev["image_b64"]) for ev in extra_views]
    return (
        c_key,
        tuple(
            (
                hashlib.sha256(ev_b).hexdigest(),
                k_digest(ev["K"]),
            )
            for ev, ev_b in zip(extra_views, decoded)
        ),
    )


def _recon_cache_key(
    T,
    support_z: float,
    allow_no_table: bool = False,
    *,
    prior_support_surfaces=None,
    workspace_min_m=None,
    workspace_max_m=None,
    metric_depth_m=None,
    cached_scale_hint=None,
) -> tuple:
    """确定性重建缓存键：相同深度图与相机外参/支撑面/工作区参数直接复用 ``rec``，免去重复反投影与 RANSAC。"""
    t_bytes = np.asarray(T, dtype=np.float64).reshape(4, 4).tobytes()
    prior_key = json.dumps(prior_support_surfaces, sort_keys=True, separators=(",", ":")) if prior_support_surfaces else ""
    wmin_bytes = np.asarray(workspace_min_m, dtype=np.float64).tobytes() if workspace_min_m is not None else b""
    wmax_bytes = np.asarray(workspace_max_m, dtype=np.float64).tobytes() if workspace_max_m is not None else b""
    mdepth_sha = (
        hashlib.sha256(np.asarray(metric_depth_m, dtype=np.float32).tobytes()).hexdigest()
        if metric_depth_m is not None
        else ""
    )
    hint_key = json.dumps(cached_scale_hint, sort_keys=True, separators=(",", ":")) if cached_scale_hint is not None else ""
    return (t_bytes, float(support_z), bool(allow_no_table), prior_key, wmin_bytes, wmax_bytes, mdepth_sha, hint_key)


def _get_or_reconstruct(entry: dict, K, T, support_z, allow_no_table: bool = False, **recon_kwargs):
    """命中同帧重建缓存时直接返回 ``entry["recs"][r_key]``，否则执行 ``_reconstruct_from_depth`` 并写入缓存。"""
    r_key = _recon_cache_key(T, support_z, allow_no_table, **recon_kwargs)
    with CLOCK:
        recs = entry.get("recs")
        if isinstance(recs, collections.OrderedDict) and r_key in recs:
            recs.move_to_end(r_key)
            rec = recs[r_key]
            entry["rec"] = rec
            STATS["rec_cache_hits"] += 1
            return rec, True
    rec = _reconstruct_from_depth(
        entry["depth"],
        entry["conf"],
        K,
        T,
        support_z,
        entry["vggt_s"],
        entry["mode"],
        allow_no_table=allow_no_table,
        **recon_kwargs,
    )
    with CLOCK:
        recs = entry.setdefault("recs", collections.OrderedDict())
        recs[r_key] = rec
        recs.move_to_end(r_key)
        while len(recs) > 4:
            recs.popitem(last=False)
        entry["rec"] = rec
    return rec, False


def _entry_with_rec(
    data,
    K,
    T,
    support_z,
    allow_no_table=False,
    *,
    pixel_domain: str | None = None,
    img_rgb: np.ndarray | None = None,
    gpu_scheduler=None,
    on_gpu_start=None,
    timing_out: dict | None = None,
    **recon_kwargs,
):
    key = image_key(data, K)
    with CLOCK:
        root_entry = CACHE.get(key)
        if root_entry is not None:
            CACHE.move_to_end(key)
        entry = _lookup_domain_entry(root_entry, pixel_domain)
    if entry is not None:
        t_r0 = time.monotonic()
        rec, rec_hit = _get_or_reconstruct(entry, K, T, support_z, allow_no_table=allow_no_table, **recon_kwargs)
        if timing_out is not None:
            timing_out["queue_wait_s"] = 0.0
            timing_out["vggt_gpu_s"] = 0.0
            timing_out["recon_cpu_s"] = 0.0 if rec_hit else max(0.0, time.monotonic() - t_r0)
        with CLOCK:
            STATS["cache_hits"] += 1
        return entry, True, rec

    t_dec0 = time.monotonic()
    img = img_rgb if img_rgb is not None else np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    if timing_out is not None and img_rgb is None:
        timing_out["decode_preprocess_s"] = timing_out.get("decode_preprocess_s", 0.0) + max(0.0, time.monotonic() - t_dec0)

    head_tag = "calibrated_rgbd" if recon_kwargs.get("metric_depth_m") is not None else "vggt_depth"
    f_key = feature_cache_key(
        key[0],
        preprocess=_vggt_preprocess_tag(int(img.shape[0]), int(img.shape[1]), s_views=1),
        pixel_domain=pixel_domain or "raw",
        head=head_tag,
    )
    queue_wait_s = 0.0
    if recon_kwargs.get("metric_depth_m") is not None:
        if callable(on_gpu_start):
            on_gpu_start(None)
        m_depth = np.asarray(recon_kwargs["metric_depth_m"], dtype=np.float32)
        depth_0 = m_depth
        conf_0 = np.ones_like(m_depth, dtype=np.float32)
        mode, dt = "calibrated_rgbd", 0.0
    else:
        if gpu_scheduler is not None:
            (depths, confs, mode, dt), queue_wait_s = gpu_scheduler(
                lambda: _run_vggt_batch([img]),
                on_start=on_gpu_start,
            )
        else:
            if callable(on_gpu_start):
                on_gpu_start(None)
            depths, confs, mode, dt = _run_vggt_batch([img])
        depth_0, conf_0 = depths[0], confs[0]

    t_r0 = time.monotonic()
    rec = _reconstruct_from_depth(
        depth_0,
        conf_0,
        K,
        T,
        support_z,
        dt,
        mode,
        allow_no_table=allow_no_table,
        **recon_kwargs,
    )
    recon_cpu_s = max(0.0, time.monotonic() - t_r0)
    r_key = _recon_cache_key(T, support_z, allow_no_table, **recon_kwargs)
    entry = _store_domain_entry(
        key,
        pixel_domain=pixel_domain,
        depth_0=depth_0,
        conf_0=conf_0,
        dt=dt,
        mode=mode,
        img=img,
        rec=rec,
        r_key=r_key,
        f_key=f_key,
    )
    if timing_out is not None:
        timing_out["queue_wait_s"] = float(queue_wait_s)
        timing_out["vggt_gpu_s"] = float(dt)
        timing_out["recon_cpu_s"] = float(recon_cpu_s)
    STATS["images"] += 1
    STATS["vggt_s"].append(dt)
    return entry, False, rec


def _entry(data, K, T, support_z, allow_no_table=False, **recon_kwargs):
    entry, hit, _ = _entry_with_rec(data, K, T, support_z, allow_no_table=allow_no_table, **recon_kwargs)
    return entry, hit


def reconstruct_endpoint(req, *, _gpu_scheduler=None):
    """POST /reconstruct: run or fetch cached VGGT depth + 4-tier SupportSurfaceGraph scale alignment."""
    t_all = time.time()
    data, K, T, support_z = _parse_cam_inputs(req)
    w_min, w_max = _parse_workspace_bounds(req)
    entry_timing: dict[str, float] = {}
    entry, hit, rec = _entry_with_rec(
        data,
        K,
        T,
        support_z,
        allow_no_table=bool(req.get("allow_no_table", False)),
        prior_support_surfaces=req.get("prior_support_surfaces"),
        workspace_min_m=w_min,
        workspace_max_m=w_max,
        metric_depth_m=_parse_optional_metric_depth(req),
        cached_scale_hint=req.get("cached_scale_hint"),
        gpu_scheduler=_gpu_scheduler,
        timing_out=entry_timing,
    )
    H, W = rec["hw"]
    total = time.time() - t_all
    queue_wait_s = float(entry_timing.get("queue_wait_s", 0.0))
    STATS["total_s"].append(total)
    recon_surfaces, _ = sanitize_detected_surfaces(
        list(rec.get("surfaces") or []),
        min_inliers=12,
        support_z_m=support_z,
    )
    return dict(
        status="ok",
        version=VERSION,
        image_sha256=hashlib.sha256(data).hexdigest(),
        cache_hit=hit,
        image_size=[W, H],
        scale=rec["s"],
        scale_source=rec.get("scale_source", "multi_surface_ransac"),
        support_fit=rec["table"],
        support_surfaces=[s.to_dict() for s in recon_surfaces],
        queue_wait_s=round(queue_wait_s, 6),
        timing=dict(
            queue_wait_s=round(queue_wait_s, 6),
            vggt_s=None if hit else rec["vggt_s"],
            total_s=total,
        ),
    )


_DEFAULT_RECONSTRUCT_ENDPOINT = reconstruct_endpoint


def handle(req, *, _gpu_scheduler=None):
    t_all = time.time()
    data, K, T, support_z = _parse_cam_inputs(req)
    method = req.get("method", "sam_point")
    if method not in ("sam_point", "window"):
        raise ValueError("unsupported_method")
    pixels = np.asarray(req.get("pixels", []), np.float64).reshape(-1, 2)
    entry_timing: dict[str, float] = {}
    if _gpu_scheduler is None:
        _reset_peak_mem()
    entry, hit, rec = _entry_with_rec(
        data,
        K,
        T,
        support_z,
        gpu_scheduler=_gpu_scheduler,
        timing_out=entry_timing,
    )
    max_h = float(req.get("max_object_height_m", OT["max_object_height"]))
    H, W = rec["hw"]
    t_sam = 0.0
    valid_pts = [(float(u), float(v)) for u, v in pixels if 0 <= u < W and 0 <= v < H]
    pt_masks_list = []
    if method == "sam_point" and valid_pts:
        t = time.time()
        pt_masks_list = sam31_points(req["image_b64"], valid_pts, H, W, float(req.get("timeout_s", 60)))
        t_sam += time.time() - t
    pt_idx = 0
    out = []
    for u, v in pixels:
        if not (0 <= u < W and 0 <= v < H):
            out.append(dict(pixel=[u, v], status="pixel_out_of_bounds"))
            continue
        ui, vi = int(u), int(v)
        surf = rec["X"][vi, ui].astype(float)
        conf_rank = float((rec["conf"] < rec["conf"][vi, ui]).mean())
        est, used, mask_px, mask_iou, mask = None, None, 0, None, None
        if method == "sam_point":
            masks, iou = pt_masks_list[pt_idx]
            pt_idx += 1
            mask, mask_iou = pick_mask(masks, iou, u, v)
            if mask is not None:
                est = estimate(rec, mask, support_z)
                mask_px = int(mask.sum())
                used = "sam_point_mask" if est is not None else None
        if est is None:
            est = window(rec, u, v, support_z)
            used = "window" if est is not None else None
        if est is None:
            out.append(dict(pixel=[u, v], status="no_points_above_support", surface_point_m=surf.tolist(),
                            depth_conf_rank=conf_rank))
            continue
        top = est["top_z_m"]
        flags, check = plausibility(rec, mask if used == "sam_point_mask" else None, support_z, T, K, top, max_h)
        out.append(dict(pixel=[float(u), float(v)], status="ok", method=used, top_z_m=top, flags=flags, **check,
                        center_z_m=(top + support_z) / 2.0, support_z_m=support_z, height_m=top - support_z,
                        surface_point_m=surf.tolist(), n_points=est["n_points"], mask_px=mask_px,
                        mask_iou_pred=mask_iou, depth_conf_rank=conf_rank,
                        **({"xy_extent_m": est["xy_extent_m"]} if "xy_extent_m" in est else {})))
    total = time.time() - t_all
    queue_wait_s = float(entry_timing.get("queue_wait_s", 0.0))
    peak = _peak_mem_mb()
    STATS["peak_mb"] = max(STATS["peak_mb"], peak)
    STATS["total_s"].append(total)
    return dict(status="ok", version=VERSION, source="vggt_estimate", image_sha256=hashlib.sha256(data).hexdigest(),
                cache_hit=hit, image_size=[W, H], vggt_mode=rec["mode"], scale=rec["s"], support_fit=rec["table"],
                pixels=out, queue_wait_s=round(queue_wait_s, 6),
                timing=dict(queue_wait_s=round(queue_wait_s, 6), vggt_s=None if hit else rec["vggt_s"], sam_s=t_sam, total_s=total),
                gpu_peak_allocated_mb=peak)


_DEFAULT_HANDLE = handle


def _is_cuda_oom(exc: BaseException) -> bool:
    oom_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None) if torch is not None else None
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    msg = str(exc).lower()
    return isinstance(exc, (RuntimeError, MemoryError)) and ("out of memory" in msg or "cuda error 2" in msg)


def _is_sticky_cuda_error(exc: BaseException) -> bool:
    if _is_cuda_oom(exc):
        return False
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and ("cuda error" in msg or "cudnn error" in msg)


def _classify_and_recover_exception(exc: BaseException) -> tuple[int, dict]:
    """区分入参/领域几何错误(422)、上游/CUDA OOM/粘滞错误(503)与未预期内部错误(500)。"""
    global CUDA_FATAL_ERROR
    msg = f"{type(exc).__name__}: {exc}"[:500]
    if _is_cuda_oom(exc):
        with CLOCK:
            CACHE.clear()
            MULTIVIEW_CACHE.clear()
        gc.collect()
        if _cuda_ready():
            torch.cuda.empty_cache()
        return 503, dict(status="error", reason="cuda_out_of_memory", error=msg, http_status=503)
    if _is_sticky_cuda_error(exc):
        CUDA_FATAL_ERROR = msg[:300]
        return 503, dict(status="error", reason="cuda_runtime_error", error=msg, http_status=503)
    if isinstance(exc, (UpstreamServiceError, urllib.error.URLError, TimeoutError)):
        return 503, dict(status="error", reason="upstream_unavailable", error=msg, http_status=503)
    if isinstance(exc, (ValueError, binascii.Error, UnidentifiedImageError)):
        return 422, dict(status="error", reason="invalid_input", error=msg, http_status=422)
    return 500, dict(status="error", reason="internal_error", error=msg, http_status=500)


def _effective_min_exec_s(timeout_s: float | None, configured_min_exec_s: float | None = None) -> float:
    """Compute safe minimum remaining execution budget (s) before starting GPU work.

    Scales down to at most 25% of ``timeout_s`` so short unit-test timeouts
    (e.g. ``timeout_s <= 2.0``) still run when dequeued promptly, while
    production timeouts (e.g. ``10.0s``) refuse to start a multi-second GPU pass
    when less than ``min_exec_s`` (default ``1.5s``) remains.
    """
    raw_base = getattr(args, "min_exec_s", 1.5) if configured_min_exec_s is None else configured_min_exec_s
    try:
        base = float(raw_base)
    except (TypeError, ValueError):
        base = 1.5
    if not math.isfinite(base) or base <= 0.0:
        return 0.0
    if timeout_s is None:
        return base
    try:
        t_val = float(timeout_s)
    except (TypeError, ValueError):
        return base
    if not math.isfinite(t_val) or t_val <= 0.0:
        return 0.0
    return min(base, t_val * 0.25)


def worker():
    while True:
        job = Q.get()
        deadline = job.get("deadline")
        clock = job.get("clock")
        if clock == "monotonic":
            now_fn = time.monotonic
        elif clock == "wall":
            now_fn = time.time
        else:
            ref = deadline if deadline is not None else job.get("t_enq")
            now_fn = time.time if (ref is not None and ref > 1e9) else time.monotonic
        t = now_fn()
        cancelled = job.get("cancelled")
        is_cancelled = bool(job.get("abandoned")) or (cancelled is not None and cancelled.is_set())
        remaining_s = (deadline - t) if deadline is not None else None
        req_timeout_s = job.get("timeout_s")
        if req_timeout_s is None and isinstance(job.get("req"), dict):
            req_timeout_s = job["req"].get("timeout_s")
        min_exec_s = _effective_min_exec_s(req_timeout_s)
        insufficient_budget = remaining_s is not None and (remaining_s <= 0.0 or remaining_s < min_exec_s)
        if is_cancelled or insufficient_budget:
            STATS["abandoned"] += 1
            if insufficient_budget and not is_cancelled:
                STATS["skipped_insufficient_budget"] += 1
            job["abandoned"] = True
            if cancelled is not None:
                cancelled.set()
            queue_wait_s = max(0.0, t - job.get("t_enq", t))
            err_code = "abandoned_in_queue" if is_cancelled else "timeout_in_queue"
            reason = "abandoned_in_queue" if is_cancelled else "insufficient_exec_budget"
            result = dict(
                status="error",
                error=err_code,
                reason=reason,
                http_status=504,
                queue_wait_s=queue_wait_s,
            )
            if remaining_s is not None:
                result["remaining_s"] = round(max(0.0, remaining_s), 4)
                result["min_exec_s"] = round(min_exec_s, 4)
            job["result"] = result
            job["done"].set()
            continue
        queue_wait_s = max(0.0, t - job.get("t_enq", t))
        if job.get("kind") == "gpu_task":
            on_start = job.get("on_start")
            if callable(on_start):
                try:
                    on_start(remaining_s)
                except Exception:
                    pass
            try:
                _reset_peak_mem()
                value = job["gpu_fn"]()
                job["result"] = dict(status="ok", value=value, queue_wait_s=queue_wait_s)
            except BaseException as e:
                job["result"] = dict(status="error", exc=e, queue_wait_s=queue_wait_s)
                if not isinstance(e, Exception):
                    job["done"].set()
                    raise
            finally:
                STATS["busy_s"] += max(0.0, now_fn() - t)
                job["done"].set()
            continue
        req_run = dict(job["req"], timeout_s=remaining_s) if remaining_s is not None else job["req"]
        fn = {
            "object_table": object_table,
            "points": points,
            "held": held,
            "reconstruct": reconstruct_endpoint,
            "session_close": session_close,
        }.get(job.get("kind"), handle)
        try:
            job["result"] = fn(req_run)
        except Exception as e:     # reported to the caller, never crashes the worker
            STATS["errors"] += 1
            _, job["result"] = _classify_and_recover_exception(e)
            log("error", traceback.format_exc()[-800:])
        STATS["busy_s"] += max(0.0, now_fn() - t)
        STATS["requests"] += 1
        job["result"]["queue_wait_s"] = queue_wait_s
        if isinstance(job["result"].get("timing"), dict):
            job["result"]["timing"]["queue_wait_s"] = round(queue_wait_s, 6)
        job["done"].set()


def _make_gpu_scheduler(*, priority_rank: int, timeout_s: float, deadline: float):
    """构造仅调度本地 VGGT GPU 前向的优先级队列适配器，GPU 推理完毕立即释放队列，绝不占锁等 SAM 3.1/CPU。"""
    def _schedule(gpu_fn, *, on_start=None):
        ensure_worker_started()
        t_enq = time.monotonic()
        rem = deadline - t_enq
        if rem <= 0.0:
            raise _QueueDispatchError(504, dict(status="error", error="timeout_in_queue", http_status=504))
        gpu_job = dict(
            kind="gpu_task",
            gpu_fn=gpu_fn,
            on_start=on_start,
            done=threading.Event(),
            cancelled=threading.Event(),
            abandoned=False,
            t_enq=t_enq,
            clock="monotonic",
            timeout_s=timeout_s,
            deadline=deadline,
            priority_rank=priority_rank,
        )
        try:
            Q.put_nowait(gpu_job)
        except queue.Full:
            raise _QueueDispatchError(503, dict(status="error", error="queue_full", http_status=503)) from None
        wait_rem = max(0.001, deadline - time.monotonic())
        if not gpu_job["done"].wait(wait_rem):
            gpu_job["abandoned"] = True
            gpu_job["cancelled"].set()
            raise _QueueDispatchError(504, dict(status="error", error="timeout_in_queue", http_status=504))
        res = gpu_job["result"]
        if res.get("status") != "ok":
            if "exc" in res:
                raise res["exc"]
            raise _QueueDispatchError(int(res.get("http_status", 504)), res)
        return res["value"], float(res.get("queue_wait_s", 0.0))

    return _schedule


def ensure_worker_started():
    global _WORKER_STARTED
    with _WORKER_LOCK:
        if not _WORKER_STARTED:
            threading.Thread(target=worker, daemon=True).start()
            _WORKER_STARTED = True


def health():
    nv = STATS["vggt_s"][-200:]
    tv = STATS["total_s"][-200:]
    with CLOCK:
        cached_images = len(CACHE)
        multiview_cached = len(MULTIVIEW_CACHE)
        active_sessions = len(SESSION_CACHE_KEYS)
    try:
        with urllib.request.urlopen(args.sam31.rstrip("/") + "/health", timeout=1.5) as r:
            s31 = json.loads(r.read()).get("version")
    except urllib.error.HTTPError as err:
        with contextlib.closing(err):
            err.read()
        s31 = None
    except Exception:
        s31 = None
    out = dict(status="error" if CUDA_FATAL_ERROR else "ok", version=VERSION, object_table=OT_VERSION, points=PTS_VERSION, held="held-v1",
               caps=list(SERVICE_CAPS),
               object_table_backend=OT["seg_backend"], sam31=s31, sam31_endpoint=args.sam31,
               pid=os.getpid(), device=torch.cuda.get_device_name(0) if _cuda_ready() else "cpu",
               cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), queue_depth=Q.qsize(),
               cached_images=cached_images, multiview_cached_images=multiview_cached,
               active_sessions=active_sessions, load_s=LOAD_S,
               allocated_mb=torch.cuda.memory_allocated() / 2**20 if _cuda_ready() else 0.0,
               reserved_mb=torch.cuda.memory_reserved() / 2**20 if _cuda_ready() else 0.0,
               peak_request_mb=STATS["peak_mb"],
               requests=STATS["requests"], images=STATS["images"], cache_hits=STATS["cache_hits"],
               rec_cache_hits=STATS["rec_cache_hits"], errors=STATS["errors"],
               abandoned=STATS["abandoned"],
               skipped_insufficient_budget=STATS["skipped_insufficient_budget"],
               client_disconnects=STATS["client_disconnects"],
               min_exec_s=float(getattr(args, "min_exec_s", 1.5)),
               vggt_s_p50=float(np.median(nv)) if nv else None, total_s_p50=float(np.median(tv)) if tv else None,
               started=STATS["started"])
    if CUDA_FATAL_ERROR:
        out["error"] = CUDA_FATAL_ERROR
    return out


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60.0

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, obj, *, close=False):
        body = json.dumps(obj).encode()
        if close:
            self.close_connection = True
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if close:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError) as exc:
            self.close_connection = True
            STATS["client_disconnects"] += 1
            log(
                f"client_disconnect count={STATS['client_disconnects']} "
                f"path={getattr(self, 'path', '')} code={code} err={type(exc).__name__}"
            )

    def do_GET(self):
        if self.path.startswith("/health"):
            h = health()
            return self._send(200 if h.get("status") == "ok" else 503, h)
        self._send(404, dict(status="error", error="not_found"))

    def do_POST(self):
        if self.path.startswith("/object_table"):
            kind = "object_table"
        elif self.path.startswith("/points"):
            kind = "points"
        elif self.path.startswith("/held"):
            kind = "held"
        elif self.path.startswith("/reconstruct"):
            kind = "reconstruct"
        elif self.path.startswith("/session_close"):
            kind = "session_close"
        elif self.path.startswith("/stream_init"):
            kind = "stream_init"
        elif self.path.startswith("/stream_step"):
            kind = "stream_step"
        elif self.path.startswith("/stream_add_or_reanchor"):
            kind = "stream_add_or_reanchor"
        elif self.path.startswith("/height"):
            kind = "height"
        else:
            return self._send(404, dict(status="error", error="not_found"), close=True)
        try:
            cl = int(self.headers.get("Content-Length", 0))
        except (ValueError, TypeError):
            return self._send(400, dict(status="error", error="invalid_content_length"), close=True)
        if cl < 0:
            return self._send(400, dict(status="error", error="invalid_content_length"), close=True)
        if cl > MAX_REQUEST_BYTES:
            return self._send(413, dict(status="error", error="payload_too_large"), close=True)
        raw = b""
        if cl > 0:
            try:
                raw = self.rfile.read(cl)
            except TimeoutError:
                return self._send(408, dict(status="error", error="request_body_timeout"), close=True)
            except OSError:
                return self._send(400, dict(status="error", error="request_body_read_error"), close=True)
            if len(raw) != cl:
                return self._send(400, dict(status="error", error="incomplete_request_body"), close=True)
        try:
            req = json.loads(raw) if cl > 0 else {}
        except Exception:
            return self._send(400, dict(status="error", error="invalid_json"))
        if not isinstance(req, dict):
            return self._send(400, dict(status="error", error="invalid_json"))
        # /session_close 与 /stream_* 直接透传至 :8333 SAM 3.1 Multiplex，绕过 VGGT GPU 队列 Q 零阻塞
        if kind == "session_close":
            code = 200
            try:
                res = session_close(req)
            except Exception as e:
                STATS["errors"] += 1
                log("error", traceback.format_exc()[-800:])
                code, res = _classify_and_recover_exception(e)
            STATS["requests"] += 1
            res["queue_wait_s"] = 0.0
            return self._send(code, res)
        if kind in ("stream_init", "stream_step", "stream_add_or_reanchor"):
            code = 200
            try:
                code, res = _sam31_post_json("/" + kind, req, float(req.get("timeout_s", 5.0)), return_status=True)
            except Exception as e:
                STATS["errors"] += 1
                code, res = _classify_and_recover_exception(e)
            STATS["requests"] += 1
            return self._send(code, res)
        try:
            raw_timeout = float(req.get("timeout_s", 120))
            if not math.isfinite(raw_timeout) or raw_timeout <= 0:
                raise ValueError("invalid_timeout_s")
            timeout_s = min(max(0.01, raw_timeout), 600.0)
        except (ValueError, TypeError, OverflowError):
            return self._send(422, dict(status="error", reason="invalid_input", error="invalid_timeout_s"))
        t_enq = time.monotonic()
        prio_rank = parse_priority_rank(req.get("priority"))
        deadline = t_enq + timeout_s
        # 解阻塞路径：所有未打桩的计算路由（/object_table、/points、/held、/reconstruct、/height）
        # 均在 HTTP 线程 + _IO_CPU_POOL 执行解码/CPU 与远程 SAM 3.1，仅 VGGT GPU 前向经 _make_gpu_scheduler 短入 Q。
        nonblocking_fn = None
        if kind == "object_table" and object_table is _DEFAULT_OBJECT_TABLE:
            nonblocking_fn = object_table
        elif kind == "points" and points is _DEFAULT_POINTS:
            nonblocking_fn = points
        elif kind == "held" and held is _DEFAULT_HELD:
            nonblocking_fn = held
        elif kind == "reconstruct" and reconstruct_endpoint is _DEFAULT_RECONSTRUCT_ENDPOINT:
            nonblocking_fn = reconstruct_endpoint
        elif kind == "height" and handle is _DEFAULT_HANDLE:
            nonblocking_fn = handle
        if nonblocking_fn is not None:
            scheduler = _make_gpu_scheduler(priority_rank=prio_rank, timeout_s=timeout_s, deadline=deadline)
            req_run = dict(req, timeout_s=timeout_s)
            try:
                res = nonblocking_fn(req_run, _gpu_scheduler=scheduler)
                code = 200 if res.get("status") == "ok" else int(res.get("http_status", 422))
            except _QueueDispatchError as qerr:
                code, res = qerr.http_status, qerr.payload
            except Exception as e:
                STATS["errors"] += 1
                code, res = _classify_and_recover_exception(e)
                log("error", traceback.format_exc()[-800:])
            STATS["requests"] += 1
            return self._send(code, res)
        ensure_worker_started()
        job = dict(
            req=req,
            done=threading.Event(),
            cancelled=threading.Event(),
            abandoned=False,
            t_enq=t_enq,
            clock="monotonic",
            timeout_s=timeout_s,
            deadline=deadline,
            kind=kind,
            priority_rank=prio_rank,
        )
        try:
            Q.put_nowait(job)
        except queue.Full:
            return self._send(503, dict(status="error", error="queue_full"))
        if not job["done"].wait(timeout_s):
            job["abandoned"] = True
            job["cancelled"].set()
            return self._send(504, dict(status="error", error="timeout_in_queue"))
        res = job["result"]
        code = 200 if res.get("status") == "ok" else int(res.get("http_status", 422))
        self._send(code, res)


class VggtHTTPServer(ThreadingHTTPServer):
    """高并发 HTTP/1.1 服务端：提升 TCP listen backlog 与连接复用配置，防止 60 并发连接重置。"""

    request_queue_size = 256
    allow_reuse_address = True
    daemon_threads = True

    def finish_request(self, request, client_address):
        with contextlib.suppress(OSError):
            request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().finish_request(request, client_address)


def _probe_bind_port(host: str, port: int) -> None:
    """Fail fast on EADDRINUSE before loading multi-GB GPU weights."""
    if int(port) <= 0:
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, int(port)))


def main(argv=None):
    global args, Q
    _configure_cpu_thread_limits()
    args = build_arg_parser().parse_args(argv)
    _probe_bind_port(args.host, args.port)
    Q = _PriorityJobQueue(maxsize=args.max_queue)
    load_runtime_model(args)
    ensure_worker_started()
    srv = VggtHTTPServer((args.host, args.port), H)
    if args.status:
        with open(args.status, "w") as fh:
            fh.write(f"UP pid={os.getpid()} port={args.port} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                     f"since={time.strftime('%F %T %Z')} load_s={LOAD_S:.1f} allocated_mb={MEM_LOADED_MB:.0f}\n")
    log(f"listening on {args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
