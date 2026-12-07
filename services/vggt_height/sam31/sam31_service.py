"""SAM 3.1 text-prompt segmentation service (binds 127.0.0.1 by default; own venv, see services/vggt_height/README.md).

Official facebookresearch/sam3 package (7f473cfd98), image model (detector only, build_sam3_image_model with
enable_inst_interactivity=False) loaded from facebook/sam3.1 sam3.1_multiplex.pt: the "detector.*" keys are the image
grounding model (same key mapping as sam3/model_builder.py _load_checkpoint); tracker keys are not used for single images.
  GET  /health
  POST /segment {image_b64, phrases:[str], threshold?: 0.5, max_per_phrase?: 20}
    -> {status, image_size [W,H], phrases:[{phrase, instances:[{score, box_xyxy, area, mask_b64}], n_scored, n_above_0_3,
        max_score}], timing}
       mask_b64 = base64 of np.packbits(mask HxW bool, row-major); unpack with np.unpackbits(...)[:H*W].reshape(H, W).
       max_score = highest detector score of the phrase over all scored candidates, also below threshold (null when none
       was scored): tells a caller whether an empty phrase missed the threshold narrowly or found nothing.
  POST /track {session_id, image_b64, phrases?:[str], points?:[[u,v],...], reanchor?:dict, threshold?:0.4, max_per_phrase?:20}
    -> {..., phrases:[{phrase, n_instances, n_scored, max_score}], ...}
  POST /session_close {session_id: str}
One GPU worker (lock), per-image backbone cache (LRU). Phrases are whatever the caller sends; this service never names objects.
"""
import argparse
import base64
import binascii
import collections
import contextlib
import gc
import hashlib
import io
import json
import os
import socket
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    import torch
except ImportError:  # 允许在无 PyTorch 的纯 CPU 单测环境中导入与桩测试
    torch = None

try:
    from .multiplex_tracker import (
        MultiplexSessionPool,
        MultiplexTrackerManager,
        MultiplexWeightError,
        NativeMultiplexEngine,
        PRIORITY_INIT,
        PRIORITY_PROGRESS,
        PRIORITY_TERMINAL,
        PriorityWorkQueue,
        load_multiplex_bundle,
        resolve_priority_rank,
        verify_multiplex_load_stats,
    )
    from .video_session_manager import (
        DEFAULT_LOW_RES_LOGITS_HW,
        MAX_GPU_HOT_SESSIONS,
        MAX_KEYFRAMES,
        MAX_SESSIONS,
        SESSION_TTL_S,
        VideoSessionManager,
        mask_iou,
    )
except ImportError:
    from multiplex_tracker import (  # type: ignore[no-redef]
        MultiplexSessionPool,
        MultiplexTrackerManager,
        MultiplexWeightError,
        NativeMultiplexEngine,
        PRIORITY_INIT,
        PRIORITY_PROGRESS,
        PRIORITY_TERMINAL,
        PriorityWorkQueue,
        load_multiplex_bundle,
        resolve_priority_rank,
        verify_multiplex_load_stats,
    )
    from video_session_manager import (  # type: ignore[no-redef]
        DEFAULT_LOW_RES_LOGITS_HW,
        MAX_GPU_HOT_SESSIONS,
        MAX_KEYFRAMES,
        MAX_SESSIONS,
        SESSION_TTL_S,
        VideoSessionManager,
        mask_iou,
    )

VERSION = "sam31-text-v1"
STREAM_VERSION = "sam31-multiplex-v1"
MAX_REQUEST_BYTES = 64 * 1024 * 1024
CUDA_FATAL_ERROR: str | None = None
LOAD_FATAL_ERROR: str | None = None


def build_arg_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("SAM31_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("SAM31_PORT", "8333")))
    ap.add_argument("--ckpt", default=os.environ.get("SAM31_CKPT", "weights/sam3.1/sam3.1_multiplex.pt"))
    ap.add_argument("--cache", type=int, default=16)
    ap.add_argument("--status", default="")
    return ap


args = build_arg_parser().parse_args([])
MODEL = None
PROC = None
MULTIPLEX_ENGINE: NativeMultiplexEngine | None = None
MULTIPLEX_MANAGER: MultiplexTrackerManager | None = None
LOAD = {}
LOAD_S = 0.0

CACHE = collections.OrderedDict()
WRITER_WATERMARK: collections.OrderedDict[tuple[str, str], tuple[int, int]] = collections.OrderedDict()
_WATERMARK_LOCK = threading.Lock()
SESSION_MANAGER = VideoSessionManager(
    max_sessions=MAX_SESSIONS,
    session_ttl_s=SESSION_TTL_S,
    max_keyframes=MAX_KEYFRAMES,
    max_gpu_hot_sessions=MAX_GPU_HOT_SESSIONS,
)
LOCK = threading.Lock()
WORK_QUEUE = PriorityWorkQueue(max_pending=256, worker_lock=LOCK)
STATS = dict(requests=0, images=0, errors=0, total_s=[], peak_mb=0.0, started=time.strftime("%F %T %Z"))


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def _cuda_ready() -> bool:
    return bool(torch is not None and torch.cuda.is_available())


def _inference_ctx():
    return torch.inference_mode() if torch is not None else contextlib.nullcontext()


def _autocast_ctx():
    if _cuda_ready():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _sync_cuda():
    if _cuda_ready():
        torch.cuda.synchronize()


def _reset_peak_mem():
    if _cuda_ready():
        torch.cuda.reset_peak_memory_stats()


def _peak_mem_mb() -> float:
    return float(torch.cuda.max_memory_allocated() / 2**20) if _cuda_ready() else 0.0


def _to_numpy(val, dtype=None):
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "float") and (
        dtype in (None, np.float32, np.float64, float) or "bfloat16" in str(getattr(val, "dtype", ""))
    ):
        val = val.float()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    return np.asarray(val, dtype=dtype) if dtype is not None else np.asarray(val)


def _encode_mask_b64(mask_bool: np.ndarray) -> str:
    return base64.b64encode(np.packbits(np.asarray(mask_bool, dtype=bool).reshape(-1)).tobytes()).decode("ascii")


def _decode_mask_b64(b64_str: str | None, H: int, W: int) -> np.ndarray | None:
    if not b64_str:
        return None
    bits = np.unpackbits(np.frombuffer(base64.b64decode(b64_str), dtype=np.uint8))
    if bits.size < H * W:
        raise ValueError("mask_b64_too_short")
    return bits[: H * W].reshape(H, W).astype(bool)


def load_runtime_model(parsed_args):
    """加载 SAM 3.1 原生 Multiplex 视频追踪与检测模型，严格校验非 RoPE 缺失键 == 0（严禁静默降级单图模型）。"""
    global MODEL, PROC, MULTIPLEX_ENGINE, MULTIPLEX_MANAGER, LOAD, LOAD_S, LOAD_FATAL_ERROR
    from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

    t0 = time.time()
    try:
        bundle = load_multiplex_bundle(
            parsed_args.ckpt,
            device="cuda" if _cuda_ready() else "cpu",
            use_fa3=False,
            use_rope_real=False,
        )
    except Exception as exc:
        LOAD_FATAL_ERROR = f"{type(exc).__name__}: {exc}"[:300]
        LOAD = dict(
            ckpt=os.path.basename(parsed_args.ckpt),
            multiplex_enabled=False,
            error=LOAD_FATAL_ERROR,
        )
        raise

    LOAD_FATAL_ERROR = None
    LOAD = dict(bundle["load_stats"])
    MODEL = bundle["detector"]
    PROC = Sam3Processor(MODEL, confidence_threshold=0.0, device=bundle["device"])
    MULTIPLEX_ENGINE = NativeMultiplexEngine(
        detector=bundle["detector"],
        tracker=bundle["tracker"],
        device=bundle["device"],
    )
    MULTIPLEX_MANAGER = MultiplexTrackerManager(MULTIPLEX_ENGINE)
    _sync_cuda()
    LOAD_S = time.time() - t0
    alloc_mb = torch.cuda.memory_allocated() / 2**20 if _cuda_ready() else 0.0
    log("loaded_multiplex", json.dumps(LOAD), f"{LOAD_S:.1f}s", f"{alloc_mb:.0f} MB")


def _clone_bb(bb):
    out = {}
    for k, v in bb.items():
        if isinstance(v, dict):
            out[k] = {sk: (list(sv) if isinstance(sv, list) else sv) for sk, sv in v.items()}
        elif isinstance(v, list):
            out[k] = list(v)
        else:
            out[k] = v
    return out


def feature_cache_key(
    content_sha256: str,
    *,
    preprocess: str,
    pixel_domain: str = "raw",
    model: str | None = None,
    head: str = "backbone",
) -> tuple[str, str, str, str, str]:
    """严格按 `(content_sha256, preprocess, pixel_domain, model, head)` 构造同图同域特征编码缓存键。"""
    model_id = str(model or os.path.basename(str(getattr(args, "ckpt", "") or VERSION)))
    return (
        str(content_sha256).strip().lower(),
        str(preprocess).strip(),
        str(pixel_domain or "raw").strip().lower(),
        model_id,
        str(head).strip(),
    )


def _normalize_pixel_domain(req: dict | None) -> str:
    val = (req or {}).get("pixel_domain")
    return str(val).strip().lower() if isinstance(val, str) and val.strip() else "raw"


def _parse_writer_seq(req: dict | None) -> tuple[int, int] | None:
    """解析请求中的单写者单调序号 `(epoch, capture_seq)`；未提供 `capture_seq` 返回 None。"""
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
    with _WATERMARK_LOCK:
        prev = WRITER_WATERMARK.get(w_key)
    return prev is not None and seq_key < prev


WRITER_WATERMARK_MIN_CAP = 256


def _writer_watermark_cap() -> int:
    """水位表容量下限 >= 256，并与当前 128+ 并发 Multiplex 会话池规模同步扩展。"""
    pool_max = (
        int(MULTIPLEX_MANAGER.pool.max_sessions)
        if MULTIPLEX_MANAGER is not None and getattr(MULTIPLEX_MANAGER, "pool", None) is not None
        else 128
    )
    return max(WRITER_WATERMARK_MIN_CAP, pool_max * 2)


def _advance_writer_seq(session_id: str, camera_id: str | None, seq_key: tuple[int, int] | None, *, force: bool = False) -> None:
    if seq_key is None:
        return
    w_key = _writer_key(session_id, camera_id)
    cap = _writer_watermark_cap()
    with _WATERMARK_LOCK:
        prev = WRITER_WATERMARK.get(w_key)
        if force or prev is None or seq_key >= prev:
            WRITER_WATERMARK[w_key] = seq_key
            WRITER_WATERMARK.move_to_end(w_key)
            while len(WRITER_WATERMARK) > cap:
                WRITER_WATERMARK.popitem(last=False)


def _clear_writer_watermarks(session_id: str, camera_id: str | None = None) -> None:
    sid = str(session_id).strip()
    with _WATERMARK_LOCK:
        if camera_id is not None:
            WRITER_WATERMARK.pop(_writer_key(sid, camera_id), None)
        else:
            for k in [k for k in WRITER_WATERMARK if k[0] == sid]:
                WRITER_WATERMARK.pop(k, None)


def _trihead_cache_get_or_extract(
    engine,
    img_pil: Image.Image,
    content_sha256: str,
    *,
    pixel_domain: str = "raw",
    need_sam3: bool = True,
    need_interactive: bool = True,
    need_propagation: bool = True,
) -> tuple[Image.Image, dict, bool]:
    """同图同域 TriHead 特征复用：严格校验 `(content_sha256, preprocess, pixel_domain, model, head)`，仅允许同域超集 head 命中。"""
    W, H = img_pil.size
    res = int(getattr(engine, "resolution", 1008))
    preprocess = f"rgb_{W}x{H}_res{res}"
    model_id = os.path.basename(str(getattr(args, "ckpt", "") or STREAM_VERSION))
    req_heads = frozenset(
        name
        for name, enabled in (("sam3", need_sam3), ("interactive", need_interactive), ("propagation", need_propagation))
        if enabled
    )
    head_str = "+".join(sorted(req_heads)) or "none"
    exact_key = feature_cache_key(
        content_sha256,
        preprocess=preprocess,
        pixel_domain=pixel_domain,
        model=model_id,
        head=head_str,
    )
    prefix = exact_key[:4]
    cached_exact = CACHE.get(exact_key)
    if isinstance(cached_exact, tuple) and len(cached_exact) == 3:
        CACHE.move_to_end(exact_key)
        return cached_exact[0], cached_exact[1], True
    # 检查同 (content_sha256, preprocess, pixel_domain, model) 的超集 head 缓存，严禁跨 pixel_domain 共享
    for k, entry in reversed(list(CACHE.items())):
        if isinstance(k, tuple) and len(k) == 5 and k[:4] == prefix and isinstance(entry, tuple) and len(entry) == 3:
            c_img, c_tri, c_heads = entry
            if req_heads.issubset(c_heads):
                CACHE.move_to_end(k)
                return c_img, c_tri, True
    trihead = engine.extract_trihead(
        img_pil,
        need_sam3=need_sam3,
        need_interactive=need_interactive,
        need_propagation=need_propagation,
    )
    CACHE[exact_key] = (img_pil, trihead, req_heads)
    while len(CACHE) > args.cache:
        CACHE.popitem(last=False)
    STATS["images"] += 1
    _sync_cuda()
    return img_pil, trihead, False


class _CachedTriheadEngineProxy:
    """单次调用作用域内的 TriHead 特征缓存代理，不改动 MultiplexTrackerManager 源码即可跨 /track、/segment 与点提示复用骨干特征。"""

    def __init__(self, engine, content_sha256: str, pixel_domain: str) -> None:
        self._engine = engine
        self._sha = content_sha256
        self._pixel_domain = pixel_domain
        self.cache_hit = False

    def extract_trihead(
        self,
        img_pil: Image.Image,
        *,
        need_sam3: bool = True,
        need_interactive: bool = True,
        need_propagation: bool = True,
    ):
        _, tri, hit = _trihead_cache_get_or_extract(
            self._engine,
            img_pil,
            self._sha,
            pixel_domain=self._pixel_domain,
            need_sam3=need_sam3,
            need_interactive=need_interactive,
            need_propagation=need_propagation,
        )
        self.cache_hit = hit
        return tri

    def __getattr__(self, name: str):
        return getattr(self._engine, name)


@contextlib.contextmanager
def _cached_multiplex_engine(mgr, content_sha256: str, pixel_domain: str):
    orig = mgr.engine
    proxy = _CachedTriheadEngineProxy(orig, content_sha256, pixel_domain)
    mgr.engine = proxy
    try:
        yield proxy
    finally:
        mgr.engine = orig


def _get_image_and_backbone(data: bytes, *, pixel_domain: str = "raw"):
    """按 `(content_sha256, preprocess, pixel_domain, model, head)` 命中或计算骨干特征（LRU 缓存）。"""
    sha = hashlib.sha256(data).hexdigest()
    f_key = feature_cache_key(sha, preprocess="sam3_proc", pixel_domain=pixel_domain, model=VERSION, head="backbone")
    t = time.time()
    hit = f_key in CACHE
    if hit:
        CACHE.move_to_end(f_key)
        img, bb = CACHE[f_key]
    else:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        st = PROC.set_image(img)
        bb = _clone_bb(st["backbone_out"])
        CACHE[f_key] = (img, bb)
        while len(CACHE) > args.cache:
            CACHE.popitem(last=False)
        STATS["images"] += 1
        _sync_cuda()
    return sha, hit, img, bb, time.time() - t


def _predict_points(points, bb, H: int, W: int):
    """在当前骨干特征上执行点提示交互分割及低分通用词兜底。"""
    pts_out = []
    obj_masks, obj_scores = None, None
    for u, v in points:
        state = dict(original_height=H, original_width=W, backbone_out=_clone_bb(bb))
        pmasks, pious, _ = MODEL.predict_inst(
            state,
            point_coords=np.array([[u, v]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
            multimask_output=True,
        )
        pmasks_bool = np.asarray(pmasks > 0, dtype=bool)
        pious_f = np.asarray(pious, dtype=np.float64).reshape(-1)
        m_list = [
            dict(
                iou=float(pious_f[k]),
                area=int(pmasks_bool[k].sum()),
                mask_b64=_encode_mask_b64(pmasks_bool[k]),
            )
            for k in range(len(pmasks_bool))
        ]
        ui, vi = min(max(int(u), 0), W - 1), min(max(int(v), 0), H - 1)
        if len(pious_f) == 0 or float(pious_f.max()) < 0.70:
            if obj_masks is None:
                ost = dict(original_height=H, original_width=W, backbone_out=_clone_bb(bb))
                ost = PROC.set_text_prompt(prompt="object", state=ost)
                osc = _to_numpy(ost["scores"], np.float32).reshape(-1)
                keep = [int(i) for i in np.argsort(-osc) if osc[i] >= 0.4][:20]
                obj_masks = _to_numpy(ost["masks"][keep, 0], bool) if keep else np.zeros((0, H, W), bool)
                obj_scores = osc[keep] if keep else np.zeros((0,), np.float32)
            for om, osc_val in zip(obj_masks, obj_scores):
                if om[vi, ui]:
                    m_list.append(
                        dict(
                            iou=float(max(osc_val, 0.75)),
                            area=int(om.sum()),
                            mask_b64=_encode_mask_b64(om),
                        )
                    )
        pts_out.append(dict(point=[u, v], masks=m_list))
    return pts_out


def _max_score(scores):
    """Highest detector score of one phrase (below the threshold too), rounded; None when nothing was scored."""
    return round(float(np.max(scores)), 4) if len(scores) else None


def _ensure_weights_healthy() -> None:
    """检查启动权重硬门禁，若存在加载错误或非 RoPE 缺失键非零则显式抛 503 异常。"""
    if LOAD_FATAL_ERROR:
        raise MultiplexWeightError(LOAD_FATAL_ERROR)
    if LOAD and LOAD.get("multiplex_enabled") and int(LOAD.get("missing_non_rope", 0)) != 0:
        verify_multiplex_load_stats(LOAD)


def _predict_points_multiplex(points, trihead, H: int, W: int):
    """在原生 Multiplex 引擎上执行点提示交互分割及低分通用词兜底。"""
    pts_out = []
    obj_masks, obj_scores = None, None
    for u, v in points:
        pmasks_bool, pious_f = MULTIPLEX_ENGINE.predict_points_interactive(
            trihead,
            np.array([[u, v]], dtype=np.float32),
            np.array([1], dtype=np.int32),
            H=H,
            W=W,
            multimask_output=True,
        )
        m_list = [
            dict(iou=float(pious_f[k]), area=int(pmasks_bool[k].sum()), mask_b64=_encode_mask_b64(pmasks_bool[k]))
            for k in range(len(pmasks_bool))
        ]
        ui, vi = min(max(int(u), 0), W - 1), min(max(int(v), 0), H - 1)
        if len(pious_f) == 0 or float(pious_f.max()) < 0.70:
            if obj_masks is None and trihead.get("sam3") is not None:
                if hasattr(MULTIPLEX_ENGINE, "detect_phrases_batch"):
                    det = MULTIPLEX_ENGINE.detect_phrase(trihead, "object", H=H, W=W, threshold=0.4, max_instances=20)
                else:
                    det = MULTIPLEX_ENGINE.detect_phrase(trihead, "object", H=H, W=W)
                osc = np.asarray(det["scores"], dtype=np.float32).reshape(-1)
                keep = [int(i) for i in np.argsort(-osc, kind="stable") if osc[i] >= 0.4][:20]
                obj_masks = det["masks_bool"][keep] if keep else np.zeros((0, H, W), bool)
                obj_scores = osc[keep] if keep else np.zeros((0,), np.float32)
            for om, osc_val in zip(
                obj_masks if obj_masks is not None else (),
                obj_scores if obj_scores is not None else (),
            ):
                if om[vi, ui]:
                    m_list.append(
                        dict(iou=float(max(osc_val, 0.75)), area=int(om.sum()), mask_b64=_encode_mask_b64(om))
                    )
        pts_out.append(dict(point=[u, v], masks=m_list))
    return pts_out


def segment(req):
    _ensure_weights_healthy()
    if not isinstance(req, dict):
        raise ValueError("request_must_be_object")
    if not isinstance(req.get("image_b64"), str) or not req["image_b64"]:
        raise ValueError("missing_image_b64")
    t_all = time.time()
    data = base64.b64decode(req["image_b64"])
    try:
        phrases = [str(p).strip()[:120] for p in req.get("phrases") or [] if str(p).strip()][:32]
        points = [[float(u), float(v)] for u, v in np.asarray(req.get("points") or [], np.float64).reshape(-1, 2)]
        thr = float(req.get("threshold", 0.5))
        cap = int(req.get("max_per_phrase", 20))
    except TypeError as exc:
        raise ValueError("invalid_segment_params") from exc
    pixel_domain = _normalize_pixel_domain(req)
    _reset_peak_mem()
    with _inference_ctx(), _autocast_ctx():
        if MULTIPLEX_ENGINE is not None:
            key = hashlib.sha256(data).hexdigest()
            t0 = time.time()
            img_in = Image.open(io.BytesIO(data)).convert("RGB")
            img, trihead, hit = _trihead_cache_get_or_extract(
                MULTIPLEX_ENGINE,
                img_in,
                key,
                pixel_domain=pixel_domain,
                # 同时投影 sam3 与 interactive 头（FPN 仅 ~0.09 ms），确保同图同域的 /segment 文本检测、
                # 点提示兜底与后续 held_estimate 无状态点查询零重复运行 ViT 骨干。
                need_sam3=True,
                need_interactive=True,
                need_propagation=False,
            )
            t_img = time.time() - t0
            W, H = img.size
            out = []
            t = time.time()
            if hasattr(MULTIPLEX_ENGINE, "detect_phrases_batch"):
                dets = MULTIPLEX_ENGINE.detect_phrases_batch(
                    trihead,
                    phrases,
                    H=H,
                    W=W,
                    threshold=thr,
                    max_instances=cap,
                )
            else:
                dets = [MULTIPLEX_ENGINE.detect_phrase(trihead, p, H=H, W=W) for p in phrases]
            for p, det in zip(phrases, dets):
                sc = np.asarray(det["scores"], dtype=np.float32).reshape(-1)
                order = [int(i) for i in np.argsort(-sc, kind="stable") if sc[i] >= thr][:cap]
                masks = det["masks_bool"]
                boxes = det["boxes_xyxy"]
                inst = [
                    dict(
                        score=float(sc[i]),
                        box_xyxy=[float(x) for x in boxes[i]],
                        area=int(masks[i].sum()),
                        mask_b64=_encode_mask_b64(masks[i]),
                    )
                    for i in order
                ]
                out.append(
                    dict(
                        phrase=p,
                        instances=inst,
                        n_scored=int(det.get("n_scored", len(sc))),
                        n_above_0_3=int(det.get("n_above_0_3", int((sc >= 0.3).sum()))),
                        max_score=det["max_score"] if "max_score" in det else _max_score(sc),
                    )
                )
            pts_out = _predict_points_multiplex(points, trihead, H, W) if points else []
            t_txt = time.time() - t
        else:
            key, hit, img, bb, t_img = _get_image_and_backbone(data, pixel_domain=pixel_domain)
            W, H = img.size
            out = []
            t = time.time()
            for p in phrases:
                state = dict(original_height=H, original_width=W, backbone_out=_clone_bb(bb))
                state = PROC.set_text_prompt(prompt=p, state=state)
                sc = _to_numpy(state["scores"], np.float32).reshape(-1)
                order = [int(i) for i in np.argsort(-sc) if sc[i] >= thr][:cap]
                masks = _to_numpy(state["masks"][:, 0], bool) if len(sc) else np.zeros((0, H, W), bool)
                boxes = _to_numpy(state["boxes"], np.float32)
                inst = []
                for i in order:
                    m = masks[i].astype(bool)
                    inst.append(
                        dict(
                            score=float(sc[i]),
                            box_xyxy=[float(x) for x in boxes[i]],
                            area=int(m.sum()),
                            mask_b64=_encode_mask_b64(m),
                        )
                    )
                out.append(dict(phrase=p, instances=inst, n_scored=int(len(sc)), n_above_0_3=int((sc >= 0.3).sum()),
                                max_score=_max_score(sc)))
            pts_out = _predict_points(points, bb, H, W)
            t_txt = time.time() - t
    peak = _peak_mem_mb()
    STATS["peak_mb"] = max(STATS["peak_mb"], peak)
    total = time.time() - t_all
    STATS["total_s"].append(total)
    return dict(
        status="ok",
        version=VERSION,
        image_sha256=key,
        cache_hit=hit,
        image_size=[W, H],
        threshold=thr,
        phrases=out,
        points=pts_out,
        timing=dict(image_s=t_img, text_s=t_txt, total_s=total),
        gpu_peak_allocated_mb=peak,
    )


def _expected_mask_input_hw(model, bb) -> tuple[int, int]:
    """读取交互预测器 Prompt Encoder 的真实低分辨率掩码输入尺寸，缺失时由骨干特征图尺寸×4 推导或回退 `(288, 288)`。"""
    prompt_enc = getattr(
        getattr(getattr(model, "inst_interactive_predictor", None), "model", None),
        "sam_prompt_encoder",
        None,
    )
    mask_size = getattr(prompt_enc, "mask_input_size", None)
    if isinstance(mask_size, (tuple, list)) and len(mask_size) == 2 and int(mask_size[0]) > 0 and int(mask_size[1]) > 0:
        return (int(mask_size[0]), int(mask_size[1]))
    fpn = bb.get("backbone_fpn") if isinstance(bb, dict) else None
    if isinstance(fpn, (list, tuple)) and fpn:
        feat_shape = getattr(fpn[-1], "shape", None)
        if feat_shape is not None and len(feat_shape) >= 4 and int(feat_shape[-2]) >= 16 and int(feat_shape[-1]) >= 16:
            return (int(feat_shape[-2]) * 4, int(feat_shape[-1]) * 4)
    return DEFAULT_LOW_RES_LOGITS_HW


def _align_mask_input(mask_input, expected_hw: tuple[int, int]) -> np.ndarray | None:
    """将传入 `mask_input` 对齐至 `(1, exp_h, exp_w)` float32，杜绝 Prompt Encoder 下采样 4 倍后的特征网格尺寸失配。"""
    if mask_input is None:
        return None
    arr = np.asarray(mask_input, dtype=np.float32)
    if arr.ndim == 2:
        arr2d = arr
    elif arr.ndim == 3 and arr.shape[0] >= 1:
        arr2d = arr[0]
    else:
        return None
    exp_h, exp_w = int(expected_hw[0]), int(expected_hw[1])
    if arr2d.shape != (exp_h, exp_w):
        arr2d = cv2.resize(arr2d, (exp_w, exp_h), interpolation=cv2.INTER_LINEAR)
    return np.asarray(arr2d, dtype=np.float32)[None, :, :]


def _format_multiplex_instances(instances: list[dict], *, include_masks: bool = True) -> list[dict]:
    out = []
    for inst in instances:
        row = dict(
            track_id=inst["track_id"],
            track_num=inst["track_num"],
            track_conf=inst["track_conf"],
            object_score_logit=inst.get("object_score_logit", 0.0),
            track_status=inst["track_status"],
            score=inst["score"],
            box_xyxy=inst["box_xyxy"],
            centroid_uv=inst.get("centroid_uv"),
            area=inst["area"],
            labels=inst["labels"],
        )
        if include_masks and inst.get("mask") is not None:
            row["mask_b64"] = _encode_mask_b64(inst["mask"])
        out.append(row)
    return out


def stream_init(req):
    """原生 SAM 3.1 Multiplex Turn-0 流式初始化端点 (`POST /stream_init`)。"""
    _ensure_weights_healthy()
    if MULTIPLEX_MANAGER is None:
        raise MultiplexWeightError("multiplex_tracker_not_loaded")
    if not isinstance(req, dict):
        raise ValueError("request_must_be_object")
    session_id = str(req.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("missing_session_id")
    if not isinstance(req.get("image_b64"), str) or not req["image_b64"]:
        raise ValueError("missing_image_b64")

    t_all = time.time()
    data = base64.b64decode(req["image_b64"])
    key = hashlib.sha256(data).hexdigest()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    W, H = img.size
    camera_id = str(req.get("camera_id") or "").strip() or None
    raw_phrases = req.get("phrases") if "phrases" in req else ["object"]
    phrases = [str(p).strip()[:120] for p in (raw_phrases or []) if str(p).strip()][:32]
    generic_set = {str(p).strip() for p in (req.get("generic_phrases") or ["object"]) if str(p).strip()}
    ignore_mask = _decode_mask_b64(req.get("ignore_mask_b64"), H, W)
    init_masks = None
    if req.get("init_masks"):
        init_masks = []
        for item in req["init_masks"]:
            m = _decode_mask_b64(item.get("mask_b64"), H, W)
            if m is not None:
                init_masks.append(
                    dict(
                        mask=m,
                        track_id=item.get("track_id"),
                        score=float(item.get("score", 1.0)),
                        labels=list(item.get("labels") or []),
                    )
                )

    pixel_domain = _normalize_pixel_domain(req)
    seq_key = _parse_writer_seq(req)
    _reset_peak_mem()
    with _inference_ctx(), _autocast_ctx(), _cached_multiplex_engine(MULTIPLEX_MANAGER, key, pixel_domain):
        res = MULTIPLEX_MANAGER.stream_init(
            session_id=session_id,
            camera_id=camera_id,
            img_pil=img,
            image_sha256=key,
            phrases=phrases,
            generic_phrases=generic_set,
            init_masks=init_masks,
            threshold=float(req.get("threshold", 0.4)),
            max_per_phrase=int(req.get("max_per_phrase", 20)),
            dedup_iou=float(req.get("dedup_iou", 0.5)),
            min_area=int(req.get("min_area", 12)),
            max_area_frac=float(req.get("max_area_frac", 0.55)),
            ignore_mask=ignore_mask,
            ignore_frac=float(req.get("ignore_frac", 0.5)),
            min_next_track_num=int(req["min_next_track_num"]) if req.get("min_next_track_num") is not None else None,
        )
        _sync_cuda()
    _advance_writer_seq(session_id, camera_id, seq_key, force=True)

    peak = _peak_mem_mb()
    STATS["peak_mb"] = max(STATS["peak_mb"], peak)
    total = time.time() - t_all
    STATS["total_s"].append(total)
    return dict(
        status="ok",
        version=VERSION,
        stream_version=STREAM_VERSION,
        session_id=session_id,
        camera_id=camera_id,
        image_sha256=key,
        image_size=[W, H],
        frame_idx=res["frame_idx"],
        detect_reason=res["detect_reason"],
        ran_detection=res["ran_detection"],
        instances=_format_multiplex_instances(res["instances"], include_masks=bool(req.get("return_masks", True))),
        phrases=res["phrases"],
        tracking=dict(
            session_id=session_id,
            persistent_ids=True,
            multiplex_native=True,
            active_tracks=res["active_tracks"],
            next_track_num=res["next_track_num"],
        ),
        timing=dict(**res["timing"], total_s=total),
        gpu_peak_allocated_mb=peak,
    )


def stream_step(req):
    """原生 SAM 3.1 Multiplex 纯视频传播端点 (`POST /stream_step`，零文本检测，1–16 目标 O(1))。"""
    _ensure_weights_healthy()
    if MULTIPLEX_MANAGER is None:
        raise MultiplexWeightError("multiplex_tracker_not_loaded")
    if not isinstance(req, dict):
        raise ValueError("request_must_be_object")
    session_id = str(req.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("missing_session_id")
    if not isinstance(req.get("image_b64"), str) or not req["image_b64"]:
        raise ValueError("missing_image_b64")

    t_all = time.time()
    data = base64.b64decode(req["image_b64"])
    key = hashlib.sha256(data).hexdigest()
    img = Image.open(io.BytesIO(data)).convert("RGB")
    W, H = img.size
    camera_id = str(req.get("camera_id") or "").strip() or None
    pixel_domain = _normalize_pixel_domain(req)
    seq_key = _parse_writer_seq(req)
    if _is_stale_writer_seq(session_id, camera_id, seq_key):
        total = time.time() - t_all
        return dict(
            status="ok",
            version=VERSION,
            stream_version=STREAM_VERSION,
            session_id=session_id,
            camera_id=camera_id,
            image_sha256=key,
            image_size=[W, H],
            skipped=True,
            reason="stale_capture_seq",
            instances=[],
            tracking=dict(session_id=session_id, persistent_ids=True, multiplex_native=True, stale_frame_ignored=True),
            timing=dict(total_s=total),
            gpu_peak_allocated_mb=0.0,
        )

    _reset_peak_mem()
    with _inference_ctx(), _autocast_ctx(), _cached_multiplex_engine(MULTIPLEX_MANAGER, key, pixel_domain):
        res = MULTIPLEX_MANAGER.stream_step(
            session_id=session_id,
            camera_id=camera_id,
            img_pil=img,
            image_sha256=key,
            min_area=int(req.get("min_area", 1)),
            include_occluded=bool(req.get("include_occluded", True)),
        )
        _sync_cuda()
    _advance_writer_seq(session_id, camera_id, seq_key)

    peak = _peak_mem_mb()
    STATS["peak_mb"] = max(STATS["peak_mb"], peak)
    total = time.time() - t_all
    STATS["total_s"].append(total)
    return dict(
        status="ok",
        version=VERSION,
        stream_version=STREAM_VERSION,
        session_id=session_id,
        camera_id=camera_id,
        image_sha256=key,
        image_size=[W, H],
        frame_idx=res["frame_idx"],
        detect_reason=res["detect_reason"],
        ran_detection=False,
        instances=_format_multiplex_instances(res["instances"], include_masks=bool(req.get("return_masks", False))),
        tracking=dict(
            session_id=session_id,
            persistent_ids=True,
            multiplex_native=True,
            active_tracks=res["active_tracks"],
            next_track_num=res["next_track_num"],
        ),
        timing=dict(**res["timing"], total_s=total),
        gpu_peak_allocated_mb=peak,
    )


def stream_add_or_reanchor(req):
    """原生 SAM 3.1 Multiplex 增量增物与重锚定端点 (`POST /stream_add_or_reanchor`)。"""
    _ensure_weights_healthy()
    if MULTIPLEX_MANAGER is None:
        raise MultiplexWeightError("multiplex_tracker_not_loaded")
    merged_req = dict(req or {})
    if "force_detect" not in merged_req and not merged_req.get("reanchor") and not merged_req.get("uncovered_regions"):
        merged_req["force_detect"] = True
    return track(merged_req)


def track(req):
    """按 `session_id` 执行跨帧持久身份分割跟踪与显式重锚定（优先原生 Multiplex，无降级）。"""
    _ensure_weights_healthy()
    if not isinstance(req, dict):
        raise ValueError("request_must_be_object")
    session_id = str(req.get("session_id") or "").strip()
    if not session_id:
        raise ValueError("missing_session_id")
    if not isinstance(req.get("image_b64"), str) or not req["image_b64"]:
        raise ValueError("missing_image_b64")
    t_all = time.time()
    data = base64.b64decode(req["image_b64"])
    raw_phrases = req.get("phrases") if "phrases" in req else ["object"]
    phrases = [str(p).strip()[:120] for p in (raw_phrases or []) if str(p).strip()][:32]
    generic_set = {str(p).strip() for p in (req.get("generic_phrases") or ["object"]) if str(p).strip()}
    reanchor = req.get("reanchor") if isinstance(req.get("reanchor"), dict) else None
    reanchor_phrases = [str(p).strip()[:120] for p in ((reanchor or {}).get("phrases") or []) if str(p).strip()][:16]
    all_phrases = list(phrases)
    for rp in reanchor_phrases:
        if rp not in all_phrases:
            all_phrases.append(rp)

    try:
        points = [[float(u), float(v)] for u, v in np.asarray(req.get("points") or [], np.float64).reshape(-1, 2)]
        thr = float(req.get("threshold", 0.4))
        cap = int(req.get("max_per_phrase", 20))
        dedup_iou = float(req.get("dedup_iou", 0.5))
        min_area = int(req.get("min_area", 12))
        max_area_frac = float(req.get("max_area_frac", 0.55))
    except TypeError as exc:
        raise ValueError("invalid_track_params") from exc

    pixel_domain = _normalize_pixel_domain(req)
    seq_key = _parse_writer_seq(req)
    camera_id = str(req.get("camera_id") or "").strip() or None
    is_full_reset = bool(reanchor and reanchor.get("reset") and not reanchor.get("target_track_id"))
    if is_full_reset:
        _clear_writer_watermarks(session_id, camera_id)
    elif _is_stale_writer_seq(session_id, camera_id, seq_key):
        # 迟到帧严禁改写当前持久跟踪会话状态与对象身份
        img_stale = Image.open(io.BytesIO(data)).convert("RGB")
        Ws, Hs = img_stale.size
        total = time.time() - t_all
        return dict(
            status="ok",
            version=VERSION,
            stream_version=STREAM_VERSION,
            session_id=session_id,
            camera_id=camera_id,
            image_sha256=hashlib.sha256(data).hexdigest(),
            image_size=[Ws, Hs],
            skipped=True,
            reason="stale_capture_seq",
            instances=[],
            phrases=[],
            points=[],
            tracking=dict(session_id=session_id, persistent_ids=False, stale_frame_ignored=True),
            timing=dict(total_s=total),
            gpu_peak_allocated_mb=0.0,
        )

    # 原生 SAM 3.1 Multiplex 路径（混合 4 事件检测边界，95% 帧纯走 track_step）
    if MULTIPLEX_MANAGER is not None:
        key = hashlib.sha256(data).hexdigest()
        img = Image.open(io.BytesIO(data)).convert("RGB")
        W, H = img.size
        ignore_mask = _decode_mask_b64(req.get("ignore_mask_b64"), H, W)
        ignore_frac = float(req.get("ignore_frac", 0.5))
        _reset_peak_mem()
        with _inference_ctx(), _autocast_ctx(), _cached_multiplex_engine(MULTIPLEX_MANAGER, key, pixel_domain) as eng_proxy:
            res = MULTIPLEX_MANAGER.track_hybrid(
                session_id=session_id,
                camera_id=camera_id,
                img_pil=img,
                image_sha256=key,
                phrases=phrases,
                generic_phrases=generic_set,
                reanchor=reanchor,
                uncovered_regions=req.get("uncovered_regions"),
                force_detect=bool(req.get("force_detect", False)),
                threshold=thr,
                max_per_phrase=cap,
                dedup_iou=dedup_iou,
                min_area=min_area,
                max_area_frac=max_area_frac,
                ignore_mask=ignore_mask,
                ignore_frac=ignore_frac,
                min_next_track_num=int(req["min_next_track_num"]) if req.get("min_next_track_num") is not None else None,
            )
            pts_out = []
            if points and MULTIPLEX_ENGINE is not None:
                _, tri_p, _ = _trihead_cache_get_or_extract(
                    MULTIPLEX_ENGINE,
                    img,
                    key,
                    pixel_domain=pixel_domain,
                    need_sam3=True,
                    need_interactive=True,
                    need_propagation=False,
                )
                pts_out = _predict_points_multiplex(points, tri_p, H, W)
            _sync_cuda()
        _advance_writer_seq(session_id, camera_id, seq_key, force=is_full_reset)

        peak = _peak_mem_mb()
        STATS["peak_mb"] = max(STATS["peak_mb"], peak)
        total = time.time() - t_all
        STATS["total_s"].append(total)
        confs = [inst["track_conf"] for inst in res["instances"]]
        low_conf_ids = [inst["track_id"] for inst in res["instances"] if inst["track_conf"] < 0.55]
        return dict(
            status="ok",
            version=VERSION,
            stream_version=STREAM_VERSION,
            session_id=session_id,
            camera_id=camera_id,
            image_sha256=key,
            cache_hit=bool(eng_proxy.cache_hit),
            image_size=[W, H],
            threshold=thr,
            frame_idx=res["frame_idx"],
            detect_reason=res["detect_reason"],
            ran_detection=res["ran_detection"],
            instances=_format_multiplex_instances(res["instances"], include_masks=bool(req.get("return_masks", True))),
            phrases=res["phrases"],
            points=pts_out,
            tracking=dict(
                session_id=session_id,
                persistent_ids=True,
                multiplex_native=True,
                detect_reason=res["detect_reason"],
                ran_detection=res["ran_detection"],
                min_track_conf=round(min(confs), 4) if confs else None,
                low_conf_ids=low_conf_ids,
                active_tracks=res["active_tracks"],
                next_track_num=res["next_track_num"],
                keyframes_kept=res["frame_idx"] + 1,
            ),
            timing=dict(
                image_s=res["timing"]["image_s"],
                text_s=res["timing"]["detect_s"],
                track_s=res["timing"]["track_s"],
                total_s=total,
            ),
            gpu_peak_allocated_mb=peak,
        )

    _reset_peak_mem()
    with _inference_ctx(), _autocast_ctx():
        key, hit, img, bb, t_img = _get_image_and_backbone(data, pixel_domain=pixel_domain)
        W, H = img.size
        img_rgb = np.asarray(img, dtype=np.uint8)
        ignore_mask = _decode_mask_b64(req.get("ignore_mask_b64"), H, W)
        ignore_frac = float(req.get("ignore_frac", 0.5))

        t = time.time()
        phrase_summaries = []
        raw_dets = []
        for p in all_phrases:
            state = dict(original_height=H, original_width=W, backbone_out=_clone_bb(bb))
            state = PROC.set_text_prompt(prompt=p, state=state)
            sc = _to_numpy(state["scores"], np.float32).reshape(-1)
            order = [int(i) for i in np.argsort(-sc) if sc[i] >= thr][:cap]
            masks = _to_numpy(state["masks"][:, 0], bool) if len(sc) else np.zeros((0, H, W), bool)
            logits = _to_numpy(state.get("masks_logits"), np.float32) if "masks_logits" in state and len(sc) else None
            if p in phrases:
                phrase_summaries.append(dict(phrase=p, n_instances=len(order), n_scored=int(len(sc)), max_score=_max_score(sc)))
            is_generic = (p in generic_set) and (p not in reanchor_phrases)
            for i in order:
                m = masks[i].astype(bool)
                area = int(m.sum())
                if area < min_area or area > int(max_area_frac * H * W):
                    continue
                if ignore_mask is not None and float(ignore_mask[m].mean()) >= ignore_frac:
                    continue
                lgt = logits[i, 0] if (logits is not None and logits.ndim == 4 and i < len(logits)) else None
                raw_dets.append(
                    dict(
                        mask=m,
                        score=float(sc[i]),
                        phrase=p,
                        is_generic=is_generic,
                        is_reanchor=(p in reanchor_phrases),
                        low_res_logits=lgt,
                    )
                )

        # 合并同帧跨短语重复检测（具名短语优先，保留全部匹配标签供上游 label_report 对齐）
        raw_dets.sort(key=lambda d: (d["is_generic"], -d["score"]))
        merged_cands = []
        for d in raw_dets:
            dup_idx, best_j = None, 0.0
            for idx_m, mc in enumerate(merged_cands):
                j = mask_iou(d["mask"], mc["mask"])
                if j >= dedup_iou and j > best_j:
                    dup_idx, best_j = idx_m, j
            if dup_idx is not None:
                if not d["is_generic"]:
                    existing_names = [x[0] for x in merged_cands[dup_idx]["labels"]]
                    if d["phrase"] not in existing_names:
                        merged_cands[dup_idx]["labels"].append([d["phrase"], round(d["score"], 3)])
                if d["is_reanchor"]:
                    merged_cands[dup_idx]["reanchor_match"] = True
                if d["score"] > merged_cands[dup_idx]["score"] and (not d["is_generic"] or not merged_cands[dup_idx]["labels"]):
                    merged_cands[dup_idx]["score"] = d["score"]
                continue
            merged_cands.append(
                dict(
                    mask=d["mask"],
                    score=d["score"],
                    labels=[] if d["is_generic"] else [[d["phrase"], round(d["score"], 3)]],
                    low_res_logits=d["low_res_logits"],
                    reanchor_match=d["is_reanchor"],
                )
            )

        pts_out = _predict_points(points, bb, H, W) if points else []
        t_txt = time.time() - t

        expected_mask_hw = _expected_mask_input_hw(MODEL, bb)

        def _predict_inst_cb(point_coords, point_labels, box=None, mask_input=None):
            st_p = dict(original_height=H, original_width=W, backbone_out=_clone_bb(bb))
            pmasks_lgt, pious_arr, low_res_arr = MODEL.predict_inst(
                st_p,
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                mask_input=_align_mask_input(mask_input, expected_mask_hw),
                multimask_output=True,
                return_logits=True,
            )
            return np.asarray(pmasks_lgt > 0.0, dtype=bool), np.asarray(pious_arr, dtype=np.float64).reshape(-1), low_res_arr

        backbone_fpn_list = bb.get("backbone_fpn") if isinstance(bb, dict) else None
        sem_feat = backbone_fpn_list[-1] if (isinstance(backbone_fpn_list, (list, tuple)) and backbone_fpn_list) else None
        hot_state = {"backbone_sem": sem_feat} if sem_feat is not None else None

        t_t0 = time.time()
        track_res = SESSION_MANAGER.update_tracks(
            session_id=session_id,
            img_rgb=img_rgb,
            image_sha256=key,
            candidates=merged_cands,
            reanchor=reanchor,
            predict_fn=_predict_inst_cb if MODEL is not None else None,
            backbone_feat=sem_feat,
            hot_gpu_state=hot_state,
            min_area=min_area,
            max_area_frac=max_area_frac,
            min_next_track_num=int(req["min_next_track_num"]) if req.get("min_next_track_num") is not None else None,
        )
        t_trk = time.time() - t_t0
    _advance_writer_seq(session_id, camera_id, seq_key, force=is_full_reset)

    peak = _peak_mem_mb()
    STATS["peak_mb"] = max(STATS["peak_mb"], peak)
    total = time.time() - t_all
    STATS["total_s"].append(total)
    return dict(
        status="ok",
        version=VERSION,
        session_id=session_id,
        image_sha256=key,
        cache_hit=hit,
        image_size=[W, H],
        threshold=thr,
        instances=[
            dict(
                track_id=inst["track_id"],
                track_num=inst["track_num"],
                track_conf=inst["track_conf"],
                track_status=inst["track_status"],
                score=inst["score"],
                box_xyxy=inst["box_xyxy"],
                area=inst["area"],
                labels=inst["labels"],
                mask_b64=_encode_mask_b64(inst["mask"]),
            )
            for inst in track_res["instances"]
        ],
        phrases=phrase_summaries,
        points=pts_out,
        tracking=dict(
            session_id=session_id,
            persistent_ids=True,
            min_track_conf=track_res["min_track_conf"],
            low_conf_ids=track_res["low_conf_ids"],
            active_tracks=track_res["active_tracks"],
            next_track_num=track_res["next_track_num"],
            keyframes_kept=track_res["keyframes_kept"],
        ),
        timing=dict(image_s=t_img, text_s=t_txt, track_s=t_trk, total_s=total),
        gpu_peak_allocated_mb=peak,
    )


def session_close(req):
    """关闭指定 `session_id` 的跨帧跟踪会话并立即释放显存/内存引用（锁无关即时返回）。"""
    session_id = str((req or {}).get("session_id") or "").strip()
    if not session_id:
        raise ValueError("missing_session_id")
    camera_id = str((req or {}).get("camera_id") or "").strip() or None
    _clear_writer_watermarks(session_id, camera_id)
    closed_legacy = SESSION_MANAGER.close_session(session_id)
    closed_mpx = MULTIPLEX_MANAGER.pool.close_session(session_id, camera_id=camera_id) if MULTIPLEX_MANAGER is not None else False
    st = MULTIPLEX_MANAGER.pool.stats() if MULTIPLEX_MANAGER is not None else SESSION_MANAGER.stats()
    return dict(status="ok", session_id=session_id, closed=bool(closed_legacy or closed_mpx), **st)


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
    """区分客户端入参错误(422)、权重硬门禁/GPU OOM/粘滞异常(503)与内部服务异常(500)，并在 OOM 时清理缓存恢复。"""
    global CUDA_FATAL_ERROR
    msg = f"{type(exc).__name__}: {exc}"[:500]
    if isinstance(exc, MultiplexWeightError):
        return 503, dict(status="error", reason="multiplex_weight_error", error=msg)
    if _is_cuda_oom(exc):
        CACHE.clear()
        SESSION_MANAGER.offload_all_gpu_sessions()
        if MULTIPLEX_MANAGER is not None:
            MULTIPLEX_MANAGER.pool.offload_all_gpu_sessions()
        gc.collect()
        if _cuda_ready():
            torch.cuda.empty_cache()
        return 503, dict(status="error", reason="cuda_out_of_memory", error=msg)
    if _is_sticky_cuda_error(exc):
        CUDA_FATAL_ERROR = msg[:300]
        return 503, dict(status="error", reason="cuda_runtime_error", error=msg)
    if isinstance(exc, TimeoutError):
        return 503, dict(status="error", reason="timeout", error=msg)
    if isinstance(exc, (ValueError, binascii.Error, UnidentifiedImageError)):
        return 422, dict(status="error", reason="invalid_input", error=msg)
    return 500, dict(status="error", reason="internal_error", error=msg)


def health():
    tv = STATS["total_s"][-200:]
    sess_stats = MULTIPLEX_MANAGER.pool.stats() if MULTIPLEX_MANAGER is not None else SESSION_MANAGER.stats()
    weight_bad = bool(LOAD_FATAL_ERROR) or bool(
        LOAD and LOAD.get("multiplex_enabled") and int(LOAD.get("missing_non_rope", 0)) != 0
    )
    unhealthy_err = CUDA_FATAL_ERROR or LOAD_FATAL_ERROR or (
        f"missing_non_rope={LOAD.get('missing_non_rope')}" if weight_bad else None
    )
    out = dict(
        status="error" if unhealthy_err else "ok",
        version=VERSION,
        stream_version=STREAM_VERSION,
        multiplex_enabled=bool(MULTIPLEX_MANAGER is not None),
        load=LOAD,
        load_s=LOAD_S,
        pid=os.getpid(),
        device=torch.cuda.get_device_name(0) if _cuda_ready() else "cpu",
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        allocated_mb=torch.cuda.memory_allocated() / 2**20 if _cuda_ready() else 0.0,
        reserved_mb=torch.cuda.memory_reserved() / 2**20 if _cuda_ready() else 0.0,
        peak_request_mb=STATS["peak_mb"],
        requests=STATS["requests"],
        images=STATS["images"],
        errors=STATS["errors"],
        total_s_p50=float(np.median(tv)) if tv else None,
        cached_images=len(CACHE),
        active_sessions=sess_stats["active_sessions"],
        gpu_hot_sessions=sess_stats["gpu_hot_sessions"],
        cpu_cold_sessions=sess_stats.get("cpu_cold_sessions", 0),
        sessions_gpu_mb=sess_stats.get("sessions_gpu_mb", 0.0),
        queue_depth=WORK_QUEUE.depth(),
        started=STATS["started"],
    )
    if unhealthy_err:
        out["error"] = unhealthy_err
    return out


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            h = health()
            return self._send(200 if h.get("status") == "ok" else 503, h)
        self._send(404, dict(status="error", error="not_found"))

    def do_POST(self):
        default_prio = PRIORITY_INIT
        if self.path.startswith("/segment"):
            fn = segment
            default_prio = PRIORITY_INIT
        elif self.path.startswith("/track"):
            fn = track
            default_prio = PRIORITY_TERMINAL
        elif self.path.startswith("/stream_init"):
            fn = stream_init
            default_prio = PRIORITY_INIT
        elif self.path.startswith("/stream_step"):
            fn = stream_step
            default_prio = PRIORITY_PROGRESS
        elif self.path.startswith("/stream_add_or_reanchor"):
            fn = stream_add_or_reanchor
            default_prio = PRIORITY_INIT
        elif self.path.startswith("/session_close"):
            fn = session_close
        else:
            return self._send(404, dict(status="error", error="not_found"))
        try:
            cl = int(self.headers.get("Content-Length", 0))
        except (ValueError, TypeError):
            return self._send(400, dict(status="error", error="invalid_content_length"))
        if cl < 0:
            return self._send(400, dict(status="error", error="invalid_content_length"))
        if cl > MAX_REQUEST_BYTES:
            return self._send(413, dict(status="error", error="payload_too_large"))
        try:
            req = json.loads(self.rfile.read(cl)) if cl > 0 else {}
        except Exception:
            return self._send(400, dict(status="error", error="invalid_json"))
        if not isinstance(req, dict):
            return self._send(400, dict(status="error", error="invalid_json"))
        # /session_close 仅走线程安全字典清理，绕过 GPU 队列与互斥锁即时返回
        if fn is session_close:
            code = 200
            try:
                r = session_close(req)
            except Exception as e:
                STATS["errors"] += 1
                log("error", traceback.format_exc()[-800:])
                code, r = _classify_and_recover_exception(e)
            STATS["requests"] += 1
            return self._send(code, r)

        prio = resolve_priority_rank(req.get("priority"), default=default_prio)
        coalesce_key = None
        if prio == PRIORITY_PROGRESS and req.get("session_id"):
            coalesce_key = MultiplexSessionPool.make_key(str(req["session_id"]), req.get("camera_id"))
        timeout_s = float(req.get("timeout_s", 60.0))

        def _exec_one():
            try:
                res = fn(req)
                return 200, res
            except ValueError as e:
                # 未初始化会话触发 422 握手信号属于正常流式控制路径，静默返回 422 JSON 不刷 Traceback
                if str(e) == "session_not_initialized":
                    return 422, dict(status="error", reason="session_not_initialized", error="session_not_initialized")
                STATS["errors"] += 1
                log("error", traceback.format_exc()[-800:])
                return _classify_and_recover_exception(e)
            except Exception as e:  # reported to the caller, never crashes the server
                STATS["errors"] += 1
                log("error", traceback.format_exc()[-800:])
                return _classify_and_recover_exception(e)
            finally:
                STATS["requests"] += 1

        try:
            out = WORK_QUEUE.submit(_exec_one, priority=prio, coalesce_key=coalesce_key, timeout_s=timeout_s)
            if isinstance(out, tuple) and len(out) == 2:
                code, r = out
            else:
                code, r = 200, out
        except Exception as e:
            STATS["errors"] += 1
            code, r = _classify_and_recover_exception(e)
        self._send(code, r)


class Sam31HTTPServer(ThreadingHTTPServer):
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
    """限制 SAM 3.1 服务进程的 OpenMP/BLAS/PyTorch/OpenCV 线程数，防止高核宿主机线程风暴与 GIL 争抢。"""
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


def main(argv=None):
    global args
    _configure_cpu_thread_limits()
    args = build_arg_parser().parse_args(argv)
    _probe_bind_port(args.host, args.port)
    load_runtime_model(args)
    srv = Sam31HTTPServer((args.host, args.port), H)
    if args.status:
        with open(args.status, "w") as fh:
            fh.write(
                f"UP pid={os.getpid()} port={args.port} gpu={os.environ.get('CUDA_VISIBLE_DEVICES')} "
                f"since={time.strftime('%F %T %Z')} load_s={LOAD_S:.1f} missing_non_rope={LOAD['missing_non_rope']} "
                f"unexpected={LOAD['unexpected']}\n"
            )
    log(f"listening on {args.host}:{args.port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
