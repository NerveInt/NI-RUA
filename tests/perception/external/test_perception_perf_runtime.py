"""Runtime & performance regression tests for VGGT-height and SAM 3.1 perception services."""
from __future__ import annotations

NI_RUA_TEST_TIER = "component"

import base64
import errno
import io
import json
import math
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import numpy as np
from PIL import Image

from services.vggt_height import vggt_height_service as vggt_svc
from services.vggt_height.sam31 import sam31_service as sam31_svc


def _reference_fit_table(X1, conf, cam_z, support_z, rng, thr_rel=0.004, iters=400):
    """Exact pre-vectorization reference RANSAC+SVD implementation for bit-level parity testing."""
    dz_support = float(support_z - cam_z)
    if not math.isfinite(dz_support) or abs(dz_support) <= 1e-6:
        raise ValueError("invalid_support_scale")
    valid = (conf > np.percentile(conf, 10)) & ((X1[..., 2] * dz_support) > 0)
    idx = np.flatnonzero(valid.reshape(-1))
    if len(idx) < 3:
        raise ValueError("no_horizontal_support_plane")
    pts = X1.reshape(-1, 3)
    thr = thr_rel * np.median(np.linalg.norm(pts[idx], axis=1))
    sub = rng.choice(idx, size=min(len(idx), 20000), replace=False)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(sub, 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        if n[2] < 0:
            n = -n
        if n[2] < math.cos(math.radians(25)):
            continue
        d = -n @ a
        cnt = int((np.abs(pts[sub] @ n + d) < thr).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    if best is None:
        raise ValueError("no_horizontal_support_plane")
    n, d = best
    inl = (np.abs(pts @ n + d) < thr) & valid.reshape(-1)
    Q = pts[inl]
    cen = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - cen, full_matrices=False)
    n = vt[2] if vt[2][2] > 0 else -vt[2]
    d = -n @ cen
    inl = (np.abs(pts @ n + d) < thr) & valid.reshape(-1)
    zs = pts[inl, 2]
    s = float(np.median((support_z - cam_z) / zs))
    if not (math.isfinite(s) and s > 0):
        raise ValueError("invalid_support_scale")
    tilt = math.degrees(math.acos(min(1.0, abs(n[2]))))
    resid = np.abs(cam_z + s * zs - support_z)
    return s, dict(
        tilt_deg=tilt,
        residual_p50_m=float(np.median(resid)),
        residual_p90_m=float(np.percentile(resid, 90)),
        inlier_frac=float(inl.mean()),
    )


class TestPerceptionServicesPerfRuntime(unittest.TestCase):
    def tearDown(self) -> None:
        vggt_svc._sam31_close_all_conns()

    def test_fit_table_batched_gemm_eigh_exact_parity(self) -> None:
        rng_data = np.random.default_rng(123)
        H, W = 128, 128
        xs, ys = np.meshgrid(np.linspace(-0.5, 0.5, W), np.linspace(-0.5, 0.5, H))
        X1 = np.stack([xs, ys, -0.7 + rng_data.normal(0.0, 0.001, (H, W))], axis=-1).astype(np.float64)
        # Add 20% off-table object outliers.
        X1[:25, :60, 2] += 0.15
        conf = rng_data.uniform(0.5, 2.0, (H, W)).astype(np.float32)

        s_ref, info_ref = _reference_fit_table(X1, conf, cam_z=1.5, support_z=0.8, rng=np.random.default_rng(0))
        s_opt, info_opt = vggt_svc.fit_table(X1, conf, cam_z=1.5, support_z=0.8, rng=np.random.default_rng(0))

        self.assertAlmostEqual(s_opt, s_ref, delta=1e-12)
        self.assertAlmostEqual(info_opt["tilt_deg"], info_ref["tilt_deg"], delta=1e-9)
        self.assertAlmostEqual(info_opt["residual_p50_m"], info_ref["residual_p50_m"], delta=1e-12)
        self.assertAlmostEqual(info_opt["residual_p90_m"], info_ref["residual_p90_m"], delta=1e-12)
        self.assertAlmostEqual(info_opt["inlier_frac"], info_ref["inlier_frac"], delta=1e-12)

    def test_fail_fast_port_bind_before_model_load(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as occupied:
            occupied.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            occupied.bind(("127.0.0.1", 0))
            occupied.listen(1)
            busy_port = occupied.getsockname()[1]

            with mock.patch.object(sam31_svc, "load_runtime_model", side_effect=AssertionError("must not load")):
                with self.assertRaises(OSError) as sam_ctx:
                    sam31_svc.main(["--host", "127.0.0.1", "--port", str(busy_port)])
                self.assertEqual(sam_ctx.exception.errno, errno.EADDRINUSE)

            with mock.patch.object(vggt_svc, "load_runtime_model", side_effect=AssertionError("must not load")):
                with self.assertRaises(OSError) as vggt_ctx:
                    vggt_svc.main(["--host", "127.0.0.1", "--port", str(busy_port)])
                self.assertEqual(vggt_ctx.exception.errno, errno.EADDRINUSE)

    def test_sam31_cache_hit_skips_cuda_sync_and_runs_inference_mode(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        png_b64 = base64.b64encode(png_bytes).decode("ascii")

        in_inference_mode: list[bool] = []
        sync_calls = {"count": 0}

        class _FakeProc:
            def set_image(self, _img):
                if sam31_svc.torch is not None:
                    in_inference_mode.append(bool(sam31_svc.torch.is_inference_mode_enabled()))
                return {"backbone_out": {"feat": [1, 2, 3]}}

            def set_text_prompt(self, prompt, state):
                if sam31_svc.torch is not None:
                    in_inference_mode.append(bool(sam31_svc.torch.is_inference_mode_enabled()))
                return {
                    **state,
                    "scores": np.array([0.9], dtype=np.float32),
                    "masks": np.ones((1, 1, 32, 32), dtype=bool),
                    "boxes": np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32),
                }

        orig_cache = dict(sam31_svc.CACHE)
        sam31_svc.CACHE.clear()
        try:
            with (
                mock.patch.object(sam31_svc, "PROC", _FakeProc()),
                mock.patch.object(
                    sam31_svc,
                    "_sync_cuda",
                    side_effect=lambda: sync_calls.__setitem__("count", sync_calls["count"] + 1),
                ),
            ):
                r1 = sam31_svc.segment({"image_b64": png_b64, "phrases": ["cup"]})
                self.assertFalse(r1["cache_hit"])
                self.assertEqual(sync_calls["count"], 1)

                r2 = sam31_svc.segment({"image_b64": png_b64, "phrases": ["cup"]})
                self.assertTrue(r2["cache_hit"])
                self.assertEqual(sync_calls["count"], 1)

            if sam31_svc.torch is not None:
                self.assertTrue(in_inference_mode)
                self.assertTrue(all(in_inference_mode))
        finally:
            sam31_svc.CACHE.clear()
            sam31_svc.CACHE.update(orig_cache)

    def test_sam31_post_json_keepalive_reuse_and_stale_socket_retry(self) -> None:
        client_ports: list[int] = []
        drop_once = {"armed": False}

        class _KeepAliveHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *a):
                pass

            def do_POST(self):
                cl = int(self.headers.get("Content-Length", 0))
                if drop_once["armed"]:
                    drop_once["armed"] = False
                    self.rfile.read(cl)
                    self.close_connection = True
                    return
                raw = self.rfile.read(cl)
                req = json.loads(raw) if raw else {}
                client_ports.append(int(self.client_address[1]))
                body = json.dumps({"status": "ok", "echo": req.get("v"), "port": self.client_address[1]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveHandler)
        srv.daemon_threads = True
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        orig_sam31 = vggt_svc.args.sam31
        try:
            vggt_svc.args.sam31 = f"http://127.0.0.1:{port}"
            a1 = vggt_svc._sam31_post_json("/segment", {"v": 1}, 5.0)
            a2 = vggt_svc._sam31_post_json("/segment", {"v": 2}, 5.0)
            self.assertEqual(a1["echo"], 1)
            self.assertEqual(a2["echo"], 2)
            # Reused HTTP/1.1 Keep-Alive TCP connection keeps the exact same ephemeral client port.
            self.assertEqual(client_ports[0], client_ports[1])

            # Server drops the pooled keep-alive socket mid-reuse: client retries once transparently.
            drop_once["armed"] = True
            a3 = vggt_svc._sam31_post_json("/segment", {"v": 3}, 5.0)
            self.assertEqual(a3["echo"], 3)
            self.assertEqual(len(client_ports), 3)
            self.assertNotEqual(client_ports[1], client_ports[2])
        finally:
            vggt_svc._sam31_close_all_conns()
            vggt_svc.args.sam31 = orig_sam31
            srv.shutdown()
            srv.server_close()
            t.join(timeout=2.0)

    def test_detect_phrase_gpu_filter_before_upsample_zero_sync_rpb_and_batch_parity(self) -> None:
        """回归验证：先过滤再上采样回传（K=0 零上采样、K=2 仅上采样 2 张）、零同步 RPB 包装与多短语分块批处理等价性。"""
        import sys
        import types
        from services.vggt_height.sam31 import multiplex_tracker as mt

        class _NpTensor:
            def __init__(self, arr, dtype=None):
                self._arr = np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)
                self.device = "cuda:0"
                self.dtype = self._arr.dtype

            @property
            def shape(self):
                return self._arr.shape

            @property
            def ndim(self):
                return self._arr.ndim

            def sigmoid(self):
                return _NpTensor(1.0 / (1.0 + np.exp(-np.clip(self._arr.astype(np.float64), -40.0, 40.0))), np.float32)

            def unsqueeze(self, axis: int):
                return _NpTensor(np.expand_dims(self._arr, axis=axis))

            def squeeze(self, axis: int | None = None):
                return _NpTensor(np.squeeze(self._arr, axis=axis))

            def reshape(self, *shape):
                return _NpTensor(self._arr.reshape(*shape))

            def detach(self):
                return self

            def float(self):
                return _NpTensor(self._arr.astype(np.float32))

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

            def item(self):
                raise AssertionError("zero-sync RPB wrapper must not call .item() when active_feat_hw is known")

            def __getitem__(self, idx):
                if isinstance(idx, tuple):
                    idx = tuple(x._arr if isinstance(x, _NpTensor) else x for x in idx)
                elif isinstance(idx, _NpTensor):
                    idx = idx._arr
                return _NpTensor(self._arr[idx])

            def __mul__(self, other):
                o = other._arr if isinstance(other, _NpTensor) else other
                return _NpTensor(self._arr * o)

            def __gt__(self, other):
                o = other._arr if isinstance(other, _NpTensor) else other
                return _NpTensor(self._arr > o, np.bool_)

        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = _NpTensor
        fake_torch.long = np.int64
        fake_torch.float32 = np.float32
        fake_torch.is_tensor = lambda x: isinstance(x, _NpTensor)
        fake_torch.zeros = lambda n, device=None, dtype=None: _NpTensor(np.zeros(n, dtype=dtype or np.float32))
        fake_torch.arange = lambda n, device=None, dtype=None: _NpTensor(np.arange(n, dtype=dtype or np.int64))
        fake_torch.tensor = lambda data, device=None, dtype=None: _NpTensor(data, dtype=dtype)
        fake_torch.cat = lambda xs, dim=0: _NpTensor(np.concatenate([x._arr for x in xs], axis=dim))

        interp_batch_sizes: list[int] = []

        def _fake_interpolate(inp, size, mode="bilinear", align_corners=False):
            interp_batch_sizes.append(int(inp.shape[0]))
            h_out, w_out = int(size[0]), int(size[1])
            arr = inp._arr
            out = np.zeros((arr.shape[0], arr.shape[1], h_out, w_out), dtype=np.float32)
            for k in range(arr.shape[0]):
                out[k, 0] = arr[k, 0, 0, 0]
            return _NpTensor(out, np.float32)

        def _fake_cxcywh_to_xyxy(boxes):
            a = boxes._arr
            cx, cy, w, h = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
            return _NpTensor(np.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], axis=-1), np.float32)

        rpb_seen_feat_sizes: list[tuple] = []
        grounding_batch_sizes: list[int] = []
        phrase_ids = {"empty_p": 0, "hit_p": 1, "third_p": 2}
        Q = 200

        class _FakeDecoder:
            def _get_rpb_matrix(self, _ref, feat_size):
                rpb_seen_feat_sizes.append(feat_size)
                return None

        class _FakeBackbone:
            def forward_text(self, phrases_list, device="cuda"):
                pid = phrase_ids.get(phrases_list[0], 0)
                return {
                    "language_features": _NpTensor(np.full((4, 1, 8), float(pid), dtype=np.float32)),
                    "language_mask": _NpTensor(np.zeros((1, 4), dtype=np.bool_)),
                }

        class _FakeDetector:
            def __init__(self):
                self.backbone = _FakeBackbone()
                self.transformer = types.SimpleNamespace(decoder=_FakeDecoder())

            def _get_dummy_prompt(self, num_prompts=1):
                return {"num_prompts": num_prompts}

            def forward_grounding(self, *, backbone_out, find_input, geometric_prompt, find_target=None):
                B = int(find_input.text_ids.shape[0])
                grounding_batch_sizes.append(B)
                # 模拟解码器向 _get_rpb_matrix 传入 0-D CUDA Tensor 尺寸
                self.transformer.decoder._get_rpb_matrix(None, (_NpTensor(72, np.int64), _NpTensor(72, np.int64)))
                logits = np.full((B, Q, 1), -6.0, dtype=np.float32)
                pres = np.full((B, 1), 6.0, dtype=np.float32)
                boxes = np.full((B, Q, 4), 0.5, dtype=np.float32)
                masks = np.full((B, Q, 8, 8), -1.0, dtype=np.float32)
                lang = backbone_out["language_features"]._arr
                for bi in range(B):
                    pid = int(round(float(lang[0, bi, 0])))
                    if pid == 0:
                        logits[bi, 5, 0] = -0.6  # sigmoid ~ 0.354 -> >= 0.3 但 < 0.4
                    elif pid == 1:
                        logits[bi, 10, 0] = 2.0  # ~0.88
                        logits[bi, 42, 0] = 1.0  # ~0.73
                        logits[bi, 99, 0] = -0.6  # ~0.354
                        masks[bi, 10] = 2.0
                        masks[bi, 42] = 2.0
                        boxes[bi, 10] = [0.25, 0.25, 0.2, 0.2]
                        boxes[bi, 42] = [0.75, 0.75, 0.2, 0.2]
                    elif pid == 2:
                        logits[bi, 7, 0] = 1.5
                        masks[bi, 7] = 2.0
                return {
                    "pred_logits": _NpTensor(logits),
                    "presence_logit_dec": _NpTensor(pres),
                    "pred_boxes": _NpTensor(boxes),
                    "pred_masks": _NpTensor(masks),
                }

        fake_sam3 = types.ModuleType("sam3")
        fake_sam3_model = types.ModuleType("sam3.model")
        fake_box_ops = types.ModuleType("sam3.model.box_ops")
        fake_box_ops.box_cxcywh_to_xyxy = _fake_cxcywh_to_xyxy
        fake_data_misc = types.ModuleType("sam3.model.data_misc")
        fake_data_misc.interpolate = _fake_interpolate

        class _FindStage:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        fake_data_misc.FindStage = _FindStage
        fake_sam3_model.box_ops = fake_box_ops
        fake_sam3_model.data_misc = fake_data_misc

        # 构造 NativeMultiplexEngine 并仅在受控上下文中注入轻量桩模块
        eng = mt.NativeMultiplexEngine.__new__(mt.NativeMultiplexEngine)
        eng.detector = _FakeDetector()
        eng.tracker = None
        eng.device = "cuda"
        eng.resolution = 1008
        eng._text_cache = mt.collections.OrderedDict()
        eng._text_cache_cap = 256
        eng._active_feat_hw = None
        eng._find_stage_cache = {}
        eng._transform = None
        eng._find_stage = None

        trihead = {
            "sam3": {
                "vision_features": _NpTensor(np.zeros((1, 8, 72, 72), dtype=np.float32)),
                "vision_mask": None,
                "vision_pos_enc": [],
                "backbone_fpn": [_NpTensor(np.zeros((1, 8, 72, 72), dtype=np.float32))],
            }
        }

        mod_patches = {
            "sam3": fake_sam3,
            "sam3.model": fake_sam3_model,
            "sam3.model.box_ops": fake_box_ops,
            "sam3.model.data_misc": fake_data_misc,
        }
        with mock.patch.object(mt, "torch", fake_torch), mock.patch.dict(sys.modules, mod_patches):
            eng._install_zero_sync_rpb_wrapper()
            eng._find_stage = eng._get_find_stage(1)

            # 1) 零命中短语：严禁触发任何掩码上采样，且 n_scored/n_above_0_3/max_score 仍反映全部 Q=200
            r_empty = eng.detect_phrase(trihead, "empty_p", H=64, W=80, threshold=0.4, max_instances=20)
            self.assertEqual(interp_batch_sizes, [])
            self.assertEqual(r_empty["masks_bool"].shape, (0, 64, 80))
            self.assertEqual(r_empty["n_scored"], Q)
            self.assertEqual(r_empty["n_above_0_3"], 1)
            self.assertAlmostEqual(r_empty["max_score"], 0.3535, delta=0.01)
            # 确认零同步 RPB 传入了 Python int 元组 (72, 72) 而非 Tensor
            self.assertEqual(rpb_seen_feat_sizes[-1], (72, 72))
            self.assertIsInstance(rpb_seen_feat_sizes[-1][0], int)

            # 2) 仅 2 个高分目标：interpolate 仅接收 2 张掩码而非 200 张！
            r_hit = eng.detect_phrase(trihead, "hit_p", H=64, W=80, threshold=0.4, max_instances=20)
            self.assertEqual(interp_batch_sizes, [2])
            self.assertEqual(r_hit["masks_bool"].shape, (2, 64, 80))
            self.assertTrue(r_hit["masks_bool"].dtype == np.bool_)
            self.assertEqual(r_hit["n_scored"], Q)
            self.assertEqual(r_hit["n_above_0_3"], 3)
            self.assertGreater(r_hit["scores"][0], r_hit["scores"][1])

            # 3) 多短语批处理与 chunk_size 分块：3 短语按 chunk_size=2 仅调用 2 次 forward_grounding，结果与单短语完全一致
            interp_batch_sizes.clear()
            grounding_batch_sizes.clear()
            bat = eng.detect_phrases_batch(
                trihead, ["empty_p", "hit_p", "third_p"], H=64, W=80, threshold=0.4, max_instances=20, chunk_size=2
            )
            self.assertEqual(grounding_batch_sizes, [2, 1])
            self.assertEqual(interp_batch_sizes, [2, 1])
            self.assertEqual(len(bat), 3)
            self.assertEqual(len(bat[0]["scores"]), 0)
            np.testing.assert_allclose(bat[1]["scores"], r_hit["scores"], atol=1e-6)
            np.testing.assert_allclose(bat[1]["boxes_xyxy"], r_hit["boxes_xyxy"], atol=1e-5)
            self.assertTrue(np.array_equal(bat[1]["masks_bool"], r_hit["masks_bool"]))
            self.assertEqual(len(bat[2]["scores"]), 1)

    def test_support_surfaces_octagon_hull_exactness_and_multi_plane_libero_parity(self) -> None:
        """验证八极值 Akl-Toussaint 凸包与原始 cv2.convexHull 精确等价，以及 3 平面 LIBERO 场景与 seed_planes 精度一致。"""
        import cv2
        from services.vggt_height import support_surfaces as ss

        rng = np.random.default_rng(19)
        # 构造带梯形边界与内部噪声的 8000 点平面投影，核验八极值剪枝不丢失任何凸包顶点
        v = rng.uniform(-0.4, 0.4, size=8000).astype(np.float32)
        u_half = 0.55 + 0.25 * v
        u = rng.uniform(-1.0, 1.0, size=8000).astype(np.float32) * u_half
        uv = np.column_stack([u, v])
        raw_hull = cv2.convexHull(uv).reshape(-1, 2)
        poly_opt = ss._simplify_polygon_2d(uv, max_vertices=64)
        self.assertIsNotNone(poly_opt)
        self.assertAlmostEqual(
            float(cv2.contourArea(np.asarray(poly_opt, dtype=np.float32))),
            float(cv2.contourArea(raw_hull)),
            places=4,
        )

        # 构造含桌面 + 高层货架 + 30 度斜坡的三支撑面 3D 点云，验证多平面尺度与支撑面恢复精度
        H, W = 96, 128
        K = np.array([[140.0, 0.0, W / 2.0], [0.0, 140.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cam = np.array([0.0, -0.45, 1.35], dtype=np.float64)
        R = np.array([[1.0, 0.0, 0.0], [0.0, -0.8660254, 0.5], [0.0, -0.5, -0.8660254]], dtype=np.float64)
        uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        dirs_w = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1) @ R.T
        z_m = (0.765 - cam[2]) / dirs_w[..., 2]
        shelf = (vv < 42) & (uu < 60)
        z_m[shelf] = (0.960 - cam[2]) / dirs_w[shelf, 2]
        n_tilt = np.array([0.0, -0.5, math.sqrt(3.0) / 2.0])
        p_tilt = np.array([0.20, 0.0, 0.90])
        rack = (vv < 42) & (uu >= 68)
        z_m[rack] = ((p_tilt - cam) @ n_tilt) / (dirs_w[rack] @ n_tilt)

        true_scale = 0.72
        X1 = dirs_w * (z_m / true_scale)[..., None] + rng.normal(0.0, 5e-4, size=(H, W, 3))
        conf = rng.uniform(1.0, 4.0, size=(H, W)).astype(np.float32)
        priors = [
            {"surface_id": "table", "kind": "horizontal", "origin_m": [0.0, 0.0, 0.765], "normal_world": [0.0, 0.0, 1.0]},
            {"surface_id": "shelf", "kind": "horizontal", "origin_m": [-0.2, 0.1, 0.960], "normal_world": [0.0, 0.0, 1.0]},
            {"surface_id": "rack", "kind": "sloped", "origin_m": p_tilt.tolist(), "normal_world": n_tilt.tolist()},
        ]
        ms = ss.solve_multi_surface_scale_and_graph(
            X1, conf, cam, support_z_m=0.765, prior_support_surfaces=priors, min_plane_pixels=80, max_planes=4
        )
        self.assertTrue(ms["ok"])
        self.assertAlmostEqual(ms["scale"], true_scale, delta=0.005)
        self.assertEqual(len(ms["surfaces"]), 3)
        self.assertIn("table", [s.surface_id for s in ms["surfaces"]])
        self.assertTrue(any(s.kind == "sloped" and 25.0 <= s.tilt_deg <= 35.0 for s in ms["surfaces"]))


if __name__ == "__main__":
    unittest.main()
