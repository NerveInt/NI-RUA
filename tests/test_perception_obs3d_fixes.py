"""Regression tests for B4 (single-arm obs3d guidance), B5 (unsuppressed handles & thin plates), and C3 (obs3d_max_objects=20)."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

from ni_rua.core.config import Config
from ni_rua.core.storage.store import Store
from ni_rua.perception.external import obs3d
from ni_rua.perception.intent_extraction import (
    QueryIntent,
    evaluate_contained_submask,
    should_retain_fixture_candidate,
)
from ni_rua.perception.scene.store import SceneStore
from ni_rua.robot.model.embodiments import ARX_X5_PROFILE, LIBERO_FRANKA_PANDA_PROFILE
from services.vggt_height import vggt_height_service
from support.geometry_fixture import IDENTITY
from support.perception_fixtures import fake_object, two_camera_observation

NI_RUA_TEST_TIER = "component"


class TestB4SingleArmObs3dInstructions(unittest.TestCase):
    def test_libero_receives_single_arm_compliance_and_scene3d_without_dual_arm_leaks(self) -> None:
        features = Config().features
        doc = obs3d.developer_instructions(features, LIBERO_FRANKA_PANDA_PROFILE)
        for expected in (
            "Agentview-camera",
            "label_px",
            "stall_guard_preset='contact_stop'",
            "tolerance_preset='compliant'",
            "allow_jaw_symmetry=true",
            "allow_approach_tilt=true",
            "obstacle_object_ids",
            "s3.check_reachability",
            "s3.solve_reachable_pose",
            "s3.plan_joint_safe_return",
            "s3.align_feature_to_target",
            "s3.se3_screw",
        ):
            self.assertIn(expected, doc)

        for forbidden in (
            "Head-camera",
            "min_bimanual_clearance_m",
            "check_source_to_dest",
            "source-to-destination reachability",
        ):
            self.assertNotIn(forbidden, doc)

        x5_doc = obs3d.developer_instructions(features, ARX_X5_PROFILE)
        self.assertIn("s3.check_source_to_dest", x5_doc)
        self.assertIn("min_bimanual_clearance_m", x5_doc)


class TestB5HandlesAndThinPlateRetention(unittest.TestCase):
    def test_contrasting_drawer_handle_not_suppressed_until_queried(self) -> None:
        H, W = 128, 128
        cabinet = np.zeros((H, W), dtype=bool)
        cabinet[20:110, 20:110] = True
        handle = np.zeros((H, W), dtype=bool)
        handle[60:68, 55:75] = True

        rgb = np.full((H, W, 3), 185, dtype=np.uint8)
        rgb[handle] = [30, 35, 45]
        z_map = np.full((H, W), 0.70, dtype=np.float64)

        dec = evaluate_contained_submask(
            mask_a=handle,
            mask_b=cabinet,
            surface_or_points=z_map,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=True,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec.keep)
        self.assertFalse(dec.suppressed_until_queried)

    def test_thin_4mm_plate_retained_while_flat_table_decal_rejected(self) -> None:
        self.assertLessEqual(vggt_height_service.OT["min_above"], 0.002)
        self.assertLessEqual(vggt_height_service.OT["min_relief"], 0.002)
        self.assertLessEqual(vggt_height_service.OT["above_frac"], 0.30)

        plate_ok, plate_reason, _ = should_retain_fixture_candidate(
            area_px=1800.0,
            image_hw=(256, 256),
            touches_image_border=False,
            touches_excluded_box=False,
            above_support_frac=0.35,
            query_intent=QueryIntent.MANIPULAND,
            explicit_label=False,
        )
        self.assertTrue(plate_ok, f"4.44mm plate should be retained, got reason={plate_reason!r}")
        self.assertIsNone(plate_reason)

        decal_ok, decal_reason, _ = should_retain_fixture_candidate(
            area_px=1800.0,
            image_hw=(256, 256),
            touches_image_border=False,
            touches_excluded_box=False,
            above_support_frac=0.10,
            query_intent=QueryIntent.MANIPULAND,
            explicit_label=False,
        )
        self.assertFalse(decal_ok)
        self.assertEqual(decal_reason, "not_above_support")


class TestC3Obs3dMaxObjects20(unittest.TestCase):
    def test_config_and_obs3d_request_default_max_objects_10_and_supports_override_20(self) -> None:
        cfg_default = Config()
        cfg_loaded = Config.load(environ={}, ignore_local=True)
        self.assertEqual(cfg_default.features.obs3d_max_objects, 10)
        self.assertEqual(cfg_loaded.features.obs3d_max_objects, 10)

        captured_reqs: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_reqs.append(body)
                objs = [
                    fake_object((0.2 + 0.01 * i, 0.0, 0.04), 0.08, 0.0, label=(100 + i, 120))
                    for i in range(15)
                ]
                resp = {
                    "status": "ok",
                    "version": "object-table-v5",
                    "support_z_m": body["support_z_m"],
                    "objects": objs[: body["max_objects"]],
                    "requested": [],
                    "omitted": max(0, len(objs) - body["max_objects"]),
                    "timing": {"total_s": 0.01},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_args):
                return None

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(tmp, IDENTITY)
                try:
                    scene = SceneStore(Path(tmp) / "scene", store.resolve_artifact, store.put_artifact)
                    bundle, _images = two_camera_observation(store)
                    scene.import_observation(bundle)
                    url = f"http://127.0.0.1:{srv.server_address[1]}"
                    feats = Config.from_dict(
                        {
                            "features": {
                                "external_perception": True,
                                "object_table_observe": True,
                                "scene3d_observe": False,
                                "persistent_object_tracking": False,
                                "vggt_endpoint": url,
                                "vggt_support_z_m": 0.0,
                            }
                        }
                    ).features
                    runtime = SimpleNamespace(
                        config=SimpleNamespace(features=feats),
                        features=feats,
                        store=store,
                        scene=scene,
                        image_settings=None,
                        identity=dict(IDENTITY),
                        embodiment=ARX_X5_PROFILE,
                    )
                    table, _overlay, _raw = obs3d._object_table(
                        runtime,
                        bundle["observation_id"],
                        5.0,
                        int(feats.obs3d_max_objects),
                        camera_id="cam_head",
                    )
                    self.assertEqual(len(captured_reqs), 1)
                    self.assertEqual(captured_reqs[0]["max_objects"], 10)
                    self.assertEqual(len(table["rows"]), 10)
                    # 显式覆写 obs3d_max_objects=20 时完整透传上限 20 并返回全部 15 行
                    table_20, _overlay_20, _raw_20 = obs3d._object_table(
                        runtime,
                        bundle["observation_id"],
                        5.0,
                        20,
                        camera_id="cam_head",
                    )
                    self.assertEqual(len(captured_reqs), 2)
                    self.assertEqual(captured_reqs[1]["max_objects"], 20)
                    self.assertEqual(len(table_20["rows"]), 15)
                finally:
                    store.close()
        finally:
            srv.shutdown()
            srv.server_close()


def _encode_rgb_b64(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _top_down_table_scene(
    h: int = 96,
    w: int = 128,
    *,
    support_z: float = 0.76,
    cam_z: float = 1.26,
    noise_m: float = 0.0,
    seed: int = 7,
):
    """Build a synthetic top-down camera, flat textured table depth, and intrinsics."""
    K = np.array([[140.0, 0.0, w / 2.0], [0.0, 140.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera X=right, Y=-world_y (image down), Z=-world_z (looking straight down)
    T = np.array(
        [
            [1.0, 0.0, 0.0, 0.40],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, cam_z],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    depth = np.full((h, w), cam_z - support_z, dtype=np.float32)
    if noise_m > 0.0:
        rng = np.random.default_rng(seed)
        depth = depth + rng.normal(0.0, noise_m, size=(h, w)).astype(np.float32)
    conf = np.full((h, w), 5.0, dtype=np.float32)
    img_rgb = np.full((h, w, 3), 185, dtype=np.uint8)
    return img_rgb, K, T, support_z, depth, conf


class TestTier3NoiseAdaptiveAndFixtureGatedSubmasks(unittest.TestCase):
    """Tier-3 generalization fixes: raw-sigma noise-adaptive thresholds, config plumbing, and fixture-gated 2D submasks."""

    def test_config_and_example_json_parity_for_tier3_features(self) -> None:
        cfg_default = Config()
        cfg_loaded = Config.load(environ={}, ignore_local=True)
        self.assertEqual(cfg_loaded.to_dict(), Config.from_dict({}).to_dict())

        repo_root = Path(__file__).resolve().parents[1]
        for rel in ("configs/ni-rua.json", "configs/ni-rua.example.json"):
            doc = json.loads((repo_root / rel).read_text(encoding="utf-8"))
            for key in (
                "obs3d_min_above_m",
                "obs3d_min_relief_m",
                "obs3d_relief_sigma_multiplier",
                "obs3d_above_support_frac",
                "obs3d_suppress_non_fixture_color_submasks",
                "obs3d_control_element_min_collar_step_m",
                "runtime_inactivity_timeout_s",
                "model_generation_inactivity_timeout_s",
                "opencode_output_limit_ceiling_tokens",
            ):
                self.assertIn(key, doc["features"], f"{rel} missing features.{key}")
                self.assertEqual(doc["features"][key], cfg_default.to_dict()["features"][key], f"{rel} mismatch on {key}")

    def test_noise_adaptive_thresholds_use_unfloored_raw_sigma_and_respect_params_override(self) -> None:
        H, W = 96, 128

        def _run_object_table(img_rgb, depth_m, conf, cand_masks, *, params=None):
            img_b64 = _encode_rgb_b64(img_rgb)
            # Clear caches inside mock block so parallel/subsequent tests stay isolated
            saved_cache = dict(vggt_height_service.CACHE)
            saved_mv = dict(vggt_height_service.MULTIVIEW_CACHE)
            vggt_height_service.CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.clear()

            def _fake_vggt(ims):
                arr = np.asarray(ims, dtype=np.float32)
                s = arr.shape[0]
                return {
                    "depth": np.repeat(depth_m[None, ...], s, axis=0)[None, ..., None],
                    "depth_conf": np.repeat(conf[None, ...], s, axis=0)[None, ...],
                }

            def _fake_sam_seg(_img_b64, _phrases, _cfg, _h, _w, _timeout=60.0):
                # Emulate auto_phrase="object" (1 phrase -> generic instances)
                out = [(m, 0, 0.92) for m in cand_masks]
                return out, [len(out)], {"total_s": 0.001}, None, [0.92 if out else None]

            try:
                with (
                    mock.patch.object(vggt_height_service, "VGGT", _fake_vggt),
                    mock.patch.object(vggt_height_service, "sam31_segment", _fake_sam_seg),
                    mock.patch.object(vggt_height_service, "sam31_points", lambda *_a, **_kw: []),
                ):
                    req = {
                        "image_b64": img_b64,
                        "K": K.tolist(),
                        "T_world_camera": T.tolist(),
                        "support_z_m": support_z,
                    }
                    if params is not None:
                        req["params"] = params
                    ans = vggt_height_service.object_table(req)
                    recs = [v["rec"] for v in vggt_height_service.CACHE.values() if isinstance(v, dict) and "rec" in v]
                    return ans, recs[0] if recs else None
            finally:
                vggt_height_service.CACHE.clear()
                vggt_height_service.CACHE.update(saved_cache)
                vggt_height_service.MULTIVIEW_CACHE.clear()
                vggt_height_service.MULTIVIEW_CACHE.update(saved_mv)

        # 1) Noiseless MuJoCo depth + 2.8mm thin plate:
        #    raw_sigma_fit_m (~0.0) keeps eff_min_relief at 0.002m (< 0.0028m) so the plate is RETAINED,
        #    whereas floored sigma_fit_m=0.002 * 1.75 = 0.0035m would have falsely killed it!
        img, K, T, support_z, depth_clean, conf = _top_down_table_scene(H, W, noise_m=0.0)
        plate = np.zeros((H, W), dtype=bool)
        plate[38:58, 54:74] = True
        depth_clean[plate] -= 0.0028
        img[plate] = [210, 60, 60]

        ans_clean, rec_clean = _run_object_table(img, depth_clean, conf, [plate])
        self.assertIsNotNone(rec_clean)
        self.assertLess(rec_clean["raw_sigma_fit_m"], 0.001)
        self.assertGreaterEqual(rec_clean["sigma_fit_m"], 0.002)
        self.assertEqual(len(ans_clean["objects"]), 1, f"expected 2.8mm plate retained in noiseless sim: {ans_clean}")

        # Explicit external params override rejects the same 2.8mm plate when min_above/min_relief are raised
        ans_override, _ = _run_object_table(
            img,
            depth_clean,
            conf,
            [plate],
            params={"min_above": 0.004, "min_relief": 0.004},
        )
        self.assertEqual(len(ans_override["objects"]), 0)

        # 2) Noisy VGGT depth (sigma ~ 3.2mm at 1.24m camera distance): 5mm local depth ripple must be REJECTED
        #    because eff_min_relief = max(0.002, 1.75 * raw_sigma_fit_m) ~ 5.5mm > 5.0mm
        img_n, K_n, T_n, support_z_n, depth_noisy, conf_n = _top_down_table_scene(
            H, W, cam_z=2.0, noise_m=0.004, seed=11
        )
        ripple = np.zeros((H, W), dtype=bool)
        ripple[38:58, 54:74] = True
        depth_noisy[ripple] = (2.0 - support_z_n) - 0.005
        # Run with updated K_n, T_n
        img_b64_n = _encode_rgb_b64(img_n)
        saved_cache_n = dict(vggt_height_service.CACHE)
        saved_mv_n = dict(vggt_height_service.MULTIVIEW_CACHE)
        vggt_height_service.CACHE.clear()
        vggt_height_service.MULTIVIEW_CACHE.clear()
        try:
            with (
                mock.patch.object(
                    vggt_height_service,
                    "VGGT",
                    lambda ims: {
                        "depth": np.repeat(depth_noisy[None, ...], np.asarray(ims).shape[0], axis=0)[None, ..., None],
                        "depth_conf": np.repeat(conf_n[None, ...], np.asarray(ims).shape[0], axis=0)[None, ...],
                    },
                ),
                mock.patch.object(
                    vggt_height_service,
                    "sam31_segment",
                    lambda *_a, **_kw: ([(ripple, 0, 0.92)], [1], {"total_s": 0.001}, None, [0.92]),
                ),
                mock.patch.object(vggt_height_service, "sam31_points", lambda *_a, **_kw: []),
            ):
                ans_noisy = vggt_height_service.object_table(
                    {
                        "image_b64": img_b64_n,
                        "K": K_n.tolist(),
                        "T_world_camera": T_n.tolist(),
                        "support_z_m": support_z_n,
                    }
                )
                recs_n = [v["rec"] for v in vggt_height_service.CACHE.values() if isinstance(v, dict) and "rec" in v]
                rec_noisy = recs_n[0] if recs_n else None
        finally:
            vggt_height_service.CACHE.clear()
            vggt_height_service.CACHE.update(saved_cache_n)
            vggt_height_service.MULTIVIEW_CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.update(saved_mv_n)
        self.assertIsNotNone(rec_noisy)
        self.assertGreater(rec_noisy["raw_sigma_fit_m"], 0.003)
        self.assertEqual(len(ans_noisy["objects"]), 0, f"expected 5mm ripple rejected under noisy depth: {ans_noisy}")

        # 3) cached_episode_scale / allow_no_table fallbacks MUST keep raw_sigma_fit_m=0.0 (eff_min_relief=0.002)
        #    while preserving sigma_fit_m=0.005 for downstream uncertainty calculations.
        with mock.patch.object(
            vggt_height_service,
            "fit_table",
            side_effect=ValueError("no_horizontal_support_plane"),
        ):
            rec_cached = vggt_height_service._reconstruct_from_depth(
                depth_clean, conf, K, T, support_z, 0.01, "native", cached_scale_hint=1.0
            )
            rec_unscaled = vggt_height_service._reconstruct_from_depth(
                depth_clean, conf, K, T, support_z, 0.01, "native", allow_no_table=True
            )
        self.assertEqual(rec_cached["scale_source"], "cached_episode_scale")
        self.assertEqual(rec_cached["raw_sigma_fit_m"], 0.0)
        self.assertEqual(rec_cached["sigma_fit_m"], 0.005)
        self.assertEqual(rec_unscaled["scale_source"], "unscaled_relative")
        self.assertEqual(rec_unscaled["raw_sigma_fit_m"], 0.0)
        self.assertEqual(rec_unscaled["sigma_fit_m"], 0.005)

        # Verify end-to-end object_table retains a 3mm plate under cached_scale fallback (no 8.75mm cutoff)
        plate_3mm = np.zeros((H, W), dtype=bool)
        plate_3mm[38:58, 54:74] = True
        depth_3mm = np.full((H, W), 1.26 - support_z, dtype=np.float32)
        depth_3mm[plate_3mm] -= 0.003
        img_3mm = img.copy()
        img_3mm[plate_3mm] = [220, 70, 50]
        with mock.patch.object(
            vggt_height_service,
            "fit_table",
            side_effect=ValueError("no_horizontal_support_plane"),
        ):
            rec_cached_3mm = vggt_height_service._reconstruct_from_depth(
                depth_3mm, conf, K, T, support_z, 0.01, "native", cached_scale_hint=1.0
            )
        self.assertEqual(rec_cached_3mm["scale_source"], "cached_episode_scale")
        self.assertEqual(rec_cached_3mm["raw_sigma_fit_m"], 0.0)
        self.assertEqual(rec_cached_3mm["sigma_fit_m"], 0.005)
        saved_cache_c = dict(vggt_height_service.CACHE)
        saved_mv_c = dict(vggt_height_service.MULTIVIEW_CACHE)
        try:
            vggt_height_service.CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.clear()
            with (
                mock.patch.object(
                    vggt_height_service,
                    "VGGT",
                    lambda ims: {
                        "depth": np.repeat(depth_3mm[None, ...], np.asarray(ims).shape[0], axis=0)[None, ..., None],
                        "depth_conf": np.repeat(conf[None, ...], np.asarray(ims).shape[0], axis=0)[None, ...],
                    },
                ),
                mock.patch.object(vggt_height_service, "_reconstruct_from_depth", return_value=rec_cached_3mm),
                mock.patch.object(
                    vggt_height_service,
                    "sam31_segment",
                    lambda *_a, **_kw: ([(plate_3mm, 0, 0.92)], [1], {"total_s": 0.001}, None, [0.92]),
                ),
                mock.patch.object(vggt_height_service, "sam31_points", lambda *_a, **_kw: []),
            ):
                ans_cached = vggt_height_service.object_table(
                    {
                        "image_b64": _encode_rgb_b64(img_3mm),
                        "K": K.tolist(),
                        "T_world_camera": T.tolist(),
                        "support_z_m": support_z,
                    }
                )
            self.assertEqual(len(ans_cached["objects"]), 1, f"3mm plate should survive cached fallback: {ans_cached}")
        finally:
            vggt_height_service.CACHE.clear()
            vggt_height_service.CACHE.update(saved_cache_c)
            vggt_height_service.MULTIVIEW_CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.update(saved_mv_c)

        # 4) Smooth 1.5 deg tilted monocular VGGT plane has global residual_p50_m > 5mm,
        #    but orthogonal plane noise stays ~0 so a 3mm central plate is still retained.
        img_t, K_t, T_t, support_z_t, _, conf_t = _top_down_table_scene(H, W, cam_z=2.0, noise_m=0.0)
        uu_t, _vv_t = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        slope = np.tan(np.radians(1.5))
        depth_tilt = ((2.0 - support_z_t) + slope * ((uu_t - W / 2.0) / K_t[0, 0] * 1.24)).astype(np.float32)
        depth_tilt[plate_3mm] -= 0.003
        img_t[plate_3mm] = [215, 65, 55]
        img_b64_t = _encode_rgb_b64(img_t)
        saved_cache_t = dict(vggt_height_service.CACHE)
        saved_mv_t = dict(vggt_height_service.MULTIVIEW_CACHE)
        try:
            vggt_height_service.CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.clear()
            with (
                mock.patch.object(
                    vggt_height_service,
                    "VGGT",
                    lambda ims: {
                        "depth": np.repeat(depth_tilt[None, ...], np.asarray(ims).shape[0], axis=0)[None, ..., None],
                        "depth_conf": np.repeat(conf_t[None, ...], np.asarray(ims).shape[0], axis=0)[None, ...],
                    },
                ),
                mock.patch.object(
                    vggt_height_service,
                    "sam31_segment",
                    lambda *_a, **_kw: ([(plate_3mm, 0, 0.92)], [1], {"total_s": 0.001}, None, [0.92]),
                ),
                mock.patch.object(vggt_height_service, "sam31_points", lambda *_a, **_kw: []),
            ):
                ans_tilt = vggt_height_service.object_table(
                    {
                        "image_b64": img_b64_t,
                        "K": K_t.tolist(),
                        "T_world_camera": T_t.tolist(),
                        "support_z_m": support_z_t,
                    }
                )
                recs_t = [v["rec"] for v in vggt_height_service.CACHE.values() if isinstance(v, dict) and "rec" in v]
                rec_tilt = recs_t[0] if recs_t else None
        finally:
            vggt_height_service.CACHE.clear()
            vggt_height_service.CACHE.update(saved_cache_t)
            vggt_height_service.MULTIVIEW_CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.update(saved_mv_t)
        self.assertIsNotNone(rec_tilt)
        self.assertGreater(rec_tilt["table"]["residual_p50_m"], 0.004)
        self.assertLess(rec_tilt["table"]["plane_residual_p50_m"], 0.0005)
        self.assertLess(rec_tilt["raw_sigma_fit_m"], 0.001)
        self.assertEqual(len(ans_tilt["objects"]), 1, f"3mm plate should survive 1.5deg VGGT plane tilt: {ans_tilt}")

    def test_obs3d_forwards_tier3_params_to_object_table_service(self) -> None:
        captured_reqs: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                captured_reqs.append(json.loads(self.rfile.read(length).decode("utf-8")))
                resp = {
                    "status": "ok",
                    "version": "object-table-v5",
                    "support_z_m": 0.0,
                    "objects": [],
                    "requested": [],
                    "omitted": 0,
                    "timing": {"total_s": 0.01},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *_args):
                return None

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(tmp, IDENTITY)
                try:
                    scene = SceneStore(Path(tmp) / "scene", store.resolve_artifact, store.put_artifact)
                    bundle, _images = two_camera_observation(store)
                    scene.import_observation(bundle)
                    feats = Config.from_dict(
                        {
                            "features": {
                                "external_perception": True,
                                "object_table_observe": True,
                                "scene3d_observe": False,
                                "persistent_object_tracking": False,
                                "vggt_endpoint": f"http://127.0.0.1:{srv.server_address[1]}",
                                "vggt_support_z_m": 0.0,
                                "obs3d_min_above_m": 0.006,
                                "obs3d_min_relief_m": 0.007,
                                "obs3d_relief_sigma_multiplier": 2.25,
                                "obs3d_above_support_frac": 0.42,
                                "obs3d_suppress_non_fixture_color_submasks": False,
                                "obs3d_control_element_min_collar_step_m": 0.0035,
                            }
                        }
                    ).features
                    runtime = SimpleNamespace(
                        config=SimpleNamespace(features=feats),
                        features=feats,
                        store=store,
                        scene=scene,
                        image_settings=None,
                        identity=dict(IDENTITY),
                        embodiment=ARX_X5_PROFILE,
                    )
                    obs3d._object_table(
                        runtime,
                        bundle["observation_id"],
                        5.0,
                        int(feats.obs3d_max_objects),
                        camera_id="cam_head",
                    )
                    params = captured_reqs[0]["params"]
                    self.assertAlmostEqual(params["min_above"], 0.006)
                    self.assertAlmostEqual(params["min_relief"], 0.007)
                    self.assertAlmostEqual(params["relief_sigma_multiplier"], 2.25)
                    self.assertAlmostEqual(params["above_frac"], 0.42)
                    self.assertFalse(params["suppress_non_fixture_color_submasks"])
                    self.assertAlmostEqual(params["control_element_min_collar_step_m"], 0.0035)
                finally:
                    store.close()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fixture_container_handle_unsuppressed_vs_movable_box_flush_patch_suppressed(self) -> None:
        H, W = 128, 128
        parent = np.zeros((H, W), dtype=bool)
        parent[20:108, 20:108] = True
        sub = np.zeros((H, W), dtype=bool)
        sub[58:70, 52:76] = True

        rgb = np.full((H, W, 3), 185, dtype=np.uint8)
        rgb[sub] = [25, 35, 50]
        z_flush = np.full((H, W), 0.90, dtype=np.float64)

        # 1a) Small non-fixture box (parent_is_fixture_or_panel=False) with flush 2D print: dropped cleanly
        dec_small_box = evaluate_contained_submask(
            mask_a=sub,
            mask_b=parent,
            surface_or_points=z_flush,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=False,
            parent_entity_role="manipuland",
            parent_touches_image_border=False,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertFalse(dec_small_box.keep)
        self.assertEqual(dec_small_box.reason, "flat_printed_or_part_of_parent")

        # 1b) Movable >=15cm container box (parent_is_fixture_or_panel=True in legacy heuristic,
        #     but parent_entity_role="manipuland", not touching border, flush collar_step_m < 0.0015):
        #     MUST stay suppressed until queried (never promoted as an unsuppressed handle!)
        dec_box_flush = evaluate_contained_submask(
            mask_a=sub,
            mask_b=parent,
            surface_or_points=z_flush,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=True,
            parent_entity_role="manipuland",
            parent_touches_image_border=False,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec_box_flush.keep)
        self.assertTrue(dec_box_flush.suppressed_until_queried)
        self.assertEqual(dec_box_flush.reason, "control_element_lab_contrast")

        # 2) Same flush dark handle on a fixture_container (or cabinet touching image border):
        #    MUST be unsuppressed immediately (suppressed_until_queried=False)
        dec_fixture = evaluate_contained_submask(
            mask_a=sub,
            mask_b=parent,
            surface_or_points=z_flush,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=True,
            parent_entity_role="fixture_container",
            parent_touches_image_border=False,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec_fixture.keep)
        self.assertFalse(dec_fixture.suppressed_until_queried)
        self.assertEqual(dec_fixture.reason, "control_element_lab_contrast")

        dec_border = evaluate_contained_submask(
            mask_a=sub,
            mask_b=parent,
            surface_or_points=z_flush,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=True,
            parent_entity_role="manipuland",
            parent_touches_image_border=True,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec_border.keep)
        self.assertFalse(dec_border.suppressed_until_queried)

        # 3) Movable container with physical relief step >= 0.0015m (4mm) OR suppress=False override: unsuppressed
        z_stepped = z_flush.copy()
        z_stepped[sub] = 0.904
        dec_stepped = evaluate_contained_submask(
            mask_a=sub,
            mask_b=parent,
            surface_or_points=z_stepped,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=True,
            parent_entity_role="manipuland",
            parent_touches_image_border=False,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec_stepped.keep)
        self.assertFalse(dec_stepped.suppressed_until_queried)

        dec_unsuppress_cfg = evaluate_contained_submask(
            mask_a=sub,
            mask_b=parent,
            surface_or_points=z_flush,
            img_rgb=rgb,
            sigma_z_m=0.002,
            parent_is_fixture_or_panel=True,
            parent_entity_role="manipuland",
            parent_touches_image_border=False,
            suppress_non_fixture_color_submasks=False,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec_unsuppress_cfg.keep)
        self.assertFalse(dec_unsuppress_cfg.suppressed_until_queried)

    def test_suppressed_submask_populates_suppressed_parts_without_bottom_z_keyerror(self) -> None:
        """端到端回归（classify_objects__g0__l0）：非夹具容器上的齐平高对比子掩码进入 suppressed_parts 时严禁触发 KeyError('bottom_z_m')。"""
        H, W = 96, 128
        # cam_z=1.76 -> 距桌面 1.0m，fx=140 -> 1px≈7.1mm，26x30px 盒体约 0.18m×0.21m（>=0.12m 且面积 6.3% < 8%，保持 manipuland）
        img, K, T, support_z, depth, conf = _top_down_table_scene(H, W, support_z=0.76, cam_z=1.76, noise_m=0.0)
        parent = np.zeros((H, W), dtype=bool)
        parent[34:60, 48:78] = True
        # 盒体顶面带轻微平滑二次凸起（中心高 4.5cm、边缘高 4.0cm）：子掩码满足 relief >= 2mm 通过初筛，但二次曲面项拟合后 collar_step ≈ 0 < 1.5mm
        yy, xx = np.mgrid[0:H, 0:W]
        dome_m = 0.045 - 0.00008 * ((yy - 47.0) ** 2 + (xx - 63.0) ** 2)
        depth[parent] -= np.clip(dome_m[parent], 0.035, 0.045).astype(np.float32)
        img[parent] = [200, 195, 185]

        # 盒体中心齐平高对比度色块（Delta E >= 10 -> 命中 suppressed_until_queried=True）
        sub = np.zeros((H, W), dtype=bool)
        sub[44:50, 59:67] = True
        img[sub] = [20, 25, 35]

        saved_cache = dict(vggt_height_service.CACHE)
        saved_mv = dict(vggt_height_service.MULTIVIEW_CACHE)
        vggt_height_service.CACHE.clear()
        vggt_height_service.MULTIVIEW_CACHE.clear()
        try:
            with (
                mock.patch.object(
                    vggt_height_service,
                    "VGGT",
                    lambda ims: {
                        "depth": np.repeat(depth[None, ...], np.asarray(ims).shape[0], axis=0)[None, ..., None],
                        "depth_conf": np.repeat(conf[None, ...], np.asarray(ims).shape[0], axis=0)[None, ...],
                    },
                ),
                mock.patch.object(
                    vggt_height_service,
                    "sam31_segment",
                    lambda *_a, **_kw: ([(parent, 0, 0.94), (sub, 0, 0.88)], [2], {"total_s": 0.001}, None, [0.94]),
                ),
                mock.patch.object(vggt_height_service, "sam31_points", lambda *_a, **_kw: []),
            ):
                ans = vggt_height_service.object_table(
                    {
                        "image_b64": _encode_rgb_b64(img),
                        "K": K.tolist(),
                        "T_world_camera": T.tolist(),
                        "support_z_m": support_z,
                    }
                )
        finally:
            vggt_height_service.CACHE.clear()
            vggt_height_service.CACHE.update(saved_cache)
            vggt_height_service.MULTIVIEW_CACHE.clear()
            vggt_height_service.MULTIVIEW_CACHE.update(saved_mv)

        self.assertEqual(ans["status"], "ok")
        self.assertEqual(len(ans["objects"]), 1)
        self.assertEqual(len(ans["suppressed_parts"]), 1)
        sp = ans["suppressed_parts"][0]
        self.assertTrue(sp["suppressed_until_queried"])
        self.assertEqual(sp["parent_entity_id"], ans["objects"][0]["track_id"])
        self.assertLessEqual(sp["bottom_z_m"], sp["top_z_m"])
        self.assertAlmostEqual(sp["centre_m"][2], (sp["top_z_m"] + sp["bottom_z_m"]) / 2.0, places=6)
        self.assertAlmostEqual(sp["top_z_m"], support_z + 0.045, delta=0.004)


if __name__ == "__main__":
    unittest.main()
