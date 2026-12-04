"""Pure-CPU unit tests for Shard W2-2:
Multi-Plane SupportSurfaceGraph, 4-Tier Scale & Depth Hierarchy, QueryIntent Parent-Part Hierarchy,
Curved-Can Quadratic Collar Step, De-X5-ified Overlays/Aperture, and Contract-Driven Sandbox s3.*."""
from __future__ import annotations

NI_RUA_TEST_TIER = "fast"

import base64
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from ni_rua.core.observation_policy import allows_metric_rgbd_perception
from ni_rua.core.specs.embodiment_spec import so3_geodesic_angle_rad
from ni_rua.core.specs.scene_spec import SupportSurface3D, SupportSurfaceGraph
from ni_rua.perception.depth import depth_geometry
from ni_rua.perception.depth_and_scale import (
    DepthAndScaleProvider,
    compute_mujoco_camera_extrinsics_opencv,
    to_core_support_surface_graph,
)
from ni_rua.perception.external import held_perception as hp
from ni_rua.perception.external import scene3d
from ni_rua.perception.external._embodiment_adapter import (
    measure_gripper_aperture_m,
    strip_held_object_prefix,
    tool_basis_from_profile_or_spec,
)
from ni_rua.perception.external.pointcloud_field import PointCloudSpatialField
from ni_rua.perception.external.virtual_field import VirtualSpatialField
from ni_rua.perception.external.wrist_progress_cache import _extract_gripper_apertures_m
from ni_rua.perception.intent_extraction import (
    QueryIntent,
    assess_roi_legibility_and_wrist_zoom,
    evaluate_contained_submask,
    infer_query_intent,
    quadratic_collar_step_m,
    shape_preserving_erode,
    should_retain_fixture_candidate,
)
from ni_rua.perception.overlays.pose_axis_overlay import draw_contact_jaw_crossbar
from ni_rua.perception.persistent_tracker_3d import PersistentTracker3D
from ni_rua.robot.model import embodiments
from ni_rua.runtime.actions import grasp_preview_3d, obstacle_registry
from services.vggt_height import support_surfaces as ss
from services.vggt_height import vggt_height_service as vhs


def _so101_profile():
    from ni_rua.robot.backends.so101.deployment import embodiment_profile, validate_deployment

    repo_root = Path(embodiments.__file__).resolve().parents[3]
    document = json.loads((repo_root / "configs" / "so101.example.json").read_text(encoding="utf-8"))
    document["gripper"]["empty_close_aperture_m"] = 0.0051
    return embodiment_profile(validate_deployment(document, base=repo_root / "configs"))


def _encode_png(rgb: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return bytes(buf)


class TestScaleDepthAndSupportSurfaceGraph(unittest.TestCase):
    """Tests 4-tier scale & depth hierarchy, neural cache decoupling, and abolition of floating_rescaled_to_table."""

    def test_observation_policy_allows_metric_rgbd_perception(self):
        self.assertTrue(allows_metric_rgbd_perception("rgbd_proprio_calibrated_v1"))
        self.assertFalse(allows_metric_rgbd_perception("rgb_proprio_calibrated_v1"))
        self.assertTrue(
            allows_metric_rgbd_perception(
                "rgb_proprio_calibrated_v1",
                camera={"calibration": {"has_metric_depth": True}},
            )
        )

    def test_vggt_neural_cache_key_decoupled_from_support_z_and_extrinsics(self):
        rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
        raw_png = _encode_png(rgb)
        K = np.array([[80.0, 0.0, 32.0], [0.0, 80.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T1 = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
        T2 = np.array([[1.0, 0.0, 0.0, 0.2], [0.0, -1.0, 0.0, 0.1], [0.0, 0.0, -1.0, 1.2], [0.0, 0.0, 0.0, 1.0]])
        calls = []

        def fake_batch(imgs):
            calls.append(len(imgs))
            d = np.full((64, 64), 1.0, dtype=np.float32)
            c = np.linspace(0.5, 0.95, 64 * 64, dtype=np.float32).reshape(64, 64)
            return [d for _ in imgs], [c for _ in imgs], "stub", 0.01

        orig_run = vhs._run_vggt_batch
        try:
            vhs.CACHE.clear()
            vhs._run_vggt_batch = fake_batch
            _, hit1, _ = vhs._entry_with_rec(raw_png, K, T1, support_z=0.0)
            _, hit2, _ = vhs._entry_with_rec(raw_png, K, T2, support_z=0.25)
            self.assertFalse(hit1)
            self.assertTrue(hit2)
            self.assertEqual(len(calls), 1)
            key = next(iter(vhs.CACHE.keys()))
            self.assertEqual(len(key), 2)
            for req_global in ("VGGT", "Q", "CLOCK", "CACHE", "H"):
                self.assertTrue(hasattr(vhs, req_global), req_global)
        finally:
            vhs._run_vggt_batch = orig_run
            vhs.CACHE.clear()

    def test_four_tier_depth_and_scale_hierarchy_and_mujoco_extrinsics(self):
        K = np.array([[200.0, 0.0, 64.0], [0.0, 200.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T_wc = compute_mujoco_camera_extrinsics_opencv(
            cam_xpos=[0.0, 0.0, 1.0],
            cam_xmat=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        )
        np.testing.assert_allclose(T_wc[:3, 2], [0.0, 0.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(T_wc[:3, 3], [0.0, 0.0, 1.0], atol=1e-12)

        provider = DepthAndScaleProvider()
        raw_depth = np.full((128, 128), 0.50, dtype=np.float64)

        # Tier 1: calibrated metric RGB-D
        metric = np.full((128, 128), 0.85, dtype=np.float64)
        res1 = provider.resolve(
            K=K,
            T_world_camera=T_wc,
            vggt_depth=raw_depth,
            metric_depth_m=metric,
            observation_profile="rgbd_proprio_calibrated_v1",
        )
        self.assertEqual(res1.scale_source, "calibrated_rgbd")
        self.assertAlmostEqual(float(res1.depth_z_m[32, 32]), 0.85, places=6)

        # Tier 2: multiview_fk_anchored affine (s=1.6, b=0.05) with silhouette border & outlier jump resilience
        yy, xx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
        d_vggt = 0.30 + 0.25 * (yy / 127.0)
        fk_depth = np.zeros((128, 128), dtype=np.float64)
        sil = np.zeros((128, 128), dtype=bool)
        sil[20:108, 30:98] = True
        fk_depth[sil] = 1.60 * d_vggt[sil] + 0.05
        # Inject boundary occlusion jumps & interior outliers
        fk_depth[20:26, 30:98] = 2.50
        fk_depth[50:53, 50:55] = 1.95
        res2 = provider.resolve(
            K=K,
            T_world_camera=T_wc,
            vggt_depth=d_vggt,
            vggt_conf=np.full((128, 128), 0.9),
            fk_depth_m=fk_depth,
            fk_silhouette_mask=sil,
            episode_id="ep_tier2",
        )
        self.assertEqual(res2.scale_source, "multiview_fk_anchored")
        self.assertAlmostEqual(res2.scale, 1.60, delta=0.02)
        self.assertAlmostEqual(res2.shift_m, 0.05, delta=0.015)

        # Tier 4 fallback: cached_episode_scale vs unscaled_relative when < 80 valid plane pixels exist
        sparse_conf = np.zeros((128, 128), dtype=np.float64)
        res4_cached = provider.resolve(
            K=K,
            T_world_camera=T_wc,
            vggt_depth=d_vggt,
            vggt_conf=sparse_conf,
            episode_id="ep_tier2",
        )
        self.assertEqual(res4_cached.scale_source, "cached_episode_scale")
        self.assertAlmostEqual(res4_cached.scale, res2.scale, places=6)

        res4_unscaled = provider.resolve(
            K=K,
            T_world_camera=T_wc,
            vggt_depth=d_vggt,
            vggt_conf=sparse_conf,
            episode_id="ep_fresh_unknown",
        )
        self.assertEqual(res4_unscaled.scale_source, "unscaled_relative")

    def test_multi_plane_support_surface_graph_with_tilted_wine_rack(self):
        rng = np.random.default_rng(42)
        # Build (64, 64, 3) world point map with 3 distinct planes:
        # 1) Main horizontal table at z = 0.00 m
        # 2) Elevated cabinet shelf at z = 0.28 m
        # 3) Tilted wine rack at 30 deg tilt (tilt <= 60 deg!)
        pts = np.zeros((64, 64, 3), dtype=np.float64)
        # Quadrant 1+2 (32x64 = 2048 px): main table z = 0.00 m
        xy_tab = rng.uniform([-0.35, -0.35], [0.35, 0.35], size=(32, 64, 2))
        pts[:32, :, :2] = xy_tab
        pts[:32, :, 2] = rng.normal(0.0, 0.0008, size=(32, 64))

        # Bottom-left (32x32 = 1024 px): elevated shelf z = 0.28 m
        xy_shelf = rng.uniform([0.05, 0.05], [0.30, 0.30], size=(32, 32, 2))
        pts[32:, :32, :2] = xy_shelf
        pts[32:, :32, 2] = rng.normal(0.28, 0.0008, size=(32, 32))

        # Bottom-right (32x32 = 1024 px): tilted wine rack (30 deg tilt)
        tilt_rad = math.radians(30.0)
        n_rack = np.array([-math.sin(tilt_rad), 0.0, math.cos(tilt_rad)], dtype=np.float64)
        xy_rack = rng.uniform([-0.30, 0.05], [-0.08, 0.28], size=(32, 32, 2))
        pts[32:, 32:, :2] = xy_rack
        pts[32:, 32:, 2] = (-(n_rack[0] * xy_rack[..., 0] - 0.12) / n_rack[2]) + rng.normal(0.0, 0.0008, size=(32, 32))

        cam_origin = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        true_scale = 1.25
        X1 = (pts - cam_origin[None, None, :]) / true_scale
        conf = np.full((64, 64), 0.90, dtype=np.float64)
        conf[0, :10] = 0.01  # ensure 10th percentile threshold < 0.90

        prior_table = SupportSurface3D(
            surface_id="main_table",
            kind="horizontal",
            origin_m=(0.0, 0.0, 0.0),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.4, -0.4), (0.4, -0.4), (0.4, 0.4), (-0.4, 0.4)),
        )
        ms = ss.solve_multi_surface_scale_and_graph(
            X1,
            conf,
            cam_origin,
            prior_support_surfaces=[prior_table],
            min_plane_pixels=80,
            max_planes=4,
        )
        self.assertTrue(ms["ok"])
        self.assertAlmostEqual(float(ms["scale"]), true_scale, delta=0.02)
        det_surfs = ms["surfaces"]
        self.assertGreaterEqual(len(det_surfs), 3)
        tilts = sorted(s.tilt_deg for s in det_surfs)
        self.assertLess(tilts[0], 2.0)
        self.assertTrue(any(25.0 <= t <= 35.0 for t in tilts), tilts)

        graph = to_core_support_surface_graph(det_surfs, scale_source="multi_surface_ransac")
        under_shelf = graph.local_support_under((0.18, 0.18, 0.31))
        self.assertIsNotNone(under_shelf)
        self.assertAlmostEqual(float(under_shelf.plane_z_at_xy(0.18, 0.18)), 0.28, delta=0.015)

        under_table_beneath_shelf = graph.local_support_under((0.18, 0.18, 0.05))
        self.assertIsNotNone(under_table_beneath_shelf)
        self.assertAlmostEqual(float(under_table_beneath_shelf.plane_z_at_xy(0.18, 0.18)), 0.0, delta=0.015)

    def test_elevated_shelf_bowl_never_stretched_to_table_while_12mm_noisy_cup_gets_non_destructive_snap(self):
        H, W = 128, 128
        K = np.array([[160.0, 0.0, 64.0], [0.0, 160.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 0.0, 1.0]])

        depth = np.full((H, W), 1.00, dtype=np.float32)
        conf = np.full((H, W), 0.90, dtype=np.float32)
        conf[0, :20] = 0.05

        # Object 1: Elevated bowl on a cabinet shelf at z = 0.25 m (25 cm above z=0 table!)
        shelf_mask = np.zeros((H, W), dtype=bool)
        shelf_mask[24:44, 24:44] = True
        depth[shelf_mask] = 0.75

        # Object 2: Tabletop cup floating +12 mm due to monocular depth bias (z = 0.012..0.062 m above z=0 table)
        cup_mask = np.zeros((H, W), dtype=bool)
        cup_mask[76:98, 76:98] = True
        ys_cup = np.linspace(0.062, 0.012, 22, dtype=np.float32)[:, None]
        depth[76:98, 76:98] = 1.0 - np.broadcast_to(ys_cup, (22, 22))

        rgb = np.full((H, W, 3), 180, dtype=np.uint8)
        rgb[shelf_mask] = [220, 60, 60]
        rgb[cup_mask] = [40, 120, 230]
        raw_png = _encode_png(rgb)

        orig_run, orig_sam = vhs._run_vggt_batch, vhs.sam31_segment
        try:
            vhs.CACHE.clear()
            vhs._run_vggt_batch = lambda imgs: ([depth.copy()], [conf.copy()], "stub", 0.01)
            vhs.sam31_segment = lambda b_in, phrases, cfg, h_i, w_i, t_s: (
                [(shelf_mask.copy(), 0, 0.95), (cup_mask.copy(), 1, 0.94)],
                [1, 1],
                {"total_s": 0.01},
                0.0,
                [0.95, 0.94],
            )
            out = vhs.object_table(
                dict(
                    image_b64=base64.b64encode(raw_png).decode("ascii"),
                    K=K.tolist(),
                    T_world_camera=T.tolist(),
                    support_z_m=0.0,
                    labels=["bowl", "cup"],
                    workspace_min_m=[-0.6, -0.6, -0.1],
                    workspace_max_m=[0.6, 0.6, 0.8],
                )
            )
        finally:
            vhs._run_vggt_batch, vhs.sam31_segment = orig_run, orig_sam
            vhs.CACHE.clear()

        self.assertEqual(out["status"], "ok")
        by_label = {o["label"]: o for o in out["objects"]}
        self.assertIn("bowl", by_label)
        self.assertIn("cup", by_label)

        bowl = by_label["bowl"]
        # CRITICAL INVARIANT: Elevated shelf bowl is NEVER stretched/pulled down to the z=0 table!
        self.assertGreater(bowl["centre_m"][2], 0.22)
        self.assertGreater(bowl["bottom_z_m"], 0.22)
        self.assertNotIn("floating_rescaled_to_table", bowl["flags"])
        self.assertIsNone(bowl["support_snapped_centre_m"])

        cup = by_label["cup"]
        self.assertNotIn("floating_rescaled_to_table", cup["flags"])
        self.assertGreater(cup["centre_m"][2], 0.025)
        self.assertIsNotNone(cup["support_snapped_centre_m"])
        self.assertGreater(cup["support_gap_m"], 0.010)
        self.assertLess(cup["support_gap_m"], 0.025)
        self.assertAlmostEqual(
            cup["support_snapped_centre_m"][2],
            cup["centre_m"][2] - cup["support_gap_m"],
            places=3,
        )


class TestQueryIntentErosionAndCollarStep(unittest.TestCase):
    """Tests QueryIntent routing, 0px erosion on 5x5px knobs at 256p, and curved soup-can label rejection."""

    def test_query_intent_inference_and_fixture_retention(self):
        self.assertEqual(infer_query_intent(labels=None), QueryIntent.MANIPULAND)
        self.assertEqual(infer_query_intent(labels=["cabinet", "wine rack"]), QueryIntent.FIXTURE_CONTAINER)
        self.assertEqual(infer_query_intent(labels=["stove knob"]), QueryIntent.ARTICULATED_PART)
        self.assertEqual(infer_query_intent(labels=None, explicit_intent="full_scene"), QueryIntent.FULL_SCENE)

        accepted, reason, role = should_retain_fixture_candidate(
            area_px=0.24 * 256 * 256,
            image_hw=(256, 256),
            touches_image_border=True,
            touches_excluded_box=False,
            above_support_frac=0.80,
            query_intent=QueryIntent.FIXTURE_CONTAINER,
            explicit_label=True,
        )
        self.assertTrue(accepted, reason)
        self.assertEqual(role, QueryIntent.FIXTURE_CONTAINER.value)

        accepted_bg, reason_bg, _ = should_retain_fixture_candidate(
            area_px=0.75 * 256 * 256,
            image_hw=(256, 256),
            touches_image_border=True,
            touches_excluded_box=False,
            above_support_frac=0.10,
            query_intent=QueryIntent.FULL_SCENE,
        )
        self.assertFalse(accepted_bg)
        self.assertEqual(reason_bg, "large")

    def test_shape_preserving_erosion_zero_pixels_on_5x5_knob_at_256p(self):
        knob = np.zeros((256, 256), dtype=bool)
        knob[120:125, 130:135] = True  # 5x5 = 25 px; 3x3 erosion leaves 9 px (9/25 = 0.36 < 0.60 -> 0 iterations!)
        eroded_knob, iters_knob = shape_preserving_erode(knob, fx=309.0)
        self.assertEqual(iters_knob, 0)
        self.assertEqual(int(eroded_knob.sum()), 25)
        np.testing.assert_array_equal(eroded_knob, knob)

        bowl = np.zeros((256, 256), dtype=bool)
        bowl[80:120, 80:120] = True
        eroded_bowl, iters_bowl = shape_preserving_erode(bowl, fx=309.0)
        self.assertEqual(iters_bowl, 1)
        self.assertEqual(int(eroded_bowl.sum()), 38 * 38)

    def test_cylindrical_soup_can_label_rejected_while_6mm_stove_knob_and_control_button_handled(self):
        H, W = 128, 128
        yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        # R = 3.3 cm cylindrical soup can (manipuland, NOT fixture/panel!)
        R = 0.033
        x_m = (xx - 64.0) * 0.001
        y_m = (yy - 64.0) * 0.001
        in_can = (np.abs(x_m) <= 0.030) & (np.abs(y_m) <= 0.045)
        depth_can = np.full((H, W), 0.55, dtype=np.float64)
        depth_can[in_can] = 0.50 - np.sqrt(np.maximum(0.0, R * R - x_m[in_can] ** 2))

        # Printed Tomato Soup graphic label spanning [-15mm, +15mm] on curved front (~3.6mm planar chord sagitta!)
        label_mask = (np.abs(x_m) <= 0.015) & (np.abs(y_m) <= 0.018)
        rgb_can = np.full((H, W, 3), 200, dtype=np.uint8)
        rgb_can[label_mask] = [215, 35, 35]

        q_info = quadratic_collar_step_m(label_mask, in_can, depth_can, collar_px=5)
        self.assertLess(float(q_info["step_m"]), 0.001)  # Quadratic collar fit cancels cylinder curvature to < 1mm!

        dec_can = evaluate_contained_submask(
            mask_a=label_mask,
            mask_b=in_can,
            surface_or_points=depth_can,
            img_rgb=rgb_can,
            sigma_z_m=0.001,
            parent_is_fixture_or_panel=False,
            query_intent=QueryIntent.MANIPULAND,
        )
        self.assertFalse(dec_can.keep, dec_can)

        # 5x5 px 6mm protruding stove knob on a flat stove panel at 256x256
        H2, W2 = 256, 256
        stove_mask = np.zeros((H2, W2), dtype=bool)
        stove_mask[80:180, 70:190] = True
        knob_mask = np.zeros((H2, W2), dtype=bool)
        knob_mask[120:125, 130:135] = True
        depth_stove = np.full((H2, W2), 0.60, dtype=np.float64)
        depth_stove[knob_mask] = 0.594  # 6 mm physical protrusion!
        rgb_stove = np.full((H2, W2, 3), 160, dtype=np.uint8)

        dec_knob = evaluate_contained_submask(
            mask_a=knob_mask,
            mask_b=stove_mask,
            surface_or_points=depth_stove,
            img_rgb=rgb_stove,
            sigma_z_m=0.001,
            parent_is_fixture_or_panel=True,
            query_intent=QueryIntent.MANIPULAND,
        )
        self.assertTrue(dec_knob.keep)
        self.assertFalse(dec_knob.suppressed_until_queried)
        self.assertEqual(dec_knob.reason, "quadratic_collar_step")

        # Flush colored push-button / drawer handle on fixture/panel -> visible immediately (not suppressed_until_queried)
        btn_mask = np.zeros((H2, W2), dtype=bool)
        btn_mask[140:148, 100:108] = True
        rgb_btn = np.full((H2, W2, 3), 180, dtype=np.uint8)
        rgb_btn[btn_mask] = [20, 200, 30]
        dec_btn_default = evaluate_contained_submask(
            mask_a=btn_mask,
            mask_b=stove_mask,
            surface_or_points=np.full((H2, W2), 0.60, dtype=np.float64),
            img_rgb=rgb_btn,
            sigma_z_m=0.001,
            parent_is_fixture_or_panel=True,
            query_intent=QueryIntent.MANIPULAND,
            has_explicit_labels=False,
        )
        self.assertTrue(dec_btn_default.keep)
        self.assertFalse(dec_btn_default.suppressed_until_queried)

        dec_btn_art = evaluate_contained_submask(
            mask_a=btn_mask,
            mask_b=stove_mask,
            surface_or_points=np.full((H2, W2), 0.60, dtype=np.float64),
            img_rgb=rgb_btn,
            sigma_z_m=0.001,
            parent_is_fixture_or_panel=True,
            query_intent=QueryIntent.ARTICULATED_PART,
            has_explicit_labels=True,
        )
        self.assertTrue(dec_btn_art.keep)
        self.assertFalse(dec_btn_art.suppressed_until_queried)

    def test_roi_legibility_and_persistent_tracker_3d(self):
        rgb = np.full((256, 256, 3), 150, dtype=np.uint8)
        leg = assess_roi_legibility_and_wrist_zoom(
            rgb,
            (100, 100, 105, 105),
            fx_px=309.0,
            estimated_depth_m=0.85,
            min_feature_size_m=0.008,
        )
        self.assertTrue(leg["nyquist_limited"])
        self.assertTrue(leg["recommend_wrist_approach"])
        self.assertEqual(leg["recommended_wrist_standoff_m"], [0.15, 0.20])

        tracker = PersistentTracker3D(planning_frame_id="franka_base")
        out1 = tracker.update(
            [
                {"id": "o1", "centre_m": [0.30, 0.0, 0.20], "entity_role": "fixture_container", "label": "stove"},
                {"id": "o2", "centre_m": [0.22, 0.05, 0.22], "entity_role": "articulated_part", "parent_entity_id": "o1", "label": "knob"},
            ],
            step=1,
        )
        self.assertEqual(len(out1), 2)
        knob_ent = next(e for e in out1 if e.label == "knob")
        self.assertEqual(knob_ent.parent_entity_id, "o1")

        # Next frame from moved wrist camera: raw detector assigns fresh IDs, tracker preserves persistent IDs & hierarchy!
        out2 = tracker.update(
            [
                {"id": "tmp_a", "centre_m": [0.302, 0.001, 0.201], "entity_role": "fixture_container", "label": "stove"},
                {"id": "tmp_b", "centre_m": [0.223, 0.049, 0.221], "entity_role": "articulated_part", "parent_entity_id": "tmp_a", "label": "knob"},
            ],
            step=2,
        )
        knob_ent2 = next(e for e in out2 if e.label == "knob")
        self.assertEqual(knob_ent2.entity_id, knob_ent.entity_id)
        self.assertEqual(knob_ent2.parent_entity_id, "o1")


class TestDecoupledApertureOverlaysAnd3DPreview(unittest.TestCase):
    """Tests Franka Panda [+0.04, -0.04] aperture, robot_mask, held_arm0_, crossbar, and 3D OBB grasp preview."""

    def test_franka_panda_opposite_sign_aperture_across_all_four_sites(self):
        panda = embodiments.LIBERO_FRANKA_PANDA_PROFILE
        arm_open = {
            "source_kind": "measurement",
            "joint_names": list(panda.arm_joint_names["arm0"]),
            "q_rad": [0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.78],
            "ee_pose": {
                "source_kind": "measurement",
                "frame_id": panda.frame_id,
                "tcp_config_id": panda.tcp_config_id,
                "position_m": [0.25, 0.0, 0.15],
                "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
            },
            "gripper": {
                "position_source_kind": "measurement",
                "position_m": [0.04, -0.04],
                "goal_normalized": 1.0,
            },
        }
        self.assertAlmostEqual(measure_gripper_aperture_m(arm_open, source=panda, arm="arm0"), 0.08, places=6)

        vf = VirtualSpatialField(robot_state={"arms": {"arm0": arm_open}}, profile=panda)
        self.assertAlmostEqual(vf.arm_apertures_m["arm0"], 0.08, places=6)

        ap_map = _extract_gripper_apertures_m({"arm0": arm_open}, profile_or_spec=panda)
        self.assertAlmostEqual(ap_map["arm0"], 0.08, places=6)

        cam_bundle = {"state": {"arms": {"arm0": arm_open}}}
        g_res = depth_geometry._gripper(cam_bundle, "arm0", profile=panda)
        self.assertIsNotNone(g_res)
        self.assertAlmostEqual(g_res[2], 0.08, places=6)

        arm_holding = dict(
            arm_open,
            gripper={"position_source_kind": "measurement", "position_m": [0.02, -0.02], "goal_normalized": 0.0},
        )
        body = hp.body_of(panda)
        self.assertIsNotNone(body)
        self.assertTrue(body.holding(panda, "arm0", arm_holding))
        meshes = body.meshes(SimpleNamespace(embodiment=panda))
        self.assertGreater(len(meshes), 5)

        from ni_rua.robot.embodiments.libero_franka_panda import profile as panda_mod

        poses = {"arm0": panda_mod.fk_all(None, arm_open["q_rad"], finger_q_m=(0.04, -0.04))}
        cam = {
            "K": [[300.0, 0.0, 128.0], [0.0, 300.0, 128.0], [0.0, 0.0, 1.0]],
            "T": [[1.0, 0.0, 0.0, 0.25], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.85], [0.0, 0.0, 0.0, 1.0]],
            "width": 256,
            "height": 256,
        }
        sil_mask = body.mask(cam, hp.posed_links(meshes, poses))
        self.assertEqual(sil_mask.shape, (256, 256))
        self.assertGreater(int(sil_mask.sum()), 100)

    def test_pointcloud_field_preserves_kdtree_across_held_arm0_prefix(self):
        panda = embodiments.LIBERO_FRANKA_PANDA_PROFILE
        self.assertEqual(strip_held_object_prefix("held_arm0_o1", ("arm0",)), "o1")

        rng = np.random.default_rng(7)
        pts_o1 = rng.uniform([-0.02, -0.02, 0.01], [0.02, 0.02, 0.06], size=(60, 3)) + np.array([0.25, 0.0, 0.0])
        cloud1 = {
            "xyz": pts_o1.astype(np.float32),
            "conf": np.full(60, 230, dtype=np.uint8),
            "obj_id": np.ones(60, dtype=np.int16),
            "table_z": 0.0,
        }
        table1 = {
            "columns": ["id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support", "quality"],
            "rows": [["o1", [0.25, 0.0, 0.035], 0.06, 0.01, 0.05, 0.05, 0.0, 90.0, "table", "ok"]],
            "table_z": 0.0,
        }
        rs1 = {
            "arms": {
                "arm0": {
                    "grasp_pose": {"position_m": [0.25, 0.0, 0.035], "angles_deg": [0.0, 0.0, 0.0]},
                    "gripper": {"position_m": [0.02, -0.02], "goal_normalized": 0.0},
                }
            }
        }
        pcf = PointCloudSpatialField(objects=table1, cloud=cloud1, table_z=0.0, robot_state=rs1, profile=panda)
        self.assertTrue(pcf.has_fine_geometry("o1"))

        table_held = dict(
            table1,
            rows=[["o1", [0.25, 0.0, 0.035], 0.06, 0.01, 0.05, 0.05, 0.0, 90.0, "held_arm0", "held_fk_depth"]],
        )
        pcf.update_from_observation(object_table=table_held, robot_state=rs1)

        rs2 = {
            "arms": {
                "arm0": {
                    "grasp_pose": {"position_m": [0.25, 0.0, 0.20], "angles_deg": [0.0, 0.0, 0.0]},
                    "gripper": {"position_m": [0.02, -0.02], "goal_normalized": 0.0},
                }
            }
        }
        pts_new = rng.uniform([-0.02, -0.02, 0.01], [0.02, 0.02, 0.05], size=(60, 3)) + np.array([0.35, 0.1, 0.0])
        cloud2 = {
            "xyz": pts_new.astype(np.float32),
            "conf": np.full(60, 230, dtype=np.uint8),
            "obj_id": np.ones(60, dtype=np.int16),
            "table_z": 0.0,
        }
        table2 = dict(
            table1,
            rows=[["o1", [0.35, 0.1, 0.03], 0.05, 0.01, 0.05, 0.05, 0.0, 90.0, "table", "ok"]],
        )
        pcf.update_from_observation(object_table=table2, robot_state=rs2, cloud=cloud2)
        self.assertIn("held_arm0_o1", pcf.objects)
        self.assertTrue(pcf.has_fine_geometry("held_arm0_o1"))

    def test_pose_axis_overlay_crossbar_uses_tool_basis_closing_axis(self):
        panda = embodiments.LIBERO_FRANKA_PANDA_PROFILE
        tb_panda = tool_basis_from_profile_or_spec(panda, arm="arm0")
        tb_x5 = tool_basis_from_profile_or_spec(embodiments.ARX_X5_PROFILE, arm="left")
        cam = {
            "K": np.array([[300.0, 0.0, 160.0], [0.0, 300.0, 120.0], [0.0, 0.0, 1.0]]),
            "D": np.zeros(5),
            "T": np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.8], [0.0, 0.0, 0.0, 1.0]]),
            "width": 320,
            "height": 240,
        }
        canvas = np.zeros((240, 320, 3), dtype=np.uint8)
        R_top_panda = tb_panda.top_down_rot_world_tcp()
        axis_panda = draw_contact_jaw_crossbar(
            canvas, cam, np.array([0.0, 0.0, 0.2]), R_top_panda, 320, 240, tool_basis=tb_panda
        )
        np.testing.assert_allclose(axis_panda, [-1.0, 0.0, 0.0], atol=1e-9)
        R_top_x5 = tb_x5.top_down_rot_world_tcp()
        axis_x5 = draw_contact_jaw_crossbar(
            canvas, cam, np.array([0.0, 0.0, 0.2]), R_top_x5, 320, 240, tool_basis=tb_x5
        )
        np.testing.assert_allclose(axis_x5, [-1.0, 0.0, 0.0], atol=1e-9)

    def test_3d_obb_matching_and_3d_distal_fingertip_clearance_and_obstacle_z_gating(self):
        panda = embodiments.LIBERO_FRANKA_PANDA_PROFILE
        table = {
            "columns": ["id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support", "quality"],
            "rows": [
                ["o_table", [0.30, 0.0, 0.03], 0.06, 0.00, 0.05, 0.05, 0.0, 90.0, "table", "ok"],
                ["o_shelf", [0.30, 0.0, 0.27], 0.30, 0.24, 0.05, 0.05, 0.0, 90.0, "shelf", "ok"],
            ],
            "table_z": 0.0,
            "support_surfaces": [
                {
                    "surface_id": "main_table",
                    "kind": "horizontal",
                    "origin_m": [0.0, 0.0, 0.0],
                    "normal_world": [0.0, 0.0, 1.0],
                    "axis_u_world": [1.0, 0.0, 0.0],
                    "axis_v_world": [0.0, 1.0, 0.0],
                    "polygon_uv_m": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
                },
                {
                    "surface_id": "upper_shelf",
                    "kind": "horizontal",
                    "origin_m": [0.30, 0.0, 0.24],
                    "normal_world": [0.0, 0.0, 1.0],
                    "axis_u_world": [1.0, 0.0, 0.0],
                    "axis_v_world": [0.0, 1.0, 0.0],
                    "polygon_uv_m": [[-0.20, -0.20], [0.20, -0.20], [0.20, 0.20], [-0.20, 0.20]],
                },
            ],
        }
        matched_shelf, _ = grasp_preview_3d._match_object_row(table, 0.30, 0.0, 0.08, gz=0.27)
        self.assertEqual(matched_shelf["id"], "o_shelf")
        matched_table, _ = grasp_preview_3d._match_object_row(table, 0.30, 0.0, 0.08, gz=0.03)
        self.assertEqual(matched_table["id"], "o_table")

        vf = VirtualSpatialField(objects=table, table_z=0.0, profile=panda)
        graph = SupportSurfaceGraph(
            surfaces=(
                SupportSurface3D(
                    surface_id="upper_shelf",
                    kind="horizontal",
                    origin_m=(0.30, 0.0, 0.24),
                    normal_world=(0.0, 0.0, 1.0),
                    axis_u_world=(1.0, 0.0, 0.0),
                    axis_v_world=(0.0, 1.0, 0.0),
                    polygon_uv_m=((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)),
                ),
            )
        )
        clr_horiz, min_tip_z, _ = grasp_preview_3d._distal_fingertip_support_clearance(
            [0.30, 0.0, 0.243],
            [90.0, 0.0, 0.0],
            vf=vf,
            fingertip_m=panda.gripper.fingertip_beyond_reference_m,
            jaw_width_m=0.06,
            fallback_support_z=0.24,
            support_graph=graph,
        )
        self.assertGreater(clr_horiz, 0.0)
        self.assertAlmostEqual(min_tip_z, 0.243, places=4)

        harness = SimpleNamespace(
            embodiment=embodiments.ARX_X5_PROFILE,
            identity={"run_id": "r1", "env_instance_id": "e1", "episode_id": "ep1", "env_generation": 1},
            _persistent_obstacles={
                "placed_mug": {
                    "id": "placed_mug",
                    "min_m": [0.27, -0.03, 0.00],
                    "max_m": [0.33, 0.03, 0.07],
                    "margin_m": 0.01,
                    "evidence": "placed",
                }
            },
            _persistent_obstacles_identity={"run_id": "r1", "env_instance_id": "e1", "episode_id": "ep1", "env_generation": 1},
        )
        merged_upper = obstacle_registry.merge_and_persist_obstacles(
            harness,
            {"stages": [{"id": "s1", "kind": "move", "arm": "left", "grasp_position_m": [0.30, 0.0, 0.27]}]},
            object_table=table,
        )
        obs_ids = [b["id"] for b in merged_upper.get("obstacles", [])]
        self.assertIn("placed_mug", obs_ids)


class TestSandboxContractSubprocessGate4(unittest.TestCase):
    """Gate 4: Staged _embodiment_contract.json (0o444 + SHA-256) + subprocess os.chdir('/') FK round-trip."""

    def test_subprocess_s3_geodesic_fk_roundtrip_and_tamper_guard_across_all_embodiments(self):
        profiles = [
            embodiments.ARX_X5_PROFILE,
            embodiments.LIBERO_FRANKA_PANDA_PROFILE,
            _so101_profile(),
        ]
        test_angles = [
            (0.0, 0.0, 0.0),
            (25.0, -35.0, 60.0),
            (-110.0, 42.0, -135.0),
            (0.0, 90.0, 0.0),    # Gimbal singularity: horizontal side grasp +90 deg
            (35.0, -90.0, 0.0),  # Gimbal singularity: horizontal side grasp -90 deg
        ]

        tmp_root = "/dev/shm/eai_tmp" if Path("/dev/shm/eai_tmp").is_dir() else None
        for prof in profiles:
            with self.subTest(robot_model_id=prof.robot_model_id):
                with tempfile.TemporaryDirectory(dir=tmp_root, prefix="w2_2_sbx_") as ws_str:
                    ws = Path(ws_str)
                    copied = scene3d.copy_workspace_modules(["scene3d_helpers.py"], ws, profile=prof)
                    self.assertTrue(copied)

                    contract_file = ws / "_embodiment_contract.json"
                    self.assertTrue(contract_file.is_file())
                    mode = stat.S_IMODE(contract_file.stat().st_mode)
                    self.assertEqual(mode, 0o444)

                    raw_doc = json.loads(contract_file.read_text(encoding="utf-8"))
                    expected_sha = raw_doc["contract_sha256"]
                    scene3d.verify_sandbox_contract_integrity(ws, expected_sha)

                    arm0 = prof.arms[0]
                    tb_host = tool_basis_from_profile_or_spec(prof, arm=arm0)

                    clean_env = dict(os.environ)
                    clean_paths = [
                        p
                        for p in sys.path
                        if p and "eai_wt_" not in p and "NI-RUA" not in p
                    ]
                    clean_env["PYTHONPATH"] = os.pathsep.join([str(ws), *clean_paths])

                    child_code = f"""
import json, os, sys
import pose_math as pm
import field_ops as fo
import scene3d_helpers as s3

os.chdir(os.sep)

assert pm.LOADED_FROM_STAGED_CONTRACT is True
assert pm.ROBOT_MODEL_ID == {prof.robot_model_id!r}
assert list(pm.ARM_IDS) == {list(prof.arms)!r}

arm = pm.ARM_IDS[0]
samples = {test_angles!r}
results = []
for p_deg, r_deg, y_deg in samples:
    p_contact = [0.22, -0.11, 0.34]
    q_wxyz = pm.angles_deg_to_quat_wxyz(p_deg, r_deg, y_deg, arm=arm)
    p_tcp = pm.tcp_position_from_contact_point(p_contact, q_wxyz, arm=arm)
    rec_contact = pm.contact_point_from_tcp_pose(p_tcp, q_wxyz, arm=arm)
    rec_angles = pm.quat_wxyz_to_angles_deg(q_wxyz, arm=arm)
    q_roundtrip = pm.angles_deg_to_quat_wxyz(*rec_angles, arm=arm)
    gf = pm.gripper_frame(p_contact, [p_deg, r_deg, y_deg], arm=arm)
    results.append({{
        "q_wxyz": [float(v) for v in q_wxyz],
        "q_roundtrip": [float(v) for v in q_roundtrip],
        "p_tcp": [float(v) for v in p_tcp],
        "rec_contact": [float(v) for v in rec_contact],
        "flange_gf": [float(v) for v in gf["flange_position_m"]],
    }})

reg = s3.align_feature_to_target(
    [0.20, -0.10, 0.30],
    [0.0, 0.0, 0.0],
    [0.24, -0.10, 0.28],
    [1.0, 0.0, 0.0],
    [0.28, 0.05, 0.36],
    [0.0, 1.0, 0.0],
)
screw = s3.se3_screw(([0.20, -0.10, 0.30], [0.0, 0.0, 0.0]), axis=[0.0, 0.0, 1.0], angle_rad=0.5, n_steps=2)
stage = fo._build_stage_move_dict(stage_id="m1", arm=arm, grasp_pos_m=reg["target_pos_m"], angles_deg=reg["target_angles_deg"])
print(json.dumps({{"samples": results, "reg": reg, "screw_len": len(screw), "stage_arm": stage["arm"]}}))
"""
                    proc = subprocess.run(
                        [sys.executable, "-c", child_code],
                        env=clean_env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, msg=f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}")
                    payload = json.loads(proc.stdout.strip().splitlines()[-1])

                    scene3d.verify_sandbox_contract_integrity(ws, expected_sha)

                    self.assertEqual(payload["screw_len"], 2)
                    self.assertEqual(payload["stage_arm"], arm0)
                    self.assertLess(payload["reg"]["feature_pos_err_m"], 1e-4)
                    self.assertLess(payload["reg"]["feature_axis_err_deg"], 0.05)

                    reg = payload["reg"]
                    q_reg_host = tb_host.angles_deg_to_quat_wxyz(*reg["target_angles_deg"])
                    p_tcp_reg_host = tb_host.tcp_position_from_contact_point(reg["target_pos_m"], q_reg_host)
                    self.assertLess(float(np.linalg.norm(np.asarray(reg["flange_position_m"]) - p_tcp_reg_host)), 1e-4)

                    for (p_deg, r_deg, y_deg), item in zip(test_angles, payload["samples"]):
                        q_host = tb_host.angles_deg_to_quat_wxyz(p_deg, r_deg, y_deg)
                        p_tcp_host = tb_host.tcp_position_from_contact_point([0.22, -0.11, 0.34], q_host)

                        pos_err = float(np.linalg.norm(np.asarray(item["p_tcp"]) - p_tcp_host))
                        gf_err = float(np.linalg.norm(np.asarray(item["flange_gf"]) - p_tcp_host))
                        rt_pos_err = float(np.linalg.norm(np.asarray(item["rec_contact"]) - np.array([0.22, -0.11, 0.34])))
                        self.assertLess(pos_err, 1e-4)
                        self.assertLess(gf_err, 1e-4)
                        self.assertLess(rt_pos_err, 1e-4)

                        ang_err_deg = math.degrees(so3_geodesic_angle_rad(item["q_wxyz"], q_host))
                        rt_ang_err_deg = math.degrees(so3_geodesic_angle_rad(item["q_roundtrip"], q_host))
                        self.assertLess(ang_err_deg, 0.05)
                        self.assertLess(rt_ang_err_deg, 0.05)

                    os.chmod(contract_file, 0o644)
                    tampered = dict(raw_doc, max_simultaneous_chains=99)
                    contract_file.write_text(json.dumps(tampered), encoding="utf-8")
                    os.chmod(contract_file, 0o444)
                    with self.assertRaises(ValueError):
                        scene3d.verify_sandbox_contract_integrity(ws, expected_sha)
                    bad_proc = subprocess.run(
                        [sys.executable, "-c", "import pose_math"],
                        env=clean_env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    self.assertNotEqual(bad_proc.returncode, 0)
                    self.assertIn("sandbox_contract_sha256_mismatch", bad_proc.stderr)

    def test_staged_kinematics_place_every_joint_and_reach_host_fk_poses_on_so101(self):
        # so101/physical.json lists joint axes and limits without origins; staging it made the sandbox chain put every
        # joint at its parent's origin, so check_reachability reported ik_unconverged for poses the arm reaches.
        from ni_rua.core.embodiment import get_embodiment_spec
        from ni_rua.robot.model.kinematics import fk_manifest
        from ni_rua.robot.model.universal_pinocchio import load_urdf_bundle
        from scipy.spatial.transform import Rotation

        tmp_root = "/dev/shm/eai_tmp" if Path("/dev/shm/eai_tmp").is_dir() else None
        for prof in (embodiments.ARX_X5_PROFILE, embodiments.LIBERO_FRANKA_PANDA_PROFILE, _so101_profile()):
            with self.subTest(robot_model_id=prof.robot_model_id):
                ws = Path(self.enterContext(tempfile.TemporaryDirectory(dir=tmp_root, prefix="kin_stage_")))
                scene3d.copy_workspace_modules(["scene3d_helpers.py"], ws, profile=prof)
                joints = json.loads((ws / "_kinematics.json").read_text(encoding="utf-8"))["joints"]
                self.assertTrue(joints)
                self.assertTrue(all("origin" in j or "T_parent_joint" in j for j in joints), joints)

        spec = get_embodiment_spec("so101")
        chain = spec.chain("right")
        _, manifest, _ = load_urdf_bundle(spec.robot_model_id, spec.urdf_package_dir, spec.urdf_archive_member)
        configurations = ([0.2, 0.4, 0.3, 1.0, 0.1], [-0.5, 0.9, -0.2, -1.1, 1.5], [0.0, 0.0, 0.0, 0.0, 0.0])
        poses = []
        for q in configurations:
            tcp = fk_manifest(manifest, dict(zip(chain.arm_joint_names, q)), require_source_kind=False)[
                chain.end_effector.tool_basis.tcp_link]
            poses.append(([float(v) for v in tcp[:3, 3]], [float(v) for v in Rotation.from_matrix(tcp[:3, :3]).as_quat()]))
        ws = Path(self.enterContext(tempfile.TemporaryDirectory(dir=tmp_root, prefix="kin_reach_")))
        scene3d.copy_workspace_modules(["scene3d_helpers.py"], ws, profile=_so101_profile())
        child_code = f"""
import json, os
import scene3d_helpers as s3
os.chdir(os.sep)
print(json.dumps([s3.check_reachability("right", p, quaternion_xyzw=q, pose_kind="flange") for p, q in {poses!r}]))
"""
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ws), *[p for p in sys.path if p and "NI-RUA" not in p]]))
        proc = subprocess.run([sys.executable, "-c", child_code], env=env, capture_output=True, text=True, timeout=60,
                              check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for q, report in zip(configurations, json.loads(proc.stdout.strip().splitlines()[-1])):
            self.assertTrue(report["reachable"], report)
            self.assertLess(report["pos_err_m"], 1e-3)
            self.assertLess(report["rot_err_rad"], 1e-2)

    def test_so101_sandbox_prefilter_agrees_with_backend_reach_and_reports_single_arm_facts(self):
        # The sandbox prefilter of a 5-DoF arm judges the caller's tolerances (no hidden 0.38 rad floor), reads robot_action
        # grasp_centre_m moves, and so gives the backend's own reach verdict; one arm means no jaw twin and no handoff.
        import copy
        from support.embodiment_golden import compile_harness

        root = self.enterContext(tempfile.TemporaryDirectory())
        harness = compile_harness("so101", root)
        self.addCleanup(harness.robot.close)
        self.addCleanup(harness.store.close)
        yaws = (0, 45, 90, 180)
        moves = [dict(id=f"c{yaw}", kind="move", arm="right", grasp_centre_m=[0.23, 0.0, 0.03], object_width_m=0.03,
                      fixed_jaw_yaw_deg=yaw) for yaw in yaws]
        reach = harness.invoke("robot_action", {"mode": "reach", "observation_id": harness.latest["observation_id"],
                                                "stages": moves}, {"tool_call_id": "reach_jaw"}, role="actor")
        backend = reach.data["stage_results"]
        home_state = harness.geometry.store.resolve_json(harness.latest["robot_state_ref"])
        moved_state = copy.deepcopy(home_state)
        moved_state["arms"]["right"]["q_rad"] = [0.4, -0.6, 0.9, 0.6, 0.5, -0.17]

        tmp_root = "/dev/shm/eai_tmp" if Path("/dev/shm/eai_tmp").is_dir() else None
        ws = Path(self.enterContext(tempfile.TemporaryDirectory(dir=tmp_root, prefix="so101_pf_")))
        scene3d.copy_workspace_modules(["scene3d_helpers.py"], ws, profile=_so101_profile())
        child_code = f"""
import json, os
import scene3d_helpers as s3
os.chdir(os.sep)
moves, home, moved = {moves!r}, {home_state!r}, {moved_state!r}
out = dict(single=[s3.prefilter_stages([m], rot_tol_rad=0.15)["stage_reports"][0] for m in moves])
out["free_roll"] = s3.prefilter_stages([moves[0]], roll_tol_rad=3.2)["stage_reports"][0]
try:
    s3.jaw_symmetric_angles_deg([0.0, 0.0, 30.0])
except ValueError as exc:
    out["twin_error"] = str(exc)
route = s3.check_source_to_dest([0.2, 0.0, 0.03], [0.0, 0.0, 90.0], [0.22, 0.05, 0.03], [0.0, 0.0, 90.0])
out["route"] = dict(arms=sorted(route["arms"]), recommended_arm=route["recommended_arm"], requires_handoff=route["requires_handoff"])
ret = s3.plan_joint_safe_return(home, moved)
out["ret"] = dict(valid=ret["valid"], ids=[st["id"] for st in ret["stages"]], terminal=ret["prefilter_report"]["terminal_joint_q_rad"])
out["screw"] = s3.se3_screw(([0.20, 0.0, 0.08], [0, 0, 90]), axis=[0, 0, 1], angle_rad=1.2, n_steps=3, arm="right")
out["screw_plain"] = s3.se3_screw(([0.20, 0.0, 0.08], [0, 0, 90]), axis=[0, 0, 1], angle_rad=1.2, n_steps=3)
held = ([0.2, 0.0, 0.10], [0, 0, 90], [0.2, 0.0, 0.05], [0, 0, -1])
upright = s3.align_feature_to_target(*held, [0.22, 0.03, 0.04], [0.0, 0.0, -1.0], arm="right")
rolls = upright["reachable_roll_about_target_axis_deg"]
out["upright"] = dict(rolls=rolls, picked=s3.align_feature_to_target(*held, [0.22, 0.03, 0.04], [0.0, 0.0, -1.0],
                      roll_about_target_axis_deg=rolls[-1], arm="right")["reachability"])
out["tilted"] = s3.align_feature_to_target(*held, [0.24, 0.05, 0.04], [0.3, 0.0, -0.95], arm="right")
out["plain"] = sorted(s3.align_feature_to_target(*held, [0.22, 0.03, 0.04], [0.0, 0.0, -1.0]))
print(json.dumps(out))
"""
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ws), *[p for p in sys.path if p and "NI-RUA" not in p]]))
        proc = subprocess.run([sys.executable, "-c", child_code], env=env, capture_output=True, text=True, timeout=120,
                              check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])

        for yaw, report in zip(yaws, out["single"]):
            with self.subTest(fixed_jaw_yaw_deg=yaw):
                self.assertEqual(report["valid"], backend[f"c{yaw}"]["ok"], (report, backend[f"c{yaw}"]))
                converted = backend[f"c{yaw}"]["grasp_centre"]
                np.testing.assert_allclose(report["tcp_target"]["position_m"], converted["tcp_target_position_m"], atol=1e-4)
                self.assertGreater(abs(float(np.dot(report["tcp_target"]["quaternion_xyzw"],
                                                    converted["tcp_target_quaternion_xyzw"]))), 1.0 - 1e-6)
                self.assertEqual(report["effective_tolerances"], {"pos_tol_m": 0.002, "rot_tol_rad": 0.15})
                self.assertIsNone(report["self_clearance_m"])
        unreachable = out["single"][0]  # yaw 0: the wrist_roll it needs is past its limit
        self.assertFalse(backend["c0"]["ok"])
        self.assertEqual(unreachable["reason"], "orientation_out_of_tolerance")
        self.assertLess(unreachable["approach_err_rad"], 0.01)
        self.assertAlmostEqual(unreachable["roll_err_rad"], unreachable["rot_err_rad"], places=3)
        self.assertTrue(out["free_roll"]["valid"], out["free_roll"])
        self.assertEqual(out["free_roll"]["effective_tolerances"],
                         {"pos_tol_m": 0.002, "approach_tol_rad": 0.02, "roll_tol_rad": 3.2})
        self.assertTrue(out["twin_error"].startswith("jaw_has_no_180deg_twin:"), out["twin_error"])
        self.assertEqual(out["route"], {"arms": ["right"], "recommended_arm": "right", "requires_handoff": False})
        self.assertTrue(out["ret"]["valid"], out["ret"])
        self.assertEqual(out["ret"]["ids"], ["return_home_right"])
        np.testing.assert_allclose(out["ret"]["terminal"]["right"], home_state["arms"]["right"]["q_rad"][:5], atol=1e-3)
        # Pure-geometry helpers answer reachability only when an arm is named; the roll about a target axis is then the
        # model's to pick from the reachable values (the needed wrist_roll is past its limit near 90 deg).
        self.assertTrue(all(wp["reachability"]["reachable"] for wp in out["screw"]), out["screw"])
        self.assertFalse(any("reachability" in wp for wp in out["screw_plain"]))
        self.assertTrue(out["upright"]["rolls"])
        self.assertNotIn(90.0, out["upright"]["rolls"])
        self.assertTrue(out["upright"]["picked"]["reachable"], out["upright"])
        self.assertEqual(out["tilted"]["reachable_roll_about_target_axis_deg"], [])
        closest = out["tilted"]["closest_roll_about_target_axis"]["reachability"]
        self.assertEqual(closest["reason"], "orientation_out_of_tolerance")
        self.assertGreater(closest["approach_err_rad"], 0.02)  # the tilt leaves the plane the arm can swing its wrist in
        self.assertFalse({"reachability", "reachable_roll_about_target_axis_deg"} & set(out["plain"]))

    def test_copy_workspace_modules_honours_explicit_resolved_run_contract_sha256(self):
        from ni_rua.core.specs.controller_spec import ControllerCapabilities
        from ni_rua.core.specs.embodiment_spec import EmbodimentSpec, EndEffectorSpec, KinematicChainSpec, ToolFrameBasis
        from ni_rua.core.specs.run_contract import BackendExecutionSpec, IkCapabilitySpec, load_sandbox_contract_dict, resolve_run_contract
        from ni_rua.core.specs.scene_spec import SceneArenaManifest

        tb = ToolFrameBasis(
            tcp_link="gripper_frame_link",
            tcp_config_id="rotary-tcp-v1",
            approach_axis_local=(0.0, 0.0, 1.0),
            closing_axis_local=(-1.0, 0.0, 0.0),
            rotational_symmetry_order=1,
            grasp_point_offset_m=0.0,
        )
        ee = EndEffectorSpec(
            ee_id="right_jaw",
            kind="rotary_linkage_jaw",
            tool_basis=tb,
            actuator_joint_names=("gripper",),
            grasp_reference_mode="asymmetric_fixed_jaw",
            empty_close_aperture_m=None,
            full_open_aperture_m=0.068,
        )
        chain = KinematicChainSpec(
            chain_id="right",
            arm_joint_names=("j1", "j2", "j3", "j4", "j5"),
            continuous_roll_joint_indices=(),
            home_q_rad=(0.0,) * 5,
            joint_lower_rad=(-3.14,) * 5,
            joint_upper_rad=(3.14,) * 5,
            velocity_limit_rad_s=(2.0,) * 5,
            end_effector=ee,
            collision_links=("base_link", "gripper_frame_link"),
        )
        emb = EmbodimentSpec(
            robot_model_id="custom-rotary-arm",
            display_name="Custom Rotary Arm",
            urdf_package_dir="",
            urdf_archive_member="arm.urdf",
            base_mobility="fixed",
            chains=(chain,),
            max_simultaneous_chains=1,
            pose_input_forms=frozenset({"tcp_quaternion", "jaw_grasp_centre"}),
            speed_scale_bounds=(0.2, 2.0, 1.0),
            gripper_speed_scale_bounds=(0.2, 2.0, 1.0),
            tolerance_presets=(("normal", (0.01, 0.1, None)),),
            default_tolerance_preset="normal",
            max_position_tolerance_m=0.05,
            max_orientation_tolerance_rad=1.57,
            stall_guard_presets_m=(("off", None),),
            tracking_divergence_range_m=(0.02, 0.10),
            default_motion_thresholds=(("target_exemption_radius_m", 0.05),),
        )
        ctrl = ControllerCapabilities(
            control_mode="joint_position",
            execution_semantics="direct_joint_servo",
            supports_variable_stiffness=False,
            nominal_translational_kp_n_per_m=None,
            max_step_pos_delta_m=None,
            max_step_ori_delta_rad=None,
            has_gravity_sag=True,
            native_action_hz=30.0,
        )
        backend = BackendExecutionSpec(
            environment_id="custom-bench",
            display_name="Custom Bench",
            controller=ctrl,
            ik_capabilities=IkCapabilitySpec(
                solver_kind="pinocchio_pink_dls",
                supports_jaw_symmetry=False,
                supports_approach_tilt=True,
                reach_pose_forms=frozenset({"tcp_quaternion"}),
            ),
            supported_modes=("preview", "execute", "reach"),
            implemented_batch_fields=frozenset(),
            implemented_stage_fields=frozenset(),
            emitted_receipt_fields=frozenset(),
        )
        scene = SceneArenaManifest(
            environment_id="custom-bench",
            display_name="Custom Bench",
            planning_frame_id="bench_base",
            workspace_min_m=(-0.5, -0.5, -0.05),
            workspace_max_m=(0.5, 0.5, 0.60),
            prior_support_surfaces=(),
            cameras={},
            clock="real_time",
            control_hz=30.0,
            step_domain="wall_tick",
            per_request_step_limit=None,
            episode_horizon_steps=None,
        )
        rc = resolve_run_contract(embodiment=emb, backend=backend, scene=scene)
        tmp_root = "/dev/shm/eai_tmp" if Path("/dev/shm/eai_tmp").is_dir() else None
        with tempfile.TemporaryDirectory(dir=tmp_root, prefix="w2_2_rc_") as ws_str:
            ws = Path(ws_str)
            copied = scene3d.copy_workspace_modules(["scene3d_helpers.py"], ws, profile=_so101_profile(), contract=rc)
            self.assertTrue(copied)
            loaded = load_sandbox_contract_dict(ws / "_embodiment_contract.json")
            self.assertEqual(loaded["contract_sha256"], rc.sandbox_contract_sha256)
            self.assertEqual(loaded, rc.to_sandbox_contract_dict())

        panda_prof = embodiments.LIBERO_FRANKA_PANDA_PROFILE
        eff_prof, supports_ndof_ik, panda_kin = scene3d._ik_staging(panda_prof)
        self.assertEqual(eff_prof, panda_prof)
        self.assertTrue(supports_ndof_ik)
        self.assertIsNotNone(panda_kin)
        eff_emb, supports_6r_rc, _ = scene3d._ik_staging(contract=rc)
        self.assertEqual(eff_emb, rc.embodiment)
        self.assertFalse(supports_6r_rc)

    def test_prior_support_surfaces_effective_support_z_and_full_residual_fk_mad(self):
        from ni_rua.core.config import Config
        from ni_rua.perception.external.object_table import (
            camera_prior_support_surfaces,
            effective_support_z_m,
        )

        panda_prof = embodiments.LIBERO_FRANKA_PANDA_PROFILE
        features_prof = Config().features
        cam_priors = {
            "prior_support_surfaces": [
                {"surface_id": "tilted_rack", "origin_m": [0.2, 0.0, 0.25], "normal_world": [0.6, 0.0, 0.8]},
                {"surface_id": "table", "origin_m": [0.0, 0.0, -0.012], "normal_world": [0.0, 0.0, 1.0]},
            ]
        }
        self.assertAlmostEqual(effective_support_z_m(features_prof, cam_priors, panda_prof), -0.012, places=6)
        cam_nested = {"calibration": cam_priors}
        self.assertAlmostEqual(effective_support_z_m(features_prof, cam_nested, panda_prof), -0.012, places=6)
        self.assertEqual(len(camera_prior_support_surfaces(cam_priors)), 2)

        # P1-4: 14 mm Gaussian noise has ~71.6% inliers within 15 mm (truncated MAD ~6.5 mm <= 8 mm)
        # yet true full-residual MAD ~9.44 mm > 8 mm and MUST be rejected with fk_mad_exceeded.
        from ni_rua.perception.depth_and_scale import fit_fk_silhouette_affine_scale

        rng = np.random.default_rng(2026)
        h, w = 64, 64
        sil = np.zeros((h, w), dtype=bool)
        sil[4:60, 4:60] = True
        yy, xx = np.mgrid[0:h, 0:w]
        fk_z = 1.10 + 0.25 * ((xx - 4) / 55.0) + 0.08 * ((yy - 4) / 55.0)
        noisy_obs = (fk_z + rng.normal(0.0, 0.014, size=(h, w))) / 2.0
        fk_res = fit_fk_silhouette_affine_scale(noisy_obs, fk_z, sil, max_rel_jump=0.12)
        self.assertFalse(fk_res["ok"])
        self.assertEqual(fk_res["reason"], "fk_mad_exceeded")
        self.assertGreater(fk_res["mad_m"], 0.008)


if __name__ == "__main__":
    unittest.main()
