"""Regression tests for B4 (single-arm obs3d guidance), B5 (unsuppressed handles & thin plates), and C3 (obs3d_max_objects=20)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np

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
    def test_config_and_obs3d_request_default_max_objects_20(self) -> None:
        cfg_default = Config()
        cfg_loaded = Config.load(environ={}, ignore_local=True)
        self.assertEqual(cfg_default.features.obs3d_max_objects, 20)
        self.assertEqual(cfg_loaded.features.obs3d_max_objects, 20)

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
                    self.assertEqual(captured_reqs[0]["max_objects"], 20)
                    self.assertEqual(len(table["rows"]), 15)
                finally:
                    store.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
