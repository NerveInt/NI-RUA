"""Regression tests for B4 (single-arm obs3d guidance), B5 (unsuppressed handles & thin plates), C3 (obs3d_max_objects=10 + truncated_count), and geom_3d_fallback gating."""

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


class TestC3Obs3dMaxObjects10(unittest.TestCase):
    def test_config_and_obs3d_request_default_max_objects_10_and_reports_truncated_count(self) -> None:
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
                omitted = max(0, len(objs) - body["max_objects"])
                resp = {
                    "status": "ok",
                    "version": "object-table-v5",
                    "support_z_m": body["support_z_m"],
                    "objects": objs[: body["max_objects"]],
                    "requested": [],
                    "omitted": omitted,
                    **({"truncated_count": omitted} if omitted > 0 else {}),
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
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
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
                    # 默认 obs3d_max_objects=10：15 个候选截断 5 个，表顶层与 spatial_meta 均透明透出 truncated_count=5
                    table_10, _overlay_10, _raw_10 = obs3d._object_table(
                        runtime,
                        bundle["observation_id"],
                        5.0,
                        int(feats.obs3d_max_objects),
                        camera_id="cam_head",
                    )
                    self.assertEqual(len(captured_reqs), 1)
                    self.assertEqual(captured_reqs[0]["max_objects"], 10)
                    self.assertEqual(len(table_10["rows"]), 10)
                    self.assertEqual(table_10["truncated_count"], 5)
                    self.assertEqual(table_10["spatial_meta"]["truncated_count"], 5)
                    # 显式放宽上限至 20 时 15 个候选零截断，不注入 truncated_count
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
                    self.assertNotIn("truncated_count", table_20)
                    self.assertNotIn("truncated_count", table_20.get("spatial_meta") or {})
                finally:
                    store.close()
        finally:
            srv.shutdown()
            srv.server_close()


class TestGeom3dFallbackZeroDetection(unittest.TestCase):
    """回归测试：SAM 3.1 零检出纯 3D 几何前景兜底（倾斜桌面正交高度、3D 机械臂胶囊扣除、光晕/低置信过滤与非盲帧零触发）。"""

    def _build_tilted_table_scene(self, *, H: int = 120, W: int = 160, support_z: float = 0.765):
        """构造含 1.8 deg 倾斜桌面、2 个桌面真实物体、悬停机械臂 3D 胶囊、低置信背景条与标定相机的合成重建场景。"""
        K = np.array([[180.0, 0.0, W / 2.0], [0.0, 180.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # 俯视偏前相机位于 (0.0, -0.55, 1.35) 朝向桌面中心
        cam_pos = np.array([0.0, -0.55, 1.35], dtype=np.float64)
        z_cam = np.array([0.0, 0.55, -0.585], dtype=np.float64)
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)
        x_cam = np.cross(y_cam, z_cam)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = np.column_stack([x_cam, y_cam, z_cam])
        T[:3, 3] = cam_pos

        # 倾斜 1.8 deg 的桌面平面（绕 x 轴倾斜，y 方向高程线性漂移 > 0.015m，检验正交平面高度消倾）
        tilt_rad = np.radians(1.8)
        n_w = np.array([0.0, -np.sin(tilt_rad), np.cos(tilt_rad)], dtype=np.float64)
        o_w = np.array([0.0, 0.0, support_z], dtype=np.float64)

        us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        dirs_cam = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
        dirs_w = np.einsum("ij,hwj->hwi", T[:3, :3], dirs_cam)
        denom = np.einsum("hwi,i->hw", dirs_w, n_w)
        t_hit = np.dot(o_w - cam_pos, n_w) / np.where(np.abs(denom) > 1e-6, denom, -1.0)
        t_hit = np.clip(t_hit, 0.2, 2.5)
        X = cam_pos[None, None, :] + dirs_w * t_hit[..., None]
        # 模拟真实 VGGT 连续深度置信度分布（近景桌面高、远景边缘低）
        conf = np.linspace(0.20, 0.85, H, dtype=np.float32)[:, None] * np.ones((1, W), dtype=np.float32)

        # 物体 1（桌面左侧，高度 +0.05m）与物体 2（桌面右侧，高度 +0.04m）
        m_obj1 = np.zeros((H, W), dtype=bool)
        m_obj1[45:65, 35:58] = True
        X[m_obj1] += n_w[None, :] * 0.050
        conf[m_obj1] = 0.92

        m_obj2 = np.zeros((H, W), dtype=bool)
        m_obj2[52:70, 100:124] = True
        X[m_obj2] += n_w[None, :] * 0.040
        conf[m_obj2] = 0.90

        # 机械臂 3D 线段悬停在物体 1 上方 0.16m（2D 投影会遮挡物体 1，但 3D 胶囊在上方不重合）
        p1_cen = X[m_obj1].mean(axis=0)
        seg_a = p1_cen + np.array([-0.06, -0.02, 0.16])
        seg_b = p1_cen + np.array([0.06, 0.02, 0.16])
        # 在像素空间放置一段与该机械臂重合的 3D 臂块（须被 3D 胶囊扣除）
        m_arm = np.zeros((H, W), dtype=bool)
        m_arm[18:30, 35:58] = True
        X[m_arm] = 0.5 * (seg_a + seg_b)
        conf[m_arm] = 0.88

        # 远端低置信背景噪点块（conf_rank < 0.25，须被 geom_low_conf 过滤）
        m_bg_low = np.zeros((H, W), dtype=bool)
        m_bg_low[8:20, 125:145] = True
        X[m_bg_low] += n_w[None, :] * 0.060
        conf[m_bg_low] = 0.22

        # 顶部边沿低置信区，确保 conf_p10 约为 0.21 左右
        conf[:4, :] = 0.05
        # 转换为深度图（沿相机 Z 轴）
        Ti = np.linalg.inv(T)
        Xc = np.einsum("ij,hwj->hwi", Ti[:3, :3], X) + Ti[:3, 3]
        depth_m = np.clip(Xc[..., 2], 0.1, 3.0).astype(np.float32)

        img_rgb = np.full((H, W, 3), 120, dtype=np.uint8)
        img_rgb[m_obj1] = [190, 60, 60]
        img_rgb[m_obj2] = [60, 170, 70]
        return img_rgb, K, T, support_z, depth_m, conf, [[seg_a.tolist(), seg_b.tolist()]], m_obj1, m_obj2, m_arm

    def test_geom_3d_fallback_triggers_only_on_zero_sam_and_filters_robot_and_low_conf(self) -> None:
        vggt_svc = vggt_height_service
        img_rgb, K, T, support_z, depth_m, conf, segments, m_obj1, m_obj2, m_arm = self._build_tilted_table_scene()
        img_b64 = _encode_rgb_b64(img_rgb)

        orig_run = vggt_svc._run_vggt_batch
        orig_seg = vggt_svc.sam31_segment
        orig_mode = vggt_svc.OT["seg_backend"]
        key = vggt_svc.image_key(base64.b64decode(img_b64), K)
        try:
            vggt_svc.OT["seg_backend"] = "sam31"
            vggt_svc._run_vggt_batch = lambda _imgs: ([depth_m], [conf], "fake", 0.001)

            # 1) SAM 3.1 返回 0 实例（模拟 store_tools_in_toolbox 全盲帧）-> 触发纯 3D 几何兜底
            vggt_svc.sam31_segment = lambda *_a, **_kw: ([], [0], {"total_s": 0.0}, 0.0, [0.18])
            ans_fb = vggt_svc.object_table(
                {
                    "image_b64": img_b64,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "robot_segments_m": segments,
                    "robot_radius_m": 0.06,
                    "max_objects": 20,
                }
            )
            self.assertEqual(ans_fb["status"], "ok")
            self.assertTrue(ans_fb["backend"].endswith("+geom_3d_fallback"))
            self.assertTrue(ans_fb["geom_fallback"]["triggered"])
            self.assertEqual(ans_fb["geom_fallback"]["source"], "geom_3d_fallback")
            self.assertEqual(len(ans_fb["objects"]), 2, ans_fb["objects"])
            self.assertNotIn("truncated_count", ans_fb)
            for obj in ans_fb["objects"]:
                self.assertEqual(obj.get("source"), "geom_3d_fallback")
                self.assertIsNone(obj.get("iou_pred"))
                self.assertLessEqual(float(obj["track_conf"]), 0.45)
                self.assertEqual(obj["track_status"], "geom_fallback")
                self.assertTrue(obj["quality"] == "geom_3d_fallback" or "geom_3d_fallback" in obj["flags"])
                # 确认检出的两个物体均在桌面高度附近，绝无半空机械臂幽灵，且跳过凹腔与凸包切片展开
                self.assertLess(obj["top_z_m"], support_z + 0.10)
                self.assertEqual(obj["cavity_depth_m"], 0.0)
                self.assertEqual(obj["surface_slices_m"], [])
            self.assertTrue(ans_fb["params"]["allow_geom_fallback"])

            # 1b) allow_geom_fallback=False 时（动作后回执路径）：即使 SAM 3.1 返回 0 实例也严格不触发几何兜底
            ans_no_fb = vggt_svc.object_table(
                {
                    "image_b64": img_b64,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "robot_segments_m": segments,
                    "robot_radius_m": 0.06,
                    "max_objects": 10,
                    "allow_geom_fallback": False,
                }
            )
            self.assertEqual(ans_no_fb["status"], "ok")
            self.assertEqual(ans_no_fb["objects"], [])
            self.assertNotIn("geom_fallback", ans_no_fb)
            self.assertNotIn("geom_3d_fallback", ans_no_fb["backend"])
            self.assertFalse(ans_no_fb["params"]["allow_geom_fallback"])

            # 2) max_objects=1 时截断 1 个物体，透明透出 truncated_count=1
            ans_trunc = vggt_svc.object_table(
                {
                    "image_b64": img_b64,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "robot_segments_m": segments,
                    "robot_radius_m": 0.06,
                    "max_objects": 1,
                }
            )
            self.assertEqual(len(ans_trunc["objects"]), 1)
            self.assertEqual(ans_trunc["omitted"], 1)
            self.assertEqual(ans_trunc["truncated_count"], 1)

            # 3) SAM 3.1 已有 >=1 个有效物体时，几何兜底 100% 零触发（防跷跷板）
            vggt_svc.sam31_segment = lambda *_a, **_kw: ([(m_obj1, 0, 0.88)], [1], {"total_s": 0.0}, 0.0, [0.88])
            ans_sam = vggt_svc.object_table(
                {
                    "image_b64": img_b64,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "robot_segments_m": segments,
                    "robot_radius_m": 0.06,
                    "max_objects": 20,
                }
            )
            self.assertEqual(len(ans_sam["objects"]), 1)
            self.assertNotIn("geom_fallback", ans_sam)
            self.assertNotIn("geom_3d_fallback", ans_sam["backend"])
            self.assertIsNone(ans_sam["objects"][0].get("source"))
            self.assertEqual(ans_sam["objects"][0]["quality"], "ok")

            # 4) SAM 3.1 仅检出被 screen() 判为 robot 的掩码时，兜底绝不复活机械臂掩码，同时仍能恢复桌面物体
            vggt_svc.sam31_segment = lambda *_a, **_kw: ([(m_arm, 0, 0.72)], [1], {"total_s": 0.0}, 0.0, [0.72])
            ans_rob_only = vggt_svc.object_table(
                {
                    "image_b64": img_b64,
                    "K": K.tolist(),
                    "T_world_camera": T.tolist(),
                    "support_z_m": support_z,
                    "robot_segments_m": segments,
                    "robot_radius_m": 0.06,
                    "max_objects": 20,
                }
            )
            self.assertEqual(len(ans_rob_only["objects"]), 2)
            self.assertTrue(all(o["top_z_m"] < support_z + 0.10 for o in ans_rob_only["objects"]))
        finally:
            vggt_svc._run_vggt_batch = orig_run
            vggt_svc.sam31_segment = orig_seg
            vggt_svc.OT["seg_backend"] = orig_mode
            with vggt_svc.CLOCK:
                vggt_svc.CACHE.pop(key, None)

    def test_obs3d_gates_allow_geom_fallback_by_reply_and_omits_grasp_hints(self) -> None:
        """端到端回归：动作回执传 allow_geom_fallback=False；显式观测与 object_table_query 传 True 且兜底行零 grasp_hints。"""
        from ni_rua.perception.external import object_table as ot_mod

        captured_reqs: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                captured_reqs.append(body)
                allow_fb = bool(body.get("allow_geom_fallback", True))
                if allow_fb:
                    objs = [
                        {
                            **fake_object((0.20, -0.10, 0.04), 0.08, 0.0, label=(100, 120)),
                            "source": "geom_3d_fallback",
                            "quality": "geom_3d_fallback",
                            "track_status": "geom_fallback",
                            "track_conf": 0.35,
                            "flags": [],
                            "width_m": 0.03,
                            "length_m": 0.12,
                        }
                    ]
                    resp = {
                        "status": "ok",
                        "version": "object-table-v5-hp1",
                        "backend": "sam31_text:object+geom_3d_fallback",
                        "support_z_m": body["support_z_m"],
                        "objects": objs,
                        "geom_fallback": {"triggered": True, "source": "geom_3d_fallback", "n_candidates": 1, "n_accepted": 1},
                        "requested": [],
                        "omitted": 0,
                        "timing": {"total_s": 0.01},
                    }
                else:
                    resp = {
                        "status": "ok",
                        "version": "object-table-v5-hp1",
                        "backend": "sam31_text:object",
                        "support_z_m": body["support_z_m"],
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
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = Store(tmp, IDENTITY)
        self.addCleanup(store.close)
        scene = SceneStore(Path(tmp) / "scene", store.resolve_artifact, store.put_artifact)
        bundle, _images = two_camera_observation(store)
        scene.import_observation(bundle)
        feats = Config.from_dict(
            {
                "features": {
                    "external_perception": True,
                    "object_table": True,
                    "object_table_observe": True,
                    "scene3d_observe": False,
                    "persistent_object_tracking": False,
                    "vggt_endpoint": f"http://127.0.0.1:{srv.server_address[1]}",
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

        # 1) 动作后附着观测（reply="action"）必须传 allow_geom_fallback=False，返回空表零噪声
        act_parts = obs3d.attachments(runtime, bundle, {"tool_call_id": "tc-act"}, reply="action")
        self.assertEqual(len(captured_reqs), 1)
        self.assertIs(captured_reqs[0]["allow_geom_fallback"], False)
        act_table = act_parts[0].value["object_table"]
        self.assertEqual(act_table["rows"], [])
        self.assertNotIn("geom_fallback", act_table)
        self.assertNotIn("grasp_hints", act_table)

        # 2) 同帧随后显式 robot_observe（reply="observe"）面对动作回执 0 行空表须重算并传 allow_geom_fallback=True，
        #    返回精简 3D 定位行但严禁产出冗长 grasp_hints
        obs_parts = obs3d.attachments(runtime, bundle, {"tool_call_id": "tc-obs"}, reply="observe")
        self.assertEqual(len(captured_reqs), 2)
        self.assertIs(captured_reqs[1]["allow_geom_fallback"], True)
        obs_table = obs_parts[0].value["object_table"]
        self.assertEqual(len(obs_table["rows"]), 1)
        self.assertEqual(obs_table["rows"][0][9], "geom_3d_fallback")
        self.assertEqual(obs_table["geom_fallback"]["source"], "geom_3d_fallback")
        self.assertNotIn("grasp_hints", obs_table)

        # 3) 再次显式 observe 同帧命中缓存，零重复请求
        obs3d.attachments(runtime, bundle, {"tool_call_id": "tc-obs-2"}, reply="observe")
        self.assertEqual(len(captured_reqs), 2)

        # 4) 直接按需 object_table_query 默认传 allow_geom_fallback=True 且同样跳过 geom_3d_fallback 行 grasp_hints
        q_res, _ = ot_mod.object_table_query(runtime, {"kind": "object_table", "observation_id": bundle["observation_id"]})
        self.assertEqual(len(captured_reqs), 3)
        self.assertIs(captured_reqs[2]["allow_geom_fallback"], True)
        self.assertEqual(q_res["value"]["grasp_hints"], {})
        self.assertEqual(len(q_res["value"]["rows"]), 1)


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
