"""Unit tests for OpenCode per-turn JSON text budget, image feedback policy defaults, and Turn-0 prompt pruning."""

from __future__ import annotations

import base64
import copy
import io
import json
import math
import os
from pathlib import Path
import pickle
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from ni_rua.core.config import Config
from ni_rua.core.contracts import canonical
from ni_rua.core.presentation.feedback_delivery import ACTION_IMAGE_POLICIES
from ni_rua.core.storage.images import (
    TransportReadyBytes,
    encode_image,
    encode_storage_and_transport,
    image_url,
)
from ni_rua.perception.external.object_table import render_source
from ni_rua.core.presentation.reply_budget import (
    OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES,
    fit_reply_report,
    opencode_tool_output_budget_bytes,
    reply_cost_tokens,
)
from ni_rua.core.presentation.reply_compaction import compact_content_items
from ni_rua.core.schema_guide import strip_guided_schema_descriptions
from ni_rua.cortex.agents.opencode.session import TOOL_NAME_PREFIX, OpenCodeSession, _compact_guided_tool
from ni_rua.cortex.context.actor_instructions import (
    CALIBRATED_OBSERVATION_INSTRUCTIONS,
    OPERATION_NOTES,
    instructions as build_instructions,
    operation_notes,
)
from ni_rua.robot.backends.libero import contract as libero_contract
from ni_rua.robot.model.embodiments import ARX_X5_PROFILE, libero_franka_panda_profile
from ni_rua.runtime.tools.catalog_guide import share_lines
from ni_rua.runtime.tools.definitions import public_definitions

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_dense_action_reply(
    *,
    status: str = "completed",
    reason: str | None = None,
    failed_stage: str | None = None,
    num_objects: int = 20,
    compact_payload_bytes: int = 8000,
    stage_payload_bytes: int = 1800,
) -> list[dict]:
    """Construct a realistic bloated multi-stage action reply with dense object_table and compact_3d_trajectory."""

    def make_stage(name: str) -> dict:
        is_failed = name == failed_stage
        return {
            "status": "failed" if is_failed else "completed",
            "reason": reason if is_failed else None,
            "endpoint_residual_m": {"dx_m": 0.001, "dy_m": -0.001, "dz_m": 0.002},
            "grasp_contact_feedback": {"detail": "g" * 900},
            "resolved_pose": {"pad": "p" * stage_payload_bytes},
        }

    rows = [
        {"check": f"c{i}", "status": "fail" if (failed_stage and i == 2) else "pass", "detail": "d" * 150}
        for i in range(3)
    ]
    trajectory = {
        "available": True,
        "trajectory_feedback_ref": "artifact:ref_traj_99",
        "measured_command_error": {"max_abs_joint_error_rad": 0.012},
        "measured": {"total_samples": 30, "samples": [{"native_step": i, "q": [0.1] * 7} for i in range(10)]},
        "planned": {"total_samples": 30, "samples": [{"native_step": i, "q": [0.1] * 7} for i in range(10)]},
        "compact_3d_trajectory": {"unit": "m", "stages": ["c" * compact_payload_bytes]},
    }
    result = {
        "action_id": "act_dense_1",
        "plan_id": "plan_dense_1",
        "action_budget": {"native_steps_remaining": 480},
        "receipt": {
            "status": status,
            "reason": reason,
            "batch_status": status,
            "endpoint_residual_m": {"position_error_m": 0.0012},
            "effective_tolerances": {"position_tolerance_m": 0.010},
            "motion_safety_checks": rows,
        },
        "stages": {name: make_stage(name) for name in ("approach", "grasp", "lift", "transport")},
        "trajectory_feedback": trajectory,
    }
    observation = {
        "bundle": {
            "observation_id": "obs_dense_5",
            "cameras": [{"camera_id": "agentview"}, {"camera_id": "wrist"}],
        },
        "robot_state": {
            "arms": {"arm0": {"q_rad": [0.0, -0.2, 0.0, -2.1, 0.0, 1.9, 0.8], "ee_pose": {"position_m": [0.12, 0.05, 0.24]}}},
        },
    }
    obj_rows = [
        [
            f"o{i}",
            [round(0.05 * i, 3), round(-0.02 * i, 3), 0.04],
            [0.06, 0.06, 0.08],
            "table",
            "ok",
            f"meta_{i:02d}_" + (f"{i:02d}" * 130),
        ]
        for i in range(1, num_objects + 1)
    ]
    scene = {
        "observation_id": "obs_dense_5",
        "object_state_delta": {
            "moved": [{"id": "o3", "displacement_m": 0.045}],
            "appeared": [],
            "vacated": [],
        },
        "object_table": {
            "observation_id": "obs_dense_5",
            "columns": ["id", "centre_m", "size_m", "support", "quality", "extra"],
            "rows": obj_rows,
            "grasp_hints": {f"o{i}": {"pad_z_m": round(0.03 + 0.001 * i, 4), "desc": f"h{i}_" + (f"{i:02d}" * 90)} for i in range(1, num_objects + 1)},
        },
        "scene3d": {"artifact": "artifact:cloud_5", "points": 2048, "table_z_m": -0.012},
    }
    return [
        {"type": "inputText", "text": canonical(result)},
        {"type": "inputImage", "imageUrl": "data:image/webp;base64,OVERLAY"},
        {"type": "inputText", "text": canonical(observation)},
        {"type": "inputImage", "imageUrl": "data:image/webp;base64,HEAD"},
        {"type": "inputText", "text": canonical(scene)},
    ]


class OpenCodeReplyBudgetTests(unittest.TestCase):
    def test_opencode_session_exposes_explicit_text_budget_and_env_override(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NI_RUA_OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES", None)
            self.assertEqual(OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES, 12_000)
            self.assertEqual(opencode_tool_output_budget_bytes(), 12_000)
            self.assertEqual(OpenCodeSession.tool_output_text_budget_bytes(None), 12_000)

        with patch.dict(os.environ, {"NI_RUA_OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES": "16000"}):
            self.assertEqual(OpenCodeSession.tool_output_text_budget_bytes(None), 16_000)
        with patch.dict(os.environ, {"NI_RUA_OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES": "none"}):
            self.assertIsNone(OpenCodeSession.tool_output_text_budget_bytes(None))
        with patch.dict(os.environ, {"NI_RUA_OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES": "not-an-int"}):
            self.assertEqual(OpenCodeSession.tool_output_text_budget_bytes(None), 12_000)

    def test_opencode_budget_caps_bloated_routine_reply_while_keeping_essential_fields(self) -> None:
        items = _make_dense_action_reply(num_objects=20, compact_payload_bytes=8000, stage_payload_bytes=1800)
        compact_fn = lambda content: compact_content_items(content, same_as=True, float32=True)

        # Without OpenCode's budget (legacy budget=None), even summary_first stays heavily bloated (>4k tokens).
        unbounded, unbounded_report = fit_reply_report(items, None, compact=compact_fn, profile="summary_first", layout=True)
        self.assertGreater(unbounded_report["cost_tokens_after"], 4500)

        # With OpenCode's explicit 12,000-byte (3,000-token) budget, reply is bounded cleanly.
        budget = OpenCodeSession.tool_output_text_budget_bytes(None)
        fitted, report = fit_reply_report(items, budget, compact=compact_fn, profile="summary_first", layout=True)
        self.assertTrue(report["applied"])
        self.assertTrue(report["fits"], report)
        self.assertLessEqual(report["cost_tokens_after"], budget // 4)
        self.assertLessEqual(reply_cost_tokens(fitted), budget // 4)
        self.assertIn("compact_3d_trajectory", report["by_reference"])
        self.assertIn("object_table_rows", report["by_reference"])

        # When stage payloads are individually distinct and large as well, clean stages are also replaced by reference.
        distinct_items = _make_dense_action_reply(num_objects=20, compact_payload_bytes=8000, stage_payload_bytes=3200)
        raw_res = json.loads(distinct_items[0]["text"])
        for idx, st in enumerate(raw_res["stages"].values()):
            st["resolved_pose"]["pad"] = f"s{idx}_" + (f"{idx:02d}" * 1600)
        distinct_items[0]["text"] = canonical(raw_res)
        _, distinct_report = fit_reply_report(distinct_items, budget, compact=compact_fn, profile="summary_first", layout=True)
        self.assertTrue(distinct_report["fits"], distinct_report)
        self.assertIn("stages", distinct_report["by_reference"])
        self.assertIn("object_table_rows", distinct_report["by_reference"])

        # All images follow their owning items and none are dropped by reply_budget.
        self.assertEqual(sum(i["type"] == "inputImage" for i in fitted), 2)

        texts = [json.loads(i["text"]) for i in fitted if i["type"] == "inputText"]
        head, scene, obs = texts[0], texts[1], texts[2]
        # Essential execution status, residuals, tolerances, and budget stay intact.
        self.assertEqual(head["action_id"], "act_dense_1")
        self.assertEqual(head["receipt"]["status"], "completed")
        self.assertEqual(head["receipt"]["endpoint_residual_m"], {"position_error_m": 0.0012})
        self.assertEqual(head["receipt"]["effective_tolerances"], {"position_tolerance_m": 0.01})
        # Essential post-action observation / robot pose stays intact.
        self.assertEqual(obs["bundle"]["observation_id"], "obs_dense_5")
        self.assertIn("arm0", obs["robot_state"]["arms"])
        # Essential scene delta, scene3d handle, moved active_rows, and retrieval reference stay intact.
        self.assertEqual(scene["object_state_delta"]["moved"][0]["id"], "o3")
        self.assertEqual(scene["scene3d"]["artifact"], "artifact:cloud_5")
        ot = scene["object_table"]
        self.assertEqual(ot["rows"]["omitted"], "by_reference")
        self.assertEqual(ot["rows"]["row_count"], 20)
        self.assertEqual(ot["rows"]["read"], {"tool": "geometry_query", "request": {"kind": "object_table", "observation_id": "obs_dense_5"}})
        self.assertEqual([r[0] for r in ot["active_rows"]], ["o3"])

    def test_opencode_budget_preserves_failed_stage_and_error_diagnostics(self) -> None:
        items = _make_dense_action_reply(
            status="failed",
            reason="tracking_error",
            failed_stage="grasp",
            num_objects=12,
            compact_payload_bytes=7000,
            stage_payload_bytes=1200,
        )
        fitted, report = fit_reply_report(items, OPENCODE_TOOL_OUTPUT_TEXT_BUDGET_BYTES, profile="summary_first", layout=True)
        self.assertTrue(report["fits"], report)
        texts = [json.loads(i["text"]) for i in fitted if i["type"] == "inputText"]
        head = texts[0]
        self.assertEqual(head["receipt"]["status"], "failed")
        self.assertEqual(head["receipt"]["reason"], "tracking_error")
        # Failed stage stays pinned in head; non-passing motion safety check stays pinned in head.
        self.assertIn("grasp", head["stages"])
        self.assertEqual(head["stages"]["grasp"]["status"], "failed")
        self.assertEqual(len(head["receipt"]["motion_safety_checks"]), 1)
        self.assertEqual(head["receipt"]["motion_safety_checks"][0]["status"], "fail")

    def test_small_scene_object_table_is_never_replaced_by_reference(self) -> None:
        items = _make_dense_action_reply(num_objects=3, compact_payload_bytes=5000, stage_payload_bytes=1200)
        _, report = fit_reply_report(items, 80, profile="summary_first", layout=True)
        self.assertNotIn("object_table_rows", report["by_reference"])


class ImagePolicyAndOverlayDefaultsTests(unittest.TestCase):
    def test_ni_rua_json_and_config_defaults_use_all_policy_no_action_overlay_and_high_quality_webp(self) -> None:
        raw_prod = json.loads((REPO_ROOT / "configs" / "ni-rua.json").read_text(encoding="utf-8"))
        raw_example = json.loads((REPO_ROOT / "configs" / "ni-rua.example.json").read_text(encoding="utf-8"))
        raw_libero = json.loads((REPO_ROOT / "configs" / "libero.example.json").read_text(encoding="utf-8"))

        self.assertEqual(raw_prod["images"]["action_feedback_policy"], "all")
        self.assertEqual(raw_prod["images"]["trim_strategy"], "legacy_window")
        self.assertIs(raw_prod["features"]["obs3d_action_overlay"], False)
        self.assertEqual(raw_example["images"]["action_feedback_policy"], "all")
        self.assertEqual(raw_example["images"]["trim_strategy"], "legacy_window")
        self.assertIs(raw_example["features"]["obs3d_action_overlay"], False)
        self.assertEqual(raw_example["images"]["transport_format"], "webp")
        self.assertEqual(raw_example["images"]["webp_quality"], 85)
        self.assertEqual(raw_libero["images"]["action_feedback_policy"], "adaptive")

        cfg_default = Config()
        cfg_loaded = Config.load(environ={})
        for cfg in (cfg_default, cfg_loaded):
            self.assertEqual(cfg.images.action_feedback_policy, "all")
            self.assertEqual(cfg.images.feedback_policy, "all")
            self.assertEqual(cfg.images.trim_strategy, "legacy_window")
            self.assertFalse(cfg.features.obs3d_action_overlay)
            self.assertEqual(cfg.images.transport_format, "webp")
            self.assertEqual(cfg.images.webp_quality, 85)
            self.assertGreaterEqual(cfg.images.webp_quality, 80)
            self.assertIn(cfg.images.action_feedback_policy, ACTION_IMAGE_POLICIES)

        # Explicit overrides remain supported for every valid policy choice.
        for policy in ACTION_IMAGE_POLICIES:
            overridden = Config.from_dict({"images": {"action_feedback_policy": policy}})
            self.assertEqual(overridden.images.action_feedback_policy, policy)


def _psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _ssim_rgb(a: np.ndarray, b: np.ndarray) -> float:
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    af, bf = a.astype(np.float64), b.astype(np.float64)
    vals = []
    for ch in range(3):
        x, y = af[:, :, ch], bf[:, :, ch]
        mu1 = cv2.GaussianBlur(x, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(y, (11, 11), 1.5)
        s1 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu1 * mu1
        s2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu2 * mu2
        s12 = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu1 * mu2
        vals.append(float(np.mean(((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)))))
    return float(np.mean(vals))


class ImageTransportCompressionAndAdaptiveTests(unittest.TestCase):
    OPENCODE_OAE_CAP_BYTES = 25 * 1024 * 1024  # 26,214,400 base64 URI bytes

    def test_adaptive_action_policy_records_baselines_and_omits_unchanged_views(self) -> None:
        from support.motion_fixtures import setup_dual_arm_harness

        setup_dual_arm_harness(self)
        paths = {}
        for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            p = self.robot.path.parent / f"{cam}.png"
            Image.new("RGB", (160, 120), (70, 70, 70)).save(p)
            paths[cam] = p
        orig_observe = self.robot.observe

        def observe_with_paths():
            raw = orig_observe()
            raw["cameras"] = [dict(camera_id=k, png_path=str(v), width=160, height=120) for k, v in paths.items()]
            return raw

        self.robot.observe = observe_with_paths
        harness = self.h
        harness.geometry.camera = Mock(return_value={})
        self.assertEqual(harness.image_settings["feedback_policy"], "all")
        self.assertEqual(harness.image_settings["action_feedback_policy"], "all")
        harness.image_settings["action_feedback_policy"] = "adaptive"

        # Initial explicit observation delivers all 3 views as WebP and seeds adaptive baselines.
        first = harness.observe()
        first_content = harness.observation_content(first, {})
        first_imgs = [item for item in first_content if item["type"] == "inputImage"]
        self.assertEqual(len(first_imgs), 3)
        self.assertTrue(all(item["imageUrl"].startswith("data:image/webp;base64,") for item in first_imgs))
        self.assertEqual(set(harness._last_delivered_views), set(paths))

        action = dict(path=dict(waypoints=[{"left": {}}]), gripper_events=[])
        clean_receipt = dict(status="completed", reason=None)

        # Unchanged frames after a clean completed action are omitted under action_feedback_policy="adaptive".
        second = harness.observe()
        second_content = harness.observation_content(
            second, {}, feedback_action=action, feedback_receipt=clean_receipt
        )
        self.assertEqual(sum(item["type"] == "inputImage" for item in second_content), 0)
        second_meta = json.loads(second_content[0]["text"])["image_feedback"]
        self.assertEqual(second_meta["policy"], "adaptive")
        self.assertEqual(second_meta["omitted_camera_ids"], list(paths))

        # Only the camera with a material RGB change is delivered; unchanged cameras remain omitted.
        Image.new("RGB", (160, 120), (140, 70, 70)).save(paths["cam_left_wrist"])
        third = harness.observe()
        third_content = harness.observation_content(
            third, {}, feedback_action=action, feedback_receipt=clean_receipt
        )
        third_imgs = [item for item in third_content if item["type"] == "inputImage"]
        self.assertEqual(len(third_imgs), 1)
        self.assertTrue(third_imgs[0]["imageUrl"].startswith("data:image/webp;base64,"))
        third_meta = json.loads(third_content[0]["text"])["image_feedback"]
        self.assertEqual(third_meta["included_camera_ids"], ["cam_left_wrist"])
        self.assertEqual(third_meta["omitted_camera_ids"], ["cam_head", "cam_right_wrist"])

        # Non-completed / failed action receipt forces full views.
        fourth = harness.observe()
        fourth_content = harness.observation_content(
            fourth, {}, feedback_action=action, feedback_receipt=dict(status="failed", reason="tracking_error")
        )
        self.assertEqual(sum(item["type"] == "inputImage" for item in fourth_content), 3)

        # Explicit robot_observe (feedback_action=None) remains full because feedback_policy="all".
        fifth = harness.observe()
        fifth_content = harness.observation_content(fifth, {})
        self.assertEqual(sum(item["type"] == "inputImage" for item in fifth_content), 3)

    def test_camera_and_overlay_transport_uses_high_quality_single_pass_webp_within_25mib_cap(self) -> None:
        settings = Config().images.to_dict()
        self.assertEqual(settings["transport_format"], "webp")
        self.assertEqual(settings["webp_quality"], 85)

        photo_path = REPO_ROOT / "services" / "vggt_height" / "testdata" / "organize_table_head.jpg"
        base_img = Image.open(photo_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        base_rgb = np.asarray(base_img)

        # Build a realistic obs3d + trajectory-style overlay at native 512x512 resolution.
        bgr = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR)
        objects = []
        for idx in range(12):
            cx = int(512 * (0.15 + 0.7 * ((idx % 4) / 3.0)))
            cy = int(512 * (0.25 + 0.55 * ((idx // 4) / 2.0)))
            pts = [[cx + int(24 * math.cos(a)), cy + int(24 * math.sin(a))] for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
            objects.append({"id": f"o{idx + 1}", "contour_px": pts, "label_px": [cx, cy], "flags": ["occluded"] if idx % 3 == 0 else []})
        drawn_bgr = render_source(bgr.copy(), objects)
        cv2.rectangle(drawn_bgr, (0, 0), (511, 56), (18, 18, 18), -1)
        cv2.putText(drawn_bgr, "MEASURED | boundary +0/+15/+30 | completed", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 1, cv2.LINE_AA)
        overlay_img = Image.fromarray(cv2.cvtColor(drawn_bgr, cv2.COLOR_BGR2RGB))
        overlay_rgb = np.asarray(overlay_img)

        # Compare against raw PNG baseline.
        png_buf = io.BytesIO()
        overlay_img.save(png_buf, format="PNG")
        png_uri_len = len("data:image/png;base64,") + len(base64.b64encode(png_buf.getvalue()))

        # 1) Camera view (archived JPEG95 -> transport WebP q=85)
        cam_jpg, _ = encode_image(base_img, settings, storage=True)
        cam_url, cam_meta = image_url(cam_jpg, settings)
        self.assertTrue(cam_url.startswith("data:image/webp;base64,"))
        self.assertEqual((cam_meta["width"], cam_meta["height"]), (512, 512))
        self.assertLess(len(cam_url), 48 * 1024)
        self.assertGreaterEqual(self.OPENCODE_OAE_CAP_BYTES // len(cam_url), 550)
        cam_dec = np.asarray(Image.open(io.BytesIO(base64.b64decode(cam_url.split(",", 1)[1]))).convert("RGB"))
        self.assertGreaterEqual(_psnr_db(base_rgb, cam_dec), 38.0)
        self.assertGreaterEqual(_ssim_rgb(base_rgb, cam_dec), 0.95)

        # 2) Overlay via encode_storage_and_transport (obs3d path) + direct PIL image_url (trajectory/contact path)
        wrapped, storage_meta = encode_storage_and_transport(overlay_img, settings)
        self.assertIsInstance(wrapped, TransportReadyBytes)
        self.assertIsInstance(wrapped, bytes)
        self.assertTrue(wrapped.startswith(b"\xff\xd8\xff"))
        self.assertEqual(storage_meta["mime_type"], "image/jpeg")

        ov_url, ov_meta = image_url(wrapped, settings)
        direct_url, direct_meta = image_url(overlay_img, settings)
        self.assertEqual(ov_url, direct_url)
        self.assertTrue(ov_url.startswith("data:image/webp;base64,"))
        self.assertEqual((ov_meta["width"], ov_meta["height"]), (512, 512))
        self.assertLess(len(ov_url), 60 * 1024)
        self.assertLess(len(ov_url) * 6, png_uri_len)
        self.assertGreaterEqual(self.OPENCODE_OAE_CAP_BYTES // len(ov_url), 430)

        # Single-pass RGB->WebP strictly improves PSNR & SSIM vs legacy double-encoded JPEG-4:2:0->WebP.
        legacy_url, _ = image_url(bytes(wrapped), settings)
        ov_dec = np.asarray(Image.open(io.BytesIO(base64.b64decode(ov_url.split(",", 1)[1]))).convert("RGB"))
        legacy_dec = np.asarray(Image.open(io.BytesIO(base64.b64decode(legacy_url.split(",", 1)[1]))).convert("RGB"))
        self.assertGreater(_psnr_db(overlay_rgb, ov_dec), _psnr_db(overlay_rgb, legacy_dec) + 0.8)
        self.assertGreater(_ssim_rgb(overlay_rgb, ov_dec), _ssim_rgb(overlay_rgb, legacy_dec) + 0.005)
        self.assertGreaterEqual(_psnr_db(overlay_rgb, ov_dec), 31.0)
        self.assertGreaterEqual(_ssim_rgb(overlay_rgb, ov_dec), 0.935)

        # Different codec settings bypass cached TransportReadyBytes and re-encode honestly.
        jpeg_url, jpeg_meta = image_url(wrapped, {**settings, "transport_format": "jpeg"})
        self.assertTrue(jpeg_url.startswith("data:image/jpeg;base64,"))
        self.assertEqual(jpeg_meta["format"], "jpeg")

        # TransportReadyBytes supports copy, deepcopy, and pickle across all protocols cleanly.
        for restored in (
            copy.copy(wrapped),
            copy.deepcopy(wrapped),
            *(pickle.loads(pickle.dumps(wrapped, protocol=proto)) for proto in range(pickle.HIGHEST_PROTOCOL + 1)),
        ):
            self.assertIsInstance(restored, TransportReadyBytes)
            self.assertEqual(bytes(restored), bytes(wrapped))
            restored_url, restored_meta = image_url(restored, settings)
            self.assertEqual(restored_url, ov_url)
            self.assertEqual(restored_meta, ov_meta)

        # Partial/None settings (including explicit None codec values) safely default to high-quality WebP.
        for partial in (
            None,
            {},
            {"action_feedback_policy": "adaptive"},
            {**settings, "transport_format": None},
            {**settings, "webp_quality": None},
            {**settings, "webp_method": None},
            {**settings, "storage_jpeg_quality": None},
        ):
            fallback_url, fallback_meta = image_url(overlay_img, partial)
            self.assertTrue(fallback_url.startswith("data:image/webp;base64,"))
            self.assertEqual((fallback_meta["format"], fallback_meta["quality"]), ("webp", 85))
            enc_bytes, enc_meta = encode_image(overlay_img, partial, storage=True)
            self.assertTrue(enc_bytes.startswith(b"\xff\xd8\xff"))
            self.assertEqual(enc_meta["format"], "jpeg")


class Turn0PromptPruningTests(unittest.TestCase):
    def test_libero_layered_v3_prompt_savings_and_schema_integrity(self) -> None:
        cfg = Config.load(environ={})
        emb = libero_franka_panda_profile()
        f = cfg.features

        full_defs = public_definitions(
            profile=emb,
            vggt_height=f.vggt_height_mode,
            object_table=f.object_table,
            scene3d=f.scene3d,
            observe3d=(f.object_table_observe, f.scene3d_observe, f.obs3d_action_overlay),
            pose_skill=f.pose_skill,
            reanchor_tracks=f.persistent_object_tracking,
            context_delivery="delta",
            catalog_profile="full_v1",
            allow_shell=True,
            strip_schema_descriptions=False,
        )
        compact_defs = public_definitions(
            profile=emb,
            vggt_height=f.vggt_height_mode,
            object_table=f.object_table,
            scene3d=f.scene3d,
            observe3d=(f.object_table_observe, f.scene3d_observe, f.obs3d_action_overlay),
            pose_skill=f.pose_skill,
            reanchor_tracks=f.persistent_object_tracking,
            context_delivery="delta",
            catalog_profile="compact_v1",
            allow_shell=True,
            strip_schema_descriptions=False,
        )
        layered_defs = share_lines(
            public_definitions(
                profile=emb,
                vggt_height=f.vggt_height_mode,
                object_table=f.object_table,
                scene3d=f.scene3d,
                observe3d=(f.object_table_observe, f.scene3d_observe, f.obs3d_action_overlay),
                pose_skill=f.pose_skill,
                reanchor_tracks=f.persistent_object_tracking,
                context_delivery="delta",
                catalog_profile="layered_v3",
                allow_shell=True,
                strip_schema_descriptions=False,
            )
        )

        # Tool names and schemas remain strictly aligned with full_v1.
        self.assertEqual([d["name"] for d in layered_defs], [d["name"] for d in full_defs])
        for layered, full in zip(layered_defs, full_defs):
            self.assertIn("Input field guide", layered["description"], layered["name"])
            expected_schema = strip_guided_schema_descriptions(full["inputSchema"], layered["description"])
            stripped_layered = strip_guided_schema_descriptions(layered["inputSchema"], layered["description"])
            self.assertEqual(json.dumps(stripped_layered), json.dumps(expected_schema), layered["name"])
            # OpenCode compaction succeeds cleanly on every guided tool.
            oc_tool = _compact_guided_tool(
                {"name": TOOL_NAME_PREFIX + layered["name"], "description": layered["description"], "parameters": stripped_layered}
            )
            self.assertIsInstance(oc_tool["parameters"], dict)

        layered_desc_chars = sum(len(d["description"]) for d in layered_defs)
        compact_desc_chars = sum(len(d["description"]) for d in compact_defs)
        # Significant Turn-0 description pruning vs both compact_v1 and pre-pruning ~107k baseline.
        self.assertLess(layered_desc_chars, compact_desc_chars - 30_000)
        self.assertLess(layered_desc_chars, 80_000)

    def test_libero_instructions_and_operation_notes_stay_concise_with_required_markers(self) -> None:
        emb = libero_franka_panda_profile()
        motion = libero_contract.actor_motion_instructions(profile=emb)
        self.assertLess(len(motion), 3_000)
        for marker in (
            "SIMULATION-ONLY",
            "NOT calibrated for physical Franka hardware",
            "local +-X is the parallel-jaw opening line",
            'local +Y points toward the "wrist" wrist camera',
            "mode='execute_if_clean'",
            "mode='preview'",
            "mode='reach'",
            "franka_base",
            "[0,1,0,0]",
            "[0.707107,0.707107,0,0]",
        ):
            self.assertIn(marker, motion)

        instr = build_instructions(
            CALIBRATED_OBSERVATION_INSTRUCTIONS,
            None,
            source_root="/tmp/actor-source",
            operation_memory=True,
            embodiment_motion=motion,
            profile=emb,
            external_agent=False,
            allow_shell=True,
            allow_external_read=True,
        )
        self.assertLess(len(instr), 11_000)
        for heading in (
            "## Task and evidence",
            "## Task plan and current concerns",
            "## Tools and execution",
            "## Motion planning",
            "## Coordinates and timing",
            "## Feedback and next decision",
            "## Programs and reviews",
            "## Reusable experience",
            "## Observation contract",
        ):
            self.assertEqual(instr.count(heading), 1, heading)

        libero_notes = operation_notes(emb)
        self.assertLess(len(libero_notes), 2_200)
        for marker in ("mode='execute_if_clean'", "mode='reach'", "stall_guard_preset='contact_stop'", "max_upward_dz_m", "obstacle_object_ids"):
            self.assertIn(marker, libero_notes)
        for forbidden in ("joint_travel_preset", "max_joint_travel_rad", "handoff", "two arms", "both arms"):
            self.assertNotIn(forbidden, libero_notes)

        # ARX-X5 default operation notes remain completely untouched.
        self.assertEqual(operation_notes(ARX_X5_PROFILE), OPERATION_NOTES)
        self.assertEqual(operation_notes(None), OPERATION_NOTES)

    def test_legacy_checkpoint_resume_preserves_tools_digest_and_rejects_real_conflicts(self) -> None:
        """旧检查点 --resume 兼容：验证历史冷字段布局与归档快照可无冲突复原 tools_digest，同时真实工具变更仍被拦截。"""
        import tempfile
        from types import SimpleNamespace
        from ni_rua.apps.gateway.workbench import Workbench
        from ni_rua.core.contracts import digest
        from ni_rua.core.storage.store import Store
        from ni_rua.runtime.tools.catalog_guide import rerender_with_cold_robot_action

        cfg = Config.load(environ={})
        emb = libero_franka_panda_profile()
        f = cfg.features
        current_tools = share_lines(
            public_definitions(
                profile=emb,
                vggt_height=f.vggt_height_mode,
                object_table=f.object_table,
                scene3d=f.scene3d,
                observe3d=(f.object_table_observe, f.scene3d_observe, f.obs3d_action_overlay),
                pose_skill=f.pose_skill,
                reanchor_tracks=f.persistent_object_tracking,
                context_delivery="delta",
                catalog_profile="layered_v3",
                allow_shell=True,
                strip_schema_descriptions=True,
            )
        )
        legacy_tools = rerender_with_cold_robot_action(
            current_tools,
            profile="layered_v3",
            robot=emb.robot_model_id,
            allow_shell=True,
        )
        self.assertNotEqual(digest(current_tools), digest(legacy_tools))
        self.assertEqual([t["name"] for t in legacy_tools], [t["name"] for t in current_tools])

        tmp_dir = self.enterContext(tempfile.TemporaryDirectory())
        identity = {"run_id": "resume-compat", "episode_id": "ep1", "env_instance_id": "env1", "env_generation": 1}
        store = Store(Path(tmp_dir) / "store", identity)
        self.addCleanup(store.close)

        wb = SimpleNamespace(
            resume=True,
            config=cfg,
            store=store,
            previous_agent={"tools_digest": digest(legacy_tools)},
            _backend_kind=lambda: "codex",
        )
        # 1) 无快照的旧 layered_v3 归档：按历史冷字段白名单确定性重渲染命中原 tools_digest
        restored_legacy = Workbench._resolve_resume_actor_tools(wb, current_tools, robot_model_id=emb.robot_model_id)
        self.assertEqual(digest(restored_legacy), digest(legacy_tools))

        # 2) 已持久化快照的归档（即便未来文案/字段压缩再次变更）：同成员+同 deferLoading 精确复原
        archived_variant = copy.deepcopy(current_tools)
        archived_variant[0]["description"] += " [historical prose]"
        wb_save = SimpleNamespace(store=store)
        Workbench._save_actor_tools_snapshot(wb_save, archived_variant)
        wb.previous_agent = {"tools_digest": digest(archived_variant)}
        restored_snap = Workbench._resolve_resume_actor_tools(wb, current_tools, robot_model_id=emb.robot_model_id)
        self.assertEqual(digest(restored_snap), digest(archived_variant))

        # 3) 真实冲突（修改 deferLoading 或禁用工具）：严禁掩盖，原样返回 current_tools 交由 session.start 拒签
        mutated_defer = copy.deepcopy(current_tools)
        mutated_defer[0]["deferLoading"] = not bool(mutated_defer[0].get("deferLoading"))
        unresolved_defer = Workbench._resolve_resume_actor_tools(wb, mutated_defer, robot_model_id=emb.robot_model_id)
        self.assertEqual(digest(unresolved_defer), digest(mutated_defer))
        self.assertNotEqual(digest(unresolved_defer), digest(archived_variant))

        mutated_disabled = current_tools[1:]
        unresolved_disabled = Workbench._resolve_resume_actor_tools(wb, mutated_disabled, robot_model_id=emb.robot_model_id)
        self.assertEqual(digest(unresolved_disabled), digest(mutated_disabled))
        self.assertNotEqual(digest(unresolved_disabled), digest(archived_variant))

    def test_all_registered_embodiments_within_turn0_desc_and_codex_gate9_budgets(self) -> None:
        from ni_rua.apps.evaluation.codex_fork import CODEX_0160_SCHEMA_BYTE_LIMIT, measure_codex_0160_dynamic_tool_schema
        from ni_rua.apps.evaluation.robot_matrix import build_registered_run_contracts

        cfg = Config.load(environ={})
        f = cfg.features
        for (env_id, robot_id), (prof, contract) in build_registered_run_contracts().items():
            with self.subTest(env_id=env_id, robot_id=robot_id):
                tools = share_lines(
                    public_definitions(
                        profile=prof,
                        contract=contract,
                        vggt_height=f.vggt_height_mode,
                        object_table=f.object_table,
                        scene3d=f.scene3d,
                        observe3d=(f.object_table_observe, f.scene3d_observe, f.obs3d_action_overlay),
                        pose_skill=f.pose_skill,
                        reanchor_tracks=f.persistent_object_tracking,
                        context_delivery="delta",
                        catalog_profile="layered_v3",
                        allow_shell=True,
                        strip_schema_descriptions=True,
                    )
                )
                desc_chars = sum(len(t["description"]) for t in tools)
                self.assertLess(desc_chars, 80_000, f"{env_id}/{robot_id} desc_chars={desc_chars}")
                ra = next(t for t in tools if t["name"] == "robot_action")
                codex_m = measure_codex_0160_dynamic_tool_schema(ra["inputSchema"])
                self.assertTrue(codex_m["within_limit"], codex_m)
                self.assertLessEqual(codex_m["serialized_bytes"], CODEX_0160_SCHEMA_BYTE_LIMIT)
                self.assertLessEqual(codex_m["passes_applied"], 1)


if __name__ == "__main__":
    unittest.main()
