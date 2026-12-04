"""Unit tests for OpenCode per-turn JSON text budget, image feedback policy defaults, and Turn-0 prompt pruning."""

from __future__ import annotations

import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from ni_rua.core.config import Config
from ni_rua.core.contracts import canonical
from ni_rua.core.presentation.feedback_delivery import ACTION_IMAGE_POLICIES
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
    def test_ni_rua_json_and_config_defaults_stop_25mib_stripping(self) -> None:
        raw_prod = json.loads((REPO_ROOT / "configs" / "ni-rua.json").read_text(encoding="utf-8"))
        raw_example = json.loads((REPO_ROOT / "configs" / "ni-rua.example.json").read_text(encoding="utf-8"))

        self.assertEqual(raw_prod["images"]["action_feedback_policy"], "on_anomaly")
        self.assertIs(raw_prod["features"]["obs3d_action_overlay"], False)
        self.assertEqual(raw_example["images"]["action_feedback_policy"], "on_anomaly")
        self.assertIs(raw_example["features"]["obs3d_action_overlay"], False)

        cfg_default = Config()
        cfg_loaded = Config.load(environ={})
        for cfg in (cfg_default, cfg_loaded):
            self.assertEqual(cfg.images.action_feedback_policy, "on_anomaly")
            self.assertFalse(cfg.features.obs3d_action_overlay)
            self.assertIn(cfg.images.action_feedback_policy, ACTION_IMAGE_POLICIES)

        # Explicit overrides remain supported for every valid policy choice.
        for policy in ACTION_IMAGE_POLICIES:
            overridden = Config.from_dict({"images": {"action_feedback_policy": policy}})
            self.assertEqual(overridden.images.action_feedback_policy, policy)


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


if __name__ == "__main__":
    unittest.main()
