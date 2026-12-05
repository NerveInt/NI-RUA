"""
- test_action_model.py: The probe preserves state semantics and rejects misbound model responses.
- test_action_policy.py: Native joint policy inputs cannot silently borrow base-model semantics.
- test_stability.py: Bounded waits stop on uncertain evidence, budget, or consecutive quiet samples.
"""
import copy
from types import SimpleNamespace
import unittest
from scripts.probes.action_model_probe import probe_state, validate_actions
from ni_rua.runtime.policy.action_policy import arx_state, validate_joint_chunk
from ni_rua.runtime.actions.action_state_ledger import (
    attach_execution_ledger,
    attach_preview_ledger,
    record_execution_outcome,
)
from unittest.mock import Mock, patch
import numpy as np
from ni_rua.runtime.actions.stability import bounded_settle, validate_options

NI_RUA_TEST_TIER = "fast"


# --- Folded from tests/test_action_model.py ---

class ActionModelProbeCheck(unittest.TestCase):
    def test_state_provenance_and_response_identity(self):
        state = {"arms": {side: dict(source_kind="measurement",
            joint_names=[f"joint{i}" for i in range(1, 7)], q_rad=[offset + i / 10 for i in range(6)],
            gripper=dict(command_source_kind="command", command_normalized=offset,
                         position_source_kind="measurement", position_m=[0.123, 0.456]))
            for side, offset in (("left", 0), ("right", 1))}}
        values, fields = probe_state(state)
        self.assertEqual(values[:14], [0, .1, .2, .3, .4, .5, 0, 1, 1.1, 1.2, 1.3, 1.4, 1.5, 1])
        self.assertEqual(values[14:], [0] * 18)
        self.assertEqual(fields[6], "left/gripper:command_normalized")
        for field, value in (("q_rad", [float("nan")] * 6), ("source_kind", "command"),
                             ("joint_names", list(reversed(state["arms"]["left"]["joint_names"])))):
            bad = copy.deepcopy(state); bad["arms"]["left"][field] = value
            with self.assertRaises(ValueError): probe_state(bad)
        bad = copy.deepcopy(state); bad["arms"]["left"]["gripper"]["command_normalized"] = 2
        with self.assertRaises(ValueError): probe_state(bad)
        rows = [[i / 10] * 32 for i in range(50)]
        actions = [SimpleNamespace(get_action=lambda row=row: SimpleNamespace(tolist=lambda: row),
                    get_timestep=lambda i=i: 100 + i, get_timestamp=lambda i=i: 10.0 + i / 30)
                   for i, row in enumerate(rows)]
        self.assertEqual(validate_actions(actions, 100, 10.0)[0], rows)
        with self.assertRaisesRegex(ValueError, "identity"): validate_actions(actions, 101, 10.0)
        with self.assertRaisesRegex(ValueError, "identity"): validate_actions(actions, 100, 9.0)
        with self.assertRaisesRegex(ValueError, "length"): validate_actions(actions[:-1], 100, 10.0)
        rows[0][0] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"): validate_actions(actions, 100, 10.0)



# --- Folded from tests/test_action_policy.py ---

class ActionPolicyCheck(unittest.TestCase):
    def test_native_joint_order_and_command_provenance(self):
        state = {"arms": {side: dict(source_kind="measurement", q_rad=[i + offset for i in range(6)],
            gripper=dict(command_source_kind="command", command_normalized=offset,
                         position_m=[0.02, -0.02])) for side, offset in (("left", 0), ("right", 1))}}
        self.assertEqual(arx_state(state), [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 1])
        for field, value in (("source_kind", "command"), ("q_rad", [float("nan")] * 6),
                             ("joint_names", [f"joint{i}" for i in range(6, 0, -1)])):
            bad = copy.deepcopy(state)
            bad["arms"]["left"][field] = value
            with self.assertRaises(ValueError):
                arx_state(bad)
        bad = copy.deepcopy(state)
        bad["arms"]["right"]["gripper"]["command_source_kind"] = "measurement"
        with self.assertRaises(ValueError):
            arx_state(bad)

    def test_no_implicit_base_model_slicing_or_nonfinite_commands(self):
        with self.assertRaisesRegex(ValueError, "50_by_14"):
            validate_joint_chunk([[0] * 32 for _ in range(50)])
        chunk = [[0] * 14 for _ in range(50)]
        self.assertEqual(validate_joint_chunk(chunk), chunk)
        chunk[4][7] = float("inf")
        with self.assertRaisesRegex(ValueError, "finite"):
            validate_joint_chunk(chunk)



# --- Folded from tests/test_action_state_ledger.py ---

class _DummyHarness:
    def __init__(self):
        self.identity = {"run_id": "r1", "episode_id": "ep0", "env_instance_id": "e1", "env_generation": 0}


class ActionStateLedgerTest(unittest.TestCase):
    def test_records_failed_hotspot_and_warns_on_repeated_preview_within_15mm(self):
        harness = _DummyHarness()
        action = {
            "stages": [
                {
                    "id": "descend_grasp",
                    "kind": "move",
                    "arm": "right",
                    "action": {
                        "path": {
                            "waypoints": [
                                {"right": {"position_m": [0.10, -0.30, 0.82], "quaternion_xyzw": [0, 0, 0, 1]}}
                            ]
                        }
                    },
                }
            ]
        }
        receipt = {
            "status": "stopped",
            "batch_status": "stopped",
            "stop_reason": "endpoint_not_reached",
            "failed_stage_id": "descend_grasp",
            "completed_stage_ids": [],
            "executed_native_steps": 18,
        }
        record_execution_outcome(harness, "plan-1", action, receipt)
        record_execution_outcome(harness, "plan-2", action, receipt)

        # Next preview targeting 8 mm away triggers repeated_hotspot warning
        next_action = {
            "stages": [
                {
                    "id": "retry_grasp",
                    "kind": "move",
                    "arm": "right",
                    "action": {
                        "path": {
                            "waypoints": [
                                {"right": {"position_m": [0.105, -0.305, 0.822], "quaternion_xyzw": [0, 0, 0, 1]}}
                            ]
                        }
                    },
                }
            ]
        }
        summary = attach_preview_ledger(harness, next_action, {"status": "planned"})
        self.assertIn("episode_ledger", summary)
        self.assertEqual(summary["episode_ledger"]["actions_executed"], 2)
        self.assertIn("repeat_failure_warning", summary)
        hotspot = summary["repeat_failure_warning"][0]
        self.assertEqual(hotspot["severity"], "repeated_hotspot")
        self.assertEqual(hotspot["prior_failures"], 2)
        self.assertNotIn("guidance", hotspot)
        self.assertEqual(
            hotspot["suggested_adjustments"],
            ["position_m", "grasp_position_m", "angles_deg", "contact_region"],
        )

        res = attach_execution_ledger(harness, {"status": "completed"})
        self.assertEqual(res["episode_ledger"]["actions_executed"], 2)

        # Vertical Z nudge (+3.2 cm at same XY) still matches cylindrical hotspot
        z_nudge_action = {
            "stages": [
                {
                    "id": "retry_z_nudge",
                    "kind": "move",
                    "arm": "right",
                    "action": {
                        "path": {
                            "waypoints": [
                                {"right": {"position_m": [0.102, -0.302, 0.852], "quaternion_xyzw": [0, 0, 0, 1]}}
                            ]
                        }
                    },
                }
            ]
        }
        z_summary = attach_preview_ledger(harness, z_nudge_action, {"status": "planned"})
        self.assertIn("repeat_failure_warning", z_summary)

        # Completing a move at the same XY evicts the hotspot
        completed_receipt = {
            "status": "completed",
            "batch_status": "completed",
            "completed_stage_ids": ["retry_z_nudge"],
            "executed_native_steps": 14,
        }
        record_execution_outcome(harness, "plan-3", z_nudge_action, completed_receipt)
        post_summary = attach_preview_ledger(harness, z_nudge_action, {"status": "planned"})
        self.assertNotIn("repeat_failure_warning", post_summary)

    def test_attribute_contact_block_3d_and_compute_object_table_delta(self):
        from ni_rua.runtime.actions.action_state_ledger import attribute_contact_block_3d, compute_object_table_delta
        harness = _DummyHarness()
        before_table = dict(
            columns=["id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support", "quality"],
            table_z=0.765,
            rows=[
                ["o1", [0.10, -0.30, 0.785], 0.815, 0.765, 0.050, 0.050, 0.0, None, "table", "ok"],
                ["o2", [-0.15, -0.25, 0.780], 0.800, 0.765, 0.040, 0.040, 0.0, None, "table", "ok"],
            ],
        )
        harness._obs3d_memo = ("obs-1", {"object_table": (before_table, None, {})})
        action = {
            "based_on_observation_id": "obs-1",
            "stages": [
                {
                    "id": "descend_o1",
                    "kind": "move",
                    "arm": "right",
                    "action": {"input_grasp_pose": {"position_m": [0.112, -0.292, 0.790]}},
                }
            ],
        }
        receipt = {
            "status": "failed",
            "batch_status": "failed",
            "reason": "tracking_error",
            "failed_stage_id": "descend_o1",
            "completed_stage_ids": [],
            "executed_native_steps": 22,
            "contact_block_summary": {
                "stage_id": "descend_o1",
                "arm": "right",
                "blocked_above_target": True,
                "actual_contact_position_m": [0.112, -0.292, 0.819],
            },
        }
        record_execution_outcome(harness, "plan-3d", action, receipt)
        attr = receipt["contact_block_summary"]["contact_object_3d"]
        self.assertEqual(attr["id"], "o1")
        self.assertAlmostEqual(attr["height_above_top_m"], 0.004, places=3)
        self.assertEqual(attr["xy_offset_from_centre_m"], [0.012, 0.008])

        # Compute before/after 3D object table delta: o1 lifted by +6 cm, o2 unchanged
        after_table = dict(
            columns=before_table["columns"],
            table_z=0.765,
            rows=[
                ["o1", [0.105, -0.295, 0.845], 0.875, 0.825, 0.050, 0.050, 0.0, None, "table", "ok"],
                ["o2", [-0.150, -0.250, 0.781], 0.801, 0.765, 0.040, 0.040, 0.0, None, "table", "ok"],
                ["o3", [0.050, -0.100, 0.920], 0.950, 0.890, 0.050, 0.030, 0.0, None, "held_left", "held_fk_depth"],
            ],
        )
        delta = compute_object_table_delta(before_table, after_table)
        self.assertEqual(len(delta["moved"]), 1)
        self.assertEqual(delta["moved"][0]["before_id"], "o1")
        self.assertTrue(delta["moved"][0]["lifted"])
        self.assertEqual(delta["unchanged_count"], 1)
        self.assertEqual(delta["vacated"], [])
        self.assertEqual(delta["appeared"], [])

    def test_unknown_status_not_masked_by_batch_status_and_missing_steps_stay_none(self):
        harness = _DummyHarness()
        action = {
            "stages": [
                {
                    "id": "move_unknown",
                    "kind": "move",
                    "arm": "left",
                    "action": {
                        "path": {
                            "waypoints": [
                                {"left": {"position_m": [0.15, -0.20, 0.80], "quaternion_xyzw": [0, 0, 0, 1]}}
                            ]
                        }
                    },
                }
            ]
        }
        unknown_receipt = {
            "status": "unknown",
            "batch_status": "completed",
            "reason": "worker_timeout",
            "completed_stage_ids": [],
        }
        record_execution_outcome(harness, "plan-unknown", action, unknown_receipt)
        res = attach_execution_ledger(harness, {"status": "unknown"})
        outcome = res["episode_ledger"]["recent_outcomes"][-1]
        self.assertEqual(outcome["status"], "unknown")
        self.assertIsNone(outcome["executed_native_steps"])



# --- Folded from tests/test_stability.py ---

class StabilityTests(unittest.TestCase):
    def harness(self, budget=50):
        harness = SimpleNamespace(latest={"observation_id": "o0"}, store=object(), identity={},
                                  enable_wait=True, disabled_tools=set(), used=0)
        harness.action_budget = lambda: dict(native_steps_remaining=budget - harness.used)
        harness._action_from_args = lambda name, args: dict(args, action_id="wait" + str(harness.used))
        def execute(action, correlation):
            harness.used += action["native_steps"]
            harness.latest = dict(observation_id="o" + str(harness.used))
            return dict(receipt=dict(status="completed", completed_native_steps=action["native_steps"]))
        harness.execute = Mock(side_effect=execute)
        return harness

    def comparison(self, motion=0, status="tracked_features"):
        return dict(target=dict(status=status, points_before_px=[[0, 0], [1, 1]],
                                points_after_px=[[motion, 0], [motion+1, 1]]))

    def run_settle(self, harness, evidence=None, **options):
        with patch("ni_rua.runtime.actions.stability._camera_pose", return_value=(np.eye(4), dict(width=100, height=100))), \
             patch("ni_rua.perception.visual_feedback.compare_observations", return_value=evidence or self.comparison()):
            return bounded_settle(harness, {"roi": [0, 0, 50, 50], **options}, {})

    def test_three_consecutive_qualified_samples_and_real_cost(self):
        harness = self.harness()
        result = self.run_settle(harness)
        self.assertEqual(result["status"], "low_visible_motion")
        self.assertEqual(result["executed_native_steps"], 15)
        self.assertEqual(harness.execute.call_count, 3)
        self.assertEqual(result["final_observation_id"], "o15")

    def test_ambiguous_visibility_is_unknown_and_stops(self):
        harness = self.harness()
        result = self.run_settle(harness, self.comparison(status="lost"))
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(harness.execute.call_count, 1)

    def test_budget_and_explicit_limit_bound_actual_waits(self):
        harness = self.harness(budget=7)
        result = self.run_settle(harness, self.comparison(2), max_native_steps=20)
        self.assertEqual(result["status"], "limit_reached")
        self.assertEqual(harness.used, 7)
        harness = self.harness()
        result = self.run_settle(harness, self.comparison(2), max_native_steps=6)
        self.assertEqual(result["status"], "limit_reached")
        self.assertEqual(harness.used, 6)

    def test_unknown_camera_and_bad_roi_do_not_advance_world(self):
        harness = self.harness()
        with patch("ni_rua.runtime.actions.stability._camera_pose", side_effect=ValueError("camera_unknown")):
            result = bounded_settle(harness, dict(roi=[0, 0, 20, 20]), {})
        self.assertEqual(result["status"], "unknown")
        harness.execute.assert_not_called()
        result = self.run_settle(harness, roi=[90, 0, 50, 50])
        self.assertEqual(result["reason"], "settle_roi_out_of_bounds")
        harness.execute.assert_not_called()

    def test_invalid_request_rejected_before_wait(self):
        for options in ({}, dict(roi=[0, 0, 20, 20], max_native_steps=51),
                        dict(roi=[0, 0, 20, 20], max_motion_px=float("nan"))):
            with self.assertRaises(ValueError):
                validate_options(options)



class P1ContractsRegressionTests(unittest.TestCase):
    """P1-3 与 P1-4 契约回归测试（双入口 Schema 校验 + 运行时行为）。"""

    def _make_harness(self, preview_fn, execute_fn=None):
        import json
        import tempfile
        import threading
        from copy import deepcopy
        from pathlib import Path
        from ni_rua.core.observation_policy import ACTOR_PROFILE
        from ni_rua.core.storage.store import Store
        from ni_rua.robot.model.embodiments import ARX_X5_PROFILE
        from ni_rua.runtime.tools.builtins import create_registry

        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        identity = dict(run_id="p1-contracts", episode_id="ep1", env_instance_id="fixture", env_generation=1)
        store = Store(tmp / "store", identity)
        self.addCleanup(store.close)
        rs = {
            "arms": {
                "left": {"q_rad": [0.0] * 6, "ee_pose": {"position_m": [0.2, 0.2, 0.9], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}},
                "right": {"q_rad": [0.0] * 6, "ee_pose": {"position_m": [0.2, -0.2, 0.9], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}},
            }
        }
        rs_ref = store.put_artifact(json.dumps(rs).encode("utf-8"), "robot_state", "application/json")
        obs = {
            **identity,
            "schema_version": "0.1",
            "world_kind": "observed",
            "observation_profile": ACTOR_PROFILE,
            "observation_id": "obs_1",
            "sim_step": 0,
            "step_domain": "sim_step",
            "robot_state_ref": rs_ref,
            "cameras": [],
        }
        store.save("observation", "obs_1", obs)
        obs2 = dict(obs, observation_id="obs_2", sim_step=5)
        store.save("observation", "obs_2", obs2)

        def _default_exec(action, correlation):
            return {
                "request": action,
                "receipt": {
                    "action_id": action["action_id"],
                    "status": "completed",
                    "batch_status": "completed",
                    "result_observation_id": "obs_2",
                    "executed_native_steps": 5,
                    "physics_advanced": True,
                    "stage_results": {st["id"]: {"status": "completed"} for st in action["stages"]},
                },
                "current_observation_id": "obs_2",
                "result_observation_is_current": True,
            }

        from ni_rua.robot.motion import arx_actions as _arx_actions
        caps = {
            "arms": ["left", "right"],
            "mode": "absolute",
            "frame_id": ARX_X5_PROFILE.frame_id,
            "tcp_config_id": ARX_X5_PROFILE.tcp_config_id,
            "limits_profile": ARX_X5_PROFILE.limits_profiles[0],
            "limits_profiles": list(ARX_X5_PROFILE.limits_profiles),
            "action_types": ["EEAction", "BatchAction"],
        }
        robot = SimpleNamespace(
            preview_batch=Mock(side_effect=preview_fn),
            capabilities=lambda: caps,
            compile_action=_arx_actions.compile_action,
            validate_action=lambda *a, **kw: None,
        )
        harness = SimpleNamespace(
            store=store,
            identity=identity,
            capabilities=caps,
            embodiment=ARX_X5_PROFILE,
            resolved_contract=None,
            config=SimpleNamespace(features=SimpleNamespace(default_motion_speed_scale=1.0, default_stall_guard_preset=None)),
            observation_profile=ACTOR_PROFILE,
            robot=robot,
            lock=threading.RLock(),
            robot_lock=threading.RLock(),
            accepting=True,
            active_action=False,
            latest=obs,
            current_observation=lambda: obs,
            action_budget=lambda: {
                "native_steps_used": 0,
                "native_steps_limit": 400,
                "native_steps_remaining": 400,
                "per_request_native_limit": 300,
                "source": "native_execution_accounting",
                "unknown_values_are_null": True,
                "semantics": "test",
            },
            execute=Mock(side_effect=execute_fn or _default_exec),
            observation_content=lambda bundle, corr, **kw: [],
            observation_pipeline=SimpleNamespace(enrich=lambda *a, **kw: SimpleNamespace(parts=())),
            tool_registry=create_registry(),
        )
        return harness

    def test_dual_entry_schema_validation_for_p1_contracts(self):
        from copy import deepcopy
        from ni_rua.core.tool_errors import ToolInputError
        from ni_rua.runtime.tools.builtins import create_registry
        from ni_rua.runtime.actions.unified_actions import validate_raw_action_presets

        registry = create_registry()
        valid_args = {
            "mode": "preflight",
            "observation_id": "obs_1",
            "stage_defaults": {"arm": "right", "speed_preset": "slow", "tolerance_preset": "normal"},
            "reachability_probe": {"yaw_range_deg": [-180, 180], "yaw_step_deg": 45, "pitch_range_deg": [-30, 30], "pitch_step_deg": 15},
            "post_measure": [{"kind": "focus_view", "track": "o1", "scale": 2}],
            "stages": [
                {
                    "id": "grasp",
                    "kind": "move",
                    "grasp_position_m": [0.18, -0.15, 0.82],
                    "angles_deg": [0.0, 0.0, -45.0],
                    "pose_alternatives": [{"yaw_offset_deg": 90.0}, {"angles_deg": [-15.0, 0.0, 135.0]}],
                },
                {"id": "close", "kind": "gripper", "goal_normalized": 0.0},
                {"id": "check", "kind": "observe", "reason": "verify"},
            ],
        }
        for role in ("actor", "program"):
            registry.validate("robot_action", valid_args, role=role)
        validate_raw_action_presets(valid_args)

        # 超过 8 个备选位姿、非法 post_measure、超大栅格均在双入口被拒
        too_many_alts = deepcopy(valid_args)
        too_many_alts["stages"][0]["pose_alternatives"] = [{"yaw_offset_deg": i * 10.0} for i in range(9)]
        for role in ("actor", "program"):
            with self.assertRaises(ToolInputError):
                registry.validate("robot_action", too_many_alts, role=role)

        bad_probe = deepcopy(valid_args)
        bad_probe["reachability_probe"] = {"yaw_range_deg": [-180, 180], "yaw_step_deg": 10, "pitch_range_deg": [-90, 90], "pitch_step_deg": 5}
        with self.assertRaisesRegex(ValueError, "reachability_probe_grid_too_large"):
            validate_raw_action_presets(bad_probe)

        missing_arm_without_default = deepcopy(valid_args)
        missing_arm_without_default["stage_defaults"] = {"speed_preset": "slow"}
        for role in ("actor", "program"):
            with self.assertRaises(ToolInputError):
                registry.validate("robot_action", missing_arm_without_default, role=role)

    def test_pose_alternatives_strict_order_principal_branch_and_no_hidden_search(self):
        from copy import deepcopy
        from ni_rua.runtime.actions.unified_actions import dispatch

        seen_calls = []

        def _preview(action):
            st = action["stages"][0]
            seen_calls.append(deepcopy(st))
            idx = len(seen_calls) - 1
            if idx == 0:
                return {"status": "failed", "reason": "path_infeasible", "failed_stage_id": "grasp", "failed_arm": "right", "physics_advanced": False, "executed_native_steps": 0}
            if idx == 1:
                return {
                    "status": "failed",
                    "reason": "motion_safety_rejected",
                    "failed_stage_id": "grasp",
                    "failed_arm": "right",
                    "motion_safety_checks": [{"stage_id": "grasp", "enabled": True, "status": "reject", "arms": {"right": {"status": "reject", "reasons": ["abnormal_joint_travel"]}}}],
                    "physics_advanced": False,
                    "executed_native_steps": 0,
                }
            return {
                "status": "planned",
                "plan_id": "native-p1",
                "planned_native_steps": 12,
                "nominal_sim_time_s": 0.4,
                "stage_costs": {"grasp": {"arm": "right", "kind": "move", "start_native_step": 0, "end_native_step": 12, "native_steps": 12}},
                "trajectory_data": {"samples": [], "stages": {}},
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        harness = self._make_harness(_preview)
        resp = dispatch(
            harness,
            {
                "mode": "preflight",
                "observation_id": "obs_1",
                "stages": [
                    {
                        "id": "grasp",
                        "kind": "move",
                        "arm": "right",
                        "grasp_position_m": [0.18, -0.15, 0.82],
                        "angles_deg": [0.0, 0.0, 150.0],
                        "pose_alternatives": [
                            {"yaw_offset_deg": 60.0},   # 150 + 60 -> -150 deg (主值分支 [-180, 180))
                            {"angles_deg": [-15.0, 0.0, 180.0], "position_offset_m": [0.0, 0.0, 0.01]},  # 180 -> -180
                        ],
                    }
                ],
            },
        )
        self.assertEqual(resp.kind, "plan")
        self.assertEqual(resp.data["status"], "planned")
        self.assertEqual(resp.data["effective_pose_index"], {"grasp": 2})
        report = resp.data["pose_alternatives_report"]["grasp"]
        self.assertEqual(report["tried_count"], 3)
        self.assertEqual([r["pose_index"] for r in report["rejected_candidates"]], [0, 1])
        self.assertEqual([r["reason"] for r in report["rejected_candidates"]], ["path_infeasible", "motion_safety_rejected"])
        self.assertEqual(report["selected_pose"]["angles_deg"], [-15.0, 0.0, -180.0])
        self.assertEqual(report["selected_pose"]["grasp_position_m"], [0.18, -0.15, 0.83])
        # 验证主值分支折叠与严禁隐式对称翻转搜索
        self.assertEqual(report["rejected_candidates"][1]["pose"]["angles_deg"], [0.0, 0.0, -150.0])
        self.assertTrue(all(st.get("allow_jaw_symmetry") is False for st in seen_calls))

    def test_path_infeasible_attaches_advisory_reachability_grid_only_on_infeasible(self):
        from ni_rua.runtime.actions.unified_actions import dispatch

        def _fail_infeasible(_action):
            return {
                "status": "failed",
                "reason": "path_infeasible",
                "failed_stage_id": "grasp",
                "failed_arm": "right",
                "failure_feedback": {"stage_id": "grasp"},
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        harness = self._make_harness(_fail_infeasible)
        resp = dispatch(
            harness,
            {
                "mode": "preflight",
                "observation_id": "obs_1",
                "reachability_probe": {"yaw_range_deg": [-90, 90], "yaw_step_deg": 90, "pitch_range_deg": [-15, 15], "pitch_step_deg": 15},
                "stages": [
                    {"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [0.0, 0.0, 0.0]}
                ],
            },
        )
        grid = resp.data["failure_feedback"]["reachability_grid"]
        self.assertTrue(grid["advisory"])
        self.assertEqual(grid["status"], "ok")
        self.assertEqual(grid["yaw_deg_values"], [-90.0, 0.0, 90.0])
        self.assertEqual(grid["pitch_deg_values"], [-15.0, 0.0, 15.0])
        self.assertEqual(grid["total_cells"], 9)
        self.assertEqual(len(grid["feasible_mask"]), 3)
        self.assertEqual(len(grid["feasible_mask"][0]), 3)

        # enabled=False 时不附带栅格
        resp_off = dispatch(
            harness,
            {
                "mode": "preflight",
                "observation_id": "obs_1",
                "reachability_probe": {"enabled": False},
                "stages": [
                    {"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [0.0, 0.0, 0.0]}
                ],
            },
        )
        self.assertNotIn("reachability_grid", resp_off.data.get("failure_feedback") or {})

    def test_stage_defaults_inheritance_and_post_measure_preserves_receipt(self):
        from copy import deepcopy
        from ni_rua.runtime.actions.unified_actions import dispatch

        captured_actions = []

        def _plan_ok(action):
            captured_actions.append(deepcopy(action))
            return {
                "status": "planned",
                "plan_id": "native-p2",
                "planned_native_steps": 10,
                "nominal_sim_time_s": 0.3,
                "stage_costs": {st["id"]: {"arm": st.get("arm"), "kind": st["kind"], "start_native_step": 0, "end_native_step": 5, "native_steps": 5} for st in action["stages"]},
                "trajectory_data": {"samples": [], "stages": {}},
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        harness = self._make_harness(_plan_ok)
        with patch("ni_rua.core.presentation.feedback_delivery.action_trajectory_feedback", return_value=(None, [])):
            resp = dispatch(
                harness,
                {
                    "mode": "direct",
                    "observation_id": "obs_1",
                    "stage_defaults": {
                        "arm": "right",
                        "speed_preset": "slow",
                        "tolerance_preset": "relaxed",
                        "grip_guard_preset": "rigid_object",
                    },
                    "post_measure": [{"kind": "focus_view", "track": "o_missing"}],
                    "stages": [
                        {"id": "m1", "kind": "move", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [0.0, 0.0, 0.0]},
                        {"id": "m2", "kind": "move", "grasp_position_m": [0.18, -0.15, 0.90], "angles_deg": [0.0, 0.0, 0.0], "position_tolerance_m": 0.005},
                        {"id": "g1", "kind": "gripper", "goal_normalized": 0.0},
                        {"id": "obs", "kind": "observe", "reason": "check"},
                    ],
                },
            )
        # 1) 验证 stage_defaults 原子组继承：m1 继承 relaxed，m2 显式 position_tolerance_m 阻止整组继承，g1 继承 arm+grip_guard，obs 不继承 arm
        compiled = captured_actions[0]["stages"]
        self.assertEqual(compiled[0]["arm"], "right")
        self.assertEqual(compiled[0]["action"]["path"]["tolerance_preset"], "relaxed")
        self.assertEqual(compiled[1]["action"]["path"]["position_tolerance_m"], 0.005)
        self.assertNotEqual(compiled[1]["action"]["path"].get("tolerance_preset"), "relaxed")
        self.assertEqual(compiled[2]["arm"], "right")
        self.assertEqual(compiled[2]["grip_guard_preset"], "rigid_object")
        self.assertIsNone(compiled[3].get("arm"))

        # 2) 验证 post_measure 在终态缺失目标时返回类型化 unavailable，绝不篡改或重放物理回执
        self.assertEqual(harness.execute.call_count, 1)
        self.assertEqual(resp.kind, "action")
        self.assertEqual(resp.data["receipt"]["status"], "completed")
        self.assertEqual(resp.data["post_measure_results"][0]["status"], "unavailable")
        self.assertTrue(resp.data["post_measure_results"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
