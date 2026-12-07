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

    def test_pose_alternatives_coupled_group_approach_tilt_delta_pos_and_explicit_jaw_symmetry(self):
        from copy import deepcopy
        from ni_rua.runtime.actions.unified_actions import dispatch

        seen_batches = []

        def _preview(action):
            seen_batches.append(deepcopy(action["stages"]))
            idx = len(seen_batches) - 1
            if idx == 0:
                # 首次尝试：hover 通过但 grasp 在主位姿 0 处失败，触发 group="pick" 同步切换
                return {
                    "status": "failed",
                    "reason": "path_infeasible",
                    "failed_stage_id": "grasp",
                    "failed_arm": "right",
                    "physics_advanced": False,
                    "executed_native_steps": 0,
                }
            return {
                "status": "planned",
                "plan_id": "native-p-grp",
                "planned_native_steps": 16,
                "nominal_sim_time_s": 0.5,
                "stage_costs": {
                    st["id"]: {"arm": "right", "kind": "move", "start_native_step": 0, "end_native_step": 8, "native_steps": 8}
                    for st in action["stages"]
                },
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
                        "id": "hover",
                        "kind": "move",
                        "arm": "right",
                        "grasp_position_m": [0.18, -0.15, 0.88],
                        "angles_deg": [0.0, 0.0, -30.0],
                        "pose_alternatives": [
                            {"group": "pick", "approach_tilt_deg": 20.0, "delta_position_m": [0.0, 0.0, 0.02], "contact_region": "fingertip"},
                        ],
                    },
                    {
                        "id": "grasp",
                        "kind": "move",
                        "arm": "right",
                        "grasp_position_m": [0.18, -0.15, 0.82],
                        "angles_deg": [0.0, 0.0, -30.0],
                        "pose_alternatives": [
                            {"group": "pick", "approach_tilt_deg": 20.0, "delta_position_m": [0.0, 0.0, 0.02], "allow_jaw_symmetry": True},
                        ],
                    },
                ],
            },
        )
        self.assertEqual(resp.kind, "plan")
        self.assertEqual(resp.data["status"], "planned")
        self.assertEqual(len(seen_batches), 2)
        # 1) 耦合组同步切换：grasp 失败后 hover 与 grasp 同步切至索引 1
        self.assertEqual(resp.data["effective_pose_index"], {"hover": 1, "grasp": 1})
        rep = resp.data["pose_alternatives_report"]
        self.assertEqual(rep["hover"]["group"], "pick")
        self.assertEqual(rep["grasp"]["group"], "pick")
        self.assertEqual(rep["grasp"]["coupled_stage_ids"], ["hover", "grasp"])
        # 2) 验证 approach_tilt_deg=20 绕局部闭合轴倾斜的精确角度与 delta_position_m 位移
        self.assertEqual(rep["hover"]["selected_pose"]["angles_deg"], [-20.0, 0.0, -30.0])
        self.assertEqual(rep["hover"]["selected_pose"]["grasp_position_m"], [0.18, -0.15, 0.9])
        self.assertEqual(rep["hover"]["selected_pose"]["contact_region"], "fingertip")
        self.assertEqual(rep["grasp"]["selected_pose"]["angles_deg"], [-20.0, 0.0, -30.0])
        self.assertEqual(rep["grasp"]["selected_pose"]["grasp_position_m"], [0.18, -0.15, 0.84])
        self.assertTrue(rep["grasp"]["selected_pose"]["allow_jaw_symmetry"])
        # 3) 验证未显式设 allow_jaw_symmetry 时保持 False，显式传 True 时按备选项精确透传，且 group 不泄漏入编译后阶段
        self.assertIs(seen_batches[0][0]["allow_jaw_symmetry"], False)
        self.assertIs(seen_batches[0][1]["allow_jaw_symmetry"], False)
        self.assertIs(seen_batches[1][0]["allow_jaw_symmetry"], False)
        self.assertIs(seen_batches[1][1]["allow_jaw_symmetry"], True)
        self.assertTrue(all("group" not in st for batch in seen_batches for st in batch))

        # 4) 验证冲突字段在 JSON Schema 入口与运行时 materialize_pose_candidate 双入口均被立即拒绝
        from jsonschema.exceptions import ValidationError
        from ni_rua.runtime.actions.pose_alternatives import materialize_pose_candidate

        base_stage = {
            "id": "grasp",
            "kind": "move",
            "arm": "right",
            "grasp_position_m": [0.18, -0.15, 0.82],
            "angles_deg": [0.0, 0.0, 0.0],
        }
        for bad_alt in (
            {"position_offset_m": [0, 0, 0.01], "delta_position_m": [0, 0, 0.02]},
            {"approach_tilt_deg": 20.0, "angles_deg": [0.0, 0.0, 0.0]},
            {"group": "", "delta_position_m": [0, 0, 0.02]},
        ):
            with self.assertRaises((ValueError, ValidationError)):
                dispatch(
                    harness,
                    {
                        "mode": "preflight",
                        "observation_id": "obs_1",
                        "stages": [{**base_stage, "pose_alternatives": [bad_alt]}],
                    },
                )
            with self.assertRaises(ValueError):
                materialize_pose_candidate(base_stage, bad_alt)

    def test_pose_alternatives_recovers_from_swept_envelope_lateral_collision_and_preserves_block_when_exhausted(self):
        from ni_rua.runtime.actions.unified_actions import dispatch

        def _plan_ok(action):
            return {
                "status": "planned",
                "plan_id": "native-p-sweep",
                "planned_native_steps": 10,
                "nominal_sim_time_s": 0.3,
                "stage_costs": {"transit": {"arm": "right", "kind": "move", "start_native_step": 0, "end_native_step": 10, "native_steps": 10}},
                "trajectory_data": {"samples": [], "stages": {}},
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        def _audit_low_collides(_harness, action, _obs_id, stage_plans=None):
            gp = action["stages"][0]["action"]["input_grasp_pose"]
            gp_arm = gp["right"] if "right" in gp else gp
            z_m = gp_arm["position_m"][2]
            if z_m < 0.85:
                return (
                    {
                        "status": "risk",
                        "blocking_risks": [
                            {
                                "code": "swept_envelope_lateral_collision",
                                "stage_id": "transit",
                                "arm": "right",
                                "object_id": "o2",
                                "lateral_sweep_m": 0.12,
                                "xy_penetration_m": 0.02,
                                "below_top_z_m": 0.04,
                                "object_top_z_m": 0.84,
                                "suggested_clearance_z_m": 0.855,
                                "message": "low lateral sweep penetrates o2",
                            }
                        ],
                        "advisory_notes": [],
                    },
                    [],
                )
            return ({"status": "aligned", "blocking_risks": [], "advisory_notes": []}, [])

        harness = self._make_harness(_plan_ok)
        with patch("ni_rua.runtime.actions.grasp_preview_3d.audit_batch_grasp_3d", side_effect=_audit_low_collides):
            # 1) 显式提供抬高备选时，扫掠碰撞自动切至索引 1 并干净通过
            resp_ok = dispatch(
                harness,
                {
                    "mode": "preflight",
                    "observation_id": "obs_1",
                    "stages": [
                        {
                            "id": "transit",
                            "kind": "move",
                            "arm": "right",
                            "grasp_position_m": [0.18, -0.15, 0.80],
                            "angles_deg": [0.0, 0.0, 0.0],
                            "pose_alternatives": [{"delta_position_m": [0.0, 0.0, 0.06]}],
                        }
                    ],
                },
            )
            self.assertEqual(resp_ok.data["status"], "planned")
            self.assertEqual(resp_ok.data["effective_pose_index"], {"transit": 1})
            self.assertEqual(resp_ok.data["blocking_risks"], [])
            rep = resp_ok.data["pose_alternatives_report"]["transit"]
            self.assertEqual(rep["rejected_candidates"][0]["reason"], "swept_envelope_lateral_collision")
            self.assertEqual(rep["rejected_candidates"][0]["detail"]["suggested_clearance_z_m"], 0.855)

            # 2) 所有备选仍触发扫掠碰撞时，100% 保留阻断，绝不静默放行
            resp_blocked = dispatch(
                harness,
                {
                    "mode": "preflight",
                    "observation_id": "obs_1",
                    "stages": [
                        {
                            "id": "transit",
                            "kind": "move",
                            "arm": "right",
                            "grasp_position_m": [0.18, -0.15, 0.78],
                            "angles_deg": [0.0, 0.0, 0.0],
                            "pose_alternatives": [{"delta_position_m": [0.0, 0.0, 0.02]}],
                        }
                    ],
                },
            )
            self.assertEqual(resp_blocked.data["blocking_risks"][0]["code"], "swept_envelope_lateral_collision")

    def test_path_infeasible_causal_split_and_target_anchored_reachability_grid(self):
        from ni_rua.perception.external import ik_prefilter
        from ni_rua.runtime.actions.unified_actions import dispatch

        # 1) endpoint_self_collision：透出碰撞连杆对并更新 cause_status
        def _fail_self_collision(_action):
            return {
                "status": "failed",
                "reason": "path_infeasible",
                "failed_stage_id": "grasp",
                "failed_arm": "right",
                "failure_feedback": {
                    "failure_stage": "inverse_kinematics",
                    "cause_status": "undetermined",
                    "solver_summary": [{"stage": "ik", "successful_seed_count": 0, "min_position_error_m": 0.0002, "min_orientation_error_rad": 0.001}],
                    "candidates": [
                        {
                            "stage": "ik",
                            "position_error_m": 0.0002,
                            "orientation_error_rad": 0.001,
                            "constraint_witness": {
                                "collision_model_witnesses": [
                                    {"kind": "self_collision", "link_names": ["link4", "link6"], "penetration_m": 0.012}
                                ],
                                "joint_limit_violations": [],
                            },
                        }
                    ],
                },
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        batch_calls = []

        def _fake_batch_ik(arm, positions_m, angles_deg_list, **kwargs):
            batch_calls.append((arm, len(positions_m), kwargs.get("contact_region")))
            return [{"reachable": True, "reason": "ok", "min_joint_margin_rad": 0.25} for _ in positions_m]

        harness_sc = self._make_harness(_fail_self_collision)
        with patch.object(ik_prefilter, "check_poses_reachability_batch", _fake_batch_ik, create=True):
            resp_sc = dispatch(
                harness_sc,
                {
                    "mode": "preflight",
                    "observation_id": "obs_1",
                    "stages": [
                        {"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [45.0, 0.0, -17.0]}
                    ],
                },
            )
        fb_sc = resp_sc.data["failure_feedback"]
        self.assertEqual(fb_sc["infeasibility_kind"], "endpoint_self_collision")
        self.assertIs(fb_sc["endpoint_ik_reachable"], False)
        self.assertEqual(fb_sc["cause_status"], "self_collision_witnessed")
        self.assertEqual(fb_sc["colliding_link_pairs"], [["link4", "link6"]])
        self.assertEqual(resp_sc.data["blocking_risks"][0]["infeasibility_kind"], "endpoint_self_collision")
        self.assertEqual(resp_sc.data["blocking_risks"][0]["colliding_link_pairs"], [["link4", "link6"]])
        # 验证默认探针锚定在请求位姿 [45, 0, -17]，且优先走 check_poses_reachability_batch 批查接口
        grid_sc = fb_sc["reachability_grid"]
        self.assertTrue(grid_sc["anchored_to_requested_pose"])
        self.assertIn(45.0, grid_sc["pitch_deg_values"])
        self.assertIn(-17.0, grid_sc["yaw_deg_values"])
        self.assertIn(163.0, grid_sc["yaw_deg_values"])
        self.assertTrue(grid_sc["feasible_approach_tilts"])
        self.assertIs(grid_sc["fingertip_reachable"], True)
        self.assertEqual(grid_sc["other_arm_reachable"]["arm"], "left")
        self.assertIs(grid_sc["z_plus_0_03m_reachable"], True)
        self.assertGreaterEqual(len(batch_calls), 2)

        # 2) path_planning_blocked：终点 IK 已可达，默认探针跳过冗余扫格
        def _fail_path_blocked(_action):
            return {
                "status": "failed",
                "reason": "path_infeasible",
                "failed_stage_id": "grasp",
                "failed_arm": "right",
                "failure_feedback": {
                    "failure_stage": "path_planning",
                    "cause_status": "undetermined",
                    "solver_summary": [{"stage": "ik", "successful_seed_count": 4, "min_position_error_m": 1e-6, "min_orientation_error_rad": 1e-5}],
                    "candidates": [{"stage": "trajopt", "constraint_witness": {"collision_model_witnesses": [], "joint_limit_violations": []}}],
                },
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        harness_pp = self._make_harness(_fail_path_blocked)
        resp_pp = dispatch(
            harness_pp,
            {
                "mode": "preflight",
                "observation_id": "obs_1",
                "stages": [
                    {"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [0.0, 0.0, 0.0]}
                ],
            },
        )
        fb_pp = resp_pp.data["failure_feedback"]
        self.assertEqual(fb_pp["infeasibility_kind"], "path_planning_blocked")
        self.assertIs(fb_pp["endpoint_ik_reachable"], True)
        self.assertEqual(fb_pp["cause_status"], "endpoint_ik_feasible_path_blocked")
        self.assertEqual(fb_pp["reachability_grid"]["status"], "skipped")
        self.assertEqual(fb_pp["reachability_grid"]["reason"], "endpoint_ik_already_reachable")

        # 3) 紧容差下 IK 明确失败（err=0.004m > tol=0.001m, succ=0, solver_success=False）严禁按魔法数误判 endpoint_ik_reachable=True
        def _fail_tight_tol(_action):
            return {
                "status": "failed",
                "reason": "path_infeasible",
                "failed_stage_id": "grasp",
                "failed_arm": "right",
                "failure_feedback": {
                    "failure_stage": "path_planning",
                    "cause_status": "undetermined",
                    "solver_summary": [{"stage": "ik", "successful_seed_count": 0, "feasible_seed_count": 0, "min_position_error_m": 0.004, "min_orientation_error_rad": 0.02}],
                    "candidates": [
                        {
                            "stage": "ik",
                            "solver_success": False,
                            "solver_feasible": False,
                            "position_error_m": 0.004,
                            "orientation_error_rad": 0.02,
                            "position_tolerance_m": 0.001,
                            "orientation_tolerance_rad": 0.01,
                            "constraint_witness": {"collision_model_witnesses": [], "joint_limit_violations": []},
                        }
                    ],
                },
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        harness_tight = self._make_harness(_fail_tight_tol)
        with patch.object(ik_prefilter, "check_poses_reachability_batch", _fake_batch_ik, create=True):
            resp_tight = dispatch(
                harness_tight,
                {
                    "mode": "preflight",
                    "observation_id": "obs_1",
                    "stages": [
                        {"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [110.0, 0.0, -30.0]}
                    ],
                },
            )
        fb_tight = resp_tight.data["failure_feedback"]
        self.assertIs(fb_tight["endpoint_ik_reachable"], False)
        self.assertEqual(fb_tight["cause_status"], "path_planning_failed")
        grid_tight = fb_tight["reachability_grid"]
        self.assertEqual(grid_tight["status"], "ok")
        # 4) 验证大 pitch（110°）按规范域 [-180, 180) 锚定，不截断至 90°
        self.assertEqual(grid_tight["pitch_deg_values"], [80.0, 95.0, 110.0, 125.0, 140.0])

        # 5) 验证水平侧抓 [90,0,0] 与俯视 [0,0,0] 严格遵循 q_0 * q_tilt(Y_local) * q_sym(X_local) 且非对称夹爪禁用 jaw_flipped
        import math
        from types import SimpleNamespace
        import numpy as np
        from ni_rua.core.pose_math import angles_deg_to_quat_wxyz, quat_wxyz_to_matrix
        from ni_rua.runtime.actions.pose_alternatives import build_path_infeasible_reachability_grid
        from ni_rua.robot.model.embodiments import ARX_X5_PROFILE

        for req_ang, expected_tilt in (([90.0, 0.0, 0.0], 15.0), ([0.0, 0.0, 0.0], 30.0)):
            with patch.object(ik_prefilter, "check_poses_reachability_batch", _fake_batch_ik, create=True):
                g_sym = build_path_infeasible_reachability_grid(
                    harness_sc,
                    {"robot_state": {}, "robot_model": {}},
                    {"stages": [{"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": req_ang}]},
                    {"reason": "path_infeasible", "failed_stage_id": "grasp", "failed_arm": "right"},
                    profile=ARX_X5_PROFILE,
                )
            a0 = quat_wxyz_to_matrix(angles_deg_to_quat_wxyz(*req_ang))[:, 0]
            pair_items = [it for it in g_sym["feasible_approach_tilts"] if math.isclose(it["approach_tilt_deg"], expected_tilt)]
            self.assertEqual({it["jaw_flipped"] for it in pair_items}, {False, True})
            axes = [quat_wxyz_to_matrix(angles_deg_to_quat_wxyz(*it["angles_deg"]))[:, 0] for it in pair_items]
            for ax in axes:
                self.assertAlmostEqual(math.degrees(math.acos(float(np.clip(np.dot(a0, ax), -1.0, 1.0)))), abs(expected_tilt), places=2)
            # jaw_flipped=False 与 True 必须朝同一世界接近方向倾斜（分离角 0°）
            self.assertLess(math.degrees(math.acos(float(np.clip(np.dot(axes[0], axes[1]), -1.0, 1.0)))), 1e-2)

        # 非对称夹爪（rotational_symmetry_order=1 及已注册 so101）严禁探测或输出 jaw_flipped=True
        base_tol_fields = {
            k: getattr(ARX_X5_PROFILE, k)
            for k in ("pose_inputs", "default_tolerance", "tolerance_presets", "default_tolerance_preset")
        }
        for asym_profile in (
            SimpleNamespace(
                **base_tol_fields,
                robot_model_id="so101",
                arms=("right",),
                gripper=SimpleNamespace(contact_sections=None),
            ),
            SimpleNamespace(
                **base_tol_fields,
                robot_model_id="custom-asym-arm",
                arms=("right",),
                rotational_symmetry_order=1,
                gripper=SimpleNamespace(contact_sections=None, rotational_symmetry_order=1),
            ),
        ):
            with patch.object(ik_prefilter, "check_poses_reachability_batch", _fake_batch_ik, create=True):
                g_asym = build_path_infeasible_reachability_grid(
                    harness_sc,
                    {"robot_state": {}, "robot_model": {}},
                    {"stages": [{"id": "grasp", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [90.0, 0.0, 0.0]}]},
                    {"reason": "path_infeasible", "failed_stage_id": "grasp", "failed_arm": "right"},
                    profile=asym_profile,
                )
            self.assertTrue(g_asym["feasible_approach_tilts"])
            self.assertTrue(all(it["jaw_flipped"] is False for it in g_asym["feasible_approach_tilts"]))

    def test_dispatch_idempotency_key_matches_default_action_mode(self):
        from ni_rua.runtime.actions.unified_actions import UNIFIED_TOOL_RESULTS_SLOT, dispatch, slot_get

        calls = []

        def _plan_ok(action):
            calls.append(action)
            return {
                "status": "planned",
                "plan_id": "native-p-idem",
                "planned_native_steps": 6,
                "nominal_sim_time_s": 0.2,
                "stage_costs": {"m1": {"arm": "right", "kind": "move", "start_native_step": 0, "end_native_step": 6, "native_steps": 6}},
                "trajectory_data": {"samples": [], "stages": {}},
                "physics_advanced": False,
                "executed_native_steps": 0,
            }

        harness = self._make_harness(_plan_ok)
        harness.capabilities["unified_action"] = {
            "available": True,
            "modes": ["preview", "preflight", "execute", "execute_if_clean", "inspect", "direct"],
        }
        req = {
            "observation_id": "obs_1",
            "stages": [{"id": "m1", "kind": "move", "arm": "right", "grasp_position_m": [0.18, -0.15, 0.82], "angles_deg": [0.0, 0.0, 0.0]}],
        }
        corr = {"tool_call_id": "tc-default-mode-idem"}
        with patch("ni_rua.core.presentation.feedback_delivery.action_trajectory_feedback", return_value=(None, [])):
            first = dispatch(harness, req, correlation=corr)
            second = dispatch(harness, req, correlation=corr)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first.data["plan_id"], second.data["plan_id"])
        cache = slot_get(harness, UNIFIED_TOOL_RESULTS_SLOT, legacy_attr="_unified_tool_results")
        self.assertIn((None, "tc-default-mode-idem", "execute_if_clean"), cache)

    def test_grasp_contact_feedback_ee_and_batch_arx_x5_and_panda_e2e(self):
        import math
        from pathlib import Path
        import tempfile
        from ni_rua.core.config import Config
        from ni_rua.core.storage.store import Store
        from ni_rua.robot.embodiments.arx_x5 import arx_x5_profile, arx_x5_spec
        from ni_rua.robot.embodiments.libero_franka_panda import libero_franka_panda_profile, libero_franka_panda_spec
        from ni_rua.runtime.actions.contract_builders import build_resolved_run_contract, compute_grasp_contact_feedback
        from ni_rua.runtime.harness import Harness

        def _pose_from_contact(tb, contact_pos, angles_deg, depth_m: float):
            q_wxyz = tb.angles_deg_to_quat_wxyz(*angles_deg)
            from ni_rua.core.specs.embodiment_spec import quat_wxyz_to_rotmat
            rot = quat_wxyz_to_rotmat(q_wxyz)
            offset_m = float(tb.grasp_point_offset_m - depth_m)
            tcp_pos = np.asarray(contact_pos, dtype=np.float64) - offset_m * (rot @ np.asarray(tb.approach_axis_local, dtype=np.float64))
            return tcp_pos.tolist(), [float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])]

        arx_spec = arx_x5_spec()
        panda_spec = libero_franka_panda_spec()
        arx_contract = build_resolved_run_contract(profile=arx_x5_profile())
        panda_contract = build_resolved_run_contract(profile=libero_franka_panda_profile())

        # 1) 单元测试 compute_grasp_contact_feedback：ARX-X5 与 Panda 的 EEAction / BatchAction 全路径均返回 available=True
        for label, contract, spec, frame_id, arm_names, depth_region, depth_m in (
            ("arx_x5", arx_contract, arx_spec, "env_origin", ("left", "right"), "fingertip", -0.0075),
            ("panda", panda_contract, panda_spec, "franka_base", ("arm0",), "finger_middle", 0.0176),
        ):
            tb = spec.chains[0].end_effector.tool_basis
            req_pos = [0.22, -0.14, 0.86]
            req_ang = [10.0, 0.0, -25.0]
            err_vec = [0.003, -0.004, 0.005]
            actual_pos = [req_pos[i] + err_vec[i] for i in range(3)]
            req_tcp, req_xyzw = _pose_from_contact(tb, req_pos, req_ang, depth_m)
            act_tcp, act_xyzw = _pose_from_contact(tb, actual_pos, req_ang, depth_m)
            measured_state = {
                "arms": {
                    arm: {
                        "source_kind": "measurement",
                        "q_rad": [0.0] * len(spec.chains[0].arm_joint_names),
                        "joint_names": list(spec.chains[0].arm_joint_names),
                        "ee_pose": {
                            "position_m": act_tcp,
                            "quaternion_xyzw": act_xyzw,
                            "source_kind": "measurement",
                            "frame_id": frame_id,
                            "tcp_config_id": tb.tcp_config_id,
                        },
                    }
                    for arm in arm_names
                }
            }
            arm0 = arm_names[0]
            wf = [{"contact_region": depth_region, "contact_depth_m": depth_m, "offset_m": float(tb.grasp_point_offset_m - depth_m)}]
            ee_action = {
                "type": "EEAction",
                "frame_id": frame_id,
                "tcp_config_id": tb.tcp_config_id,
                "path": {"kind": "backend_free", "waypoints": [{arm0: {"position_m": req_tcp, "quaternion_xyzw": req_xyzw}}]},
                "input_grasp_pose": {
                    arm0: {
                        "position_m": req_pos,
                        "angles_deg": req_ang,
                        "contact_region": depth_region,
                        "contact_depth_m": depth_m,
                        "offset_m": float(tb.grasp_point_offset_m - depth_m),
                        "waypoint_contact_frames": wf,
                    }
                },
            }
            batch_action = {
                "type": "BatchAction",
                "frame_id": frame_id,
                "stages": [
                    {
                        "id": f"move_{arm}",
                        "kind": "move",
                        "arm": arm,
                        "action": {
                            "type": "EEAction",
                            "frame_id": frame_id,
                            "tcp_config_id": tb.tcp_config_id,
                            "path": {"kind": "backend_free", "waypoints": [{arm: {"position_m": req_tcp, "quaternion_xyzw": req_xyzw}}]},
                            "input_grasp_pose": {
                                arm: {
                                    "position_m": req_pos,
                                    "angles_deg": req_ang,
                                    "contact_region": depth_region,
                                    "contact_depth_m": depth_m,
                                    "offset_m": float(tb.grasp_point_offset_m - depth_m),
                                    "waypoint_contact_frames": wf,
                                }
                            },
                        },
                    }
                    for arm in arm_names
                ],
            }
            with self.subTest(embodiment=label):
                fb_ee = compute_grasp_contact_feedback(contract, ee_action, measured_state)
                fb_ee_generic = compute_grasp_contact_feedback(
                    contract, ee_action, measured_state, contact_target_feedback_fn=lambda *_: {}
                )
                fb_batch = compute_grasp_contact_feedback(contract, batch_action, measured_state)
                # 兼容路径 EEAction 保持 legacy 顶层元信息；BatchAction/通用路径剥离零决策价值静态文案与来源字段
                self.assertEqual(fb_ee["frame_id"], frame_id)
                self.assertEqual(fb_ee["source_kind"], f"derived_from_terminal_measured_{tb.tcp_link}")
                for lean_fb in (fb_ee_generic, fb_batch):
                    self.assertEqual(set(lean_fb.keys()), {"arms"})
                    for removed in ("interpretation", "target_scope", "source_kind", "frame_id"):
                        self.assertNotIn(removed, lean_fb)
                for fb, expected_arms in ((fb_ee, (arm0,)), (fb_ee_generic, (arm0,)), (fb_batch, arm_names)):
                    for arm in expected_arms:
                        entry = fb["arms"][arm]
                        self.assertIs(entry["available"], True, entry)
                        self.assertEqual(entry["contact_region"], depth_region)
                        # 非默认接触截面（fingertip/finger_middle）完整保留 contact_depth_m 与 offset_m
                        self.assertAlmostEqual(entry["contact_depth_m"], depth_m, places=9)
                        self.assertAlmostEqual(entry["offset_m"], float(tb.grasp_point_offset_m - depth_m), places=9)
                        np.testing.assert_allclose(entry["requested_contact_position_m"], req_pos, atol=1e-9)
                        np.testing.assert_allclose(entry["actual_contact_position_m"], actual_pos, atol=1e-9)
                        np.testing.assert_allclose(entry["position_error_vector_m"], err_vec, atol=1e-9)
                        self.assertAlmostEqual(entry["position_error_m"], math.sqrt(sum(v * v for v in err_vec)), places=9)
                        self.assertAlmostEqual(entry["orientation_error_rad"], 0.0, places=9)
                        self.assertTrue(math.isfinite(entry["approach_shortfall_m"]))

        # 2) 经 Harness.execute 端到端验证 EEAction 与 BatchAction（ARX-X5 & Panda）不再触发 AttributeError 降级
        for label, profile, spec, frame_id, arm0, depth_region, depth_m in (
            ("arx_x5", arx_x5_profile(), arx_spec, "env_origin", "right", "pad_center", 0.0),
            ("panda", libero_franka_panda_profile(), panda_spec, "franka_base", "arm0", "pad_center", 0.0),
        ):
            tb = spec.chains[0].end_effector.tool_basis
            req_pos = [0.20, -0.12, 0.85]
            req_ang = [0.0, 0.0, 0.0]
            act_pos = [0.202, -0.120, 0.854]
            req_tcp, req_xyzw = _pose_from_contact(tb, req_pos, req_ang, depth_m)
            act_tcp, act_xyzw = _pose_from_contact(tb, act_pos, req_ang, depth_m)
            arm_state = {
                "arms": {
                    arm_id: {
                        "source_kind": "measurement",
                        "q_rad": [0.0] * len(spec.chains[0].arm_joint_names),
                        "joint_names": list(spec.chains[0].arm_joint_names),
                        "ee_pose": {
                            "position_m": act_tcp,
                            "quaternion_xyzw": act_xyzw,
                            "source_kind": "measurement",
                            "frame_id": frame_id,
                            "tcp_config_id": tb.tcp_config_id,
                        },
                    }
                    for arm_id in profile.arms
                }
            }

            from support.fixture_robot import FixtureRobot

            with self.subTest(e2e_embodiment=label):
                run_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
                fixture = FixtureRobot(run_dir)
                arm_state["data_origin"] = "synthetic_fixture"
                arm_state["source_kind"] = "measurement"

                class _StubRobot:
                    observation_profile = "rgb_proprio_v1"

                    def __init__(self):
                        self.step = 0

                    def embodiment_profile(self):
                        return profile

                    def start(self):
                        return {
                            "data_origin": "synthetic_fixture",
                            "frame_id": frame_id,
                            "tcp_config_id": tb.tcp_config_id,
                            "robot_model_id": spec.robot_model_id,
                            "arms": list(profile.arms),
                            "limits_profile": profile.limits_profiles[0],
                            "modes": ["absolute"],
                            "path_kinds": ["backend_free"],
                            "observation_profile": "rgb_proprio_v1",
                            "current_action_budget": {"native_steps_limit": 200, "native_steps_used": 0, "native_steps_remaining": 200},
                        }

                    def observe(self):
                        return {
                            "data_origin": "synthetic_fixture",
                            "world_kind": "observed",
                            "sim_step": self.step,
                            "step_domain": "adapter_control_step",
                            "sim_time_s": None,
                            "captured_at": "2026-12-08T00:00:00Z",
                            "cameras": [{"camera_id": "cam_head", "png_path": str(fixture.path), "width": 1, "height": 1}],
                            "robot_state": copy.deepcopy(arm_state),
                            "current_action_budget": {"native_steps_limit": 200, "native_steps_used": self.step, "native_steps_remaining": 200 - self.step},
                        }

                    def execute(self, action, progress_callback=None, cancel_flag=None):
                        self.step += 5
                        return {
                            "status": "completed",
                            "data_origin": "synthetic_fixture",
                            "physics_advanced": True,
                            "executed_native_steps": 5,
                            "completed_native_steps": 5,
                            "executed_steps": 5,
                            "executed_control_steps": 50,
                            "sim_step": self.step,
                            "terminal_observation": self.observe(),
                            "current_action_budget": {"native_steps_limit": 200, "native_steps_used": self.step, "native_steps_remaining": 200 - self.step},
                        }

                    def validate_action(self, action):
                        pass

                    def close(self):
                        pass

                ident = {"run_id": f"r-{label}", "episode_id": "ep-1", "env_instance_id": "env-1", "env_generation": 1}
                store = Store(run_dir, ident)
                self.addCleanup(store.close)
                harness = Harness(store, _StubRobot(), observation_profile="rgb_proprio_v1", config=Config())
                harness.start()
                obs = harness.observe({"tool_call_id": f"obs-{label}"})
                obs_id = obs["observation_id"]

                ee_req = {
                    "schema_version": "0.1",
                    **ident,
                    "type": "EEAction",
                    "action_id": f"act-ee-{label}",
                    "based_on_observation_id": obs_id,
                    "mode": "absolute",
                    "frame_id": frame_id,
                    "tcp_config_id": tb.tcp_config_id,
                    "limits_profile": profile.limits_profiles[0],
                    "timeout_s": 30,
                    "path": {"kind": "backend_free", "waypoints": [{arm0: {"position_m": req_tcp, "quaternion_xyzw": req_xyzw}}]},
                    "gripper_events": [],
                    "input_grasp_pose": {arm0: {"position_m": req_pos, "angles_deg": req_ang, "contact_region": depth_region}},
                }
                ee_res = harness.execute(ee_req, {"tool_call_id": f"tc-ee-{label}"})
                ee_fb = ee_res["receipt"]["grasp_contact_feedback"]
                self.assertIs(ee_fb["arms"][arm0]["available"], True, ee_fb)
                self.assertAlmostEqual(ee_fb["arms"][arm0]["position_error_m"], math.hypot(0.002, 0.004), places=6)

                obs2_id = ee_res["receipt"]["result_observation_id"]
                stage_ee = copy.deepcopy(ee_req)
                stage_ee["action_id"] = f"act-batch-stage-{label}"
                stage_ee["based_on_observation_id"] = obs2_id
                batch_req = {
                    k: v for k, v in stage_ee.items() if k not in ("path", "gripper_events", "input_grasp_pose")
                } | {
                    "type": "BatchAction",
                    "action_id": f"act-batch-{label}",
                    "stages": [
                        {
                            "id": "grasp_move",
                            "kind": "move",
                            "arm": arm0,
                            "action": stage_ee,
                        }
                    ],
                }
                batch_res = harness.execute(batch_req, {"tool_call_id": f"tc-batch-{label}"})
                self.assertEqual(batch_res["receipt"]["status"], "completed", batch_res["receipt"])
                batch_fb = batch_res["receipt"]["grasp_contact_feedback"]
                self.assertEqual(set(batch_fb.keys()), {"arms"})
                self.assertIs(batch_fb["arms"][arm0]["available"], True, batch_fb)
                # 默认 pad_center (depth=0.0) 省略静态 contact_depth_m / offset_m，物理残差零损失
                self.assertNotIn("contact_depth_m", batch_fb["arms"][arm0])
                self.assertNotIn("offset_m", batch_fb["arms"][arm0])
                self.assertAlmostEqual(batch_fb["arms"][arm0]["position_error_m"], math.hypot(0.002, 0.004), places=6)


if __name__ == "__main__":
    unittest.main()
