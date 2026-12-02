"""Regression tests for NI-RUA LIBERO motion, compliance, B3 allow_contact_ids, and C4 stall guard fixes."""

from __future__ import annotations

import math
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from ni_rua.core.config import Config, ConfigError
from ni_rua.core.specs import TaskComplianceSpec
from ni_rua.core.storage.store import Store
from ni_rua.robot.backends.libero import LiberoBackend, contract as libero_contract
from ni_rua.robot.backends.libero.worker import LiberoAdapter
from ni_rua.robot.embodiments.libero_franka_panda import (
    libero_franka_panda_profile,
    libero_franka_panda_spec,
)
from ni_rua.robot.embodiments.libero_franka_panda.profile import ARM_JOINTS, GRIPPER_JOINTS
from ni_rua.robot.motion.compliance_tracker import ComplianceTracker
from ni_rua.robot.motion.motion_tolerance import resolve_stall_guard
from ni_rua.runtime.actions.grasp_preview_3d import _prepare_simulation_stages, audit_batch_grasp_3d
from ni_rua.runtime.actions.robot_action_schema import build as build_robot_action_contract
from ni_rua.runtime.actions.unified_actions import (
    _summarize_effective_tolerances,
    compile_request,
)
from ni_rua.runtime.harness import Harness

NI_RUA_TEST_TIER = "component"


def _make_osc_libero_adapter(
    run_dir: Path,
    *,
    start_pos_m: tuple[float, float, float] = (0.10, 0.0, 0.85),
    wall_x_m: float | None = None,
    default_stall_guard_preset: str | None = None,
) -> tuple[LiberoAdapter, dict[str, object]]:
    """Build a standalone ``LiberoAdapter`` backed by critically-damped 20 Hz robosuite OSC_POSE physics."""
    pos = np.array(start_pos_m, dtype=np.float64)
    vel = np.zeros(3, dtype=np.float64)
    # Standard top-down Panda TCP pose: [0, 1, 0, 0] xyzw -> approach (0, 0, -1), jaw +-X
    quat_xyzw = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    R_fixed = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    state: dict[str, object] = {
        "pos": pos,
        "vel": vel,
        "step_actions": [],
        "max_lag_m": 0.0,
    }

    kp = 150.0
    wn = math.sqrt(kp)
    kd = 2.0 * wn
    dt_ctrl = 0.05
    substeps = 25
    sub_dt = dt_ctrl / substeps

    def _step(action_vec: np.ndarray) -> None:
        vec = np.asarray(action_vec, dtype=np.float64)
        state["step_actions"].append(vec.copy())
        target_pos = pos + vec[:3] * 0.05
        for _ in range(substeps):
            acc = kp * (target_pos - pos) - kd * vel
            vel[:] = vel + acc * sub_dt
            pos[:] = pos + vel * sub_dt
            if wall_x_m is not None and pos[0] > wall_x_m:
                pos[0] = wall_x_m
                vel[0] = min(0.0, vel[0])

    robot = SimpleNamespace(gripper=SimpleNamespace(current_action=np.zeros(2, dtype=np.float64)))
    sim = SimpleNamespace(forward=lambda: None)
    env = SimpleNamespace(
        env=SimpleNamespace(robots=[robot], control_freq=20.0),
        sim=sim,
        step=_step,
        check_success=lambda: False,
    )

    adapter = object.__new__(LiberoAdapter)
    adapter.env = env
    adapter.sim = sim
    adapter.robot = robot
    adapter.arm = libero_contract.ARM_ID
    adapter.run_dir = Path(run_dir)
    adapter.task = "libero_spatial:0"
    adapter.control_hz = 20.0
    adapter.control_step = 0
    adapter.native_actions_dispatched = 0
    adapter.max_episode_steps = 1000
    adapter.stop_on_success = False
    adapter.recording = False
    adapter._locked_terminal = None
    adapter._active_preload_T_hold = None
    adapter.jaw_servo_goal = 1.0
    adapter.motion_thresholds = {}
    adapter.embodiment_spec = libero_franka_panda_spec()
    adapter.controller_capabilities = libero_contract.libero_controller_capabilities()
    adapter.default_stall_guard_preset = default_stall_guard_preset
    adapter._T_world_base = np.eye(4, dtype=np.float64)
    adapter._current_joint_q = [0.0] * 7

    def _read() -> dict[str, object]:
        T_bt = np.eye(4, dtype=np.float64)
        T_bt[:3, :3] = R_fixed
        T_bt[:3, 3] = pos
        return {
            "q_rad": list(adapter._current_joint_q),
            "qdot_rad_s": [0.0] * 7,
            "finger_q_m": [0.04, -0.04],
            "aperture_m": 0.08,
            "jaw_normalized": float(adapter.jaw_servo_goal),
            "position_m": pos.tolist(),
            "quaternion_xyzw": quat_xyzw.tolist(),
            "T_base_tcp": T_bt,
        }

    def _read_snapshot():
        T_bt = np.eye(4, dtype=np.float64)
        T_bt[:3, :3] = R_fixed
        T_bt[:3, 3] = pos
        snap = SimpleNamespace(base_transform=lambda _arm: np.eye(4, dtype=np.float64))
        snap.arms = {adapter.arm: SimpleNamespace(T_base_tcp=T_bt)}
        return snap

    adapter.read = _read
    adapter.read_snapshot = _read_snapshot
    adapter.robot_state = lambda cur, step=0: {
        "frame_id": libero_contract.FRAME_ID,
        "tcp_config_id": libero_contract.TCP_CONFIG_ID,
        "sim_step": int(step),
        "arms": {
            adapter.arm: {
                "ee_pose": {
                    "position_m": list(cur["position_m"]),
                    "quaternion_xyzw": list(cur["quaternion_xyzw"]),
                }
            }
        },
    }
    adapter._snapshot_pristine_scene = lambda: None
    return adapter, state


def _make_libero_harness(
    tmp_dir: Path,
    *,
    default_stall_guard_preset: str | None = None,
    with_table: bool = False,
) -> Harness:
    raw_cfg: dict[str, object] = {
        "backend": {"environment": "libero", "robot_model_id": "libero-franka-panda"}
    }
    if default_stall_guard_preset is not None:
        raw_cfg["features"] = {"default_stall_guard_preset": default_stall_guard_preset}
    cfg = Config.from_dict(raw_cfg)
    backend = LiberoBackend(config=cfg, python="/bin/true")
    backend.capabilities = {
        "arms": ["arm0"],
        "dual_arm": False,
        "frame_id": libero_contract.FRAME_ID,
        "tcp_config_id": libero_contract.TCP_CONFIG_ID,
        "limits_profile": libero_contract.LIMITS_PROFILE,
        "limits_profiles": [libero_contract.LIMITS_PROFILE],
        "path_kinds": ["hold", "backend_free", "joint_cubic"],
        "orientation_modes": ["backend_free", "slerp"],
        "motion_execution_mode": "resampled",
        "gripper_after_motion": True,
        "data_origin": "libero_mujoco",
        "gripper_phases": ["after_motion", "during_motion"],
    }
    identity = {"run_id": "test-run", "episode_id": "ep_1", "env_instance_id": "env_1", "env_generation": 1}
    store = Store(tmp_dir / "store", dict(identity))
    harness = Harness(robot=backend, store=store, config=cfg)
    harness.identity = dict(identity)
    harness.capabilities = deepcopy(backend.capabilities)

    obs = {
        "observation_id": "obs_1",
        "sim_step": 0,
        "step_domain": "libero_control_step",
        "robot_state": {
            "frame_id": libero_contract.FRAME_ID,
            "tcp_config_id": libero_contract.TCP_CONFIG_ID,
            "sim_step": 0,
            "arms": {
                "arm0": {
                    "joint_names": list(ARM_JOINTS),
                    "q_rad": [0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.7],
                    "ee_pose": {
                        "position_m": [0.0, 0.0, 0.90],
                        "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
                    },
                    "gripper": {
                        "goal_normalized": 1.0,
                        "command_normalized": 1.0,
                        "joint_names": list(GRIPPER_JOINTS),
                        "position_m": [0.04, 0.04],
                    },
                }
            },
        },
        "cameras": [],
    }
    if with_table:
        obs["object_table"] = {
            "columns": [
                "id",
                "centre_m",
                "top_z",
                "bottom_z",
                "length",
                "width",
                "yaw_deg",
                "tilt_deg",
                "support",
                "quality",
            ],
            "table_z": -0.012,
            "table_z_m": -0.012,
            "rows": [
                ["o1", [0.22, 0.02, 0.04], 0.12, -0.012, 0.16, 0.14, 0.0, 0.0, "table", "ok"],
                ["o2", [0.16, 0.02, 0.05], 0.07, 0.03, 0.04, 0.03, 0.0, 0.0, "o1", "ok"],
                ["o3", [0.22, -0.18, 0.03], 0.06, -0.012, 0.12, 0.12, 0.0, 0.0, "table", "ok"],
            ],
            "support_surfaces": [
                {
                    "id": "surf_1",
                    "z_m": -0.012,
                    "centroid_m": [0.22, -0.18, -0.012],
                    "normal_world": [0.0, 0.0, 1.0],
                    "inlier_count": 32,
                    "min_inliers": 12,
                }
            ],
        }
    harness.latest = obs
    harness.store.save("observation", "obs_1", obs)
    return harness


class TestB1OscMotionAndHorizon(unittest.TestCase):
    def test_long_slow_move_exceeding_240_steps_is_not_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter, _ = _make_osc_libero_adapter(Path(tmp), start_pos_m=(0.0, 0.0, 0.85))
            run = {"commands": 0, "dispatched": [], "boundary": [], "deadline": time.monotonic() + 30.0}
            pose = {"position_m": [0.55, 0.0, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}
            path = {"stall_guard_preset": "compliant"}
            ok, reason, _meta = adapter._move_stage(run, pose, path, speed_scale=0.25, stage_id="long_slow")
            self.assertTrue(ok, f"expected clean arrival without 240-step truncation, got reason={reason!r}")
            self.assertGreater(run["commands"], 240)
            self.assertLessEqual(run["commands"], 440)
            final_pos = np.asarray(adapter.read()["position_m"], dtype=np.float64)
            self.assertLess(float(np.linalg.norm(final_pos - np.array([0.55, 0.0, 0.85]))), 0.01)

    def test_speed_scale_1_0_does_not_clip_feedforward_or_trip_compliant_stall_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter, state = _make_osc_libero_adapter(Path(tmp), start_pos_m=(0.0, 0.0, 0.85))
            run = {"commands": 0, "dispatched": [], "boundary": [], "deadline": time.monotonic() + 30.0}
            pose = {"position_m": [0.50, 0.0, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}
            path = {"stall_guard_preset": "compliant"}
            ok, reason, _meta = adapter._move_stage(run, pose, path, speed_scale=1.0, stage_id="fast_compliant")
            self.assertTrue(ok, f"unclipped 50 mm/step authority must not trip compliant 20 mm guard: {reason!r}")
            max_cmd_step_m = max(float(np.linalg.norm(v[:3])) * 0.05 for v in state["step_actions"])
            self.assertGreater(max_cmd_step_m, 0.0325)

    def test_early_exit_applies_with_vertical_window_and_articulated_arc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter, _ = _make_osc_libero_adapter(Path(tmp), start_pos_m=(0.10, 0.0, 0.85))
            run_vw = {"commands": 0, "dispatched": [], "boundary": [], "deadline": time.monotonic() + 30.0}
            pose = {"position_m": [0.22, 0.0, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}
            ok_vw, reason_vw, _ = adapter._move_stage(
                run_vw,
                pose,
                {"max_upward_dz_m": 0.03},
                speed_scale=1.0,
                stage_id="vw_early_exit",
            )
            self.assertTrue(ok_vw, reason_vw)
            self.assertLess(run_vw["commands"], 65)

            adapter.env.step(np.zeros(7))  # reset settle dummy no-op
            run_arc = {"commands": 0, "dispatched": [], "boundary": [], "deadline": time.monotonic() + 30.0}
            pose_arc = {"position_m": [0.10, 0.0, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}
            ok_arc, reason_arc, meta_arc = adapter._move_stage(
                run_arc,
                pose_arc,
                {
                    "tolerance_preset": "compliant",
                    "compliance": {
                        "mode": "articulated_arc",
                        "contact_direction_world": [-1.0, 0.0, 0.0],
                        "task_stiffness_scale": [0.80, 0.25, 0.25, 0.35, 0.35, 0.35],
                    },
                },
                speed_scale=1.0,
                stage_id="arc_early_exit",
            )
            self.assertTrue(ok_arc, reason_arc)
            self.assertLess(run_arc["commands"], meta_arc["completed_steps"] + 15)
            self.assertLess(run_arc["commands"], 65)


class TestB2ComplianceFrameAndChaining(unittest.TestCase):
    def test_compliance_tracker_aligns_col0_with_contact_direction_world(self) -> None:
        # Top-down Panda pose: world R_meas has local +Z along -Z_world, and Panda ToolBasis maps local col0=+Z
        # So old R_meas @ tool_basis gave col 0 == [0, 0, -1], breaking horizontal push_planar!
        R_topdown = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        T_start = np.eye(4, dtype=np.float64)
        T_start[:3, :3] = R_topdown
        T_start[:3, 3] = [0.10, 0.00, 0.85]
        T_nom = T_start.copy()
        T_nom[:3, 3] = [0.30, 0.00, 0.85]

        prof = libero_franka_panda_profile()
        spec = prof.to_embodiment_spec() if hasattr(prof, "to_embodiment_spec") else None
        from ni_rua.runtime.actions.contract_builders import build_embodiment_spec_from_profile

        spec = spec or build_embodiment_spec_from_profile(prof)
        tb = spec.chain("arm0").end_effector.tool_basis

        comp = TaskComplianceSpec(
            mode="compliant_push",
            contact_direction_world=(1.0, 0.0, 0.0),
            task_stiffness_scale=(0.65, 1.0, 0.35, 0.70, 0.70, 0.85),
        )
        tracker = ComplianceTracker(
            T_start_world=T_start,
            T_nom_world=T_nom,
            compliance=comp,
            controller=libero_contract.libero_controller_capabilities(),
            pos_tol_m=0.015,
            ori_tol_rad=0.20,
            tool_basis=tb,
        )
        R_c_0, t_0, n_0 = tracker.co_moving_basis(R_topdown)
        np.testing.assert_allclose(R_c_0[:, 0], [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(np.abs(R_c_0[:, 2]), [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(R_c_0.T @ R_c_0, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(float(np.linalg.det(R_c_0)), 1.0, places=6)
        np.testing.assert_allclose(t_0, [1.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(n_0, [0.0, 0.0, -1.0], atol=1e-6)

        # Verify T_cmd_world scales push(x)=0.65, lateral(y)=1.0, vertical(z)=0.35 and caps normal/push lag
        T_meas = T_start.copy()
        T_ref = T_start.copy()
        T_ref[:3, 3] = [0.10 + 0.02, 0.00 + 0.01, 0.85 + 0.02]
        T_cmd, _, _, _ = tracker.prepare_step_command(T_meas, T_ref[:3, 3], T_ref[:3, :3])
        delta_cmd = T_cmd[:3, 3] - T_meas[:3, 3]
        self.assertAlmostEqual(delta_cmd[0], 0.65 * 0.02, places=6)
        self.assertAlmostEqual(delta_cmd[1], 1.00 * 0.01, places=6)
        self.assertAlmostEqual(delta_cmd[2], 0.35 * 0.02, places=6)

        # Articulated arc EMA rotation aligns R_c_k[:, 0] with updated _ema_tangent_world
        arc_comp = TaskComplianceSpec(
            mode="articulated_arc",
            contact_direction_world=(1.0, 0.0, 0.0),
            task_stiffness_scale=(0.80, 0.25, 0.25, 0.35, 0.35, 0.35),
        )
        arc_tracker = ComplianceTracker(
            T_start_world=T_start,
            T_nom_world=T_nom,
            compliance=arc_comp,
            controller=libero_contract.libero_controller_capabilities(),
            pos_tol_m=0.015,
            ori_tol_rad=0.20,
            tool_basis=tb,
        )
        arc_tracker._ema_tangent_world = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        R_c_arc, t_arc, _ = arc_tracker.co_moving_basis(R_topdown)
        np.testing.assert_allclose(R_c_arc[:, 0], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(t_arc, [0.0, 1.0, 0.0], atol=1e-6)

    def test_worker_uses_T_cmd_world_without_double_stiffness_scaling_on_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter, _ = _make_osc_libero_adapter(
                Path(tmp),
                start_pos_m=(0.10, 0.0, 0.85),
                wall_x_m=0.14,
            )
            calls: list[tuple[np.ndarray, object]] = []
            orig_step = adapter._step_osc

            def _spy_step(target_T_base, **kwargs):
                calls.append((np.asarray(target_T_base, dtype=np.float64).copy(), kwargs.get("task_stiffness_scale")))
                return orig_step(target_T_base, **kwargs)

            adapter._step_osc = _spy_step
            run = {"commands": 0, "dispatched": [], "boundary": [], "deadline": time.monotonic() + 30.0}
            pose = {"position_m": [0.35, 0.0, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}
            path = {
                "tolerance_preset": "compliant",
                "stall_guard_preset": "off",
                "compliance": {
                    "mode": "compliant_push",
                    "contact_direction_world": [1.0, 0.0, 0.0],
                    "task_stiffness_scale": [0.65, 1.0, 0.35, 0.70, 0.70, 0.85],
                },
            }
            adapter._move_stage(run, pose, path, speed_scale=1.0, stage_id="push_wall")
            self.assertTrue(len(calls) > 0)
            self.assertTrue(all(stiff is None for _, stiff in calls), "stiffness must not be applied twice")
            # Rigid wall stops TCP at x=0.14; T_cmd_world clamps reference lead to <= 0.14 + 0.65 * 0.035 = 0.16275 m
            max_cmd_x = max(float(T_cmd[0, 3]) for T_cmd, _ in calls)
            self.assertLessEqual(max_cmd_x, 0.17)

    def test_multi_stage_batch_chains_prior_stage_endpoint_for_dp_m(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            harness = _make_libero_harness(Path(tmp))
            compiled = compile_request(
                harness,
                {
                    "observation_id": "obs_1",
                    "stages": [
                        {
                            "id": "s1_approach",
                            "arm": "arm0",
                            "kind": "move",
                            "grasp_position_m": [0.15, -0.20, 0.82],
                            "angles_deg": [0.0, 0.0, 0.0],
                        },
                        {
                            "id": "s2_push",
                            "arm": "arm0",
                            "kind": "move",
                            "depends_on": ["s1_approach"],
                            "grasp_position_m": [0.15, 0.15, 0.82],
                            "angles_deg": [0.0, 0.0, 0.0],
                            "compliance_preset": "push_planar",
                        },
                    ],
                },
            )
            push_stage = compiled["stages"][1]["action"]["path"]
            c_dir = push_stage["compliance"]["contact_direction_world"]
            self.assertAlmostEqual(c_dir[0], 0.0, places=5)
            self.assertAlmostEqual(c_dir[1], 1.0, places=5)
            self.assertAlmostEqual(c_dir[2], 0.0, places=5)


class TestB3AllowContactIdsPropagation(unittest.TestCase):
    def test_grasp_at_and_place_at_propagate_allow_contact_ids_without_breaking_validation_or_hash(self) -> None:
        built_contract = build_robot_action_contract(profile=libero_franka_panda_profile())
        # Public schema remains clean (no uncontracted properties added to robot_action tool schema)
        stage_props = built_contract.tool["inputSchema"]["properties"]["stages"]["items"]["properties"]
        self.assertNotIn("allow_contact_ids", stage_props)

        with tempfile.TemporaryDirectory() as tmp:
            harness = _make_libero_harness(Path(tmp), with_table=True)
            compiled = compile_request(
                harness,
                {
                    "observation_id": "obs_1",
                    "stages": [
                        {
                            "id": "g1",
                            "kind": "grasp_at",
                            "arm": "arm0",
                            "target_ref": {"id": "o2"},
                            "hover_dz_m": 0.08,
                            "lift_dz_m": 0.08,
                        },
                        {
                            "id": "p1",
                            "kind": "place_at",
                            "arm": "arm0",
                            "depends_on": ["g1"],
                            "target_ref": {"id": "o3"},
                            "hover_dz_m": 0.08,
                            "lift_dz_m": 0.08,
                        },
                    ],
                },
            )
            by_id = {st["id"]: st for st in compiled["stages"]}
            self.assertEqual(set(by_id["g1/descend"]["allow_contact_ids"]), {"o1", "o2"})
            self.assertEqual(set(by_id["g1/lift"]["allow_contact_ids"]), {"o1", "o2"})
            self.assertEqual(set(by_id["p1/lower"]["allow_contact_ids"]), {"o3"})
            self.assertEqual(set(by_id["p1/retract"]["allow_contact_ids"]), {"o3"})
            # Hover/transit stay strict for obstacle avoidance
            self.assertNotIn("allow_contact_ids", by_id["g1/hover"])
            self.assertNotIn("allow_contact_ids", by_id["p1/transit"])

            # Check coalescing & grasp_preview_3d consumption
            from ni_rua.perception.external.virtual_field import VirtualSpatialField

            vf = VirtualSpatialField(
                objects=harness.latest["object_table"],
                table_z=-0.012,
                profile=libero_franka_panda_profile(),
            )
            coalesced, _ = _prepare_simulation_stages(compiled["stages"], harness.latest["object_table"], vf, {}, arms=("arm0",))
            c_by_id = {st["id"]: st for st in coalesced}
            self.assertIn("o1", c_by_id["g1/descend"]["allow_contact_ids"])
            self.assertIn("o2", c_by_id["g1/descend"]["allow_contact_ids"])

            harness._obs3d_memo = ("obs_1", {"object_table": (harness.latest["object_table"], None, {})})
            review, _ = audit_batch_grasp_3d(harness, compiled, "obs_1")
            self.assertIsNotNone(review)
            self.assertEqual(review.get("blocking_risks", []), [])


class TestC4DefaultStallGuardPreset(unittest.TestCase):
    def test_config_default_none_omitted_in_to_dict_and_validates(self) -> None:
        cfg_def = Config()
        self.assertIsNone(cfg_def.features.default_stall_guard_preset)
        self.assertNotIn("default_stall_guard_preset", cfg_def.to_dict()["features"])

        cfg_comp = Config.from_dict({"features": {"default_stall_guard_preset": "compliant"}})
        self.assertEqual(cfg_comp.features.default_stall_guard_preset, "compliant")
        self.assertEqual(cfg_comp.to_dict()["features"]["default_stall_guard_preset"], "compliant")

        with self.assertRaises(ConfigError):
            Config.from_dict({"features": {"default_stall_guard_preset": "bogus_preset"}})

    def test_resolve_stall_guard_unified_actions_and_worker_fallback(self) -> None:
        self.assertEqual(resolve_stall_guard({}, default_preset="compliant"), {
            "stall_guard_preset": "compliant",
            "max_tracking_divergence_m": 0.02,
        })
        self.assertEqual(resolve_stall_guard({"stall_guard_preset": "off"}, default_preset="compliant"), {
            "stall_guard_preset": "off",
            "max_tracking_divergence_m": None,
        })

        with tempfile.TemporaryDirectory() as tmp:
            harness = _make_libero_harness(Path(tmp), default_stall_guard_preset="compliant")
            compiled = compile_request(
                harness,
                {
                    "observation_id": "obs_1",
                    "stages": [
                        {"id": "m1", "arm": "arm0", "kind": "move", "position_m": [0.2, 0.0, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]},
                        {"id": "m2", "arm": "arm0", "kind": "move", "depends_on": ["m1"], "position_m": [0.2, 0.1, 0.85], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0], "stall_guard_preset": "off"},
                    ],
                },
            )
            self.assertEqual(compiled["stages"][0]["action"]["path"]["stall_guard_preset"], "compliant")
            self.assertEqual(compiled["stages"][0]["action"]["path"]["max_tracking_divergence_m"], 0.02)
            self.assertEqual(compiled["stages"][1]["action"]["path"]["stall_guard_preset"], "off")

            summary = _summarize_effective_tolerances(harness, compiled)
            self.assertEqual(summary["m1"]["stall_guard_preset"], "compliant")
            self.assertEqual(summary["m2"]["stall_guard_preset"], "off")

            # Mock harness (MagicMock features) safely ignored
            mock_h = MagicMock()
            mock_h.embodiment = libero_franka_panda_profile()
            mock_h.capabilities = harness.capabilities
            mock_h.config.features.default_stall_guard_preset = MagicMock()
            resolved = _summarize_effective_tolerances(mock_h, compiled)
            self.assertIn("m1", resolved)

            # Worker _effective_tolerances & backend payload wiring
            adapter, _ = _make_osc_libero_adapter(Path(tmp), default_stall_guard_preset="compliant")
            self.assertEqual(adapter._effective_tolerances({})["stall_guard_preset"], "compliant")
            self.assertEqual(adapter._effective_tolerances({})["max_tracking_divergence_m"], 0.02)
            self.assertEqual(adapter._effective_tolerances({"stall_guard_preset": "off"})["stall_guard_preset"], "off")

            backend = harness.robot
            self.assertEqual(backend._episode_payload()["default_stall_guard_preset"], "compliant")


if __name__ == "__main__":
    unittest.main()
