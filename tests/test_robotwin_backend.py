"""Unit tests for RoboTwin 2.0 embodiment, control sync, progress tracker, driver, and backend."""
from __future__ import annotations

import gc
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
import weakref
from typing import Any

import numpy as np

from ni_rua.core.config import Config
from ni_rua.core.embodiment import get_embodiment_profile, get_embodiment_spec, registered_robot_model_ids
from ni_rua.core.specs.run_contract import resolve_run_contract
from ni_rua.robot.backends.factory import ENVIRONMENT_BACKENDS, create_backend
from ni_rua.robot.backends.robotwin import (
    ACTION_REMAP,
    INVERSE_ACTION_REMAP,
    RoboTwinBackend,
    RoboTwinDriver,
    RoboTwinProgressTracker,
    aperture_m_from_finger_joints,
    build_synchronized_dual_arm_trajectory,
    convert_gl_cam2world_to_cv,
    extract_measured_arm_state,
    remap_policy_qpos_to_robotwin,
    remap_robotwin_to_policy_qpos,
    sapien_depth_m_from_position,
)
from ni_rua.robot.backends.robotwin.driver import (
    _LeanCameraScene,
    _UnusedCameraStub,
    _break_check_arm_cycles,
    _deterministic_instruction,
    _is_unstable_error,
)
from ni_rua.robot.embodiments import robotwin_aloha_agilex as rw_emb
from ni_rua.robot.ipc import SocketWorkerClient, UnifiedSimAdapter, serve_socket_pool
from ni_rua.robot.model.robot_information import robot_information

NI_RUA_TEST_TIER = "fast"


class RoboTwinEmbodimentTests(unittest.TestCase):
    def test_profile_spec_and_robot_information(self) -> None:
        self.assertIn("robotwin-aloha-agilex", registered_robot_model_ids())
        prof = get_embodiment_profile("robotwin-aloha-agilex")
        spec = get_embodiment_spec("robotwin-aloha-agilex")

        self.assertEqual(prof.robot_model_id, "robotwin-aloha-agilex")
        self.assertEqual(prof.frame_id, "world")
        self.assertEqual(prof.arms, ("left", "right"))
        self.assertEqual(prof.max_simultaneous_arms, 2)
        self.assertEqual(prof.overview_camera, "head_camera")
        self.assertEqual(dict(prof.wrist_cameras), {"left": "left_camera", "right": "right_camera"})
        self.assertAlmostEqual(prof.support_surface_z_m, 0.74, places=6)
        self.assertAlmostEqual(prof.gripper.full_open_aperture_m, 0.0953, places=6)
        self.assertAlmostEqual(prof.gripper.grasp_reference_offset_m, 0.12, places=6)

        # v2 heterogeneous multi-arm arm_profiles verification
        self.assertIsNotNone(prof.arm_profiles)
        self.assertEqual(prof.arm_profiles["left"].kinematics.tip_link, "fl_link6")
        self.assertEqual(prof.arm_profiles["right"].kinematics.tip_link, "fr_link6")
        self.assertEqual(prof.arm_profiles["left"].wrist_camera, "left_camera")
        self.assertEqual(prof.arm_profiles["right"].wrist_camera, "right_camera")

        self.assertEqual(spec.robot_model_id, "robotwin-aloha-agilex")
        self.assertEqual(spec.arm_ids, ("left", "right"))
        self.assertEqual(spec.chain("left").arm_joint_names, rw_emb.LEFT_ARM_JOINTS)
        self.assertEqual(spec.chain("right").arm_joint_names, rw_emb.RIGHT_ARM_JOINTS)

        # Verbatim URDF & physical metadata packaged in robot_information
        info = robot_information("robotwin-aloha-agilex")
        self.assertIn("<robot", info["urdf"])
        self.assertIn("fl_link6", info["urdf"])
        self.assertIn("fr_link6", info["urdf"])
        self.assertIn("left_camera", info["urdf"])
        self.assertIn("right_camera", info["urdf"])

    def test_dual_arm_fk_ik_roundtrip(self) -> None:
        for arm, q_true in (
            ("left", [0.15, -0.25, 0.35, -0.15, 0.20, -0.10]),
            ("right", [-0.15, 0.20, -0.30, 0.12, -0.18, 0.08]),
        ):
            T_target = rw_emb.fk(q_true, arm=arm)
            sol = rw_emb.ik(T_target, [0.0] * 6, arm=arm)
            self.assertTrue(sol["converged"], f"IK failed for {arm}: {sol}")
            T_rec = rw_emb.fk(sol["q_rad"], arm=arm)
            pos_err = float(np.linalg.norm(T_target[:3, 3] - T_rec[:3, 3]))
            self.assertLess(pos_err, 1e-4)


class RoboTwinControlSyncTests(unittest.TestCase):
    def test_action_remap_bijection(self) -> None:
        policy_vec = np.arange(14, dtype=np.float64)
        native = remap_policy_qpos_to_robotwin(policy_vec)
        # Native layout: [L0..L5, Lg(12), R0..R5(6..11), Rg(13)]
        self.assertEqual(native[6], 12.0)
        self.assertEqual(native[7], 6.0)
        self.assertEqual(native[13], 13.0)
        recovered = remap_robotwin_to_policy_qpos(native)
        np.testing.assert_allclose(recovered, policy_vec)
        self.assertEqual(len(ACTION_REMAP), 14)
        self.assertEqual(len(INVERSE_ACTION_REMAP), 14)

    def test_zero_delta_dual_arm_sync_preserves_stationary_arm_and_gripper(self) -> None:
        q_left = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0])
        q_right_start = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        q_right_goal = np.array([0.4, -0.3, 0.2, 0.1, 0.0, 0.0])

        # Left arm has ZERO joint delta (<= 1e-8) while left gripper closes 1.0 -> 0.0 and right arm moves.
        traj = build_synchronized_dual_arm_trajectory(
            left_q_start=q_left,
            left_q_goal=q_left.copy(),
            left_grip_start=1.0,
            left_grip_goal=0.0,
            right_q_start=q_right_start,
            right_q_goal=q_right_goal,
            right_grip_start=1.0,
            right_grip_goal=1.0,
        )
        n = int(traj["n_steps"])
        self.assertGreater(n, 10)
        self.assertEqual(traj["left_position"].shape, (n, 6))
        self.assertEqual(traj["right_position"].shape, (n, 6))
        self.assertEqual(traj["left_gripper"].shape, (n,))
        self.assertEqual(traj["right_gripper"].shape, (n,))
        # Left arm held strictly at q_left while left gripper ramped smoothly to 0.0
        np.testing.assert_allclose(traj["left_position"][-1], q_left, atol=1e-9)
        self.assertAlmostEqual(float(traj["left_gripper"][-1]), 0.0, places=6)
        self.assertLess(float(traj["left_gripper"][n // 2]), 0.6)
        np.testing.assert_allclose(traj["right_position"][-1], q_right_goal, atol=1e-9)

    def test_gl_to_cv_extrinsics_and_sapien_metric_depth(self) -> None:
        # OpenGL camera looking along -Z in world frame (identity cam2world_gl)
        T_gl = np.eye(4, dtype=np.float64)
        T_gl[:3, 3] = [0.1, -0.2, 1.3]
        T_cv = convert_gl_cam2world_to_cv(T_gl)
        self.assertAlmostEqual(float(np.linalg.det(T_cv[:3, :3])), 1.0, places=6)
        # OpenCV +Z optical axis aligns with OpenGL -Z
        np.testing.assert_allclose(T_cv[:3, 2], [0.0, 0.0, -1.0], atol=1e-9)
        np.testing.assert_allclose(T_cv[:3, 3], [0.1, -0.2, 1.3], atol=1e-9)

        # SAPIEN Position buffer stores Z <= 0 in camera frame (metres)
        pos_buf = np.zeros((2, 2, 4), dtype=np.float32)
        pos_buf[0, 0] = [0.0, 0.0, -0.75, 1.0]
        pos_buf[0, 1] = [0.0, 0.0, -1.25, 1.0]
        pos_buf[1, 0] = [0.0, 0.0, 0.0, 0.0]       # invalid background
        pos_buf[1, 1] = [0.0, 0.0, np.nan, 0.0]    # NaN pixel
        depth_m = sapien_depth_m_from_position(pos_buf)
        self.assertEqual(depth_m.dtype, np.float32)
        self.assertAlmostEqual(float(depth_m[0, 0]), 0.75, places=5)
        self.assertAlmostEqual(float(depth_m[0, 1]), 1.25, places=5)
        self.assertEqual(float(depth_m[1, 0]), 0.0)
        self.assertEqual(float(depth_m[1, 1]), 0.0)

    def test_extract_measured_arm_state_never_uses_drive_target(self) -> None:
        class _FakeEntity:
            def get_qvel(self):
                return np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0])

            def get_qpos(self):
                return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.025, 0.025])

        class _FakeRobot:
            left_entity = _FakeEntity()
            left_arm_joints_id = [0, 1, 2, 3, 4, 5]
            left_gripper_id = [6, 7]

            def get_left_arm_jointState(self):
                raise AssertionError("MUST NOT call PD drive target getter get_left_arm_jointState()!")

            def get_left_arm_real_jointState(self):
                return [0.11, -0.22, 0.33, -0.44, 0.55, -0.66, 0.5]

        q, dq, ee = extract_measured_arm_state(_FakeRobot(), "left")
        np.testing.assert_allclose(q, [0.11, -0.22, 0.33, -0.44, 0.55, -0.66])
        np.testing.assert_allclose(dq, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertAlmostEqual(aperture_m_from_finger_joints(ee), 0.050, places=6)


class RoboTwinProgressAndReliabilityTests(unittest.TestCase):
    def test_espr_zero_action_is_zero_and_multistage_credit(self) -> None:
        class _Actor:
            def __init__(self, p):
                self._p = np.asarray(p, dtype=np.float64)

            def get_pose(self):
                return SimpleNamespace(p=self._p)

        env = SimpleNamespace(
            block1=_Actor([0.0, 0.0, 0.76]),
            block2=_Actor([0.2, 0.0, 0.76]),
            block3=_Actor([-0.2, 0.0, 0.76]),
        )
        tracker = RoboTwinProgressTracker("stack_blocks_three", table_z_m=0.74)
        tracker.on_reset(env, left_tcp_xyz=[0.0, -0.2, 0.9], right_tcp_xyz=[0.2, -0.2, 0.9])

        # Zero-action episode -> 0.0 partial credit
        ev0 = tracker.evaluate(env, task_success=False, valid_episode=True, step=0)
        self.assertEqual(ev0["subgoal_summary"]["newly_satisfied_count"], 0)
        self.assertEqual(ev0["native_process_score"], 0.0)
        self.assertGreaterEqual(len(ev0["observer_anchor_timeline"]), 1)

        # Stack block2 on block1 -> partial credit (1 of 3 unsatisfied clauses)
        env.block2._p = np.array([0.01, -0.01, 0.81])
        ev1 = tracker.evaluate(env, task_success=False, valid_episode=True, step=5)
        self.assertEqual(ev1["subgoal_summary"]["total_clauses"], 3)
        self.assertEqual(ev1["subgoal_summary"]["initial_unsatisfied_count"], 3)
        self.assertEqual(ev1["subgoal_summary"]["newly_satisfied_count"], 1)
        self.assertAlmostEqual(ev1["native_process_score"], round(100.0 / 3.0, 4), places=3)

        # Fallback single-clause task -> 0.0 on failure, 100.0 on success
        fb = RoboTwinProgressTracker("click_bell", table_z_m=0.74)
        fb.on_reset(None)
        ev_fb = fb.evaluate(None, task_success=False, valid_episode=True, step=3)
        self.assertEqual(ev_fb["subgoal_summary"]["total_clauses"], 1)
        self.assertEqual(ev_fb["subgoal_summary"]["initial_unsatisfied_count"], 1)
        self.assertEqual(ev_fb["native_process_score"], 0.0)

    def test_acyclic_check_arm_lean_camera_and_deterministic_instruction(self) -> None:
        # 1. Acyclic check_arm_function breaks strong self-reference cycle
        class _LeakyTask:
            def __init__(self) -> None:
                self.check_arm_function = self._check

            def _check(self, x: int) -> int:
                return x + 1

        obj = _LeakyTask()
        _break_check_arm_cycles(obj)
        self.assertEqual(obj.check_arm_function(41), 42)
        ref = weakref.ref(obj)
        del obj
        gc.collect()
        self.assertIsNone(ref(), "check_arm_function cycle leaked env object")

        # 2. LeanCameraScene skips observer/world/front cameras
        created: list[str] = []

        class _FakeScene:
            def add_camera(self, name: str, *a, **kw):
                created.append(name)
                return SimpleNamespace(name=name)

        lean = _LeanCameraScene(_FakeScene())
        for cam in ("observer_camera", "world_camera1", "world_camera2", "front_camera"):
            self.assertIsInstance(lean.add_camera(cam), _UnusedCameraStub)
        for cam in ("head_camera", "left_camera", "right_camera"):
            self.assertEqual(lean.add_camera(cam).name, cam)
        self.assertEqual(created, ["head_camera", "left_camera", "right_camera"])

        # 3. Deterministic instruction selection
        cands = ["Pick the red hammer.", "Grab the hammer and hit the block.", "Strike the block with the hammer."]
        i1 = _deterministic_instruction("beat_block_hammer", "demo_clean", 42, cands)
        i2 = _deterministic_instruction("beat_block_hammer", "demo_clean", 42, cands)
        self.assertEqual(i1, i2)

        # 4. UnStableError detector
        class UnStableError(RuntimeError):
            pass

        self.assertTrue(_is_unstable_error(UnStableError("unstable pose")))
        self.assertFalse(_is_unstable_error(ValueError("other")))


class RoboTwinBackendAndFactoryTests(unittest.TestCase):
    def test_factory_and_run_contract(self) -> None:
        self.assertIn("robotwin", ENVIRONMENT_BACKENDS)
        cfg = Config.from_dict(
            {
                "backend": {"environment": "robotwin", "robot_model_id": "robotwin-aloha-agilex"},
                "features": {"observation_profile": "rgbd_proprio_calibrated_v1"},
            }
        )
        backend = create_backend(
            config=cfg,
            transport_uri="unix:///dev/shm/nonexistent_rw.sock",
            suite="demo_randomized",
            task="demo_randomized/place_dual_shoes",
            task_name="place_dual_shoes",
            eval_seed=17,
            observation_profile="default",
            render_profile="rt",
            planner="cpu_mplib",
            asset_root="/dev/shm/eai/assets/robotwin",
            extra_ignored_kwarg=True,
        )
        self.assertIsInstance(backend, RoboTwinBackend)
        self.assertEqual(backend.socket_path, "/dev/shm/nonexistent_rw.sock")
        self.assertEqual(backend.suite, "demo_randomized")
        self.assertEqual(backend.task, "place_dual_shoes")
        self.assertEqual(backend.seed, 17)

        rc = resolve_run_contract(
            embodiment=backend.embodiment_spec(),
            backend=backend.backend_execution_spec(),
            scene=backend.scene_manifest(),
        )
        self.assertEqual(rc.embodiment.robot_model_id, "robotwin-aloha-agilex")

    def test_backend_loopback_with_mock_driver_and_injected_client(self) -> None:
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_rw_be_") as tmp_dir:
            sock_path = Path(tmp_dir) / "rw.sock"
            run_dir = Path(tmp_dir) / "run"

            # Lightweight RoboTwinDriver subclass bypassing real SAPIEN for offline loopback
            class _StubRoboTwinDriver(RoboTwinDriver):
                def open_or_reset_episode(self, episode_payload: dict[str, Any]):
                    self._task_name = str(episode_payload.get("task", "beat_block_hammer"))
                    self._suite = str(episode_payload.get("suite", "demo_clean"))
                    self._seed = int(episode_payload.get("seed", 0))
                    self._instruction = _deterministic_instruction(self._task_name, self._suite, self._seed, ["Beat the block."])
                    self._valid_episode = bool(episode_payload.get("valid_episode", True))
                    self._control_step = 0
                    self._manifest = self._build_manifest()
                    self._progress = RoboTwinProgressTracker(self._task_name, table_z_m=self._table_z_m)
                    self._progress.on_reset(None)
                    return self._manifest, self.read_snapshot()

            driver = _StubRoboTwinDriver(render_profile="rt", planner="cpu_mplib")
            server_thread = threading.Thread(
                target=serve_socket_pool,
                args=(
                    sock_path,
                    lambda ns: UnifiedSimAdapter(driver, driver_name="robotwin", initial_payload=vars(ns)),
                    SimpleNamespace(driver="robotwin", max_episodes=10, run_dir=str(run_dir)),
                ),
                kwargs={"backend_name": "unified_robotwin", "exit_process_on_shutdown": False},
                daemon=True,
            )
            server_thread.start()
            deadline = time.monotonic() + 5.0
            while not sock_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)

            try:
                cfg = Config.from_dict(
                    {
                        "backend": {"environment": "robotwin", "robot_model_id": "robotwin-aloha-agilex"},
                        "features": {"observation_profile": "rgbd_proprio_calibrated_v1"},
                    }
                )
                be = RoboTwinBackend(
                    config=cfg,
                    socket_path=sock_path,
                    run_dir=run_dir,
                    suite="demo_clean",
                    task="beat_block_hammer",
                    seed=3,
                )
                caps = be.start()
                self.assertEqual(caps["robot_model_id"], "robotwin-aloha-agilex")
                self.assertEqual(be.language_instruction, "Beat the block.")
                obs = be.observe()
                self.assertEqual(len(obs["cameras"]), 3)
                res = be.execute({"type": "WaitAction", "steps": 2})
                self.assertTrue(res["ok"])
                self.assertEqual(res["sim_step"], 2)
                ev = be.evaluate(final_check=False, settle_steps=0)
                self.assertTrue(ev["valid_episode"])
                self.assertEqual(ev["subgoal_summary"]["total_clauses"], 1)
                closed = be.close()
                self.assertTrue(closed["closed"])
                self.assertEqual(closed["episodes_served"], 1)

                # Also verify injected rpc_client mode (doesn't close caller's client)
                raw_client = SocketWorkerClient(sock_path)
                try:
                    be2 = RoboTwinBackend(config=cfg, rpc_client=raw_client, run_dir=run_dir, task="open_laptop", seed=5)
                    caps2 = be2.start()
                    self.assertEqual(caps2["task_metadata"]["task"], "open_laptop")
                    closed2 = be2.close()
                    self.assertTrue(closed2["closed"])
                    # Caller's client must still be alive
                    hello = raw_client.request("hello")
                    self.assertEqual(hello["episodes_served"], 2)
                finally:
                    raw_client.close()
            finally:
                SocketWorkerClient.shutdown(sock_path)
                server_thread.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
