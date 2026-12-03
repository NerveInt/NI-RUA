"""Unit tests for RoboTwin 2.0 embodiment, control sync, progress tracker, driver, and backend."""
from __future__ import annotations

import gc
import importlib.util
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
    _prepare_robotwin_workdir,
    _resolve_robotwin_root,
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
            self.assertTrue(sol["ok"], f"IK missing ok alias for {arm}: {sol}")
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
            is_left_gripper_open=lambda: True,
            is_right_gripper_open=lambda: True,
        )
        tracker = RoboTwinProgressTracker("stack_blocks_three", table_z_m=0.74)
        tracker.on_reset(env, left_tcp_xyz=[0.0, -0.2, 0.9], right_tcp_xyz=[0.2, -0.2, 0.9])

        # Zero-action episode -> 0.0 partial credit
        ev0 = tracker.evaluate(env, task_success=False, valid_episode=True, step=0)
        self.assertEqual(ev0["subgoal_summary"]["newly_satisfied_count"], 0)
        self.assertEqual(ev0["native_process_score"], 0.0)
        self.assertGreaterEqual(len(ev0["observer_anchor_timeline"]), 1)

        # Stack block2 on block1 with open grippers -> partial credit (1 of 2 verbatim clauses)
        env.block2._p = np.array([0.01, -0.01, 0.81])
        ev1 = tracker.evaluate(env, task_success=False, valid_episode=True, step=5)
        self.assertEqual(ev1["subgoal_summary"]["total_clauses"], 2)
        self.assertEqual(ev1["subgoal_summary"]["initial_unsatisfied_count"], 2)
        self.assertEqual(ev1["subgoal_summary"]["newly_satisfied_count"], 1)
        self.assertTrue(ev1["subgoal_summary"]["all_initial_maintained"])
        self.assertAlmostEqual(ev1["native_process_score"], 50.0, places=3)

        # Holding block2 with closed gripper violates maintenance guard -> 0.0 partial credit
        env.is_left_gripper_open = lambda: False
        ev_held = tracker.evaluate(env, task_success=False, valid_episode=True, step=6)
        self.assertFalse(ev_held["subgoal_summary"]["all_initial_maintained"])
        self.assertEqual(ev_held["native_process_score"], 0.0)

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

    def test_live_sapien_camera_sync_seed_cache_pkl_instructions_and_workdir(self) -> None:
        import pickle
        import random

        # 1 & 2. head_camera from static_camera_list + update_wrist_camera called before update_render
        call_log: list[str] = []

        class _FakeSapienCam:
            def __init__(self, name: str, pos: list[float]) -> None:
                self.name = name
                self.pos = list(pos)

            def take_picture(self) -> None:
                call_log.append(f"take:{self.name}")

            def get_picture(self, kind: str):
                if kind == "Color":
                    return np.full((8, 8, 4), 0.5, dtype=np.float32)
                buf = np.zeros((8, 8, 4), dtype=np.float32)
                buf[..., 2] = -0.85
                return buf

            def get_intrinsic_matrix(self):
                return np.array([[600.0, 0.0, 4.0], [0.0, 600.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float64)

            def get_model_matrix(self):
                m = np.eye(4, dtype=np.float64)
                m[:3, 3] = self.pos
                return m

        head_cam = _FakeSapienCam("head_camera", [0.0, -0.32, 1.38])
        left_cam = _FakeSapienCam("left_camera", [0.0, 0.0, 0.0])
        right_cam = _FakeSapienCam("right_camera", [0.0, 0.0, 0.0])

        class _FakeCameras:
            def __init__(self) -> None:
                self.left_camera = left_cam
                self.right_camera = right_cam
                self.static_camera_list = [head_cam]
                self.static_camera_name = ["head_camera"]

            def update_wrist_camera(self, l_pose, r_pose) -> None:
                call_log.append("update_wrist_camera")
                self.left_camera.pos = list(l_pose)
                self.right_camera.pos = list(r_pose)

        class _FakeScene:
            def update_render(self) -> None:
                call_log.append("update_render")

        drv = RoboTwinDriver(render_profile="rt", planner="cpu_mplib")
        drv._env = SimpleNamespace(
            scene=_FakeScene(),
            cameras=_FakeCameras(),
            robot=SimpleNamespace(
                left_camera=SimpleNamespace(get_pose=lambda: [-0.25, -0.30, 0.95]),
                right_camera=SimpleNamespace(get_pose=lambda: [0.25, -0.30, 0.95]),
            ),
        )
        frames = drv.capture_cameras(("head_camera", "left_camera", "right_camera"), include_depth=True)
        self.assertEqual(set(frames.keys()), {"head_camera", "left_camera", "right_camera"})
        self.assertLess(call_log.index("update_wrist_camera"), call_log.index("update_render"))
        np.testing.assert_allclose(frames["left_camera"].T_world_camera[:3, 3], [-0.25, -0.30, 0.95])
        np.testing.assert_allclose(frames["right_camera"].T_world_camera[:3, 3], [0.25, -0.30, 0.95])
        np.testing.assert_allclose(frames["head_camera"].T_world_camera[:3, 3], [0.0, -0.32, 1.38])

        # 3. seed-cache .pkl loading & 0..99 index -> SAPIEN seed mapping
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_rw_sc_") as tmp_dir:
            asset_root = Path(tmp_dir) / "assets"
            sc_dir = asset_root / "seed-cache" / "demo_clean"
            sc_dir.mkdir(parents=True)
            entries = [
                {"seed": 1001000 + i, "episode_info": {"info": {"{A}": "020_hammer/base0", "{a}": "left" if i % 2 == 0 else "right"}}}
                for i in range(100)
            ]
            (sc_dir / "beat_block_hammer.pkl").write_bytes(pickle.dumps(entries))
            drv2 = RoboTwinDriver(asset_root=asset_root)

            e0, s0, n0 = drv2._load_seed_cache_entry("beat_block_hammer", "demo_clean", 0, {})
            self.assertIsNotNone(e0)
            self.assertEqual(s0, 1001000)
            self.assertEqual(n0, 0)

            e80, s80, n80 = drv2._load_seed_cache_entry("beat_block_hammer", "demo_clean", 80, {})
            self.assertEqual(s80, 1001080)
            self.assertEqual(n80, 80)

            e85, s85, n85 = drv2._load_seed_cache_entry("beat_block_hammer", "demo_clean", 0, {}, layout_id=85)
            self.assertEqual(s85, 1001085)
            self.assertEqual(n85, 85)

            e_raw, s_raw, n_raw = drv2._load_seed_cache_entry("beat_block_hammer", "demo_clean", 1001042, {})
            self.assertEqual(s_raw, 1001042)
            self.assertEqual(n_raw, 42)

            e_miss, s_miss, _ = drv2._load_seed_cache_entry("beat_block_hammer", "demo_clean", 999999, {})
            self.assertIsNone(e_miss)
            self.assertEqual(s_miss, 999999)

            # 4. Packaged workdir auto-symlink assets -> asset_root
            fake_rw = Path(tmp_dir) / "RoboTwin"
            (fake_rw / "envs").mkdir(parents=True)
            work = _prepare_robotwin_workdir(fake_rw, asset_root)
            self.assertEqual(work, fake_rw)
            self.assertTrue((fake_rw / "assets").is_symlink())
            self.assertEqual((fake_rw / "assets").resolve(), asset_root.resolve())

            # Official instruction generation (if RoboTwin description files exist locally) preserves global RNG
            if drv2.robotwin_root is not None and (drv2.robotwin_root / "description" / "utils").is_dir():
                random.seed(12345)
                before_rng = random.getstate()
                cands = drv2._generate_official_instructions(
                    "beat_block_hammer",
                    "demo_clean",
                    1001000,
                    {"{A}": "020_hammer/base0", "{a}": "left"},
                )
                after_rng = random.getstate()
                self.assertEqual(before_rng, after_rng)
                if cands:
                    self.assertTrue(any("hammer" in c.lower() or "block" in c.lower() for c in cands))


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

    @unittest.skipIf(
        importlib.util.find_spec("coal") is None,
        "Full parent Harness e2e requires parent NI-RUA dependencies (coal)",
    )
    def test_harness_e2e_rgb_and_rgbd_calibrated_tools_and_actions(self) -> None:
        """Full NI-RUA Harness e2e across start, robot_observe, geometry_query, robot_action, robot_wait."""
        import json
        from ni_rua.core.observation_policy import reject_privileged
        from ni_rua.core.storage.store import Store
        from ni_rua.runtime.harness import Harness

        class _StubRoboTwinDriver(RoboTwinDriver):
            def open_or_reset_episode(self, episode_payload: dict[str, Any]):
                self._task_name = str(episode_payload.get("task", "beat_block_hammer"))
                self._suite = str(episode_payload.get("suite", "demo_clean"))
                self._seed = int(episode_payload.get("seed", 0))
                self._observation_profile = str(
                    episode_payload.get("observation_profile") or self._observation_profile
                )
                self._instruction = _deterministic_instruction(
                    self._task_name, self._suite, self._seed, ["Beat the block with the hammer."]
                )
                self._valid_episode = True
                self._control_step = 0
                self._last_grip_cmd = {"left": 1.0, "right": 1.0}
                self._sim_q = {
                    "left": np.zeros(6, dtype=np.float64),
                    "right": np.zeros(6, dtype=np.float64),
                }
                self._sim_ee = {
                    "left": np.array([0.04765, 0.04765], dtype=np.float64),
                    "right": np.array([0.04765, 0.04765], dtype=np.float64),
                }
                self._plans.clear()
                self._cached_wrist_T_link_cam.clear()
                self._cached_head_T_world_cam = None
                self._cached_camera_K.clear()
                self._manifest = self._build_manifest()
                self._progress = RoboTwinProgressTracker(self._task_name, table_z_m=self._table_z_m)
                self._progress.on_reset(None)
                return self._manifest, self.read_snapshot()

        for obs_profile in ("rgb_proprio_calibrated_v1", "rgbd_proprio_calibrated_v1"):
            with tempfile.TemporaryDirectory(dir="/dev/shm", prefix=f"ni_rua_rw_h_{obs_profile[:4]}_") as tmp_dir:
                sock_path = Path(tmp_dir) / "rw.sock"
                run_dir = Path(tmp_dir) / "run"
                store_dir = Path(tmp_dir) / "store"
                driver = _StubRoboTwinDriver(render_profile="rt", planner="cpu_mplib")
                server_thread = threading.Thread(
                    target=serve_socket_pool,
                    args=(
                        sock_path,
                        lambda ns: UnifiedSimAdapter(driver, driver_name="robotwin", initial_payload=vars(ns)),
                        SimpleNamespace(
                            driver="robotwin",
                            max_episodes=10,
                            run_dir=str(run_dir),
                            observation_profile=obs_profile,
                        ),
                    ),
                    kwargs={"backend_name": "unified_robotwin", "exit_process_on_shutdown": False},
                    daemon=True,
                )
                server_thread.start()
                deadline = time.monotonic() + 5.0
                while not sock_path.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)

                store = Store(
                    store_dir,
                    {"run_id": f"r_{obs_profile}", "episode_id": "ep1", "env_instance_id": "inst1", "env_generation": 1},
                )
                try:
                    cfg = Config.from_dict(
                        {
                            "backend": {"environment": "robotwin", "robot_model_id": "robotwin-aloha-agilex"},
                            "features": {"observation_profile": obs_profile},
                        }
                    )
                    backend = RoboTwinBackend(
                        config=cfg,
                        socket_path=sock_path,
                        run_dir=run_dir,
                        suite="demo_clean",
                        task="beat_block_hammer",
                        seed=1,
                    )
                    instr = backend.actor_motion_instructions()
                    self.assertIn("ALOHA-AgileX", instr)
                    self.assertNotIn("0.088", instr)
                    self.assertNotIn("env_origin", instr)
                    self.assertEqual(len(backend.joint_limits_rad()), 12)

                    harness = Harness(
                        robot=backend,
                        store=store,
                        config=cfg,
                        task_plan_required=True,
                    )
                    seq = 0

                    def call(name: str, args: dict[str, Any]):
                        nonlocal seq
                        seq += 1
                        return harness.invoke(name, args, {"tool_call_id": f"{name}_{seq}"}, role="actor")

                    try:
                        start_obs = harness.start()
                        self.assertEqual(start_obs["observation_profile"], obs_profile)
                        self.assertEqual(len(start_obs["cameras"]), 3)
                        if obs_profile == "rgbd_proprio_calibrated_v1":
                            for cam in start_obs["cameras"]:
                                self.assertIn("depth_ref", cam)
                                self.assertEqual(cam["depth_kind"], "z")
                                self.assertEqual(cam["depth_unit"], "m")

                        # 1. robot_observe
                        obs_resp = call("robot_observe", {})
                        self.assertTrue(obs_resp.success, obs_resp.data)
                        reject_privileged(obs_resp.data, obs_profile)
                        obs_id = harness.latest["observation_id"]
                        rs = json.loads(store.resolve_artifact(harness.latest["robot_state_ref"])[1])
                        l_ee = rs["arms"]["left"]["ee_pose"]
                        r_ee = rs["arms"]["right"]["ee_pose"]

                        # 2. task_plan submit
                        tp_resp = call(
                            "task_plan",
                            {
                                "operation": "submit",
                                "observation_id": obs_id,
                                "plan": "Move left arm slightly, close gripper, wait, then move right arm.",
                                "ledger": [],
                            },
                        )
                        self.assertTrue(tp_resp.success, tp_resp.data)

                        # 3. geometry_query (camera_pose, fk on both wrist cameras, project_points)
                        gq_head = call(
                            "geometry_query",
                            {"request": {"kind": "camera_pose", "observation_id": obs_id, "camera_id": "head_camera"}},
                        )
                        self.assertTrue(gq_head.success, gq_head.data)
                        for wrist_cam in ("left_camera", "right_camera"):
                            gq_fk = call(
                                "geometry_query",
                                {"request": {"kind": "fk", "observation_id": obs_id, "camera_id": wrist_cam}},
                            )
                            self.assertTrue(gq_fk.success, f"{wrist_cam} fk failed: {gq_fk.data}")
                            self.assertLess(gq_fk.data["value"]["translation_residual_m"], 1e-4)
                            self.assertLess(gq_fk.data["value"]["rotation_residual_rad"], 1e-3)
                        gq_proj = call(
                            "geometry_query",
                            {
                                "request": {
                                    "kind": "project_points",
                                    "observation_id": obs_id,
                                    "camera_id": "head_camera",
                                    "points_m": [l_ee["position_m"], r_ee["position_m"]],
                                }
                            },
                        )
                        self.assertTrue(gq_proj.success, gq_proj.data)

                        # Compute reachable left/right target poses from FK
                        T_left_target = rw_emb.fk([0.10, -0.15, 0.20, -0.05, 0.10, 0.0], arm="left")
                        T_right_target = rw_emb.fk([-0.10, 0.15, -0.20, 0.05, -0.10, 0.0], arm="right")
                        from ni_rua.robot.backends.robotwin.driver import _matrix_to_quaternion_xyzw

                        l_pos = T_left_target[:3, 3].tolist()
                        l_quat = _matrix_to_quaternion_xyzw(T_left_target[:3, :3])
                        r_pos = T_right_target[:3, 3].tolist()
                        r_quat = _matrix_to_quaternion_xyzw(T_right_target[:3, :3])

                        # 4. robot_action: preview -> execute (using cached plan_id)
                        prev_resp = call(
                            "robot_action",
                            {
                                "mode": "preview",
                                "observation_id": obs_id,
                                "stages": [
                                    {"id": "s_move_l", "kind": "move", "arm": "left", "position_m": l_pos, "quaternion_xyzw": l_quat},
                                    {"id": "s_grip_l", "kind": "gripper", "arm": "left", "goal_normalized": 0.2},
                                ],
                            },
                        )
                        self.assertTrue(prev_resp.success, prev_resp.data)
                        self.assertEqual(prev_resp.data["status"], "planned")
                        plan_id = prev_resp.data["plan_id"]
                        exec_resp = call(
                            "robot_action",
                            {"mode": "execute", "plan_id": plan_id, "expected_cursor": 0, "expected_revision": 0},
                        )
                        self.assertTrue(exec_resp.success, exec_resp.data)
                        self.assertEqual(exec_resp.data["receipt"]["status"], "completed")
                        self.assertIsNotNone(exec_resp.data["receipt"]["result_observation_id"])
                        self.assertIsNotNone(harness.latest)

                        # 5. robot_action: execute_if_clean (with grasp_position_m + angles_deg + gripper)
                        obs_id2 = harness.latest["observation_id"]
                        grasp_pos_r = (T_right_target[:3, 3] + 0.12 * T_right_target[:3, 0]).tolist()
                        from ni_rua.robot.embodiments.robotwin_aloha_agilex import pose_convention as rw_pose

                        r_angles_deg = list(rw_pose.quat_to_angles([r_quat[3], r_quat[0], r_quat[1], r_quat[2]]))
                        eic_resp = call(
                            "robot_action",
                            {
                                "mode": "execute_if_clean",
                                "observation_id": obs_id2,
                                "stages": [
                                    {
                                        "id": "s_move_r",
                                        "kind": "move",
                                        "arm": "right",
                                        "grasp_position_m": grasp_pos_r,
                                        "angles_deg": r_angles_deg,
                                    },
                                    {"id": "s_grip_r", "kind": "gripper", "arm": "right", "goal_normalized": 0.4},
                                ],
                            },
                        )
                        self.assertTrue(eic_resp.success, eic_resp.data)
                        self.assertEqual(eic_resp.data["receipt"]["status"], "completed")
                        self.assertIsNotNone(harness.latest)

                        # 6. robot_action: direct (with observe checkpoint + resume)
                        obs_id3 = harness.latest["observation_id"]
                        direct_resp = call(
                            "robot_action",
                            {
                                "mode": "direct",
                                "observation_id": obs_id3,
                                "stages": [
                                    {"id": "s_open_l", "kind": "gripper", "arm": "left", "goal_normalized": 1.0},
                                    {"id": "s_chk", "kind": "observe", "reason": "verify open jaw before retract"},
                                    {"id": "s_open_r", "kind": "gripper", "arm": "right", "goal_normalized": 1.0},
                                ],
                            },
                        )
                        self.assertTrue(direct_resp.success, direct_resp.data)
                        self.assertEqual(direct_resp.data["receipt"]["status"], "paused")
                        self.assertEqual(direct_resp.data["receipt"]["batch_status"], "awaiting_observation")
                        resume_resp = call(
                            "robot_action",
                            {
                                "mode": "execute",
                                "plan_id": direct_resp.data["plan_id"],
                                "expected_cursor": direct_resp.data["receipt"]["batch_cursor"],
                                "expected_revision": direct_resp.data["receipt"]["batch_revision"],
                            },
                        )
                        self.assertTrue(resume_resp.success, resume_resp.data)
                        self.assertEqual(resume_resp.data["receipt"]["status"], "completed")

                        # 7. robot_wait
                        obs_id4 = harness.latest["observation_id"]
                        wait_resp = call("robot_wait", {"observation_id": obs_id4, "native_steps": 3})
                        self.assertTrue(wait_resp.success, wait_resp.data)
                        self.assertEqual(wait_resp.data["receipt"]["status"], "completed")

                        self.assertEqual(
                            len(harness.internal_runtime_errors),
                            0,
                            f"internal_runtime_errors for {obs_profile}: {harness.internal_runtime_errors}",
                        )
                    finally:
                        backend.close()
                finally:
                    store.close()
                    SocketWorkerClient.shutdown(sock_path)
                    server_thread.join(timeout=3.0)

    def test_stdio_start_injects_nvgfx_shim_tbb_oidn_and_bundled_robotwin(self) -> None:
        from unittest.mock import patch

        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_rw_env_") as tmp_dir:
            prefix = Path(tmp_dir) / "env_prefix"
            fake_py = prefix / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
            (prefix / "RoboTwin" / "envs").mkdir(parents=True)
            (prefix / "nvgfx_shim" / "icd").mkdir(parents=True)
            (prefix / "nvgfx_shim" / "egl").mkdir(parents=True)
            (prefix / "nvgfx_shim" / "lib").mkdir(parents=True)
            (prefix / "nvgfx_shim" / "icd" / "nvidia_icd.json").write_text("{}", encoding="utf-8")
            (prefix / "nvgfx_shim" / "egl" / "10_nvidia.json").write_text("{}", encoding="utf-8")

            cfg = Config.from_dict(
                {
                    "backend": {
                        "environment": "robotwin",
                        "robot_model_id": "robotwin-aloha-agilex",
                        "python": str(fake_py),
                    },
                    "features": {"observation_profile": "rgbd_proprio_calibrated_v1"},
                }
            )
            be = RoboTwinBackend(config=cfg, run_dir=Path(tmp_dir) / "run", gpu_id=0)
            captured: dict[str, Any] = {}

            def _fake_start_process(command, *, cwd, environment):
                captured["command"] = list(command)
                captured["cwd"] = cwd
                captured["env"] = dict(environment)
                return {"robot_model_id": "robotwin-aloha-agilex"}

            with patch.dict("os.environ", {}, clear=True):
                with patch.object(be, "start_process", side_effect=_fake_start_process):
                    be.start()

            env = captured["env"]
            self.assertEqual(env["TBB_NUM_THREADS"], "1")
            self.assertEqual(env["OIDN_NUM_THREADS"], "1")
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
            self.assertEqual(env["VK_ICD_FILENAMES"], str(prefix / "nvgfx_shim" / "icd" / "nvidia_icd.json"))
            self.assertEqual(
                env["__EGL_VENDOR_LIBRARY_FILENAMES"],
                str(prefix / "nvgfx_shim" / "egl" / "10_nvidia.json"),
            )
            self.assertIn(str(prefix / "nvgfx_shim" / "lib"), env["LD_LIBRARY_PATH"].split(":"))
            self.assertIn(str(prefix / "RoboTwin"), env["PYTHONPATH"].split(":"))
            self.assertIn("--stdio", captured["command"])

    def test_preview_motion_and_execute_joint_prefix_over_socket_pool(self) -> None:
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation

        class _StubRoboTwinDriver(RoboTwinDriver):
            def open_or_reset_episode(self, episode_payload: dict[str, Any]):
                payload = dict(episode_payload or {})
                self._suite = str(payload.get("suite") or "demo_clean")
                self._task_name = str(payload.get("task_name") or payload.get("task") or "beat_block_hammer")
                self._seed = int(payload.get("seed", 0) or 0)
                self._layout_id = int(payload.get("layout_id", 0) or 0)
                self._observation_profile = str(payload.get("observation_profile") or self._observation_profile)
                self._tracking_guard = bool(payload.get("tracking_guard", False))
                self._joint_replan = bool(payload.get("joint_replan", False))
                self._motion_safety_guard = bool(payload.get("motion_safety_guard", True))
                self._control_step = 0
                self._valid_episode = True
                self._episode_succeeded = False
                self._last_grip_cmd = {"left": 1.0, "right": 1.0}
                self._sim_q = {"left": np.zeros(6, dtype=np.float64), "right": np.zeros(6, dtype=np.float64)}
                self._sim_ee = {
                    "left": np.array([0.04765, 0.04765], dtype=np.float64),
                    "right": np.array([0.04765, 0.04765], dtype=np.float64),
                }
                self._plans.clear()
                self._motion_previews.clear()
                self._manifest = self._build_manifest()
                return self._manifest, self.read_snapshot()

        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_rw_pm_") as tmp_dir:
            root = Path(tmp_dir)
            sock_path = root / "robotwin_pm.sock"
            driver = _StubRoboTwinDriver(render_profile="rt", planner="cpu_mplib")
            server_thread = threading.Thread(
                target=serve_socket_pool,
                args=(
                    sock_path,
                    lambda ns: UnifiedSimAdapter(driver, driver_name="robotwin", initial_payload=vars(ns)),
                    SimpleNamespace(
                        driver="robotwin",
                        max_episodes=10,
                        run_dir=str(root / "robot"),
                        observation_profile="rgbd_proprio_calibrated_v1",
                    ),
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
                        "features": {
                            "observation_profile": "rgbd_proprio_calibrated_v1",
                            "motion_review": True,
                            "joint_replan": True,
                            "motion_safety_guard": True,
                        },
                    }
                )
                backend = RoboTwinBackend(
                    config=cfg,
                    socket_path=sock_path,
                    suite="demo_clean",
                    task="beat_block_hammer",
                    seed=7,
                    run_dir=root / "robot",
                )
                self.assertTrue(backend.joint_replan)
                self.assertTrue(backend.motion_safety_guard)
                self.assertFalse(backend.tracking_guard)

                caps = backend.start()
                self.assertTrue(caps["motion_preview"]["available"])
                self.assertTrue(caps["motion_safety_guard"]["enabled"])

                # Build a reachable single-arm EEAction using FK
                from ni_rua.robot.backends.robotwin.driver import _matrix_to_quaternion_xyzw

                T_left_target = rw_emb.fk([0.12, -0.15, 0.25, -0.1, 0.15, 0.05], arm="left")
                l_pos = T_left_target[:3, 3].tolist()
                l_quat = _matrix_to_quaternion_xyzw(T_left_target[:3, :3])
                prof = backend.embodiment_profile()
                leaf_action = {
                    "type": "EEAction",
                    "mode": "absolute",
                    "frame_id": prof.frame_id,
                    "tcp_config_id": prof.tcp_config_id,
                    "limits_profile": prof.limits_profiles[0],
                    "timeout_s": 20.0,
                    "path": {
                        "kind": "backend_free",
                        "waypoints": [{"left": {"position_m": l_pos, "quaternion_xyzw": l_quat}}],
                    },
                    "gripper_events": [
                        {"arm": "left", "phase": "after_motion", "goal_normalized": 0.3},
                    ],
                }

                # 1. preview_motion succeeds without advancing physics
                prev = backend.preview_motion(leaf_action)
                self.assertEqual(prev["status"], "planned", prev)
                self.assertFalse(prev["physics_advanced"])
                self.assertEqual(prev["executed_native_steps"], 0)
                self.assertGreater(prev["planned_native_steps"], 0)
                plan_id = prev["plan_id"]
                self.assertTrue(isinstance(plan_id, str) and plan_id.startswith("plan-"))
                self.assertIn("T_world_bases", prev)
                self.assertEqual(prev["planned_trace"]["arm"], "left")

                # 2. preview_motion rejects existing preview_plan_id & dual-arm / BatchAction
                with self.assertRaisesRegex(ValueError, "motion_preview_cannot_reference_existing_plan"):
                    backend.preview_motion({**leaf_action, "preview_plan_id": plan_id})
                with self.assertRaisesRegex(ValueError, "dual_arm_motion_preview_unsupported"):
                    backend.preview_motion({"type": "BatchAction", "stages": []})

                # 3. execute with cached preview_plan_id succeeds & marks preview_plan_id
                rec = backend.execute({**leaf_action, "preview_plan_id": plan_id})
                self.assertEqual(rec["status"], "completed", rec)
                self.assertEqual(rec["preview_plan_id"], plan_id)
                self.assertTrue(rec["physics_advanced"])

                # 4. Re-executing consumed preview_plan_id is rejected cleanly without advancing physics
                rec2 = backend.execute({**leaf_action, "preview_plan_id": plan_id})
                self.assertEqual(rec2["status"], "rejected", rec2)
                self.assertEqual(rec2["reason"], "preview_plan_unknown_expired_or_consumed")
                self.assertFalse(rec2["physics_advanced"])

                # 5. execute_joint_prefix with Harness-style `actions` (Nx14) advances physics
                jp_action = {
                    "type": "JointPrefixAction",
                    "actions": [
                        [0.05, 0.1, 0.1, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.8],
                        [0.06, 0.12, 0.11, 0.0, 0.0, 0.0, 0.4, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.8],
                    ],
                    "timeout_s": 20.0,
                }
                jp_rec = backend.execute_joint_prefix(jp_action)
                self.assertEqual(jp_rec["status"], "completed", jp_rec)
                self.assertTrue(jp_rec["physics_advanced"])
                self.assertEqual(jp_rec["executed_native_steps"], 2)
                backend.close()
            finally:
                SocketWorkerClient.shutdown(sock_path)
                server_thread.join(timeout=3.0)

    @unittest.skipIf(
        importlib.util.find_spec("coal") is None,
        "full parent Workbench/Harness e2e requires parent runtime geometry dependency (coal)",
    )
    def test_workbench_and_harness_e2e_with_robotwin_workbench_features(self) -> None:
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation

        from ni_rua.apps.gateway.workbench import Workbench

        class _StubRoboTwinDriver(RoboTwinDriver):
            def open_or_reset_episode(self, episode_payload: dict[str, Any]):
                payload = dict(episode_payload or {})
                self._suite = str(payload.get("suite") or "demo_clean")
                self._task_name = str(payload.get("task_name") or payload.get("task") or "beat_block_hammer")
                self._seed = int(payload.get("seed", 0) or 0)
                self._layout_id = int(payload.get("layout_id", 0) or 0)
                self._observation_profile = str(payload.get("observation_profile") or self._observation_profile)
                self._tracking_guard = bool(payload.get("tracking_guard", False))
                self._joint_replan = bool(payload.get("joint_replan", False))
                self._motion_safety_guard = bool(payload.get("motion_safety_guard", True))
                self._control_step = 0
                self._valid_episode = True
                self._episode_succeeded = False
                self._last_grip_cmd = {"left": 1.0, "right": 1.0}
                self._sim_q = {"left": np.zeros(6, dtype=np.float64), "right": np.zeros(6, dtype=np.float64)}
                self._sim_ee = {
                    "left": np.array([0.04765, 0.04765], dtype=np.float64),
                    "right": np.array([0.04765, 0.04765], dtype=np.float64),
                }
                self._plans.clear()
                self._motion_previews.clear()
                self._manifest = self._build_manifest()
                return self._manifest, self.read_snapshot()

        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_rw_wb_") as tmp_dir:
            root = Path(tmp_dir)
            sock_path = root / "robotwin_wb.sock"
            driver = _StubRoboTwinDriver(render_profile="rt", planner="cpu_mplib")
            server_thread = threading.Thread(
                target=serve_socket_pool,
                args=(
                    sock_path,
                    lambda ns: UnifiedSimAdapter(driver, driver_name="robotwin", initial_payload=vars(ns)),
                    SimpleNamespace(
                        driver="robotwin",
                        max_episodes=10,
                        run_dir=str(root / "run" / "private" / "robot"),
                        observation_profile="rgbd_proprio_calibrated_v1",
                    ),
                ),
                kwargs={"backend_name": "unified_robotwin", "exit_process_on_shutdown": False},
                daemon=True,
            )
            server_thread.start()
            deadline = time.monotonic() + 5.0
            while not sock_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            wb = None
            try:
                cfg = Config.from_dict(
                    {
                        "run": {
                            "task": "demo_clean/beat_block_hammer",
                            "seed": 3,
                            "layout_id": 0,
                        },
                        "backend": {
                            "environment": "robotwin",
                            "robot_model_id": "robotwin-aloha-agilex",
                        },
                        "agent": {
                            "backend": "external",
                        },
                        "features": {
                            "observation_profile": "rgbd_proprio_calibrated_v1",
                            "sandbox_enabled": False,
                            "record_video": False,
                            "motion_review": True,
                            "tracking_guard": False,
                            "joint_replan": True,
                            "motion_safety_guard": True,
                            "completion_guidance": "none",
                            "bounded_continuation": False,
                            "recovery_evidence": False,
                            "persistent_object_tracking": True,
                            "obs3d_action_overlay": True,
                            "held_perception": True,
                            "grasp_memory_dir": str(root / "grasp_mem"),
                        },
                    }
                )
                backend = RoboTwinBackend(
                    config=cfg,
                    socket_path=sock_path,
                    suite="demo_clean",
                    task="beat_block_hammer",
                    seed=3,
                    run_dir=root / "run" / "private" / "robot",
                )
                wb = Workbench(root / "run", robot=backend, config=cfg, task_plan_required=False)
                self.assertTrue(wb.motion_review)
                self.assertTrue(wb.joint_replan)
                self.assertTrue(wb.harness.motion_review)

                first_obs = wb.harness.start()
                self.assertEqual(first_obs["observation_profile"], "rgbd_proprio_calibrated_v1")
                self.assertTrue(wb.harness.capabilities["motion_review_enabled"])
                self.assertTrue(wb.harness.capabilities["motion_preview"]["available"])
                self.assertTrue(wb.harness.capabilities["motion_safety_guard"]["enabled"])

                seq = 0

                def call(name: str, args: dict[str, Any]):
                    nonlocal seq
                    seq += 1
                    return wb.harness.invoke(name, args, {"tool_call_id": f"{name}_{seq}"}, role="actor")

                obs_resp = call("robot_observe", {})
                self.assertTrue(obs_resp.success, obs_resp.data)
                obs_id = wb.harness.latest["observation_id"]

                geo_resp = call(
                    "geometry_query",
                    {"request": {"kind": "camera_pose", "observation_id": obs_id, "camera_id": "head_camera"}},
                )
                self.assertTrue(geo_resp.success, geo_resp.data)

                from ni_rua.robot.backends.robotwin.driver import _matrix_to_quaternion_xyzw

                T_left_target = rw_emb.fk([0.10, -0.15, 0.20, -0.05, 0.10, 0.0], arm="left")
                l_pos = T_left_target[:3, 3].tolist()
                l_quat = _matrix_to_quaternion_xyzw(T_left_target[:3, :3])
                act_resp = call(
                    "robot_action",
                    {
                        "mode": "execute_if_clean",
                        "observation_id": obs_id,
                        "stages": [
                            {"id": "s_move", "kind": "move", "arm": "left", "position_m": l_pos, "quaternion_xyzw": l_quat},
                            {"id": "s_grip", "kind": "gripper", "arm": "left", "goal_normalized": 0.25},
                        ],
                    },
                )
                self.assertTrue(act_resp.success, act_resp.data)
                self.assertEqual(act_resp.data["receipt"]["status"], "completed")

                wait_resp = call("robot_wait", {"observation_id": wb.harness.latest["observation_id"], "native_steps": 2})
                self.assertTrue(wait_resp.success, wait_resp.data)
                self.assertEqual(wait_resp.data["receipt"]["status"], "completed")
                self.assertEqual(len(wb.harness.internal_runtime_errors), 0, wb.harness.internal_runtime_errors)
            finally:
                if wb is not None:
                    try:
                        wb.robot.close()
                    finally:
                        wb.store.close()
                        if wb.grasp_memory_store is not None:
                            wb.grasp_memory_store.close()
                        wb.run_lock.close()
                SocketWorkerClient.shutdown(sock_path)
                server_thread.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
