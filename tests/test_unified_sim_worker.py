"""Unit and AF_UNIX loopback tests for pure-stdlib ``ni_rua.robot.ipc.unified_worker``."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any

from ni_rua.robot.ipc import SocketWorkerClient, UnifiedSimAdapter, serve_socket_pool
from ni_rua.robot.ipc import unified_worker as uw

NI_RUA_TEST_TIER = "fast"
REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockSimDriver:
    """Minimal duck-typed EnvironmentBackendDriver for pure-stdlib AF_UNIX loopback tests."""

    def __init__(self, *, valid_episode: bool = True) -> None:
        self.valid_episode = valid_episode
        self.step_count = 0
        self.closed_episodes = 0
        self.closed = False
        self.last_payload: dict[str, Any] = {}
        self.last_chunk: Any = None
        self.embodiment_spec = SimpleNamespace(
            robot_model_id="robotwin-aloha-agilex",
            max_simultaneous_chains=2,
            chains=(
                SimpleNamespace(chain_id="left", arm_joint_names=("fl_joint1", "fl_joint2")),
                SimpleNamespace(chain_id="right", arm_joint_names=("fr_joint1", "fr_joint2")),
            ),
        )
        self.controller_capabilities = SimpleNamespace(control_hz=25.0)

    def scene_manifest(self) -> dict[str, Any]:
        return {
            "environment_id": "robotwin",
            "planning_frame_id": "world",
            "control_hz": 25.0,
            "step_domain": "robotwin_control_step",
            "cameras": {
                "head_camera": {"width": 4, "height": 4},
                "left_camera": {"width": 4, "height": 4},
                "right_camera": {"width": 4, "height": 4},
            },
        }

    def _make_snapshot(self) -> SimpleNamespace:
        return SimpleNamespace(
            native_step=self.step_count,
            timestamp_s=round(self.step_count / 25.0, 4),
            T_world_bases={"left": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
            chain_q_rad={"left": [0.1, 0.2], "right": [-0.1, -0.2]},
            chain_dq_rad_s={"left": [0.0, 0.0], "right": [0.0, 0.0]},
            ee_raw_joint_pos={"left": [0.02, 0.02], "right": [0.02, 0.02]},
            dynamic_task_instruction="stack the blocks",
        )

    def open_or_reset_episode(self, episode_payload: dict[str, Any]):
        self.last_payload = dict(episode_payload)
        self.step_count = 0
        if "force_valid_episode" in episode_payload:
            self.valid_episode = bool(episode_payload["force_valid_episode"])
        return self.scene_manifest(), self._make_snapshot()

    def read_snapshot(self):
        return self._make_snapshot()

    def capture_cameras(self, camera_ids: tuple[str, ...], include_depth: bool = False):
        rgb = [[[255, 0, 0] for _ in range(4)] for _ in range(4)]
        depth = [[0.85 for _ in range(4)] for _ in range(4)] if include_depth else None
        K = [[300.0, 0.0, 2.0], [0.0, 300.0, 2.0], [0.0, 0.0, 1.0]]
        T = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
        out = {}
        for cid in camera_ids:
            out[cid] = SimpleNamespace(
                camera_id=cid,
                rgb=rgb,
                depth_m=depth,
                intrinsics_K=K,
                T_world_camera=T,
                frame_id=f"f-{self.step_count}-{cid}",
                sim_step=self.step_count,
            )
        return out

    def step_control(self, cmd: Any):
        self.step_count += 1
        return self._make_snapshot()

    def step_raw_policy_chunk(self, chunk: Any, representation: str):
        self.last_chunk = (chunk, representation)
        snaps = []
        for _ in chunk:
            self.step_count += 1
            snaps.append(self._make_snapshot())
        return snaps

    def evaluate_episode(self, *, final_check: bool = True, settle_steps: int = 10) -> dict[str, Any]:
        ok = self.valid_episode and self.step_count >= 2
        return {
            "task_success": ok,
            "success": ok,
            "reward": 1.0 if ok else 0.0,
            "valid_episode": self.valid_episode,
            "subgoal_summary": {
                "total_clauses": 1,
                "initial_unsatisfied_count": 1,
                "newly_satisfied_count": 1 if ok else 0,
                "all_initial_maintained": True,
                "workspace_bounds_ok": self.valid_episode,
            },
            "observer_anchor_timeline": [{"step": self.step_count, "anchor": "mock"}],
        }

    def close_episode(self) -> dict[str, Any]:
        self.closed_episodes += 1
        return {"closed": True, "episodes_closed": self.closed_episodes}

    def close(self) -> None:
        self.closed = True


def make_mock_driver(_cfg: dict[str, Any]) -> _MockSimDriver:
    """Module-level driver factory for ``--driver module:factory --stdio`` subprocess tests."""
    return _MockSimDriver()


class UnifiedSimWorkerTests(unittest.TestCase):
    def test_gate_0b_pure_stdlib_import_purity(self) -> None:
        script = (
            "import sys\n"
            "before = set(sys.modules)\n"
            "import ni_rua.robot.ipc.unified_worker as uw\n"
            "after = set(sys.modules) - before\n"
            "bad = [m for m in sorted(after) if m.split('.')[0] not in sys.stdlib_module_names and m.split('.')[0] != 'ni_rua']\n"
            "assert bad == [], f'non-stdlib imports detected: {bad}'\n"
            "assert 'robotwin' in uw.registered_drivers()\n"
            "print('PURE_STDLIB_OK')\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-S", "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PURE_STDLIB_OK", proc.stdout)

    def test_cli_arg_parser_frozen_flags(self) -> None:
        parser = uw.build_arg_parser()
        args = parser.parse_args(
            [
                "--driver",
                "robotwin",
                "--socket",
                "/dev/shm/rw_test.sock",
                "--render-profile",
                "rt",
                "--planner",
                "cpu_mplib",
                "--asset-root",
                "/dev/shm/eai/assets/robotwin",
                "--max-episodes-before-recycle",
                "30",
            ]
        )
        self.assertEqual(args.driver, "robotwin")
        self.assertEqual(args.socket, "/dev/shm/rw_test.sock")
        self.assertEqual(args.render_profile, "rt")
        self.assertEqual(args.planner, "cpu_mplib")
        self.assertEqual(args.asset_root, "/dev/shm/eai/assets/robotwin")
        self.assertEqual(args.max_episodes_before_recycle, 30)

    def test_af_unix_socket_pool_loopback_and_recycle(self) -> None:
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_uw_test_") as tmp_dir:
            sock_path = Path(tmp_dir) / "worker.sock"
            run_dir = Path(tmp_dir) / "ep0"
            driver = _MockSimDriver()

            def _factory(ns: Any) -> UnifiedSimAdapter:
                return UnifiedSimAdapter(driver, driver_name="mock_robotwin", initial_payload=vars(ns))

            default_args = SimpleNamespace(
                driver="mock_robotwin",
                max_episodes=2,
                observation_profile="rgbd_proprio_calibrated_v1",
                run_dir=str(run_dir),
            )
            server_thread = threading.Thread(
                target=serve_socket_pool,
                args=(sock_path, _factory, default_args),
                kwargs={
                    "backend_name": "unified_mock_robotwin",
                    "simulation_only": True,
                    "exit_process_on_shutdown": False,
                },
                daemon=True,
            )
            server_thread.start()

            deadline = time.monotonic() + 5.0
            while not sock_path.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(sock_path.exists(), "socket file was not created")

            try:
                hello = SocketWorkerClient.hello(sock_path)
                self.assertTrue(hello["ok"])
                self.assertEqual(hello["episodes_served"], 0)
                self.assertEqual(hello["max_episodes"], 2)
                self.assertFalse(hello["needs_recycle"])

                client = SocketWorkerClient(sock_path)
                try:
                    caps = client.request("open_episode", {"run_dir": str(run_dir), "task": "beat_block_hammer", "seed": 7})
                    self.assertEqual(caps["robot_model_id"], "robotwin-aloha-agilex")
                    self.assertTrue(caps["dual_arm"])
                    self.assertEqual(caps["arms"], ["left", "right"])

                    obs = client.request("observe")
                    self.assertEqual(obs["sim_step"], 0)
                    self.assertEqual(len(obs["cameras"]), 3)
                    for cam in obs["cameras"]:
                        self.assertTrue(Path(cam["rgb_path"]).is_file())
                        self.assertIsInstance(cam["image_encoding"], dict)
                        self.assertIn(cam["image_encoding"].get("format"), ("jpeg", "png"))
                        self.assertTrue(Path(cam["depth_path"]).is_file())
                        self.assertEqual(cam["depth_kind"], "z")
                        self.assertEqual(cam["depth_unit"], "m")
                    self.assertIn("camera_calibration", obs)
                    self.assertIn("camera_pose_sample", obs)
                    self.assertIn("robot_model", obs)
                    self.assertIn("head_camera", obs["camera_calibration"]["cameras"])

                    prev = client.request("preview_batch", {"type": "BatchAction", "stages": [{"kind": "move"}]})
                    self.assertEqual(prev["status"], "planned")

                    exec_res = client.request(
                        "execute",
                        {"type": "BatchAction", "stages": [{"id": "s1", "kind": "move", "arm": "left"}]},
                    )
                    self.assertTrue(exec_res["ok"])
                    self.assertIsInstance(exec_res["stage_results"], dict)
                    self.assertIn("s1", exec_res["stage_results"])
                    self.assertIn("terminal_observation", exec_res)
                    self.assertNotIn("observation", exec_res)
                    self.assertEqual(exec_res["sim_step"], 1)

                    chunk_res = client.request(
                        "execute",
                        {"type": "JointPrefixAction", "chunk": [[0.0] * 14], "representation": "joint_position"},
                    )
                    self.assertEqual(chunk_res["executed_steps"], 1)
                    self.assertEqual(chunk_res["sim_step"], 2)

                    ev = client.request("evaluate", {"final_check": True, "settle_steps": 0})
                    self.assertTrue(ev["task_success"])
                    self.assertEqual(ev["reward"], 1.0)
                    self.assertTrue(ev["valid_episode"])

                    snap = client.request("observer_snapshot")
                    self.assertIn("robot_state", snap)

                    close1 = client.request("close_episode")
                    self.assertTrue(close1["closed"])
                    self.assertEqual(close1["episodes_served"], 1)
                    self.assertFalse(close1["needs_recycle"])

                    # Episode 2 with force_valid_episode=False -> verify recycle triggers on close
                    client.request(
                        "open_episode",
                        {"run_dir": str(Path(tmp_dir) / "ep1"), "task": "open_laptop", "seed": 9, "force_valid_episode": False},
                    )
                    ev2 = client.request("evaluate", {"final_check": False, "settle_steps": 0})
                    self.assertFalse(ev2["valid_episode"])
                    self.assertFalse(ev2["task_success"])
                    close2 = client.request("close_episode")
                    self.assertEqual(close2["episodes_served"], 2)
                    self.assertTrue(close2["needs_recycle"])
                finally:
                    client.close()
            finally:
                shut = SocketWorkerClient.shutdown(sock_path)
                self.assertTrue(shut["ok"])
                server_thread.join(timeout=3.0)
                self.assertTrue(driver.closed)

    def test_stdio_worker_subprocess_end_to_end(self) -> None:
        from ni_rua.robot.ipc import WorkerProcess

        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="ni_rua_uw_stdio_") as tmp_dir:
            run_dir = Path(tmp_dir) / "ep_stdio"
            wp = WorkerProcess(run_dir)
            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = os.pathsep.join(
                p for p in (str(REPO_ROOT), str(REPO_ROOT / "tests"), env.get("PYTHONPATH", "")) if p
            )
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "ni_rua.robot.ipc.unified_worker",
                "--driver",
                "tests.test_unified_sim_worker:make_mock_driver",
                "--stdio",
                "--run-dir",
                str(run_dir),
                "--task",
                "beat_block_hammer",
                "--suite",
                "demo_clean",
                "--seed",
                "3",
                "--observation-profile",
                "rgbd_proprio_calibrated_v1",
            ]
            try:
                caps = wp.start_process(cmd, cwd=str(REPO_ROOT), environment=env)
                self.assertEqual(caps["robot_model_id"], "robotwin-aloha-agilex")
                self.assertEqual(caps["observation_profile"], "rgbd_proprio_calibrated_v1")
                obs = wp._request("observe")
                self.assertEqual(obs["sim_step"], 0)
                self.assertEqual(len(obs["cameras"]), 3)
                exec_res = wp._request(
                    "execute",
                    {"type": "BatchAction", "stages": [{"id": "s1", "kind": "move", "arm": "left"}]},
                )
                self.assertTrue(exec_res["ok"])
                self.assertEqual(exec_res["sim_step"], 1)
                ev = wp._request("evaluate", {"final_check": False, "settle_steps": 0})
                self.assertTrue(ev["valid_episode"])
            finally:
                closed = wp.close()
                self.assertTrue(closed["native_close_acknowledged"], closed)


if __name__ == "__main__":
    unittest.main()
