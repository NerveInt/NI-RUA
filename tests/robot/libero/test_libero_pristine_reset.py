"""Regression tests: a reused (pooled) LIBERO environment resets to exactly the state of a freshly built one.

The pooled LIBERO worker keeps its robosuite environment between episodes (``hard_reset=False``). A soft
``env.reset()`` restores ``mjData`` (``mj_resetData``) and rebuilds the arm controller, but the panda gripper's
``current_action`` command is only initialised by the gripper model's constructor; the worker's settle steps then kept
driving the previous episode's jaw command, so a reused worker started from a history-dependent state.

* ``LiberoPristineResetUnitTests`` / ``PristineResetHelloTests`` run anywhere (in-memory fakes, no simulator).
* ``LiberoPristineResetSimulatorTests`` builds real LIBERO environments and is skipped unless ``libero``, ``robosuite``
  and ``mujoco`` import in the running interpreter (run it with the sim-libero environment's python). The multi-task,
  fresh-process proof is ``scripts/probes/libero_pristine_reset_proof.py``.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from ni_rua.robot.backends.libero import worker as libero_worker
from ni_rua.robot.backends.libero.worker import LiberoAdapter
from ni_rua.robot.ipc import SocketWorkerClient, serve_socket_pool
from ni_rua.robot.ipc import unified_worker as uw
from support.paths import wait_for_unix_listener

NI_RUA_TEST_TIER = "fast"

HAS_LIBERO_SIM = all(importlib.util.find_spec(m) is not None for m in ("libero", "robosuite", "mujoco"))


class _PandaLikeGripper:
    """Mirrors robosuite's ``PandaGripper``: ``current_action`` starts at ``zeros(dof)`` in the constructor only and
    every command is integrated onto it (``format_action``)."""

    dof = 1
    speed = 0.01

    def __init__(self) -> None:
        self.current_action = np.zeros(self.dof)

    def format_action(self, action: np.ndarray) -> np.ndarray:
        self.current_action = np.clip(
            self.current_action + np.array([-1.0, 1.0]) * self.speed * np.sign(action), -1.0, 1.0
        )
        return self.current_action


def _soft_reset_adapter(gripper: _PandaLikeGripper, events: list[tuple[str, np.ndarray]]) -> LiberoAdapter:
    """In-memory adapter whose env behaves like robosuite with ``hard_reset=False``: ``reset()`` leaves the gripper
    model untouched, ``step()`` turns ``current_action`` into the jaw command it applies."""
    robot = SimpleNamespace(gripper=gripper)
    sim = SimpleNamespace(
        model=SimpleNamespace(opt=SimpleNamespace(timestep=0.002)),
        data=SimpleNamespace(),
        forward=lambda: None,
    )

    def _step(action: np.ndarray) -> None:
        events.append(("step", np.array(gripper.format_action(np.asarray(action)[-1:]), copy=True)))

    env = SimpleNamespace(
        env=SimpleNamespace(robots=[robot], control_freq=20.0),
        sim=sim,
        seed=lambda _s: None,
        reset=lambda: events.append(("reset", np.array(gripper.current_action, copy=True))),
        set_init_state=lambda _st: events.append(("set_init_state", np.array(gripper.current_action, copy=True))),
        step=_step,
    )
    adapter = object.__new__(LiberoAdapter)
    adapter.env = env
    adapter.explicit_init_state_id = None
    adapter._init_states = [np.zeros(4, dtype=np.float64)]
    adapter.perturbation = None
    adapter.calibrated = False
    adapter.reset_settle_steps = 10
    adapter._plans = {}
    adapter._restore_pristine_scene = lambda: None
    adapter._bind_mujoco_handles = lambda: None
    adapter.read = lambda: {"jaw_normalized": 0.5135}
    adapter._measure_table_z_m = lambda: -0.012
    adapter._extract_mujoco_support_surfaces = lambda: ()
    adapter._movable_object_positions_base = lambda: {}
    adapter._ensure_progress_tracker = lambda: SimpleNamespace(on_reset=lambda *_a, **_k: [])
    adapter._record_observer_anchor = lambda **_k: None
    return adapter


class LiberoPristineResetUnitTests(unittest.TestCase):
    def _settle_commands(self, stale_action: np.ndarray | None) -> tuple[list[tuple[str, np.ndarray]], LiberoAdapter]:
        gripper = _PandaLikeGripper()
        if stale_action is not None:
            gripper.current_action = np.asarray(stale_action, dtype=np.float64)
        events: list[tuple[str, np.ndarray]] = []
        adapter = _soft_reset_adapter(gripper, events)
        adapter._reset_sim_state(seed=0, layout_id=0)
        return events, adapter

    def test_reused_environment_settles_with_the_fresh_gripper_command(self) -> None:
        fresh_events, fresh = self._settle_commands(None)
        # previous episode closed the jaw; the worker's _apply_gripper_goal(0.0) left [-1, 1] behind
        reused_events, reused = self._settle_commands([-1.0, 1.0])

        self.assertEqual([kind for kind, _ in fresh_events], ["reset", "set_init_state"] + ["step"] * 10)
        self.assertEqual([kind for kind, _ in reused_events], [kind for kind, _ in fresh_events])
        for (kind, fresh_cmd), (_, reused_cmd) in zip(fresh_events[1:], reused_events[1:]):
            self.assertEqual(fresh_cmd.tobytes(), reused_cmd.tobytes(), kind)
        # the restore happens before set_init_state and has the constructor's shape and dtype
        set_init_cmd = reused_events[1][1]
        self.assertEqual((set_init_cmd.shape, set_init_cmd.dtype), ((1,), np.dtype(np.float64)))
        self.assertFalse(set_init_cmd.any())
        # after the reset both hold the worker's own servo command for the measured jaw
        np.testing.assert_array_equal(fresh.robot.gripper.current_action, reused.robot.gripper.current_action)
        self.assertEqual(fresh.jaw_goal, reused.jaw_goal)

    def test_every_gripper_of_every_robot_is_restored(self) -> None:
        g_left, g_right, g_single = _PandaLikeGripper(), _PandaLikeGripper(), _PandaLikeGripper()
        for g in (g_left, g_right, g_single):
            g.current_action = np.array([0.7, -0.7])
        no_dof = SimpleNamespace(current_action=np.array([0.3, -0.3]))  # gripper object without a ``dof`` attribute
        adapter = object.__new__(LiberoAdapter)
        adapter.env = SimpleNamespace(env=SimpleNamespace(robots=[
            SimpleNamespace(gripper={"left": g_left, "right": g_right}),
            SimpleNamespace(gripper=g_single),
            SimpleNamespace(gripper=no_dof),
            SimpleNamespace(gripper=None),
        ]))
        adapter._restore_fresh_gripper_command()
        for g in (g_left, g_right, g_single):
            np.testing.assert_array_equal(g.current_action, np.zeros(1))
        np.testing.assert_array_equal(no_dof.current_action, np.zeros(2))

    def test_adapter_declares_pristine_reset(self) -> None:
        self.assertIs(LiberoAdapter.PRISTINE_RESET, True)

    def test_site_rgba_is_snapshotted_and_restored(self) -> None:
        """LIBERO's stove burner toggles its site alpha (``1 - alpha``) on every reset; a soft reset must undo it."""
        site_rgba = np.array([[0.9, 0.05, 0.05, 1.0], [0.2, 0.3, 0.4, 0.5]])
        model = SimpleNamespace(
            cam_pos=np.zeros((1, 3)), cam_quat=np.array([[1.0, 0.0, 0.0, 0.0]]), nlight=1,
            light_pos=np.ones((1, 3)), light_diffuse=np.full((1, 3), 0.7), site_rgba=site_rgba.copy(),
            vis=SimpleNamespace(headlight=SimpleNamespace(ambient=np.full(3, 0.1), diffuse=np.full(3, 0.4))),
        )
        adapter = object.__new__(LiberoAdapter)
        adapter.env = SimpleNamespace(sim=SimpleNamespace(model=model))
        adapter._snapshot_pristine_scene()
        model.site_rgba[0, 3] = -2.0  # the burner alpha after a few flips on reused episodes
        model.site_rgba[1] = 0.0
        view = model.site_rgba
        adapter._restore_pristine_scene()
        self.assertIs(model.site_rgba, view)  # restored in place: robosuite/mujoco hold views of the model arrays
        self.assertEqual(model.site_rgba.tobytes(), site_rgba.tobytes())
        # the snapshot is a copy, not a view that the drift would have changed with it
        model.site_rgba[0, 3] = -5.0
        adapter._restore_pristine_scene()
        self.assertEqual(model.site_rgba.tobytes(), site_rgba.tobytes())

    def test_site_rgba_restore_tolerates_missing_or_mismatched_snapshot(self) -> None:
        model = SimpleNamespace(
            cam_pos=np.zeros((1, 3)), cam_quat=np.array([[1.0, 0.0, 0.0, 0.0]]), nlight=0,
            light_pos=np.zeros((0, 3)), light_diffuse=np.zeros((0, 3)), site_rgba=np.full((2, 4), 0.5),
            vis=SimpleNamespace(headlight=SimpleNamespace(ambient=np.full(3, 0.1), diffuse=np.full(3, 0.4))),
        )
        adapter = object.__new__(LiberoAdapter)
        adapter.env = SimpleNamespace(sim=SimpleNamespace(model=model))
        adapter._snapshot_pristine_scene()
        del adapter._pristine_site_rgba  # an adapter whose snapshot predates the attribute
        model.site_rgba[0, 3] = 2.0
        adapter._restore_pristine_scene()
        self.assertEqual(model.site_rgba[0, 3], 2.0)
        adapter._pristine_site_rgba = np.zeros((3, 4))  # snapshot of another model's sites: left alone
        adapter._restore_pristine_scene()
        self.assertEqual(model.site_rgba[0, 3], 2.0)


class PristineResetHelloTests(unittest.TestCase):
    def _hello(self, **kwargs) -> dict:
        with tempfile.TemporaryDirectory(prefix="nrps_") as tmp:
            sock = Path(tmp) / "w.sock"
            thread = threading.Thread(
                target=serve_socket_pool,
                args=(sock, lambda _ns: None, SimpleNamespace(max_episodes=0)),
                kwargs={"backend_name": "test_backend", "exit_process_on_shutdown": False, **kwargs},
                daemon=True,
            )
            thread.start()
            wait_for_unix_listener(sock)
            try:
                return SocketWorkerClient.hello(sock)
            finally:
                SocketWorkerClient.shutdown(sock)
                thread.join(timeout=10.0)

    def test_hello_carries_backend_capability_flags(self) -> None:
        hello = self._hello(hello_capabilities={"pristine_reset": True})
        self.assertIs(hello["pristine_reset"], True)
        self.assertEqual(hello["episodes_served"], 0)
        self.assertTrue(hello["ok"])

    def test_hello_without_flags_has_no_pristine_reset(self) -> None:
        self.assertNotIn("pristine_reset", self._hello())

    def test_capability_flags_cannot_override_fixed_hello_keys(self) -> None:
        hello = self._hello(hello_capabilities={"ok": False, "episodes_served": 99, "pristine_reset": True})
        self.assertTrue(hello["ok"])
        self.assertEqual(hello["episodes_served"], 0)

    def test_libero_daemon_advertises_pristine_reset_and_unified_daemon_does_not(self) -> None:
        with mock.patch.object(libero_worker, "serve_socket_pool") as libero_pool:
            libero_worker._serve_socket_daemon(Path("unused.sock"), SimpleNamespace())
        self.assertEqual(libero_pool.call_args.kwargs["hello_capabilities"], {"pristine_reset": True})
        with mock.patch.object(LiberoAdapter, "PRISTINE_RESET", False), \
                mock.patch.object(libero_worker, "serve_socket_pool") as libero_pool:
            libero_worker._serve_socket_daemon(Path("unused.sock"), SimpleNamespace())
        self.assertFalse(libero_pool.call_args.kwargs.get("hello_capabilities"))
        with mock.patch.object(uw, "serve_socket_pool") as unified_pool:
            uw.main(["--driver", "robotwin", "--socket", "unused.sock"])
        self.assertFalse(unified_pool.call_args.kwargs.get("hello_capabilities"))


def _integration_state(adapter: LiberoAdapter) -> np.ndarray:
    """Everything MuJoCo integrates from (time, qpos, qvel, act, ctrl, qacc_warmstart, mocap, userdata, plugin state,
    applied forces, eq_active) plus the robosuite gripper command."""
    import mujoco

    m, d = adapter.sim.model._model, adapter.sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, state, spec)
    return np.concatenate([state, np.ravel(adapter.robot.gripper.current_action)])


@unittest.skipUnless(HAS_LIBERO_SIM, "LIBERO/robosuite/mujoco not importable in this interpreter")
class LiberoPristineResetSimulatorTests(unittest.TestCase):
    TASK = os.environ.get("NI_RUA_PRISTINE_RESET_TASK", "libero_spatial:0")

    def _args(self, run_dir: Path, layout: int):
        return libero_worker._parse_args([
            "--task", self.TASK, "--seed", "0", "--layout-id", str(layout),
            "--run-dir", str(run_dir), "--camera-resolution", "128",
        ])

    @staticmethod
    def _rollout(adapter: LiberoAdapter) -> tuple[list[bytes], int]:
        states = [_integration_state(adapter).tobytes()]
        rng = np.random.RandomState(5)
        for _ in range(60):
            adapter.env.step(np.concatenate([rng.uniform(-0.5, 0.5, 6), [np.sign(rng.uniform(-1, 1))]]))
            states.append(_integration_state(adapter).tobytes())
        before = adapter.native_actions_dispatched
        from ni_rua.robot.backends.libero import contract

        caps = adapter.capabilities()
        ident = {"run_id": "r", "episode_id": "e", "env_instance_id": "i", "env_generation": 1}
        act = contract.compile_action(
            "gripper", {"arm": "arm0", "action_id": "a0", "observation_id": "o0", "goal_normalized": 0.0}, ident, caps
        )
        receipt = adapter.execute(act)
        states.append(_integration_state(adapter).tobytes())
        return states, (receipt.get("status"), int(adapter.native_actions_dispatched - before))

    def test_reused_environment_matches_fresh_environment_bitwise(self) -> None:
        with tempfile.TemporaryDirectory(prefix="nrps_sim_") as tmp:
            fresh = LiberoAdapter(self._args(Path(tmp) / "fresh", 0))
            try:
                fresh_start = _integration_state(fresh).tobytes()
                fresh_states, fresh_native = self._rollout(fresh)
            finally:
                fresh.close()

            reused = LiberoAdapter(self._args(Path(tmp) / "reused", 1))
            try:
                # previous episode on a different init state: arm moves, jaw closes, objects get displaced
                reused._apply_gripper_goal(0.0)
                for _ in range(40):
                    reused.env.step(np.array([0.4, -0.2, -0.4, 0.1, 0.0, 0.0, -1.0]))
                m, d = reused.sim.model._model, reused.sim.data
                for j in range(m.njnt):
                    if int(m.jnt_type[j]) == 0:
                        d.qpos[int(m.jnt_qposadr[j])] += 0.03
                reused.sim.forward()
                for _ in range(5):
                    reused.env.step(np.zeros(7))
                reused.open_episode(self._args(Path(tmp) / "reused", 0))
                self.assertTrue(_integration_state(reused).tobytes() == fresh_start, "reset state differs")
                reused_states, reused_native = self._rollout(reused)
            finally:
                reused.close()
        self.assertEqual(len(reused_states), len(fresh_states))
        for idx, (a, b) in enumerate(zip(fresh_states, reused_states)):
            self.assertTrue(a == b, f"state differs at native step {idx}")
        self.assertEqual(fresh_native, reused_native)


if __name__ == "__main__":
    unittest.main()
