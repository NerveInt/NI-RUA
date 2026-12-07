"""Unit tests for E-SPR initial-delta atomic subgoal evaluation (LIBERO & RoboDojo) and Codex custom-model catalog."""

from __future__ import annotations

import json
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from ni_rua.core.config import Config
from ni_rua.core.specs.scene_spec import SupportSurface3D
from ni_rua.core.storage.store import Store
from ni_rua.cortex.agents.codex.session import (
    DEFAULT_CUSTOM_MODEL_CONTEXT_WINDOW,
    CodexSession,
    codex_tool_output_budget_bytes,
    codex_tool_output_token_limit,
    write_direct_model_catalog,
)
from ni_rua.robot.backends.libero.worker import LiberoAdapter
from ni_rua.robot.backends.robodojo.robot_worker import RoboDojoAdapter

NI_RUA_TEST_TIER = "component"


def _make_mock_libero_adapter(
    run_dir: Path,
    *,
    goal_clauses: list[list[str]],
    predicate_values: dict[tuple[str, ...], bool],
    movable_positions: dict[str, tuple[float, float, float]] | None = None,
    table_z_m: float = -0.012,
    reset_settle_steps: int = 0,
) -> tuple[LiberoAdapter, dict[tuple[str, ...], bool], dict[str, list[float]]]:
    """Build a deterministic in-memory ``LiberoAdapter`` wired to a mutable BDDL + MuJoCo mock."""
    live_preds: dict[tuple[str, ...], bool] = {tuple(k): bool(v) for k, v in predicate_values.items()}
    obj_names = list((movable_positions or {"mug_1": (0.25, 0.0, 0.04)}).keys())
    live_pos: dict[str, list[float]] = {
        name: list((movable_positions or {"mug_1": (0.25, 0.0, 0.04)})[name]) for name in obj_names
    }

    # Body 0: world, Body 1: robot0_link0, Bodies 2..N+1: movable free-joint objects
    body_names = ["world", "robot0_link0", *obj_names]
    nbody = len(body_names)

    class _MockModel:
        def __init__(self) -> None:
            self.nbody = nbody
            self.ngeom = 0
            self.nlight = 0
            self.njnt = 9 + len(obj_names)
            # 7 arm hinge joints (type 3), 2 finger slide joints (type 2), then free joints (type 0)
            self.jnt_type = [3] * 7 + [2] * 2 + [0] * len(obj_names)
            self.jnt_bodyid = [1] * 9 + [2 + idx for idx in range(len(obj_names))]
            self.jnt_qposadr = list(range(9 + len(obj_names)))
            self.jnt_dofadr = list(range(9 + len(obj_names)))
            self.cam_pos = np.zeros((2, 3), dtype=np.float64)
            self.cam_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (2, 1))
            self.cam_fovy = np.array([45.0, 45.0], dtype=np.float64)
            self.opt = SimpleNamespace(timestep=0.002)
            self.vis = SimpleNamespace(
                headlight=SimpleNamespace(
                    ambient=np.array([0.4, 0.4, 0.4], dtype=np.float64),
                    diffuse=np.array([0.8, 0.8, 0.8], dtype=np.float64),
                )
            )

        def body_name2id(self, name: str) -> int:
            return body_names.index(name)

        def body_id2name(self, bid: int) -> str:
            return body_names[bid]

        def site_name2id(self, _name: str) -> int:
            return 0

        def joint_name2id(self, name: str) -> int:
            if name.startswith("robot0_joint"):
                return int(name.removeprefix("robot0_joint")) - 1
            if name == "gripper0_finger_joint1":
                return 7
            if name == "gripper0_finger_joint2":
                return 8
            return 0

        def camera_name2id(self, name: str) -> int:
            return 0 if name == "agentview" else 1

    class _MockData:
        def __init__(self) -> None:
            self.qpos = np.zeros(32, dtype=np.float64)
            self.qvel = np.zeros(32, dtype=np.float64)
            self.ctrl = np.zeros(16, dtype=np.float64)
            self.body_xmat = np.tile(np.eye(3, dtype=np.float64).reshape(9), (nbody, 1))
            self.site_xpos = np.array([[0.30, 0.0, 0.25]], dtype=np.float64)
            self.site_xmat = np.eye(3, dtype=np.float64).reshape(1, 9)
            self.cam_xpos = np.array([[0.6, 0.0, 0.8], [0.3, 0.0, 0.3]], dtype=np.float64)
            self.cam_xmat = np.tile(np.eye(3, dtype=np.float64).reshape(9), (2, 1))

        @property
        def body_xpos(self) -> np.ndarray:
            rows = [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                *[live_pos[name] for name in obj_names],
            ]
            return np.asarray(rows, dtype=np.float64)

    sim = SimpleNamespace(model=_MockModel(), data=_MockData(), forward=lambda: None)

    def _eval_predicate(state: list[str] | tuple[str, ...]) -> bool | None:
        if len(state) not in (2, 3):
            return None
        key = tuple(state)
        if key not in live_preds:
            raise KeyError(key)
        return bool(live_preds[key])

    domain = SimpleNamespace(
        parsed_problem={"goal_state": [list(c) for c in goal_clauses]},
        _eval_predicate=_eval_predicate,
        robots=[SimpleNamespace(gripper=SimpleNamespace(current_action=np.zeros(2, dtype=np.float64)))],
        control_freq=20.0,
        table_offset=[0.0, 0.0, table_z_m],
        sim=sim,
    )

    def _check_success() -> bool:
        return bool(goal_clauses) and all(bool(_eval_predicate(c)) for c in goal_clauses)

    env = SimpleNamespace(
        env=domain,
        sim=sim,
        seed=lambda _s: None,
        reset=lambda: None,
        set_init_state=lambda _st: None,
        step=lambda _act: None,
        check_success=_check_success,
    )

    adapter = object.__new__(LiberoAdapter)
    adapter.env = env
    adapter.sim = sim
    adapter.arm = "arm0"
    adapter.run_dir = Path(run_dir)
    adapter.task = "libero_10:0"
    adapter.suite_name = "libero_10"
    adapter.task_id = 0
    adapter.task_name = "put_mug_in_microwave_and_close_it"
    adapter.language_instruction = "put the mug in the microwave and close it"
    adapter.seed = 0
    adapter.layout_id = 0
    adapter.explicit_init_state_id = None
    adapter._init_states = [np.zeros(16, dtype=np.float64)]
    adapter.episode_index = 0
    adapter.max_episode_steps = 500
    adapter.stop_on_success = False
    adapter.calibrated = False
    adapter.camera_resolution = 128
    adapter.perturbation = None
    adapter.reset_settle_steps = reset_settle_steps
    adapter._plans = {}
    adapter._initial_goal_mask = []
    adapter._initial_object_z_base = {}
    adapter._apply_gripper_goal = lambda _g: None
    adapter.read = lambda: {
        "q_rad": [0.0] * 7,
        "qdot_rad_s": [0.0] * 7,
        "finger_q_m": [0.04, -0.04],
        "aperture_m": 0.08,
        "jaw_normalized": 1.0,
        "position_m": [0.30, 0.0, 0.25],
        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "T_base_tcp": np.eye(4, dtype=np.float64),
    }
    adapter._snapshot_pristine_scene()
    adapter._reset_sim_state(seed=0, layout_id=0)
    return adapter, live_preds, live_pos


class LiberoEsprSubgoalEvaluationTests(unittest.TestCase):
    def test_zero_action_scores_zero_even_when_initial_clause_already_true(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 2-clause goal `(and (In mug microwave) (Close microwave))` where `(Close microwave)` is ALREADY True at t=0
            clauses = [["in", "mug_1", "microwave_1_region"], ["close", "microwave_1"]]
            adapter, live_preds, _ = _make_mock_libero_adapter(
                Path(tmp),
                goal_clauses=clauses,
                predicate_values={
                    ("in", "mug_1", "microwave_1_region"): False,
                    ("close", "microwave_1"): True,
                },
            )
            self.assertEqual(adapter._initial_goal_mask, [False, True])

            res0 = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(res0["task_success"])
            self.assertEqual(res0["native_reward"], 0.0)
            self.assertEqual(res0["normalized_score"], 0.0)
            self.assertEqual(res0["native_process_score"], 0.0)
            self.assertEqual(
                res0["subgoal_summary"],
                {
                    "total_clauses": 2,
                    "initial_unsatisfied_count": 1,
                    "newly_satisfied_count": 0,
                    "all_initial_maintained": True,
                    "workspace_bounds_ok": True,
                    "necessity_consistent": True,
                    "scoring_mode": "multi_goal_discrete",
                    "process_telemetry": {
                        "version": "proc_tel.v1",
                        "applicable": False,
                        "reason": "not_atomic_single_clause",
                    },
                },
            )

            # Opening the microwave mid-task breaks the initial clause -> still 0.0 (never negative, no partial credit)
            live_preds[("close", "microwave_1")] = False
            res_opened = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(res_opened["task_success"])
            self.assertEqual(res_opened["native_reward"], 0.0)
            self.assertEqual(res_opened["native_process_score"], 0.0)
            self.assertFalse(res_opened["subgoal_summary"]["all_initial_maintained"])
            self.assertEqual(res_opened["subgoal_summary"]["newly_satisfied_count"], 0)

            # Placing the mug inside while microwave is still open: initial_unsatisfied_count == 1 (< 2) & initial broken -> 0.0
            live_preds[("in", "mug_1", "microwave_1_region")] = True
            res_open_with_mug = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(res_open_with_mug["task_success"])
            self.assertEqual(res_open_with_mug["native_reward"], 0.0)
            self.assertEqual(res_open_with_mug["native_process_score"], 0.0)
            self.assertEqual(res_open_with_mug["subgoal_summary"]["newly_satisfied_count"], 1)
            self.assertFalse(res_open_with_mug["subgoal_summary"]["all_initial_maintained"])

            # Closing the microwave completes all clauses -> task_success=True, native_reward=1.0, native_process_score=100.0
            live_preds[("close", "microwave_1")] = True
            res_solved = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertTrue(res_solved["task_success"])
            self.assertEqual(res_solved["native_reward"], 1.0)
            self.assertEqual(res_solved["normalized_score"], 1.0)
            self.assertEqual(res_solved["native_process_score"], 100.0)
            self.assertTrue(res_solved["subgoal_summary"]["all_initial_maintained"])

    def test_multi_clause_partial_progress_regression_and_workspace_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 3-clause goal: 2 unsatisfied at t=0, 1 already satisfied at t=0
            clauses = [
                ["open", "wooden_cabinet_1_top_region"],
                ["in", "bowl_1", "wooden_cabinet_1_top_region"],
                ["on", "plate_1", "table_region"],
            ]
            adapter, live_preds, live_pos = _make_mock_libero_adapter(
                Path(tmp),
                goal_clauses=clauses,
                predicate_values={
                    ("open", "wooden_cabinet_1_top_region"): False,
                    ("in", "bowl_1", "wooden_cabinet_1_top_region"): False,
                    ("on", "plate_1", "table_region"): True,
                },
                movable_positions={
                    "bowl_1": (0.20, -0.10, 0.04),
                    "plate_1": (0.30, 0.15, 0.02),
                },
                table_z_m=-0.012,
            )

            # 1. At t=0 (0 actions): strictly 0 newly satisfied and 0.0 process score
            r0 = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertEqual(r0["subgoal_summary"]["initial_unsatisfied_count"], 2)
            self.assertEqual(r0["subgoal_summary"]["newly_satisfied_count"], 0)
            self.assertEqual(r0["native_process_score"], 0.0)

            # 2. Satisfy 1 of 2 active clauses cleanly -> 50.0 process score while native_reward stays 0.0
            live_preds[("open", "wooden_cabinet_1_top_region")] = True
            r1 = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(r1["task_success"])
            self.assertEqual(r1["native_reward"], 0.0)
            self.assertEqual(r1["normalized_score"], 0.0)
            self.assertEqual(r1["native_process_score"], 50.0)
            self.assertEqual(
                r1["subgoal_summary"],
                {
                    "total_clauses": 3,
                    "initial_unsatisfied_count": 2,
                    "newly_satisfied_count": 1,
                    "all_initial_maintained": True,
                    "workspace_bounds_ok": True,
                    "necessity_consistent": True,
                    "scoring_mode": "multi_goal_discrete",
                    "process_telemetry": {
                        "version": "proc_tel.v1",
                        "applicable": False,
                        "reason": "not_atomic_single_clause",
                    },
                },
            )

            # 3. Knock bowl off table (drops below table_z_m - 0.15) -> workspace_bounds_ok=False, process_score=0.0
            live_pos["bowl_1"] = [0.20, -0.10, -0.45]
            r_oob = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(r_oob["subgoal_summary"]["workspace_bounds_ok"])
            self.assertEqual(r_oob["native_process_score"], 0.0)

            # 4. Restore bowl on table, but break initially true plate clause -> all_initial_maintained=False, score=0.0
            live_pos["bowl_1"] = [0.20, -0.10, 0.04]
            live_preds[("on", "plate_1", "table_region")] = False
            r_broken_init = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertTrue(r_broken_init["subgoal_summary"]["workspace_bounds_ok"])
            self.assertFalse(r_broken_init["subgoal_summary"]["all_initial_maintained"])
            self.assertEqual(r_broken_init["native_process_score"], 0.0)

            # 5. Horizontal arena OOB also resets workspace_bounds_ok to False
            live_preds[("on", "plate_1", "table_region")] = True
            live_pos["bowl_1"] = [2.10, 0.0, 0.04]
            r_xy_oob = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(r_xy_oob["subgoal_summary"]["workspace_bounds_ok"])
            self.assertEqual(r_xy_oob["native_process_score"], 0.0)

    def test_floor_initialized_objects_and_malformed_bddl_fallback_never_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Coffee-table scene: primary table_z_m = +0.38, basket starts on floor at z = +0.05
            clauses = [["in", "milk_1", "basket_1"], ["in", "butter_1", "basket_1"]]
            adapter, live_preds, live_pos = _make_mock_libero_adapter(
                Path(tmp),
                goal_clauses=clauses,
                predicate_values={
                    ("in", "milk_1", "basket_1"): False,
                    ("in", "butter_1", "basket_1"): False,
                },
                movable_positions={
                    "milk_1": (0.35, 0.0, 0.05),
                    "butter_1": (0.35, 0.1, 0.42),
                },
                table_z_m=0.38,
            )
            live_preds[("in", "milk_1", "basket_1")] = True
            res_floor_ok = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertTrue(res_floor_ok["subgoal_summary"]["workspace_bounds_ok"])
            self.assertEqual(res_floor_ok["native_process_score"], 50.0)

            # Dropping the tabletop object (`butter_1`, init_z=0.42) onto the floor (z=0.05 < 0.38 - 0.15) is flagged OOB
            live_pos["butter_1"] = [0.35, 0.1, 0.05]
            res_table_drop = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertFalse(res_table_drop["subgoal_summary"]["workspace_bounds_ok"])
            self.assertEqual(res_table_drop["native_process_score"], 0.0)

            # Malformed / nested / raising BDDL structures return [] safely without crashing evaluate()
            for bad_goal in (
                [["not", ["open", "microwave_1"]]],
                [["unknown_4ary", "a", "b", "c"]],
                [["missing_predicate", "x"]],
                "not_a_list",
            ):
                adapter.env.env.parsed_problem = {"goal_state": bad_goal}
                self.assertEqual(adapter._eval_bddl_goal_clauses(), [])
                fallback = adapter.evaluate(final_check=False, settle_steps=0)
                self.assertEqual(fallback["subgoal_summary"]["total_clauses"], 0)
                self.assertEqual(fallback["subgoal_summary"]["newly_satisfied_count"], 0)
                self.assertEqual(fallback["native_reward"], 0.0)


class RoboDojoEsprSubgoalEvaluationTests(unittest.TestCase):
    def _make_robodojo_adapter(
        self,
        directory: Path,
        *,
        initial_score: float = 25.0,
        has_get_score: bool = True,
    ) -> tuple[RoboDojoAdapter, dict[str, float]]:
        state = {"reward": 0.0, "score": float(initial_score)}
        adapter = object.__new__(RoboDojoAdapter)
        adapter.directory = Path(directory)
        adapter.task, adapter.seed, adapter.layout_id = "fixture_robodojo", 0, 0
        adapter.episode_index = adapter.control_step = 0
        adapter.versions = {}
        adapter.layout_acceptance = {
            "valid": True,
            "stable": True,
            "unstable_envs": [],
            "authority": "fixture",
        }
        reward_manager = SimpleNamespace(
            get_reward=Mock(side_effect=lambda final_check=False: [state["reward"]]),
            get_score=Mock(side_effect=lambda _r: [state["score"]]),
        )
        env_kwargs: dict[str, object] = {
            "end_flag": [False],
            "success": [False],
            "take_action_cnt": [0],
            "step_lim": 400,
            "unstable_envs": set(),
            "scene_manager": SimpleNamespace(layout_manager=SimpleNamespace(layout_valid=[True])),
            "reward_manager": reward_manager,
            "run_reward": Mock(),
        }
        if has_get_score:
            env_kwargs["get_score"] = Mock()
        adapter.env = SimpleNamespace(**env_kwargs)
        adapter._initialize_evaluator()
        return adapter, state

    def test_robodojo_initial_delta_zero_action_progress_and_regression(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            adapter, state = self._make_robodojo_adapter(Path(tmp), initial_score=25.0)
            self.assertEqual(adapter._initial_process_score, 25.0)

            # 1. 0-action at t=0: even with initial_process_score=25.0, delta progress is strictly 0
            r0 = adapter.evaluate(final_check=True)
            self.assertFalse(r0["task_success"])
            self.assertEqual(r0["native_reward"], 0.0)
            self.assertEqual(r0["native_process_score"], 25.0)
            self.assertEqual(
                r0["subgoal_summary"],
                {
                    "total_clauses": 100,
                    "initial_unsatisfied_count": 75,
                    "newly_satisfied_count": 0,
                    "delta_process_ratio": 0.0,
                    "all_initial_maintained": True,
                    "workspace_bounds_ok": True,
                },
            )

            # 2. Genuine progress from 25.0 -> 62.5 (half of remaining 75 points)
            state["score"] = 62.5
            r_prog = adapter.evaluate(final_check=True)
            self.assertFalse(r_prog["task_success"])
            self.assertEqual(r_prog["native_reward"], 0.0)
            self.assertEqual(r_prog["native_process_score"], 62.5)
            self.assertAlmostEqual(r_prog["subgoal_summary"]["delta_process_ratio"], 0.5, places=6)
            self.assertEqual(r_prog["subgoal_summary"]["initial_unsatisfied_count"], 75)
            self.assertEqual(r_prog["subgoal_summary"]["newly_satisfied_count"], 38)
            self.assertTrue(r_prog["subgoal_summary"]["all_initial_maintained"])
            self.assertTrue(r_prog["subgoal_summary"]["workspace_bounds_ok"])

            # 3. Regression below initial_process_score (25.0 -> 10.0)
            state["score"] = 10.0
            r_reg = adapter.evaluate(final_check=True)
            self.assertFalse(r_reg["subgoal_summary"]["all_initial_maintained"])
            self.assertEqual(r_reg["subgoal_summary"]["newly_satisfied_count"], 0)
            self.assertEqual(r_reg["subgoal_summary"]["delta_process_ratio"], 0.0)

            # 4. Episode marked unstable -> valid_episode=False & workspace_bounds_ok=False
            state["score"] = 62.5
            adapter.env.unstable_envs.add(0)
            r_invalid = adapter.evaluate(final_check=True)
            self.assertFalse(r_invalid["valid_episode"])
            self.assertFalse(r_invalid["subgoal_summary"]["workspace_bounds_ok"])

        # 5. Binary RoboDojo task without get_score
        with tempfile.TemporaryDirectory() as tmp_bin:
            bin_adapter, _ = self._make_robodojo_adapter(Path(tmp_bin), has_get_score=False)
            self.assertIsNone(bin_adapter._initial_process_score)
            r_bin = bin_adapter.evaluate(final_check=True)
            self.assertIsNone(r_bin["native_process_score"])
            self.assertEqual(r_bin["subgoal_summary"]["total_clauses"], 0)
            self.assertEqual(r_bin["subgoal_summary"]["delta_process_ratio"], 0.0)


class CodexCustomModelCatalogTests(unittest.TestCase):
    def test_custom_model_slug_synthesizes_direct_catalog_entry_and_respects_allow_shell(self) -> None:
        from support.fake_model_servers import FakeResponsesServer, text_step

        # Pinned lookup for uncatalogued slug remains None when no custom catalog_path is supplied
        self.assertIsNone(codex_tool_output_token_limit("Qwen/Qwen3.8-27B"))
        self.assertIsNone(codex_tool_output_budget_bytes("Qwen/Qwen3.8-27B"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat_path = write_direct_model_catalog(
                root / "custom_models.json",
                ensure_model="Qwen/Qwen3.8-27B",
                extra_models=[{"slug": "custom/extra-vlm", "context_window": 131072}],
            )
            cat = json.loads(cat_path.read_text())
            by_slug = {m["slug"]: m for m in cat["models"]}
            self.assertIn("Qwen/Qwen3.8-27B", by_slug)
            self.assertIn("custom/extra-vlm", by_slug)
            qwen = by_slug["Qwen/Qwen3.8-27B"]
            self.assertEqual(qwen["context_window"], DEFAULT_CUSTOM_MODEL_CONTEXT_WINDOW)
            self.assertEqual(qwen["max_context_window"], DEFAULT_CUSTOM_MODEL_CONTEXT_WINDOW)
            self.assertEqual(qwen["tool_mode"], "direct")
            self.assertFalse(qwen["supports_search_tool"])
            self.assertEqual(qwen["visibility"], "hide")
            self.assertEqual(qwen["truncation_policy"], {"mode": "tokens", "limit": 10000})
            self.assertEqual(by_slug["custom/extra-vlm"]["context_window"], 131072)
            self.assertEqual(codex_tool_output_token_limit("Qwen/Qwen3.8-27B", catalog_path=cat_path), 10000)
            self.assertEqual(codex_tool_output_budget_bytes("Qwen/Qwen3.8-27B", catalog_path=cat_path), 48000)

            # Live loopback verification with CodexSession(model="Qwen/Qwen3.8-27B", allow_shell=False)
            rt_dir = root / "rt"
            rt_dir.mkdir(mode=0o700)
            os.chmod(rt_dir, 0o700)
            server = FakeResponsesServer([text_step("custom relay ok")]).start()
            old_xdg = os.environ.get("XDG_RUNTIME_DIR")
            os.environ["XDG_RUNTIME_DIR"] = str(rt_dir)
            try:
                src = root / "codex_src"
                src.mkdir()
                (src / "config.toml").write_text(
                    'model_provider = "skycap"\n[model_providers.skycap]\n'
                    f'name = "Skycap"\nbase_url = "{server.base_url}"\n'
                    'wire_api = "responses"\nrequires_openai_auth = true\n',
                    encoding="utf-8",
                )
                (src / "auth.json").write_text(json.dumps({"OPENAI_API_KEY": "skycap-local"}), encoding="utf-8")
                (src / "auth.json").chmod(0o600)

                store = Store(
                    root / "run",
                    {"run_id": "r_qwen", "episode_id": "ep_qwen", "env_instance_id": "env_qwen", "env_generation": 1},
                )
                cfg = Config.from_dict(
                    {
                        "agent": {"backend": "codex"},
                        "features": {"sandbox_enabled": False},
                        "model": {
                            "name": "Qwen/Qwen3.8-27B",
                            "effort": "xhigh",
                            "codex_home": str(src),
                            "native_memories": False,
                        },
                    }
                )
                sess = CodexSession(store.root, store, lambda _p: {}, config=cfg, allow_shell=False)
                try:
                    tools = [
                        {
                            "type": "function",
                            "name": "robot_observe",
                            "description": "Observe robot state.",
                            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                        }
                    ]
                    sess.start(tools, "Follow robot safety rules.")
                    sess.run_turn("Inspect scene.")
                    self.assertTrue(sess.turn_done.wait(10))
                    self.assertEqual(sess.state, "completed")
                    self.assertEqual(sess.tool_output_text_budget_bytes(), 48000)

                    written_cfg = tomllib.loads((sess.codex_home / "config.toml").read_text(encoding="utf-8"))
                    self.assertEqual(written_cfg["model"], "Qwen/Qwen3.8-27B")
                    self.assertEqual(written_cfg["tool_output_token_limit"], 10000)
                    self.assertIs(written_cfg["features"]["shell_tool"], False)
                    self.assertIs(written_cfg["features"]["unified_exec"], False)
                    self.assertEqual(sess.env.get("GIT_CEILING_DIRECTORIES"), str(sess.actor_dir.parent))

                    post_reqs = [r for r in server.requests if r.method == "POST"]
                    self.assertEqual(len(post_reqs), 1)
                    body = post_reqs[0].body if isinstance(post_reqs[0].body, dict) else json.loads(post_reqs[0].body)
                    sent_tools = [t.get("name") or t.get("type") for t in body.get("tools", [])]
                    self.assertIn("robot_observe", sent_tools)
                    self.assertNotIn("exec_command", sent_tools)
                    self.assertNotIn("write_stdin", sent_tools)
                finally:
                    sess.close()
                    store.close()
            finally:
                if old_xdg is None:
                    os.environ.pop("XDG_RUNTIME_DIR", None)
                else:
                    os.environ["XDG_RUNTIME_DIR"] = old_xdg
                server.close()


class ObserverAnchorTimelineIsolationAndDeterminismTests(unittest.TestCase):
    def test_libero_observer_anchor_timeline_determinism_dedup_cap_and_gate5_isolation(self) -> None:
        clauses = [["in", "mug_1", "microwave_1_region"], ["close", "microwave_1"]]
        init_t0_anchors: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            for r_idx in range(8):
                run_dir = Path(tmp) / f"rollout_{r_idx}"
                adapter, live_preds, _ = _make_mock_libero_adapter(
                    run_dir,
                    goal_clauses=clauses,
                    predicate_values={
                        ("in", "mug_1", "microwave_1_region"): False,
                        ("close", "microwave_1"): True,
                    },
                )
                # Gate 5: actor-visible state/read payloads MUST NEVER expose observer_anchor_timeline or BDDL clauses.
                actor_st = json.dumps(adapter.robot_state())
                self.assertNotIn("observer_anchor_timeline", actor_st)
                self.assertNotIn("sg:", actor_st)
                self.assertNotIn("observer_only", actor_st)

                ev0 = adapter.evaluate(final_check=False, settle_steps=0)
                self.assertEqual(ev0["audience"], "observer_only")
                tl0 = ev0["observer_anchor_timeline"]
                self.assertEqual(len(tl0), 1)
                self.assertEqual(tl0[0]["sim_step"], 0)
                init_t0_anchors.append(tl0[0]["anchor_key"])

                if r_idx == 0:
                    # Add a named fixture support surface (`surf_1`, e.g. microwave shelf at z=0.18) alongside `table` (z=-0.012)
                    adapter._prior_support_surfaces = (
                        *adapter._prior_support_surfaces,
                        SupportSurface3D(
                            surface_id="surf_1",
                            kind="horizontal",
                            origin_m=(0.45, 0.25, 0.18),
                            normal_world=(0.0, 0.0, 1.0),
                            axis_u_world=(1.0, 0.0, 0.0),
                            axis_v_world=(0.0, 1.0, 0.0),
                            polygon_uv_m=((-0.12, -0.12), (0.12, -0.12), (0.12, 0.12), (-0.12, 0.12)),
                        ),
                    )
                    # Step transition: grasp & lift mug over tabletop (`z=0.21`, `dz=0.222m` -> `table_above`)
                    tcp_pos = [0.32, 0.04, 0.21]
                    jaw_val = [0.18]
                    adapter.jaw_goal = 0.0

                    def _read_mock(_tcp: list[float] = tcp_pos, _jaw: list[float] = jaw_val) -> dict[str, object]:
                        return {
                            "q_rad": [0.0] * 7,
                            "qdot_rad_s": [0.0] * 7,
                            "finger_q_m": [0.015, -0.015],
                            "aperture_m": 0.030,
                            "jaw_normalized": _jaw[0],
                            "position_m": list(_tcp),
                            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                            "T_base_tcp": np.eye(4, dtype=np.float64),
                        }

                    adapter.read = _read_mock
                    adapter.control_step = 12
                    adapter.native_actions_dispatched = 12
                    adapter._record_observer_anchor(now=100.5)
                    # Consecutive hover with continuous 12cm XY jitter over the same tabletop height band MUST collide
                    # and deduplicate while retaining the earliest `wall_time_s`!
                    tcp_pos[:] = [0.20, -0.08, 0.24]
                    adapter.control_step = 16
                    adapter._record_observer_anchor(now=102.0)
                    self.assertEqual(len(adapter._observer_anchor_timeline), 2)
                    self.assertEqual(
                        adapter._observer_anchor_timeline[1]["anchor_key"],
                        "sg:02|grip:holding|zone:table_above",
                    )
                    self.assertAlmostEqual(adapter._observer_anchor_timeline[1]["wall_time_s"], 100.5, places=5)

                    # Satisfy subgoal 0 and open gripper near fixture `surf_1` (`z=0.22`, `dz_surf1=+0.04m` -> `surf_1_near`,
                    # beating generic `table`!)
                    live_preds[("in", "mug_1", "microwave_1_region")] = True
                    adapter.jaw_goal = 1.0
                    jaw_val[0] = 0.95
                    tcp_pos[:] = [0.44, 0.24, 0.22]
                    adapter.control_step = 30
                    adapter.native_actions_dispatched = 30
                    adapter._record_observer_anchor(now=105.25)

                    # Retract high into free workspace (`z=0.56 > table_z + 0.35`, outside `surf_1`) -> `z25:1,0,2` fallback!
                    tcp_pos[:] = [0.30, 0.05, 0.56]
                    adapter.control_step = 35
                    adapter.native_actions_dispatched = 35
                    adapter._record_observer_anchor(now=108.0)

                    ev_mid = adapter.evaluate(final_check=False, settle_steps=0)
                    self.assertEqual(
                        [e["anchor_key"] for e in ev_mid["observer_anchor_timeline"]],
                        [
                            "sg:02|init",
                            "sg:02|grip:holding|zone:table_above",
                            "sg:03|grip:open|zone:surf_1_near",
                            "sg:03|grip:open|zone:z25:1,0,2",
                        ],
                    )

                    # Verify hard cap <= 256 transitions across distinct `z25` coarse zones while preserving t=0 init entry:
                    for extra_i in range(300):
                        tcp_pos[:] = [
                            -1.5 + 0.25 * (extra_i % 9),
                            -1.5 + 0.25 * ((extra_i // 9) % 9),
                            0.60 + 0.25 * ((extra_i // 81) % 5),
                        ]
                        adapter.control_step = 40 + extra_i
                        adapter._record_observer_anchor(now=200.0 + extra_i)
                    ev_capped = adapter.evaluate(final_check=False, settle_steps=0)
                    self.assertEqual(len(ev_capped["observer_anchor_timeline"]), 256)
                    self.assertEqual(ev_capped["observer_anchor_timeline"][0]["anchor_key"], "sg:02|init")

            # All 8 sibling rollouts sharing (task, seed) produce the exact same canonical t=0 anchor!
            self.assertEqual(len(set(init_t0_anchors)), 1)
            self.assertEqual(init_t0_anchors[0], "sg:02|init")

    def test_robodojo_observer_anchor_timeline_determinism_and_gate5_isolation(self) -> None:
        helper = RoboDojoEsprSubgoalEvaluationTests()
        t0_anchors: list[str] = []
        with tempfile.TemporaryDirectory() as tmp:
            for r_idx in range(8):
                rd_dir = Path(tmp) / f"rd_{r_idx}"
                rd_dir.mkdir(parents=True, exist_ok=True)
                adapter, state = helper._make_robodojo_adapter(rd_dir, initial_score=20.0)
                ev0 = adapter.evaluate(final_check=True)
                self.assertEqual(ev0["audience"], "observer_only")
                tl0 = ev0["observer_anchor_timeline"]
                self.assertEqual(len(tl0), 1)
                self.assertEqual(tl0[0]["sim_step"], 0)
                t0_anchors.append(tl0[0]["anchor_key"])

                if r_idx == 0:
                    mock_state = {
                        "arms": {
                            "left": {
                                "ee_pose": {"position_m": [0.24, 0.12, 0.31]},
                                "gripper": {"goal_normalized": 0.0, "command_normalized": 0.05},
                            },
                            "right": {
                                "ee_pose": {"position_m": [0.24, -0.15, 0.31]},
                                "gripper": {"goal_normalized": 1.0, "command_normalized": 0.95},
                            },
                        },
                        "sim_step": 25,
                    }
                    state["score"] = 60.0  # (60 - 20) / (100 - 20) = 0.5 -> bucket 5
                    adapter.control_step = 25
                    adapter.env.take_action_cnt = [25]
                    adapter._record_observer_anchor(state_snapshot=mock_state, now=50.0)
                    # Duplicate state deduplicates cleanly
                    adapter.control_step = 30
                    adapter._record_observer_anchor(state_snapshot=mock_state, now=52.0)
                    self.assertEqual(len(adapter._observer_anchor_timeline), 2)
                    # Without table_info configured on the minimal mock, falls back to coarse 25cm `z25:<ix>,<iy>,<iz>` zones:
                    self.assertEqual(
                        adapter._observer_anchor_timeline[1]["anchor_key"],
                        "ps:5|grip:closed_open|zone:L:z25:0,0,1.R:z25:0,-1,1",
                    )
                    self.assertAlmostEqual(adapter._observer_anchor_timeline[1]["wall_time_s"], 50.0, places=5)
                    # When `LayoutManager.table_info` / `_prior_support_surfaces` provides `surf_main_table` (e.g. top_z=0.15),
                    # left arm near tabletop (`z=0.21, dz=+0.06`) and right arm high in free space (`z=0.60, dz=+0.45 > 0.35`)
                    # resolve to `surf_main_table_near` and `z25:...` respectively!
                    adapter.env.scene_manager.layout_manager.table_info = [
                        {"height": 0.15, "pos": [0.35, 0.0, 0.15], "size": [1.2, 1.6, 0.05, 1.0]}
                    ]
                    adapter._prior_support_surfaces = adapter._extract_robodojo_support_surfaces()
                    # Intra-motion `_cache_next_observe=True` progress polling inside `dispatch()` MUST NOT
                    # invoke `reward_manager` or append transient mid-motion sectors, whereas actor-boundary
                    # `_cache_next_observe=False` `observe()` records the settled post-action anchor.
                    adapter._step_capture_cache = None
                    adapter.legacy_png_ipc = True
                    adapter.observation_profile = "state_only"
                    adapter.robot_description = SimpleNamespace(robot_model_id="test_bot", frame_id="base")
                    adapter.env.dt = 0.04
                    adapter.env.sim = SimpleNamespace(sim=SimpleNamespace(current_time=1.4))
                    adapter.versions = {}
                    adapter.camera_calibration = None
                    adapter.recording = False
                    adapter.recorded_frames = []
                    adapter.obs = SimpleNamespace(
                        render_for_capture=lambda: None,
                        get_obs=lambda _idx: [{"vision": {}, "instruction": "test"}],
                    )
                    transient_state = {
                        "arms": {
                            "left": {
                                "ee_pose": {"position_m": [0.49, 0.35, 0.52]},
                                "gripper": {"goal_normalized": 0.5, "command_normalized": 0.5},
                            },
                            "right": {
                                "ee_pose": {"position_m": [0.11, -0.35, 0.42]},
                                "gripper": {"goal_normalized": 0.5, "command_normalized": 0.5},
                            },
                        },
                        "sim_step": 35,
                    }
                    adapter.state = lambda _st=transient_state: _st
                    adapter.control_step = 35
                    adapter.env.take_action_cnt = [35]
                    calls_before_intra = int(adapter.env.reward_manager.get_reward.call_count)
                    adapter._cache_next_observe = True
                    try:
                        adapter.observe()
                    finally:
                        adapter._cache_next_observe = False
                    self.assertEqual(int(adapter.env.reward_manager.get_reward.call_count), calls_before_intra)
                    self.assertEqual(len(adapter._observer_anchor_timeline), 2)

                    # Settled actor `observe()` MUST ALSO invoke 0 `reward_manager.get_reward` calls while
                    # reusing `_last_process_score` (60.0 -> monotonic `ps:5`), and once physical action
                    # completion refreshes `_last_process_score = _snapshot_initial_process_score()` (80.0),
                    # the subsequent `observe()` records `ps:8` with 0 `get_reward` calls inside `observe()`.
                    settled_state = {
                        "arms": {
                            "left": {
                                "ee_pose": {"position_m": [0.34, 0.12, 0.21]},
                                "gripper": {"goal_normalized": 0.0, "command_normalized": 0.02},
                            },
                            "right": {
                                "ee_pose": {"position_m": [0.34, -0.15, 0.60]},
                                "gripper": {"goal_normalized": 0.0, "command_normalized": 0.02},
                            },
                        },
                        "sim_step": 40,
                    }
                    state["score"] = 80.0
                    adapter._step_capture_cache = None
                    adapter.state = lambda _st=settled_state: _st
                    adapter.control_step = 40
                    adapter.env.take_action_cnt = [40]
                    # Pure actor observe() before action completion: 0 get_reward calls, reuses cached ps:5!
                    adapter.observe()
                    self.assertEqual(int(adapter.env.reward_manager.get_reward.call_count), calls_before_intra)
                    self.assertEqual(len(adapter._observer_anchor_timeline), 3)
                    self.assertEqual(
                        adapter._observer_anchor_timeline[2]["anchor_key"],
                        "ps:5|grip:closed_closed|zone:L:surf_main_table_near.R:z25:1,-1,2",
                    )
                    # Physical action completion refreshes `_last_process_score` once; next observe() still adds 0 get_reward calls!
                    adapter._last_process_score = adapter._snapshot_initial_process_score()
                    calls_after_action = int(adapter.env.reward_manager.get_reward.call_count)
                    self.assertEqual(calls_after_action, calls_before_intra + 1)
                    adapter._step_capture_cache = None
                    adapter.control_step = 41
                    adapter.env.take_action_cnt = [41]
                    adapter.observe()
                    self.assertEqual(int(adapter.env.reward_manager.get_reward.call_count), calls_after_action)
                    self.assertEqual(len(adapter._observer_anchor_timeline), 4)
                    self.assertEqual(
                        adapter._observer_anchor_timeline[3]["anchor_key"],
                        "ps:8|grip:closed_closed|zone:L:surf_main_table_near.R:z25:1,-1,2",
                    )
                    # Actor state snapshot never contains observer_anchor_timeline
                    self.assertNotIn("observer_anchor_timeline", json.dumps(mock_state))

            self.assertEqual(len(set(t0_anchors)), 1)
            self.assertEqual(t0_anchors[0], "ps:0|init")

    def test_libero_qacc_warmstart_preserved_and_observe_reuses_cached_goal_mask(self) -> None:
        clauses = [["in", "mug_1", "microwave_1_region"], ["close", "microwave_1"]]
        with tempfile.TemporaryDirectory() as tmp:
            adapter, live_preds, _ = _make_mock_libero_adapter(
                Path(tmp),
                goal_clauses=clauses,
                predicate_values={
                    ("in", "mug_1", "microwave_1_region"): False,
                    ("close", "microwave_1"): True,
                },
            )
            warm_orig = np.array([1.25, -0.75, 0.5, 3.125, -2.5], dtype=np.float64)
            adapter.sim.data.qacc_warmstart = warm_orig.copy()

            forward_calls = [0]

            def _mutating_forward() -> None:
                forward_calls[0] += 1
                # Emulate MuJoCo < 3.3.6 mj_forward() clobbering qacc_warmstart
                adapter.sim.data.qacc_warmstart[:] = -999.0

            adapter.sim.forward = _mutating_forward
            mask = adapter._eval_bddl_goal_clauses()
            self.assertEqual(mask, [False, True])
            self.assertGreaterEqual(forward_calls[0], 1)
            np.testing.assert_array_equal(adapter.sim.data.qacc_warmstart, warm_orig)

            ev = adapter.evaluate(final_check=False, settle_steps=0)
            self.assertEqual(ev["subgoal_summary"]["newly_satisfied_count"], 0)
            np.testing.assert_array_equal(adapter.sim.data.qacc_warmstart, warm_orig)

            # Verify observe() reuses _last_goal_mask without calling _eval_bddl_goal_clauses()
            from ni_rua.robot.backends.libero.worker import load_image_settings

            adapter.image_settings = load_image_settings(None)
            adapter.want_depth = False
            adapter.observation_profile = "rgb_proprio_v1"
            adapter.recording = False
            adapter.recorded_frames = []
            adapter.jaw_goal = 1.0
            adapter.sim.model.stat = SimpleNamespace(extent=1.0)
            adapter.sim.model.vis.map = SimpleNamespace(znear=0.01, zfar=10.0)
            adapter.sim.render = lambda **_kw: np.zeros((32, 32, 3), dtype=np.uint8)
            adapter.camera_resolution = 32
            adapter.control_step = 10
            adapter.native_actions_dispatched = 10
            eval_clause_calls = [0]
            orig_eval = adapter._eval_bddl_goal_clauses

            def _counted_eval() -> list[bool]:
                eval_clause_calls[0] += 1
                return orig_eval()

            adapter._eval_bddl_goal_clauses = _counted_eval
            live_preds[("in", "mug_1", "microwave_1_region")] = True
            # Before step_control/evaluate refreshes _last_goal_mask, observe() reuses cached [False, True] with 0 eval calls
            adapter.observe()
            self.assertEqual(eval_clause_calls[0], 0)
            self.assertEqual(
                adapter._observer_anchor_timeline[-1]["anchor_key"],
                "sg:02|grip:open|zone:table_above",
            )
            # Surface extraction also preserves qacc_warmstart
            adapter.sim.data.qacc_warmstart = warm_orig.copy()
            _ = adapter._extract_mujoco_support_surfaces()
            np.testing.assert_array_equal(adapter.sim.data.qacc_warmstart, warm_orig)

    def test_explicit_runtime_dir_in_resolve_ipc_layout_and_app_server_transport(self) -> None:
        from ni_rua.cortex.agents.backend import AppServerTransport
        from ni_rua.cortex.agents.isolation import resolve_ipc_layout

        with tempfile.TemporaryDirectory() as tmp:
            env_rt = Path(tmp) / "env_xdg"
            explicit_rt = Path(tmp) / "explicit_rt"
            env_rt.mkdir(mode=0o700)
            explicit_rt.mkdir(mode=0o700)
            old_xdg = os.environ.get("XDG_RUNTIME_DIR")
            os.environ["XDG_RUNTIME_DIR"] = str(env_rt)
            try:
                layout = resolve_ipc_layout(
                    Path(tmp) / "deep_session_root",
                    prefix="codex",
                    longest="codex.sock",
                    runtime_dir=explicit_rt,
                )
                self.assertEqual(layout.runtime_dir, explicit_rt)
                self.assertEqual(layout.base, explicit_rt / "ni-rua")
                transport = AppServerTransport(
                    Path(tmp) / "deep_session_root",
                    longest="codex.sock",
                    runtime_dir=explicit_rt,
                )
                self.assertEqual(transport.layout.runtime_dir, explicit_rt)
                self.assertTrue(str(transport.socket_path).startswith(str(explicit_rt)))
                self.assertEqual(os.environ.get("XDG_RUNTIME_DIR"), str(env_rt))
            finally:
                if old_xdg is None:
                    os.environ.pop("XDG_RUNTIME_DIR", None)
                else:
                    os.environ["XDG_RUNTIME_DIR"] = old_xdg


if __name__ == "__main__":
    unittest.main()
