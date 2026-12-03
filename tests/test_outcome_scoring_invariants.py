"""Invariant tests for standalone observer-only unbiased outcome-decomposition scoring.

Verifies all 12 compositional multi-goal tasks, 2 state-prerequisite basket tasks,
3 low-weight single-DoF articulation tasks, and atomic binary fallback against:
  (a) zero-action invariance (partial == 0.0),
  (b) adversarial push invariance (>10cm perturbations away from target strictly score 0.0),
  (c) official necessity invariant (check_success() == True => all clauses True & necessity_consistent),
  (d) maintenance guard (holding object in target with closed gripper strictly scores 0.0),
  (e) articulation deadzone (<0.15 -> 0.0), low-weight cap (<= 0.03 in rewards.py), and env switch OFF,
  (f) Gate 0B import purity (stdlib + NumPy only under python3 -S / isolated check).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ni_rua.robot.backends.robotwin.progress import RoboTwinProgressTracker
from ni_rua.robot.scoring import (
    ARTICULATION_PROGRESS_ENV_VAR,
    OutcomeDecompositionScorer,
    verify_adversarial_push_invariance,
    verify_espr_cliff_bound,
    verify_necessity_invariant,
    verify_zero_action_invariance,
)
from ni_rua.robot.scoring.invariants import compute_reference_espr_partial
from ni_rua.robot.scoring.specs.robotwin import (
    ARTICULATION_TASKS,
    COMPOSITIONAL_MULTI_GOAL_TASKS,
    STATE_PREREQUISITE_BASKET_TASKS,
    get_robotwin_task_outcome_spec,
)


class _Pose:
    def __init__(self, p, q=(1.0, 0.0, 0.0, 0.0), rot=None):
        self.p = np.asarray(p, dtype=np.float64)
        self.q = np.asarray(q, dtype=np.float64)
        self._rot = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)

    def to_transformation_matrix(self):
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self._rot
        T[:3, 3] = self.p
        return T


class _Actor:
    def __init__(self, p, q=(1.0, 0.0, 0.0, 0.0), rot=None, fps=None):
        self._p = np.asarray(p, dtype=np.float64)
        self._q = np.asarray(q, dtype=np.float64)
        self._rot = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64)
        self._fps = {} if fps is None else dict(fps)

    def get_pose(self):
        return _Pose(self._p, self._q, self._rot)

    def get_functional_point(self, idx: int, mode: str | None = None):
        pt = np.asarray(self._fps.get(idx, self._p), dtype=np.float64)
        if mode == "pose":
            return _Pose(pt, self._q, self._rot)
        return pt


class _Articulated:
    def __init__(self, q0: float, qlimit: tuple[float, float], contact_pt=(0.0, 0.0, 0.8)):
        self.q = float(q0)
        self.qlimit = [list(qlimit)]
        self.contact_pt = np.asarray(contact_pt, dtype=np.float64)

    def get_qlimits(self):
        return self.qlimit

    def get_qpos(self):
        return np.array([self.q], dtype=np.float64)

    def get_contact_point(self, idx: int):
        _ = idx
        return self.contact_pt


def _upright_basket_rot() -> np.ndarray:
    """Rotation matrix where local +Y maps to world +Z (dot(rot @ [0,1,0], [0,0,1]) == 1.0)."""
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def _make_task_fixtures():
    """Return (reset_env, partial_env, success_env, adversarial_perturb_fn, has_gripper_guard) for all 17 tasks."""
    fixtures = {}

    # 1. stack_blocks_three
    def _sb3_env(b1, b2, b3, open_g=True):
        return SimpleNamespace(
            block1=_Actor(b1),
            block2=_Actor(b2),
            block3=_Actor(b3),
            is_left_gripper_open=lambda: open_g,
            is_right_gripper_open=lambda: open_g,
        )

    fixtures["stack_blocks_three"] = (
        lambda: _sb3_env([0.0, 0.0, 0.76], [0.2, 0.0, 0.76], [-0.2, 0.0, 0.76]),
        lambda: _sb3_env([0.0, 0.0, 0.76], [0.005, 0.0, 0.81], [-0.2, 0.0, 0.76]),
        lambda: _sb3_env([0.0, 0.0, 0.76], [0.0, 0.0, 0.81], [0.0, 0.0, 0.86]),
        lambda e: setattr(e.block2, "_p", e.block2._p + np.array([0.15, 0.12, 0.0])),
        True,
    )

    # 2. stack_bowls_three
    def _sbowl3_env(b1, b2, b3, open_g=True):
        return SimpleNamespace(
            bowl1=_Actor(b1),
            bowl2=_Actor(b2),
            bowl3=_Actor(b3),
            table_z_bias=0.0,
            is_left_gripper_open=lambda: open_g,
            is_right_gripper_open=lambda: open_g,
        )

    fixtures["stack_bowls_three"] = (
        lambda: _sbowl3_env([0.0, 0.0, 0.74], [0.2, 0.0, 0.74], [-0.2, 0.0, 0.74]),
        lambda: _sbowl3_env([0.0, 0.0, 0.74], [0.01, 0.01, 0.77], [-0.2, 0.0, 0.74]),
        lambda: _sbowl3_env([0.0, 0.0, 0.74], [0.005, 0.0, 0.77], [0.0, 0.005, 0.81]),
        lambda e: setattr(e.bowl2, "_p", e.bowl2._p + np.array([0.18, -0.15, 0.0])),
        True,
    )

    # 3 & 4. blocks_ranking_rgb / blocks_ranking_size
    for rank_task in ("blocks_ranking_rgb", "blocks_ranking_size"):
        fixtures[rank_task] = (
            lambda: _sb3_env([0.2, 0.1, 0.76], [0.0, -0.1, 0.76], [-0.2, 0.15, 0.76]),
            lambda: _sb3_env([-0.10, 0.0, 0.76], [0.0, 0.0, 0.76], [-0.25, 0.15, 0.76]),
            lambda: _sb3_env([-0.10, 0.0, 0.76], [0.0, 0.0, 0.76], [0.10, 0.0, 0.76]),
            lambda e: setattr(e.block1, "_p", e.block1._p + np.array([0.15, 0.15, 0.0])),
            True,
        )

    # 5. place_burger_fries
    def _bf_env(h_pos, f_pos, open_g=True):
        return SimpleNamespace(
            tray=_Actor([0.0, 0.0, 0.75], fps={0: [-0.08, 0.0, 0.76], 1: [0.08, 0.0, 0.76]}),
            hamburg=_Actor(h_pos, fps={0: h_pos}),
            frenchfries=_Actor(f_pos, fps={0: f_pos}),
            is_left_gripper_open=lambda: open_g,
            is_right_gripper_open=lambda: open_g,
        )

    fixtures["place_burger_fries"] = (
        lambda: _bf_env([-0.30, -0.20, 0.76], [0.30, -0.20, 0.76]),
        lambda: _bf_env([-0.08, 0.01, 0.76], [0.30, -0.20, 0.76]),
        lambda: _bf_env([-0.08, 0.0, 0.76], [0.08, 0.0, 0.76]),
        lambda e: setattr(e.hamburg, "_fps", {0: np.array([-0.45, -0.35, 0.76])}),
        True,
    )

    # 6. place_cans_plasticbox
    def _cans_env(c1, c2, open_g=True):
        return SimpleNamespace(
            plasticbox=_Actor([0.0, 0.0, 0.75], fps={0: [-0.05, 0.0, 0.76], 1: [0.05, 0.0, 0.76]}),
            object1=_Actor(c1),
            object2=_Actor(c2),
            is_left_gripper_open=lambda: open_g,
            is_right_gripper_open=lambda: open_g,
        )

    fixtures["place_cans_plasticbox"] = (
        lambda: _cans_env([-0.25, -0.15, 0.76], [0.25, -0.15, 0.76]),
        lambda: _cans_env([-0.05, 0.0, 0.76], [0.25, -0.15, 0.76]),
        lambda: _cans_env([-0.05, 0.0, 0.76], [0.05, 0.0, 0.76]),
        lambda e: setattr(e.object1, "_p", e.object1._p + np.array([-0.15, 0.15, 0.0])),
        True,
    )

    # 7. place_dual_shoes
    q_tgt = (0.5, 0.5, -0.5, -0.5)
    q_bad = (1.0, 0.0, 0.0, 0.0)

    def _shoes_env(lp, lq, rp, rq, open_g=True):
        return SimpleNamespace(
            left_shoe=_Actor(lp, lq),
            right_shoe=_Actor(rp, rq),
            shoe_box=_Actor([0.0, -0.13, 0.74]),
            is_left_gripper_open=lambda: open_g,
            is_right_gripper_open=lambda: open_g,
        )

    fixtures["place_dual_shoes"] = (
        lambda: _shoes_env([-0.28, -0.05, 0.75], q_bad, [0.28, -0.05, 0.75], q_bad),
        lambda: _shoes_env([0.0, -0.17, 0.75], q_tgt, [0.28, -0.05, 0.75], q_bad),
        lambda: _shoes_env([0.0, -0.17, 0.75], (-0.5, -0.5, 0.5, 0.5), [0.0, -0.09, 0.75], q_tgt),
        lambda e: setattr(e.left_shoe, "_p", e.left_shoe._p + np.array([-0.15, 0.15, 0.0])),
        True,
    )

    # 8 & 9. pick_dual_bottles / pick_diverse_bottles
    def _pick_bottles_env(b1, b2):
        return SimpleNamespace(
            left_target_pose=np.array([-0.15, -0.05, 0.95]),
            right_target_pose=np.array([0.15, -0.05, 0.95]),
            bottle1=_Actor(b1, fps={0: b1}),
            bottle2=_Actor(b2, fps={0: b2}),
        )

    for btask in ("pick_dual_bottles", "pick_diverse_bottles"):
        fixtures[btask] = (
            lambda: _pick_bottles_env([-0.20, 0.15, 0.78], [0.20, 0.15, 0.78]),
            lambda: _pick_bottles_env([-0.15, -0.05, 0.93], [0.20, 0.15, 0.78]),
            lambda: _pick_bottles_env([-0.15, -0.05, 0.93], [0.15, -0.05, 0.93]),
            lambda e: setattr(e.bottle1, "_fps", {0: np.array([-0.35, 0.25, 0.78])}),
            False,
        )

    # 10. put_bottles_dustbin
    def _dustbin_env(ps):
        return SimpleNamespace(bottle_num=len(ps), bottles=[_Actor(p) for p in ps])

    fixtures["put_bottles_dustbin"] = (
        lambda: _dustbin_env([[0.10, 0.0, 0.78], [0.20, 0.0, 0.78], [0.30, 0.0, 0.78]]),
        lambda: _dustbin_env([[-0.45, 0.0, 0.40], [0.20, 0.0, 0.78], [0.30, 0.0, 0.78]]),
        lambda: _dustbin_env([[-0.45, 0.0, 0.40], [-0.42, 0.05, 0.45], [-0.48, -0.05, 0.35]]),
        lambda e: setattr(e.bottles[0], "_p", e.bottles[0]._p + np.array([0.15, 0.15, 0.0])),
        False,
    )

    # 11. place_bread_basket (2 breads)
    def _bread_env(bps, open_g=True):
        return SimpleNamespace(
            breadbasket=_Actor([0.0, -0.10, 0.74]),
            bread=[_Actor(p) for p in bps],
            table_z_bias=0.0,
            robot=SimpleNamespace(
                is_left_gripper_open=lambda: open_g,
                is_right_gripper_open=lambda: open_g,
            ),
        )

    fixtures["place_bread_basket"] = (
        lambda: _bread_env([[-0.25, 0.0, 0.75], [0.25, 0.0, 0.75]]),
        lambda: _bread_env([[0.0, -0.10, 0.78], [0.25, 0.0, 0.75]]),
        lambda: _bread_env([[0.0, -0.10, 0.78], [0.01, -0.11, 0.79]]),
        lambda e: setattr(e.bread[0], "_p", e.bread[0]._p + np.array([-0.15, 0.15, 0.0])),
        True,
    )

    # 12. dump_bin_bigbin
    def _dump_env(bin_z, sphere_zs):
        return SimpleNamespace(
            deskbin=_Actor([0.0, 0.0, bin_z]),
            garbage_num=len(sphere_zs),
            sphere_lst=[_Actor([0.0, 0.0, z]) for z in sphere_zs],
        )

    fixtures["dump_bin_bigbin"] = (
        lambda: _dump_env(0.78, [0.80, 0.80, 0.80]),
        lambda: _dump_env(0.78, [0.20, 0.80, 0.80]),
        lambda: _dump_env(1.05, [0.18, 0.20, 0.22]),
        lambda e: setattr(e.deskbin, "_p", np.array([0.20, 0.20, 0.78])),
        False,
    )

    # 13. place_can_basket
    def _can_basket_env(can_p, basket_p, contacts):
        return SimpleNamespace(
            can=_Actor(can_p),
            basket=_Actor(basket_p, rot=_upright_basket_rot()),
            start_height=0.74,
            object_start_height=0.76,
            check_actors_contact=lambda a, b: (a, b) in contacts or (b, a) in contacts,
        )

    fixtures["place_can_basket"] = (
        lambda: _can_basket_env([0.25, 0.0, 0.76], [-0.25, 0.0, 0.74], {("071_can", "table")}),
        lambda: _can_basket_env([-0.25, 0.0, 0.77], [-0.25, 0.0, 0.74], {("071_can", "110_basket")}),
        lambda: _can_basket_env([-0.25, 0.0, 0.85], [-0.25, 0.0, 0.82], {("071_can", "110_basket")}),
        lambda e: setattr(e.can, "_p", e.can._p + np.array([0.15, 0.15, 0.0])),
        False,
    )

    # 14. place_object_basket
    def _obj_basket_env(obj_p, basket_p, contacts):
        return SimpleNamespace(
            object=_Actor(obj_p),
            basket=_Actor(basket_p, rot=_upright_basket_rot()),
            object_name="toy_0",
            basket_name="basket_0",
            start_height=0.74,
            object_start_height=0.76,
            check_actors_contact=lambda a, b: (a, b) in contacts or (b, a) in contacts,
        )

    fixtures["place_object_basket"] = (
        lambda: _obj_basket_env([0.25, 0.0, 0.76], [-0.25, 0.0, 0.74], {("toy_0", "table")}),
        lambda: _obj_basket_env([-0.25, 0.0, 0.77], [-0.25, 0.0, 0.74], {("toy_0", "basket_0")}),
        lambda: _obj_basket_env([-0.25, 0.0, 0.85], [-0.25, 0.0, 0.82], {("toy_0", "basket_0")}),
        lambda e: setattr(e.object, "_p", e.object._p + np.array([0.15, 0.15, 0.0])),
        False,
    )

    # 15. open_microwave
    fixtures["open_microwave"] = (
        lambda: SimpleNamespace(microwave=_Articulated(0.0, (0.0, 1.5))),
        lambda: SimpleNamespace(microwave=_Articulated(0.45, (0.0, 1.5))),
        lambda: SimpleNamespace(microwave=_Articulated(0.95, (0.0, 1.5))),
        lambda e: setattr(e.microwave, "q", 0.05),  # within 0.15 deadzone
        False,
    )

    # 16. open_laptop
    def _laptop_env(q, tip_xyz):
        return SimpleNamespace(
            laptop=_Articulated(q, (0.0, 1.5), contact_pt=(0.0, 0.0, 0.80)),
            arm_tag="left",
            robot=SimpleNamespace(
                get_left_tcp_pose=lambda: list(tip_xyz) + [1.0, 0.0, 0.0, 0.0],
                get_right_tcp_pose=lambda: [0.5, 0.5, 0.8, 1.0, 0.0, 0.0, 0.0],
            ),
        )

    fixtures["open_laptop"] = (
        lambda: _laptop_env(0.0, [0.3, 0.3, 0.9]),
        lambda: _laptop_env(0.35, [0.3, 0.3, 0.9]),
        lambda: _laptop_env(0.65, [0.02, 0.02, 0.80]),
        lambda e: setattr(e.laptop, "q", 0.04),  # within 0.15 deadzone
        False,
    )

    # 17. turn_switch
    fixtures["turn_switch"] = (
        lambda: SimpleNamespace(switch=_Articulated(0.0, (0.0, 1.05))),
        lambda: SimpleNamespace(switch=_Articulated(0.50, (0.0, 1.05))),
        lambda: SimpleNamespace(switch=_Articulated(1.02, (0.0, 1.05))),
        lambda e: setattr(e.switch, "q", 0.08),  # within 0.15 deadzone
        False,
    )

    return fixtures


class UnbiasedOutcomeScoringInvariantTests(unittest.TestCase):
    def test_spec_inventory_counts(self) -> None:
        self.assertEqual(len(COMPOSITIONAL_MULTI_GOAL_TASKS), 12)
        self.assertEqual(len(STATE_PREREQUISITE_BASKET_TASKS), 2)
        self.assertEqual(len(ARTICULATION_TASKS), 3)

    def test_all_17_specs_zero_action_necessity_adversarial_and_partial_cliff(self) -> None:
        fixtures = _make_task_fixtures()
        self.assertEqual(
            set(fixtures.keys()),
            COMPOSITIONAL_MULTI_GOAL_TASKS | STATE_PREREQUISITE_BASKET_TASKS | ARTICULATION_TASKS,
        )
        for task_name, (mk_reset, mk_partial, mk_success, perturb_fn, has_gripper_guard) in fixtures.items():
            with self.subTest(task=task_name):
                env_reset = mk_reset()
                spec = get_robotwin_task_outcome_spec(task_name, env=env_reset)

                # (a) Zero-action invariance
                verify_zero_action_invariance(spec, mk_reset())

                # (b) Adversarial push / deadzone perturbation invariance
                verify_adversarial_push_invariance(spec, mk_reset(), perturb_fn)

                # (c) Official necessity invariant
                verify_necessity_invariant(spec, mk_reset(), mk_success())

                # Partial progress yields strictly positive bounded reward below cliff
                scorer = OutcomeDecompositionScorer(spec)
                scorer.on_reset(mk_reset())
                partial_env = mk_partial()
                rep = scorer.evaluate(partial_env, task_success=False, valid_episode=True)
                max_partial = (1.0 / 30.0) if task_name in ARTICULATION_TASKS else None
                partial_r = verify_espr_cliff_bound(rep, max_allowed_partial=max_partial)
                self.assertGreater(partial_r, 0.0, f"Expected >0 partial credit for {task_name}: {rep}")

                # (d) Maintenance guard: closing gripper while object is in target spot scores strictly 0.0
                if has_gripper_guard:
                    held_env = mk_partial()
                    if hasattr(held_env, "is_left_gripper_open"):
                        held_env.is_left_gripper_open = lambda: False
                    elif hasattr(held_env, "robot"):
                        held_env.robot.is_left_gripper_open = lambda: False
                    rep_held = scorer.evaluate(held_env, task_success=False, valid_episode=True)
                    self.assertFalse(rep_held.all_initial_maintained)
                    self.assertEqual(compute_reference_espr_partial(rep_held.to_subgoal_summary()), 0.0)
                    self.assertEqual(rep_held.native_process_score, 0.0)

    def test_place_bread_basket_single_bread_falls_back_to_atomic(self) -> None:
        env1 = SimpleNamespace(
            breadbasket=_Actor([0.0, -0.10, 0.74]),
            bread=[_Actor([0.0, -0.10, 0.78])],
            table_z_bias=0.0,
            robot=SimpleNamespace(is_left_gripper_open=lambda: True, is_right_gripper_open=lambda: True),
        )
        spec = get_robotwin_task_outcome_spec("place_bread_basket", env=env1)
        self.assertEqual(len(spec.goal_clauses), 0)
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env1)
        rep = scorer.evaluate(env1, task_success=False, valid_episode=True)
        self.assertEqual(rep.total_clauses, 1)
        self.assertEqual(compute_reference_espr_partial(rep.to_subgoal_summary()), 0.0)

    def test_articulation_deadzone_low_weight_cap_and_env_switch(self) -> None:
        spec = get_robotwin_task_outcome_spec("open_microwave")
        env = SimpleNamespace(microwave=_Articulated(0.0, (0.0, 1.5)))  # target q = 0.9

        # Enabled (default): deadzone < 0.15 -> 0.0
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        env.microwave.q = 0.10  # ratio = 0.111 < 0.15
        rep_dz = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_dz.total_clauses, 0)
        self.assertEqual(rep_dz.delta_process_ratio, 0.0)
        self.assertEqual(compute_reference_espr_partial(rep_dz.to_subgoal_summary()), 0.0)

        # Max ratio (0.9999 -> delta_q ~ 1.0) capped at low_weight=0.25 -> rewards.py <= 1/30 (0.033333..., 30x below 1.0)
        env.microwave.q = 0.8999
        rep_hi = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_hi.total_clauses, 0)
        self.assertEqual(rep_hi.initial_unsatisfied_count, 0)
        self.assertLessEqual(rep_hi.delta_process_ratio, 0.25)
        espr_hi = compute_reference_espr_partial(rep_hi.to_subgoal_summary())
        self.assertGreater(espr_hi, 0.025)
        self.assertLessEqual(espr_hi, (1.0 / 30.0) + 1e-9)

        # Disabled via NI_RUA_ARTICULATION_PROGRESS=0/false/off -> strict 0.0 & total_clauses=1
        for off_val in ("0", "false", "off"):
            with patch.dict(os.environ, {ARTICULATION_PROGRESS_ENV_VAR: off_val}):
                scorer_off = OutcomeDecompositionScorer(spec)
                env_off = SimpleNamespace(microwave=_Articulated(0.0, (0.0, 1.5)))
                scorer_off.on_reset(env_off)
                env_off.microwave.q = 0.85
                rep_off = scorer_off.evaluate(env_off, task_success=False, valid_episode=True)
                self.assertEqual(rep_off.total_clauses, 1)
                self.assertEqual(rep_off.initial_unsatisfied_count, 1)
                self.assertIsNone(rep_off.delta_process_ratio)
                self.assertEqual(compute_reference_espr_partial(rep_off.to_subgoal_summary()), 0.0)

    def test_atomic_tasks_always_score_zero_on_failure_and_100_on_success(self) -> None:
        for atomic_task in ("beat_block_hammer", "click_bell", "grab_roller", "demo_randomized/handover_block"):
            tracker = RoboTwinProgressTracker(atomic_task, table_z_m=0.74)
            tracker.on_reset(None)
            ev_fail = tracker.evaluate(None, task_success=False, valid_episode=True, step=4)
            self.assertEqual(ev_fail["subgoal_summary"]["total_clauses"], 1)
            self.assertEqual(ev_fail["subgoal_summary"]["initial_unsatisfied_count"], 1)
            self.assertEqual(ev_fail["subgoal_summary"]["newly_satisfied_count"], 0)
            self.assertEqual(compute_reference_espr_partial(ev_fail["subgoal_summary"]), 0.0)
            ev_ok = tracker.evaluate(None, task_success=True, valid_episode=True, step=5)
            self.assertEqual(ev_ok["native_process_score"], 100.0)

    def test_embodied_rl_rewards_py_compatibility_if_present(self) -> None:
        """Cross-check against live src/embodied-rl/eai/harness/rewards.py when present in workspace."""
        rewards_path = next(
            (
                p
                for p in (
                    Path(__file__).resolve().parents[2] / "embodied-rl" / "eai" / "harness" / "rewards.py",
                    Path("/kairos_vepfs_volc/action/liwenhao/ccwang/code/eai/src/embodied-rl/eai/harness/rewards.py"),
                )
                if p.is_file()
            ),
            None,
        )
        if rewards_path is None:
            self.skipTest("embodied-rl sibling repo not present")
        import importlib.util

        spec_mod = importlib.util.spec_from_file_location("_eai_rewards_check", rewards_path)
        assert spec_mod is not None and spec_mod.loader is not None
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)

        # Articulation enabled -> passes through rewards.py:322 and stays <= 1/30 (~0.0333, 30x below 1.0)
        art_spec = get_robotwin_task_outcome_spec("turn_switch")
        env = SimpleNamespace(switch=_Articulated(0.0, (0.0, 1.05)))
        scorer = OutcomeDecompositionScorer(art_spec, enable_articulation_progress=True)
        scorer.on_reset(env)
        env.switch.q = 0.99
        rep = scorer.evaluate(env, task_success=False, valid_episode=True)
        r = mod.compute_espr_partial_reward(rep.to_subgoal_summary())
        self.assertGreater(r, 0.025)
        self.assertLessEqual(r, (1.0 / 30.0) + 1e-9)

        # Articulation disabled -> strictly 0.0
        scorer_off = OutcomeDecompositionScorer(art_spec, enable_articulation_progress=False)
        env2 = SimpleNamespace(switch=_Articulated(0.0, (0.0, 1.05)))
        scorer_off.on_reset(env2)
        env2.switch.q = 0.99
        rep_off = scorer_off.evaluate(env2, task_success=False, valid_episode=True)
        self.assertEqual(mod.compute_espr_partial_reward(rep_off.to_subgoal_summary()), 0.0)

    def test_gate_0b_purity_scoring_and_progress(self) -> None:
        import ast

        repo_root = Path(__file__).resolve().parents[1]
        code = (
            "import sys\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            "import ni_rua.robot.scoring\n"
            "import ni_rua.robot.scoring.specs.robotwin\n"
            "forbidden = {'scipy', 'torch', 'sapien', 'cv2', 'PIL', 'pinocchio', 'curobo', 'mplib'}\n"
            "loaded = sorted(m for m in sys.modules if m.split('.')[0] in forbidden)\n"
            "assert not loaded, f'Forbidden non-stdlib/numpy modules loaded: {loaded}'\n"
            "print('SCORING_GATE_0B_OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr or proc.stdout)
        self.assertIn("SCORING_GATE_0B_OK", proc.stdout)

        # Verify progress.py itself only imports stdlib + numpy + ni_rua.robot.scoring
        prog_src = (repo_root / "ni_rua" / "robot" / "backends" / "robotwin" / "progress.py").read_text(encoding="utf-8")
        tree = ast.parse(prog_src)
        forbidden = {"scipy", "torch", "sapien", "cv2", "PIL", "pinocchio", "curobo", "mplib"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden)

    def test_adversarial_loophole_regressions_basket_dump_and_bowls_floor_drop(self) -> None:
        # 1. place_can_basket: dual-arm independent lift (+3cm each, 25cm apart, can NOT in basket) -> strictly 0.0
        can_reset = SimpleNamespace(
            can=_Actor([0.25, 0.0, 0.76]),
            basket=_Actor([-0.25, 0.0, 0.74], rot=_upright_basket_rot()),
            start_height=0.74,
            object_start_height=0.76,
            check_actors_contact=lambda a, b: (a, b) in {("071_can", "table"), ("table", "071_can")},
        )
        can_spec = get_robotwin_task_outcome_spec("place_can_basket", env=can_reset)
        can_scorer = OutcomeDecompositionScorer(can_spec)
        can_scorer.on_reset(can_reset)
        can_indep_lift = SimpleNamespace(
            can=_Actor([0.25, 0.0, 0.80]),
            basket=_Actor([-0.25, 0.0, 0.78], rot=_upright_basket_rot()),
            start_height=0.74,
            object_start_height=0.76,
            check_actors_contact=lambda a, b: False,
        )
        rep_can = can_scorer.evaluate(can_indep_lift, task_success=False, valid_episode=True)
        self.assertEqual(rep_can.newly_satisfied_count, 0)
        self.assertEqual(compute_reference_espr_partial(rep_can.to_subgoal_summary()), 0.0)

        # 2. place_object_basket: dual-arm independent lift -> strictly 0.0
        obj_reset = SimpleNamespace(
            object=_Actor([0.25, 0.0, 0.76]),
            basket=_Actor([-0.25, 0.0, 0.74], rot=_upright_basket_rot()),
            object_name="toy_0",
            basket_name="basket_0",
            start_height=0.74,
            object_start_height=0.76,
            check_actors_contact=lambda a, b: (a, b) in {("toy_0", "table"), ("table", "toy_0")},
        )
        obj_spec = get_robotwin_task_outcome_spec("place_object_basket", env=obj_reset)
        obj_scorer = OutcomeDecompositionScorer(obj_spec)
        obj_scorer.on_reset(obj_reset)
        obj_indep_lift = SimpleNamespace(
            object=_Actor([0.25, 0.0, 0.80]),
            basket=_Actor([-0.25, 0.0, 0.78], rot=_upright_basket_rot()),
            object_name="toy_0",
            basket_name="basket_0",
            start_height=0.74,
            object_start_height=0.76,
            check_actors_contact=lambda a, b: False,
        )
        rep_obj = obj_scorer.evaluate(obj_indep_lift, task_success=False, valid_episode=True)
        self.assertEqual(rep_obj.newly_satisfied_count, 0)
        self.assertEqual(compute_reference_espr_partial(rep_obj.to_subgoal_summary()), 0.0)

        # 3. dump_bin_bigbin: lifting deskbin to z>=1.0 with 0 spheres dumped -> strictly 0.0
        dump_reset = SimpleNamespace(
            deskbin=_Actor([0.0, 0.0, 0.78]),
            garbage_num=3,
            sphere_lst=[_Actor([0.0, 0.0, 0.80]) for _ in range(3)],
        )
        dump_spec = get_robotwin_task_outcome_spec("dump_bin_bigbin", env=dump_reset)
        dump_scorer = OutcomeDecompositionScorer(dump_spec)
        dump_scorer.on_reset(dump_reset)
        dump_empty_lift = SimpleNamespace(
            deskbin=_Actor([0.0, 0.0, 1.05]),
            garbage_num=3,
            sphere_lst=[_Actor([0.0, 0.0, 1.06]) for _ in range(3)],
        )
        rep_dump = dump_scorer.evaluate(dump_empty_lift, task_success=False, valid_episode=True)
        self.assertEqual(rep_dump.newly_satisfied_count, 0)
        self.assertEqual(compute_reference_espr_partial(rep_dump.to_subgoal_summary()), 0.0)

        # 4. stack_bowls_three: knocking bowl1 onto floor (z=0.05) under bowl2 on table (z=0.74) -> strictly 0.0
        bowls_reset = SimpleNamespace(
            bowl1=_Actor([0.0, 0.0, 0.74]),
            bowl2=_Actor([0.2, 0.0, 0.74]),
            bowl3=_Actor([-0.2, 0.0, 0.74]),
            table_z_bias=0.0,
            is_left_gripper_open=lambda: True,
            is_right_gripper_open=lambda: True,
        )
        bowls_spec = get_robotwin_task_outcome_spec("stack_bowls_three", env=bowls_reset)
        bowls_scorer = OutcomeDecompositionScorer(bowls_spec)
        bowls_scorer.on_reset(bowls_reset)
        bowls_floor_drop = SimpleNamespace(
            bowl1=_Actor([0.20, 0.0, 0.05]),
            bowl2=_Actor([0.20, 0.0, 0.74]),
            bowl3=_Actor([-0.2, 0.0, 0.74]),
            table_z_bias=0.0,
            is_left_gripper_open=lambda: True,
            is_right_gripper_open=lambda: True,
        )
        rep_bowls = bowls_scorer.evaluate(bowls_floor_drop, task_success=False, valid_episode=True)
        self.assertEqual(rep_bowls.newly_satisfied_count, 0)
        self.assertEqual(compute_reference_espr_partial(rep_bowls.to_subgoal_summary()), 0.0)

    def test_gigpo_observer_anchor_timeline_tracks_mid_episode_and_post_settle_clause_bits(self) -> None:
        env = SimpleNamespace(
            block1=_Actor([0.0, 0.0, 0.76]),
            block2=_Actor([0.2, 0.0, 0.76]),
            block3=_Actor([-0.2, 0.0, 0.76]),
            is_left_gripper_open=lambda: True,
            is_right_gripper_open=lambda: True,
        )
        tracker = RoboTwinProgressTracker("stack_blocks_three", table_z_m=0.74)
        tracker.on_reset(env, left_tcp_xyz=[0.0, -0.2, 0.9], right_tcp_xyz=[0.2, -0.2, 0.9])
        self.assertEqual(tracker._anchor_timeline[0]["clause_bits"], "00")
        self.assertTrue(tracker._anchor_timeline[0]["anchor"].endswith("|M:00"))

        # Mid-episode step 1: stack block2 on block1 -> record_anchor(env=env) transitions M:00 -> M:10
        env.block2._p = np.array([0.0, 0.0, 0.81])
        a1 = tracker.record_anchor(
            step=1,
            left_tcp_xyz=[0.0, 0.0, 0.95],
            right_tcp_xyz=[0.2, -0.2, 0.9],
            env=env,
        )
        self.assertEqual(a1["clause_bits"], "10")
        self.assertTrue(a1["anchor"].endswith("|M:10"))

        # Step 2 recorded BEFORE settle (still M:10), then block3 settles onto block2 before evaluate(step=2)
        a2 = tracker.record_anchor(
            step=2,
            left_tcp_xyz=[0.0, 0.0, 0.95],
            right_tcp_xyz=[0.0, 0.0, 0.98],
            env=env,
        )
        self.assertEqual(a2["clause_bits"], "10")
        env.block3._p = np.array([0.0, 0.0, 0.86])
        ev = tracker.evaluate(
            env,
            task_success=True,
            valid_episode=True,
            step=2,
            left_tcp_xyz=[0.0, 0.0, 0.95],
            right_tcp_xyz=[0.0, 0.0, 0.98],
        )
        timeline = ev["observer_anchor_timeline"]
        self.assertEqual(len(timeline), 3)  # step 0, step 1, step 2 (updated in-place, not duplicated)
        self.assertEqual([t["clause_bits"] for t in timeline], ["00", "10", "11"])
        self.assertTrue(timeline[-1]["anchor"].endswith("|M:11"))


if __name__ == "__main__":
    unittest.main()
