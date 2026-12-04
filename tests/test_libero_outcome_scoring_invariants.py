"""Invariant tests for declarative BDDL-driven LIBERO unbiased outcome decomposition.

Verifies all 4 LIBERO outcome-scoring modes under the 4 Outcome-Scoring Axioms:
  1. Compositional Multi-Goal (`libero_10` / `libero_90`), including:
     - Empty-container-close loophole closure (`Close(C)` gated on paired `In(obj, R)` when C starts open),
     - Zero artificial ordering on independent `Close(drawer)` + `On(bowl, cabinet_top_side)`,
     - Initial-clause maintenance preservation (`KITCHEN_SCENE8` stove already ON).
  2. Closed-Container State-Prerequisite Decomposition:
     - Case 2A (`In(bowl, closed_drawer)`): drawer-site isolation, zero-action/push invariance,
       honest 1/2 partial credit on opening target drawer, 100% necessity consistency even when
       re-closing drawer after placing bowl inside.
     - Already-open container falls back cleanly to `atomic_binary`.
     - Case 2B (`On(bowl, plate)` when bowl starts inside a closed drawer): symmetric prerequisite.
  3. Low-Weight Single-DoF Articulation (`Open`, `Close`, `Turnon`, `Turnoff`):
     - Exact official LIBERO thresholds for `WoodenCabinet`, `Microwave`, `FlatStove`,
     - Deadzone (`< 0.15 -> 0.0`), wrong-direction (`0.0`), workspace OOB (`0.0`),
       low-weight cap (`<= 0.035`), and `NI_RUA_ARTICULATION_PROGRESS=0` toggle OFF.
  4. Atomic Single-Goal Tasks (`On`, `In`, `push_the_plate`):
     - Clean binary 0/1 with zero trajectory/distance/grasp guidance.
  5. Cross-repo `embodied-rl/eai/harness/rewards.py` parity + Gate 0B import purity.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ni_rua.robot.backends.libero.progress import LiberoProgressTracker
from ni_rua.robot.scoring import (
    ARTICULATION_PROGRESS_ENV_VAR,
    OutcomeClause,
    OutcomeDecompositionScorer,
    TaskOutcomeSpec,
    verify_adversarial_push_invariance,
    verify_espr_cliff_bound,
    verify_necessity_invariant,
    verify_zero_action_invariance,
)
from ni_rua.robot.scoring.invariants import compute_reference_espr_partial
from ni_rua.robot.scoring.specs.libero import (
    _eval_domain_predicate,
    _region_belongs_to_container,
    _resolve_articulated_handle,
    get_libero_task_outcome_spec,
)


# ----------------------------------------------------------- realistic mocks --
class _MockArticulatedObj:
    def __init__(self, name: str, joints: list[str], art_props: dict[str, list[float]]):
        self.name = name
        self.joints = list(joints)
        self.object_properties = {"articulation": dict(art_props)}


class _MockSiteObj:
    def __init__(self, name: str, parent_name: str, joints: list[str] | None = None):
        self.name = name
        self.parent_name = parent_name
        self.joints = list(joints) if joints else []


class _MockSim:
    def __init__(self, joint_qpos: dict[str, float]):
        self._joint_names = list(joint_qpos.keys())
        self._name_to_addr = {jn: i for i, jn in enumerate(self._joint_names)}
        qpos_arr = np.array([float(joint_qpos[jn]) for jn in self._joint_names], dtype=np.float64)
        self.data = SimpleNamespace(
            qpos=qpos_arr,
            qacc_warmstart=np.array([0.25, -0.5, 1.0], dtype=np.float64),
        )
        self.model = SimpleNamespace(get_joint_qpos_addr=lambda jn: self._name_to_addr[jn])
        self.forward_calls = 0

    def set_q(self, jname: str, val: float) -> None:
        self.data.qpos[self._name_to_addr[jname]] = float(val)

    def get_q(self, jname: str) -> float:
        return float(self.data.qpos[self._name_to_addr[jname]])

    def forward(self) -> None:
        self.forward_calls += 1


class _MockObjectState:
    def __init__(self, sim: _MockSim, obj: _MockArticulatedObj):
        self.object_state_type = "object"
        self.object_name = obj.name
        self._sim = sim
        self._obj = obj

    def is_open(self) -> bool:
        art = self._obj.object_properties["articulation"]
        rng = art["default_open_ranges"]
        opp = art["default_close_ranges"]
        q = self._sim.get_q(self._obj.joints[0])
        return (q < max(rng)) if (max(rng) <= min(opp)) else (q > min(rng))

    def is_close(self) -> bool:
        art = self._obj.object_properties["articulation"]
        rng = art["default_close_ranges"]
        opp = art["default_open_ranges"]
        q = self._sim.get_q(self._obj.joints[0])
        return (q > min(rng)) if (min(rng) >= max(opp)) else (q < max(rng))

    def turn_on(self) -> bool:
        rng = self._obj.object_properties["articulation"]["default_turnon_ranges"]
        q = self._sim.get_q(self._obj.joints[0])
        return q >= min(rng)

    def turn_off(self) -> bool:
        rng = self._obj.object_properties["articulation"]["default_turnoff_ranges"]
        q = self._sim.get_q(self._obj.joints[0])
        return q < max(rng)


class _MockSiteObjectState:
    def __init__(self, sim: _MockSim, site: _MockSiteObj, parent: _MockArticulatedObj):
        self.object_state_type = "site"
        self.object_name = site.name
        self.parent_name = site.parent_name
        self._sim = sim
        self._site = site
        self._parent = parent

    def is_open(self) -> bool:
        if not self._site.joints:
            return False
        art = self._parent.object_properties["articulation"]
        rng = art["default_open_ranges"]
        opp = art["default_close_ranges"]
        q = self._sim.get_q(self._site.joints[0])
        return (q < max(rng)) if (max(rng) <= min(opp)) else (q > min(rng))

    def is_close(self) -> bool:
        if not self._site.joints:
            return False
        art = self._parent.object_properties["articulation"]
        rng = art["default_close_ranges"]
        opp = art["default_open_ranges"]
        q = self._sim.get_q(self._site.joints[0])
        return (q > min(rng)) if (min(rng) >= max(opp)) else (q < max(rng))


def _make_libero_domain(
    *,
    goal_state: list[list[str]],
    initial_state: list[list[str]] | None = None,
    pred_values: dict[tuple[str, ...], bool] | None = None,
    joint_qpos: dict[str, float] | None = None,
    objects: dict[str, _MockArticulatedObj] | None = None,
    sites: dict[str, _MockSiteObj] | None = None,
):
    """Build a realistic LIBERO wrapper + BDDLBaseDomain mock mirroring installed LIBERO."""
    sim = _MockSim(joint_qpos or {})
    objs = dict(objects or {})
    site_map = dict(sites or {})
    preds = {tuple(k): bool(v) for k, v in (pred_values or {}).items()}

    states: dict[str, Any] = {}
    for oname, oobj in objs.items():
        states[oname] = _MockObjectState(sim, oobj)
    for sname, sobj in site_map.items():
        if sobj.parent_name in objs:
            states[sname] = _MockSiteObjectState(sim, sobj, objs[sobj.parent_name])

    def _eval_predicate(clause: list[str]) -> bool:
        key = tuple(tok.lower() if i == 0 else tok for i, tok in enumerate(clause))
        if key in preds:
            return bool(preds[key])
        p = key[0]
        target = key[1]
        if target in states:
            st = states[target]
            if p == "open" and hasattr(st, "is_open"):
                return bool(st.is_open())
            if p == "close" and hasattr(st, "is_close"):
                return bool(st.is_close())
            if p == "turnon" and hasattr(st, "turn_on"):
                return bool(st.turn_on())
            if p == "turnoff" and hasattr(st, "turn_off"):
                return bool(st.turn_off())
        return False

    domain = SimpleNamespace(
        sim=sim,
        parsed_problem={
            "goal_state": goal_state,
            "initial_state": list(initial_state or []),
        },
        object_states_dict=states,
        object_sites_dict=site_map,
        get_object=lambda name: objs.get(name) or site_map.get(name),
        _eval_predicate=_eval_predicate,
    )
    wrapper = SimpleNamespace(
        env=domain,
        sim=sim,
        check_success=lambda: all(_eval_predicate(c) for c in goal_state),
    )
    return wrapper, domain, sim, preds


def _wooden_cabinet_fixture() -> tuple[_MockArticulatedObj, dict[str, _MockSiteObj]]:
    cab = _MockArticulatedObj(
        "wooden_cabinet_1",
        ["top_level", "middle_level", "bottom_level"],
        {"default_open_ranges": [-0.16, -0.14], "default_close_ranges": [0.0, 0.005]},
    )
    sites = {
        "wooden_cabinet_1_top_region": _MockSiteObj("wooden_cabinet_1_top_region", "wooden_cabinet_1", ["top_level"]),
        "wooden_cabinet_1_middle_region": _MockSiteObj("wooden_cabinet_1_middle_region", "wooden_cabinet_1", ["middle_level"]),
        "wooden_cabinet_1_bottom_region": _MockSiteObj("wooden_cabinet_1_bottom_region", "wooden_cabinet_1", ["bottom_level"]),
        "wooden_cabinet_1_top_side": _MockSiteObj("wooden_cabinet_1_top_side", "wooden_cabinet_1", []),
    }
    return cab, sites


def _microwave_fixture() -> tuple[_MockArticulatedObj, dict[str, _MockSiteObj]]:
    mw = _MockArticulatedObj(
        "microwave_1",
        ["microjoint"],
        {"default_open_ranges": [-2.094, -1.3], "default_close_ranges": [-0.005, 0.0]},
    )
    sites = {
        "microwave_1_heating_region": _MockSiteObj("microwave_1_heating_region", "microwave_1", []),
        "microwave_1_top_side": _MockSiteObj("microwave_1_top_side", "microwave_1", []),
    }
    return mw, sites


def _flat_stove_fixture() -> _MockArticulatedObj:
    return _MockArticulatedObj(
        "flat_stove_1",
        ["button"],
        {"default_turnon_ranges": [0.5, 2.1], "default_turnoff_ranges": [-0.005, 0.0]},
    )


class LiberoOutcomeScoringInvariantsTests(unittest.TestCase):
    # ---------------------------------------------------- 1. Multi-goal + Loophole closure
    def test_empty_microwave_close_loophole_closed(self) -> None:
        """KITCHEN_SCENE6: slamming empty open microwave shut MUST score strictly 0.0."""
        mw, sites = _microwave_fixture()
        env, _dom, sim, preds = _make_libero_domain(
            goal_state=[
                ["In", "white_yellow_mug_1", "microwave_1_heating_region"],
                ["Close", "microwave_1"],
            ],
            initial_state=[["Open", "microwave_1"]],
            pred_values={("in", "white_yellow_mug_1", "microwave_1_heating_region"): False},
            joint_qpos={"microjoint": -1.6},
            objects={"microwave_1": mw},
            sites=sites,
        )
        spec = get_libero_task_outcome_spec(env, task_name="KITCHEN_SCENE6_put_mug_in_microwave_and_close")
        verify_zero_action_invariance(spec, env)
        verify_adversarial_push_invariance(spec, env, lambda _e: sim.set_q("microjoint", 0.0))

        # Reset with microwave open, slam it shut empty -> strictly 0.0!
        sim.set_q("microjoint", -1.6)
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        sim.set_q("microjoint", 0.0)
        rep_slam = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_slam.scoring_mode, "multi_goal_discrete")
        self.assertEqual(rep_slam.newly_satisfied_count, 0)
        self.assertEqual(rep_slam.native_process_score, 0.0)
        self.assertEqual(compute_reference_espr_partial(rep_slam.to_subgoal_summary()), 0.0)

        # Open microwave & place mug inside -> honest 1/2 partial credit
        sim.set_q("microjoint", -1.6)
        preds[("in", "white_yellow_mug_1", "microwave_1_heating_region")] = True
        rep_in = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_in.newly_satisfied_count, 1)
        self.assertEqual(rep_in.native_process_score, 50.0)
        espr_in = verify_espr_cliff_bound(rep_in)
        self.assertGreater(espr_in, 0.0)

        # Now close microwave with mug inside -> task_success=True & necessity_consistent=True
        sim.set_q("microjoint", 0.0)
        rep_ok = scorer.evaluate(env, task_success=True, valid_episode=True)
        self.assertTrue(rep_ok.necessity_consistent)
        self.assertEqual(rep_ok.native_process_score, 100.0)

    def test_empty_drawer_close_loophole_closed_and_independent_on_not_gated(self) -> None:
        """KITCHEN_SCENE4 (In+Close gated) vs KITCHEN_SCENE10 (On+Close ungated)."""
        cab, sites = _wooden_cabinet_fixture()
        # A) In(bowl, bottom_region) + Close(bottom_region): slamming empty drawer -> 0.0
        env_a, _dom_a, sim_a, preds_a = _make_libero_domain(
            goal_state=[
                ["Close", "wooden_cabinet_1_bottom_region"],
                ["In", "akita_black_bowl_1", "wooden_cabinet_1_bottom_region"],
            ],
            pred_values={("in", "akita_black_bowl_1", "wooden_cabinet_1_bottom_region"): False},
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": -0.15},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        spec_a = get_libero_task_outcome_spec(env_a, task_name="KITCHEN_SCENE4_drawer_in_and_close")
        verify_adversarial_push_invariance(spec_a, env_a, lambda _e: sim_a.set_q("bottom_level", 0.002))

        # B) Close(top_region) + On(bowl, top_side): independent order allowed!
        env_b, _dom_b, sim_b, preds_b = _make_libero_domain(
            goal_state=[
                ["Close", "wooden_cabinet_1_top_region"],
                ["On", "akita_black_bowl_1", "wooden_cabinet_1_top_side"],
            ],
            pred_values={("on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"): False},
            joint_qpos={"top_level": -0.15, "middle_level": 0.0, "bottom_level": 0.0},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        spec_b = get_libero_task_outcome_spec(env_b, task_name="KITCHEN_SCENE10_close_and_on_top")
        scorer_b = OutcomeDecompositionScorer(spec_b)
        scorer_b.on_reset(env_b)
        sim_b.set_q("top_level", 0.002)
        rep_b = scorer_b.evaluate(env_b, task_success=False, valid_episode=True)
        self.assertEqual(rep_b.newly_satisfied_count, 1)
        self.assertEqual(rep_b.native_process_score, 50.0)
        self.assertGreater(verify_espr_cliff_bound(rep_b), 0.0)

    def test_three_clause_with_initial_true_enforces_maintenance(self) -> None:
        """KITCHEN_SCENE8: 2 moka pots + stove already ON -> turning stove OFF zeroes partial credit."""
        stove = _flat_stove_fixture()
        env, _dom, sim, preds = _make_libero_domain(
            goal_state=[
                ["On", "moka_pot_1", "flat_stove_1_cook_region"],
                ["On", "moka_pot_2", "flat_stove_1_cook_region"],
                ["Turnon", "flat_stove_1"],
            ],
            pred_values={
                ("on", "moka_pot_1", "flat_stove_1_cook_region"): False,
                ("on", "moka_pot_2", "flat_stove_1_cook_region"): False,
            },
            joint_qpos={"button": 1.0},
            objects={"flat_stove_1": stove},
        )
        spec = get_libero_task_outcome_spec(env, task_name="KITCHEN_SCENE8_both_moka_pots")
        verify_zero_action_invariance(spec, env)

        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        # Place 1 pot while keeping stove ON -> 1/2 partial credit
        preds[("on", "moka_pot_1", "flat_stove_1_cook_region")] = True
        rep_ok = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_ok.initial_unsatisfied_count, 2)
        self.assertEqual(rep_ok.newly_satisfied_count, 1)
        self.assertTrue(rep_ok.all_initial_maintained)
        self.assertEqual(rep_ok.native_process_score, 50.0)

        # Accidentally turn stove OFF -> all_initial_maintained=False -> 0.0
        sim.set_q("button", -0.002)
        rep_reg = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertFalse(rep_reg.all_initial_maintained)
        self.assertEqual(rep_reg.native_process_score, 0.0)
        self.assertEqual(compute_reference_espr_partial(rep_reg.to_subgoal_summary()), 0.0)

    # ---------------------------------------- 2. Closed-container prerequisite
    def test_closed_drawer_in_prerequisite_and_reclose_autonomy(self) -> None:
        """libero_goal/open_the_top_drawer_and_put_the_bowl_inside: 2-clause prerequisite + reclose freedom."""
        cab, sites = _wooden_cabinet_fixture()
        env, _dom, sim, preds = _make_libero_domain(
            goal_state=[["In", "akita_black_bowl_1", "wooden_cabinet_1_top_region"]],
            pred_values={("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"): False},
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": 0.0},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        spec = get_libero_task_outcome_spec(env, task_name="open_the_top_drawer_and_put_the_bowl_inside")
        self.assertEqual(len(spec.goal_clauses), 2)
        verify_zero_action_invariance(spec, env)

        # Opening the WRONG drawer (middle_level) MUST score strictly 0.0!
        verify_adversarial_push_invariance(spec, env, lambda _e: sim.set_q("middle_level", -0.15))

        # Reset and open the TARGET top drawer -> honest 1/2 partial credit
        sim.set_q("middle_level", 0.0)
        sim.set_q("top_level", 0.0)
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        sim.set_q("top_level", -0.15)
        rep_open = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_open.scoring_mode, "multi_goal_discrete")
        self.assertEqual(rep_open.newly_satisfied_count, 1)
        self.assertEqual(rep_open.native_process_score, 50.0)
        self.assertGreater(verify_espr_cliff_bound(rep_open), 0.0)

        # Put bowl inside and leave drawer open -> necessity_consistent=True
        preds[("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region")] = True
        rep_solved_open = scorer.evaluate(env, task_success=True, valid_episode=True)
        self.assertTrue(rep_solved_open.necessity_consistent)

        # Voluntarily re-close the drawer after putting bowl inside -> STILL necessity_consistent=True!
        sim.set_q("top_level", 0.0)
        rep_solved_closed = scorer.evaluate(env, task_success=True, valid_episode=True)
        self.assertTrue(rep_solved_closed.necessity_consistent)
        self.assertEqual(rep_solved_closed.native_process_score, 100.0)

    def test_already_open_drawer_in_stays_atomic_binary(self) -> None:
        """When drawer already starts OPEN at reset, In(bowl, drawer) stays atomic_binary (0.0 on fail)."""
        cab, sites = _wooden_cabinet_fixture()
        env, _dom, _sim, _preds = _make_libero_domain(
            goal_state=[["In", "akita_black_bowl_1", "wooden_cabinet_1_bottom_region"]],
            pred_values={("in", "akita_black_bowl_1", "wooden_cabinet_1_bottom_region"): False},
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": -0.15},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        spec = get_libero_task_outcome_spec(env, task_name="KITCHEN_SCENE4_put_bowl_in_open_drawer")
        self.assertEqual(len(spec.goal_clauses), 1)
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        rep = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep.scoring_mode, "atomic_binary")
        self.assertEqual(rep.native_process_score, 0.0)
        self.assertEqual(compute_reference_espr_partial(rep.to_subgoal_summary()), 0.0)

    def test_closed_source_container_prerequisite(self) -> None:
        """Case 2B: On(bowl, plate) when bowl starts inside a CLOSED drawer auto-adds open prerequisite."""
        cab, sites = _wooden_cabinet_fixture()
        env, _dom, sim, preds = _make_libero_domain(
            goal_state=[["On", "akita_black_bowl_1", "plate_1"]],
            initial_state=[["In", "akita_black_bowl_1", "wooden_cabinet_1_top_region"]],
            pred_values={
                ("on", "akita_black_bowl_1", "plate_1"): False,
                ("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"): True,
            },
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": 0.0},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        spec = get_libero_task_outcome_spec(env, task_name="extract_bowl_from_closed_drawer_to_plate")
        self.assertEqual(len(spec.goal_clauses), 2)
        verify_zero_action_invariance(spec, env)

        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        sim.set_q("top_level", -0.15)
        rep_open = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_open.newly_satisfied_count, 1)
        self.assertEqual(rep_open.native_process_score, 50.0)

        # Extract bowl, place on plate, re-close drawer -> necessity_consistent=True
        preds[("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region")] = False
        preds[("on", "akita_black_bowl_1", "plate_1")] = True
        sim.set_q("top_level", 0.0)
        rep_done = scorer.evaluate(env, task_success=True, valid_episode=True)
        self.assertTrue(rep_done.necessity_consistent)

    # ---------------------------------------- 3. Single-DoF Articulation specs
    def test_single_dof_articulation_all_four_predicates_deadzone_and_switch(self) -> None:
        """Open / Close / Turnon / Turnoff respect exact thresholds, deadzone, cap, OOB, and env toggle."""
        cab, cab_sites = _wooden_cabinet_fixture()
        mw, mw_sites = _microwave_fixture()
        stove = _flat_stove_fixture()

        cases = [
            # (label, goal_state, joint_name, q_init, q_wrong, q_below_dz, q_mid, q_done, objs, sites)
            (
                "open_middle_drawer",
                [["Open", "wooden_cabinet_1_middle_region"]],
                "middle_level",
                0.0,
                0.005,
                -0.014,  # 10% < 15% deadzone
                -0.098,  # 70%
                -0.15,   # < -0.14 open
                {"wooden_cabinet_1": cab},
                cab_sites,
            ),
            (
                "open_microwave",
                [["Open", "microwave_1"]],
                "microjoint",
                0.0,
                0.01,
                -0.13,   # 10% < 15%
                -0.91,   # 70%
                -1.45,   # < -1.3 open
                {"microwave_1": mw},
                mw_sites,
            ),
            (
                "close_microwave",
                [["Close", "microwave_1"]],
                "microjoint",
                -1.6,
                -1.8,
                -1.45,   # ~9.4% < 15%
                -0.48,   # ~70%
                -0.002,  # > -0.005 close
                {"microwave_1": mw},
                mw_sites,
            ),
            (
                "turnon_stove",
                [["Turnon", "flat_stove_1"]],
                "button",
                0.0,
                -0.01,
                0.05,    # 10% < 15%
                0.35,    # 70%
                0.65,    # >= 0.5 turnon
                {"flat_stove_1": stove},
                {},
            ),
            (
                "turnoff_stove",
                [["Turnoff", "flat_stove_1"]],
                "button",
                1.2,
                1.5,
                1.08,    # 10% < 15%
                0.36,    # 70%
                -0.002,  # < 0.0 turnoff
                {"flat_stove_1": stove},
                {},
            ),
        ]

        for label, goal_state, jname, q_init, q_wrong, q_dz, q_mid, q_done, objs, sites in cases:
            with self.subTest(case=label):
                qmap = {jn: 0.0 for o in objs.values() for jn in o.joints}
                qmap[jname] = q_init
                env, _dom, sim, _preds = _make_libero_domain(
                    goal_state=goal_state,
                    joint_qpos=qmap,
                    objects=objs,
                    sites=sites,
                )
                spec = get_libero_task_outcome_spec(env, task_name=label)
                self.assertIsNotNone(spec.articulation_spec)
                verify_zero_action_invariance(spec, env)
                verify_adversarial_push_invariance(spec, env, lambda _e: sim.set_q(jname, q_wrong))

                sim.set_q(jname, q_init)
                scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=True)
                scorer.on_reset(env)

                # Below deadzone -> 0.0
                sim.set_q(jname, q_dz)
                rep_dz = scorer.evaluate(env, task_success=False, valid_episode=True)
                self.assertEqual(rep_dz.scoring_mode, "articulation_low_weight")
                self.assertEqual(rep_dz.delta_process_ratio, 0.0)
                self.assertEqual(compute_reference_espr_partial(rep_dz.to_subgoal_summary()), 0.0)

                # Meaningful partial progress -> bounded low-weight E-SPR (<= 0.035)
                sim.set_q(jname, q_mid)
                rep_mid = scorer.evaluate(env, task_success=False, valid_episode=True)
                espr_mid = verify_espr_cliff_bound(rep_mid, max_allowed_partial=0.035)
                self.assertGreater(espr_mid, 0.0)
                self.assertEqual(rep_mid.total_clauses, 0)
                self.assertEqual(rep_mid.initial_unsatisfied_count, 0)

                # Workspace OOB zeroes articulation partial credit
                rep_oob = scorer.evaluate(env, task_success=False, valid_episode=False)
                self.assertEqual(rep_oob.delta_process_ratio, 0.0)
                self.assertEqual(compute_reference_espr_partial(rep_oob.to_subgoal_summary()), 0.0)

                # Env toggle OFF -> strict atomic 0.0
                with patch.dict(os.environ, {ARTICULATION_PROGRESS_ENV_VAR: "0"}):
                    sim.set_q(jname, q_init)
                    sc_off = OutcomeDecompositionScorer(spec)
                    sc_off.on_reset(env)
                    sim.set_q(jname, q_mid)
                    rep_off = sc_off.evaluate(env, task_success=False, valid_episode=True)
                    self.assertEqual(rep_off.scoring_mode, "articulation_disabled_atomic")
                    self.assertEqual(compute_reference_espr_partial(rep_off.to_subgoal_summary()), 0.0)

                # Full completion -> task_success=True, necessity_consistent=True
                sim.set_q(jname, q_init)
                env_done, _d2, sim_done, _p2 = _make_libero_domain(
                    goal_state=goal_state,
                    joint_qpos={**qmap, jname: q_done},
                    objects=objs,
                    sites=sites,
                )
                verify_necessity_invariant(spec, env, env_done)

    # ---------------------------------------------------- 4. Atomic binary tasks
    def test_atomic_pick_place_and_push_remain_strict_binary(self) -> None:
        """Single-clause On/In pick-place or push tasks score strictly 0.0 on failure (zero guidance)."""
        for label, goal_state in (
            ("put_bowl_on_plate", [["On", "akita_black_bowl_1", "plate_1"]]),
            ("put_soup_in_basket", [["In", "alphabet_soup_1", "basket_1_contain_region"]]),
            ("push_plate_to_stove_front", [["On", "plate_1", "main_table_stove_front_region"]]),
        ):
            with self.subTest(task=label):
                key = tuple(t.lower() if i == 0 else t for i, t in enumerate(goal_state[0]))
                env, _dom, _sim, preds = _make_libero_domain(
                    goal_state=goal_state,
                    pred_values={key: False},
                )
                spec = get_libero_task_outcome_spec(env, task_name=label)
                self.assertEqual(len(spec.goal_clauses), 1)
                self.assertIsNone(spec.articulation_spec)
                verify_zero_action_invariance(spec, env)

                scorer = OutcomeDecompositionScorer(spec)
                scorer.on_reset(env)
                rep_fail = scorer.evaluate(env, task_success=False, valid_episode=True)
                self.assertEqual(rep_fail.scoring_mode, "atomic_binary")
                self.assertEqual(rep_fail.native_process_score, 0.0)
                self.assertEqual(compute_reference_espr_partial(rep_fail.to_subgoal_summary()), 0.0)

                preds[key] = True
                rep_ok = scorer.evaluate(env, task_success=True, valid_episode=True)
                self.assertTrue(rep_ok.necessity_consistent)
                self.assertEqual(rep_ok.native_process_score, 100.0)

    # ----------------------------------------- 5. LiberoProgressTracker & warmstart
    def test_libero_progress_tracker_warmstart_and_malformed_fallback(self) -> None:
        cab, sites = _wooden_cabinet_fixture()
        env, dom, sim, _preds = _make_libero_domain(
            goal_state=[["Open", "wooden_cabinet_1_middle_region"]],
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": 0.0},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        orig_ws = sim.data.qacc_warmstart.copy()

        def _clobbering_forward() -> None:
            sim.forward_calls += 1
            sim.data.qacc_warmstart[:] = -777.0

        sim.forward = _clobbering_forward

        tracker = LiberoProgressTracker("open_middle_drawer")
        init_mask = tracker.on_reset(env)
        self.assertEqual(init_mask, [False])
        np.testing.assert_array_equal(sim.data.qacc_warmstart, orig_ws)

        sim.set_q("middle_level", -0.098)
        ev = tracker.evaluate(env, task_success=False, workspace_bounds_ok=True)
        np.testing.assert_array_equal(sim.data.qacc_warmstart, orig_ws)
        self.assertEqual(ev["subgoal_summary"]["scoring_mode"], "articulation_low_weight")
        self.assertGreater(compute_reference_espr_partial(ev["subgoal_summary"]), 0.0)

        # Malformed BDDL mutation falls back safely without crashing
        dom.parsed_problem = {"goal_state": [["not", ["open", "wooden_cabinet_1_middle_region"]]]}
        self.assertEqual(tracker.current_clause_mask(env), [])
        ev_bad = tracker.evaluate(env, task_success=False, workspace_bounds_ok=True)
        self.assertEqual(ev_bad["subgoal_summary"]["total_clauses"], 0)
        self.assertEqual(ev_bad["subgoal_summary"]["scoring_mode"], "malformed_bddl_fallback")

    # ---------------------------------- 6. Cross-repo rewards.py + Gate 0B purity
    def test_embodied_rl_rewards_parity_for_libero_articulation_and_prereq(self) -> None:
        rewards_path = Path(__file__).resolve().parents[2] / "embodied-rl" / "eai" / "harness" / "rewards.py"
        if not rewards_path.is_file():
            self.skipTest(f"embodied-rl rewards.py not found at {rewards_path}")
        spec_mod = importlib.util.spec_from_file_location("_eai_rewards_libero_parity", rewards_path)
        assert spec_mod is not None and spec_mod.loader is not None
        rewards_mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(rewards_mod)

        # Articulation task partial credit matches reference formula verbatim
        stove = _flat_stove_fixture()
        env, _dom, sim, _preds = _make_libero_domain(
            goal_state=[["Turnon", "flat_stove_1"]],
            joint_qpos={"button": 0.0},
            objects={"flat_stove_1": stove},
        )
        t_spec = get_libero_task_outcome_spec(env, task_name="turn_on_the_stove")
        scorer = OutcomeDecompositionScorer(t_spec, enable_articulation_progress=True)
        scorer.on_reset(env)
        sim.set_q("button", 0.35)
        rep = scorer.evaluate(env, task_success=False, valid_episode=True)
        r_actual = rewards_mod.compute_espr_partial_reward(rep.to_subgoal_summary())
        r_ref = compute_reference_espr_partial(rep.to_subgoal_summary())
        self.assertAlmostEqual(r_actual, r_ref, places=10)
        self.assertGreater(r_actual, 0.0)
        self.assertLessEqual(r_actual, 0.035)

    def test_gate0b_import_purity(self) -> None:
        """specs/libero.py and backends/libero/progress.py must import with stdlib + NumPy only."""
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import ni_rua.robot.scoring.specs.libero as s; "
                    "import ni_rua.robot.backends.libero.progress as p; "
                    "assert hasattr(s, 'get_libero_task_outcome_spec'); "
                    "assert hasattr(p, 'LiberoProgressTracker')"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Gate 0B import failed:\n{proc.stderr}")

    # ------------------------- 7. Hardening invariants (multi-joint, _side, fail-closed, vis_site, -S)
    def test_multi_joint_object_state_falls_back_to_atomic_binary(self) -> None:
        """Multi-joint ObjectState goals like (Close/Open wooden_cabinet_1) must fall back to atomic_binary."""
        cab, sites = _wooden_cabinet_fixture()
        for label, goal_state, init_q, partial_q in (
            (
                "close_whole_cabinet",
                [["Close", "wooden_cabinet_1"]],
                {"top_level": -0.15, "middle_level": -0.15, "bottom_level": -0.15},
                ("top_level", 0.002),
            ),
            (
                "open_whole_cabinet",
                [["Open", "wooden_cabinet_1"]],
                {"top_level": 0.0, "middle_level": 0.0, "bottom_level": 0.0},
                ("top_level", -0.10),
            ),
        ):
            with self.subTest(case=label):
                env, _dom, sim, _preds = _make_libero_domain(
                    goal_state=goal_state,
                    joint_qpos=init_q,
                    objects={"wooden_cabinet_1": cab},
                    sites=sites,
                )
                spec = get_libero_task_outcome_spec(env, task_name=label)
                self.assertIsNone(spec.articulation_spec)
                self.assertEqual(len(spec.goal_clauses), 1)
                scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=True)
                scorer.on_reset(env)
                sim.set_q(partial_q[0], partial_q[1])
                rep = scorer.evaluate(env, task_success=False, valid_episode=True)
                self.assertEqual(rep.scoring_mode, "atomic_binary")
                self.assertEqual(rep.native_process_score, 0.0)
                self.assertEqual(compute_reference_espr_partial(rep.to_subgoal_summary()), 0.0)

    def test_free_joint_7dof_qpos_slice_rejected_to_atomic_binary(self) -> None:
        """7-DoF free-joint qpos slices (0, 7) must be rejected and fall back to atomic_binary."""
        box = _MockArticulatedObj(
            "free_box_1",
            ["free_joint"],
            {"default_open_ranges": [-1.5, -1.0], "default_close_ranges": [-0.01, 0.0]},
        )
        env, dom, sim, _preds = _make_libero_domain(
            goal_state=[["Open", "free_box_1"]],
            joint_qpos={"free_joint": 0.0},
            objects={"free_box_1": box},
        )
        sim.data.qpos = np.zeros(7, dtype=np.float64)
        sim.model.get_joint_qpos_addr = lambda _jn: (0, 7)

        spec = get_libero_task_outcome_spec(env, task_name="open_free_box_7dof")
        self.assertIsNone(spec.articulation_spec)
        scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=True)
        scorer.on_reset(env)
        sim.data.qpos[0] = -0.8
        rep = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep.scoring_mode, "atomic_binary")
        self.assertEqual(rep.native_process_score, 0.0)
        self.assertEqual(compute_reference_espr_partial(rep.to_subgoal_summary()), 0.0)

        # Sanity check: a genuine 1-DoF (0, 1) slice IS still accepted.
        sim.data.qpos[0] = 0.0
        sim.model.get_joint_qpos_addr = lambda _jn: (0, 1)
        spec_1dof = get_libero_task_outcome_spec(env, task_name="open_box_1dof_tuple")
        self.assertIsNotNone(spec_1dof.articulation_spec)

    def test_microwave_exterior_top_side_not_container_door_and_not_gated(self) -> None:
        """microwave_1_top_side must neither resolve as container door nor trigger In+Close gating."""
        mw, sites = _microwave_fixture()

        # 1. Direct handle & region ownership checks
        env_closed, dom_closed, _sim_c, _preds_c = _make_libero_domain(
            goal_state=[["In", "akita_black_bowl_1", "microwave_1_top_side"]],
            pred_values={("in", "akita_black_bowl_1", "microwave_1_top_side"): False},
            joint_qpos={"microjoint": 0.0},
            objects={"microwave_1": mw},
            sites=sites,
        )
        self.assertIsNone(_resolve_articulated_handle(dom_closed, "microwave_1_top_side"))
        self.assertFalse(_region_belongs_to_container(dom_closed, "microwave_1_top_side", "microwave_1"))
        self.assertIsNotNone(_resolve_articulated_handle(dom_closed, "microwave_1_heating_region"))
        self.assertTrue(_region_belongs_to_container(dom_closed, "microwave_1_heating_region", "microwave_1"))

        # Case 2A must NOT treat exterior microwave_1_top_side as a closed container interior
        spec_top = get_libero_task_outcome_spec(env_closed, task_name="in_microwave_top_side")
        self.assertEqual(len(spec_top.goal_clauses), 1)
        scorer_top = OutcomeDecompositionScorer(spec_top)
        scorer_top.on_reset(env_closed)
        rep_top = scorer_top.evaluate(env_closed, task_success=False, valid_episode=True)
        self.assertEqual(rep_top.scoring_mode, "atomic_binary")

        # 2. Multi-goal Close(microwave_1) + In(bowl, microwave_1_top_side) must NOT gate Close
        env_open, _dom_o, sim_o, _preds_o = _make_libero_domain(
            goal_state=[
                ["Close", "microwave_1"],
                ["In", "akita_black_bowl_1", "microwave_1_top_side"],
            ],
            pred_values={("in", "akita_black_bowl_1", "microwave_1_top_side"): False},
            joint_qpos={"microjoint": -1.6},
            objects={"microwave_1": mw},
            sites=sites,
        )
        spec_multi = get_libero_task_outcome_spec(env_open, task_name="close_mw_and_in_top_side")
        clause_names = [c.name for c in spec_multi.goal_clauses]
        self.assertIn("close:microwave_1", clause_names)
        self.assertNotIn("close:microwave_1[gated_on_in]", clause_names)

        scorer_m = OutcomeDecompositionScorer(spec_multi)
        scorer_m.on_reset(env_open)
        sim_o.set_q("microjoint", 0.0)
        rep_m = scorer_m.evaluate(env_open, task_success=False, valid_episode=True)
        self.assertEqual(rep_m.newly_satisfied_count, 1)
        self.assertEqual(rep_m.native_process_score, 50.0)

    def test_case2b_prereq_fails_closed_when_eval_predicate_returns_none(self) -> None:
        """Case 2B prerequisite must fail closed (False) when _eval_domain_predicate returns None."""
        cab, sites = _wooden_cabinet_fixture()
        env, dom, _sim, _preds = _make_libero_domain(
            goal_state=[["On", "akita_black_bowl_1", "plate_1"]],
            initial_state=[["In", "akita_black_bowl_1", "wooden_cabinet_1_top_region"]],
            pred_values={
                ("on", "akita_black_bowl_1", "plate_1"): False,
                ("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"): True,
            },
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": 0.0},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        spec = get_libero_task_outcome_spec(env, task_name="case2b_fail_closed")
        self.assertEqual(len(spec.goal_clauses), 2)
        self.assertEqual(spec.goal_clauses[0].name, "prerequisite_open_source:wooden_cabinet_1_top_region")

        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)

        # Simulate predicate evaluation returning None (or raising) while drawer stays closed
        dom._eval_predicate = lambda _clause: None
        self.assertFalse(spec.goal_clauses[0].check_fn(env))
        rep_none = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(rep_none.newly_satisfied_count, 0)
        self.assertEqual(rep_none.native_process_score, 0.0)
        self.assertEqual(compute_reference_espr_partial(rep_none.to_subgoal_summary()), 0.0)

        def _raising_eval(_clause: list[str]) -> bool:
            raise RuntimeError("predicate unavailable")

        dom._eval_predicate = _raising_eval
        self.assertFalse(spec.goal_clauses[0].check_fn(env))

    def test_flat_stove_turnoff_preserves_vis_site_names(self) -> None:
        """Observer polling of Turnoff/Turnon must leave FlatStove vis_site_names['burner'] untouched."""
        stove = _flat_stove_fixture()
        orig_vis = {"burner": ("flat_stove_1_burner", False)}
        stove.object_properties["vis_site_names"] = dict(orig_vis)
        vis_dict_ref = stove.object_properties["vis_site_names"]

        env, dom, sim, _preds = _make_libero_domain(
            goal_state=[["Turnoff", "flat_stove_1"]],
            joint_qpos={"button": 0.2},  # OFF zone [0.0, 0.5) where upstream turn_off mutates burner=True
            objects={"flat_stove_1": stove},
        )
        stove_state = dom.object_states_dict["flat_stove_1"]

        def _mutating_turn_off() -> bool:
            q = sim.get_q("button")
            if q < 0.0:
                stove.object_properties["vis_site_names"]["burner"] = ("flat_stove_1_burner", False)
                return True
            # Mirrors upstream LIBERO FlatStove.turn_off side effect for q >= 0.0
            stove.object_properties["vis_site_names"]["burner"] = ("flat_stove_1_burner", True)
            return False

        stove_state.turn_off = _mutating_turn_off

        # Direct predicate evaluation must restore vis_site_names in-place
        val_off_zone = _eval_domain_predicate(env, ("Turnoff", "flat_stove_1"))
        self.assertFalse(val_off_zone)
        self.assertIs(stove.object_properties["vis_site_names"], vis_dict_ref)
        self.assertEqual(stove.object_properties["vis_site_names"], orig_vis)

        # Full spec build + scorer reset + evaluate must also leave vis_site_names unchanged
        spec = get_libero_task_outcome_spec(env, task_name="turnoff_flat_stove_no_side_effect")
        scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=True)
        scorer.on_reset(env)
        sim.set_q("button", 0.1)
        _ = scorer.evaluate(env, task_success=False, valid_episode=True)
        self.assertEqual(stove.object_properties["vis_site_names"], orig_vis)

        # LiberoProgressTracker on_reset / current_clause_mask / evaluate must also leave vis_site_names unchanged
        sim.set_q("button", 0.25)
        tracker = LiberoProgressTracker("turnoff_flat_stove_no_side_effect", enable_articulation_progress=True)
        self.assertEqual(tracker.on_reset(env), [False])
        self.assertIs(stove.object_properties["vis_site_names"], vis_dict_ref)
        self.assertEqual(stove.object_properties["vis_site_names"], orig_vis)
        self.assertEqual(tracker.current_clause_mask(env), [False])
        self.assertEqual(stove.object_properties["vis_site_names"], orig_vis)
        _ = tracker.evaluate(env, task_success=False, workspace_bounds_ok=True)
        self.assertEqual(stove.object_properties["vis_site_names"], orig_vis)

        # Turning off past threshold returns True and still preserves original snapshot
        sim.set_q("button", -0.002)
        stove.object_properties["vis_site_names"]["burner"] = ("flat_stove_1_burner", True)
        val_done = _eval_domain_predicate(env, ("Turnoff", "flat_stove_1"))
        self.assertTrue(val_done)
        self.assertEqual(
            stove.object_properties["vis_site_names"]["burner"],
            ("flat_stove_1_burner", True),
        )

    def test_gate0b_specs_libero_pure_stdlib_python_S(self) -> None:
        """ni_rua.robot.scoring.specs.libero must import cleanly under `python3 -S` (pure stdlib, no numpy)."""
        repo_root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root)
        proc = subprocess.run(
            [
                sys.executable,
                "-S",
                "-c",
                (
                    "import sys; "
                    "import ni_rua.robot.scoring.specs as specs_pkg; "
                    "import ni_rua.robot.scoring.specs.libero as s; "
                    "from ni_rua.robot.scoring.specs import ("
                    "MALFORMED_BDDL_NOTE, extract_bddl_clauses, "
                    "get_libero_task_outcome_spec, unwrap_libero_domain"
                    "); "
                    "assert get_libero_task_outcome_spec is s.get_libero_task_outcome_spec; "
                    "assert 'numpy' not in sys.modules, f'numpy loaded: {sys.modules.get(\"numpy\")}'; "
                    "assert 'ni_rua.robot.scoring.specs.robotwin' not in sys.modules; "
                    "assert set(specs_pkg.__all__) >= {"
                    "'ARTICULATION_TASKS', 'COMPOSITIONAL_MULTI_GOAL_TASKS', "
                    "'MALFORMED_BDDL_NOTE', 'STATE_PREREQUISITE_BASKET_TASKS', "
                    "'extract_bddl_clauses', 'get_libero_task_outcome_spec', "
                    "'get_robotwin_task_outcome_spec', 'unwrap_libero_domain'"
                    "}"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"python3 -S pure-stdlib import failed:\n{proc.stderr}")

        # Verify lazy robotwin exports remain 100% intact in normal interpreter
        import ni_rua.robot.scoring.specs as specs_pkg

        for export_name in specs_pkg.__all__:
            self.assertTrue(hasattr(specs_pkg, export_name), f"Missing lazy export: {export_name}")



# ------------------------------------------------ 7. Observer-only shadow process telemetry
class _ContactSim:
    """Minimal MuJoCo-like sim exposing only what the telemetry probe reads (bodies, contacts, qvel, sites)."""

    #            0       1        2                     3            4          5                  6               7
    BODIES = ["world", "table", "akita_black_bowl_1_main", "bowl_rim", "plate_1_main", "gripper0_leftfinger",
              "robot0_link7", "wooden_cabinet_1_main"]
    PARENT = [0, 0, 0, 2, 0, 6, 0, 0]

    def __init__(self) -> None:
        names = list(self.BODIES)
        self.model = SimpleNamespace(
            nbody=len(names),
            body_parentid=list(self.PARENT),
            body_id2name=lambda bid: names[bid],
            geom_bodyid=list(range(len(names))),  # geom i belongs to body i
            get_joint_qvel_addr=lambda _j: (0, 6),
        )
        self.data = SimpleNamespace(
            ncon=0,
            contact=[],
            qvel=np.zeros(6),
            body_xpos=np.zeros((len(names), 3)),
            body_xquat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (len(names), 1)),
            get_site_xpos=lambda _n: np.array([0.0, 0.3, 1.0]),
            get_site_xmat=lambda _n: np.eye(3),
        )
        self.data.body_xpos[2] = [0.0, 0.0, 0.90]
        self.data.body_xpos[4] = [0.1, 0.0, 0.90]
        self.forward_calls = 0

    def set_contacts(self, *body_pairs: tuple[int, int]) -> None:
        self.data.contact = [SimpleNamespace(geom1=a, geom2=b) for a, b in body_pairs]
        self.data.ncon = len(self.data.contact)

    def forward(self) -> None:
        self.forward_calls += 1


def _make_telemetry_env(goal: list[str], *, preds: dict[tuple[str, ...], bool] | None = None,
                        initial_state: list[list[str]] | None = None):
    sim = _ContactSim()
    pv = dict(preds or {})
    domain = SimpleNamespace(
        sim=sim,
        parsed_problem={"goal_state": [goal], "initial_state": list(initial_state or [])},
        object_states_dict={},
        object_sites_dict={
            "wooden_cabinet_1_top_side": SimpleNamespace(parent_name="wooden_cabinet_1", size=[0.1, 0.1, 0.01]),
            "main_table_stove_front_region": SimpleNamespace(parent_name="main_table", size=[0.1, 0.1, 0.01]),
        },
        objects_dict={
            "akita_black_bowl_1": SimpleNamespace(joints=["bowl_joint"]),
            "plate_1": SimpleNamespace(joints=["plate_joint"]),
        },
        obj_body_id={"akita_black_bowl_1": 2, "plate_1": 4, "wooden_cabinet_1": 7},
        get_object=lambda _n: None,
        _eval_predicate=lambda clause: bool(pv.get(tuple(t.lower() if i == 0 else t for i, t in enumerate(clause)), False)),
    )
    env = SimpleNamespace(env=domain, sim=sim)
    return env, domain, sim, pv


class LiberoProcessTelemetryTests(unittest.TestCase):
    """Shadow ``process_telemetry`` is observer-only: recorded, never scored, never fatal."""

    GOAL = ["On", "akita_black_bowl_1", "plate_1"]
    ON_PLATE = ("on", "akita_black_bowl_1", "plate_1")

    def _reset(self, goal=None, **kw):
        env, dom, sim, pv = _make_telemetry_env(goal or self.GOAL, **kw)
        sim.set_contacts((2, 1))  # bowl rests on table at reset
        tracker = LiberoProgressTracker(task_name="tel")
        tracker.on_reset(env, task_name="tel")
        return env, dom, sim, pv, tracker

    def test_reset_state_is_applicable_and_never_near_miss(self) -> None:
        env, _d, _s, _p, tracker = self._reset(initial_state=[["On", "akita_black_bowl_1", "main_table_bowl_region"]])
        summary = tracker.evaluate(env, task_success=False)["subgoal_summary"]
        tel = summary["process_telemetry"]
        self.assertEqual(tel["version"], "proc_tel.v1")
        self.assertTrue(tel["applicable"])
        self.assertEqual(tel["goal_entity"], "plate_1")
        self.assertEqual(tel["init_support_entities"], ["table"])
        self.assertFalse(tel["C_near_miss"])
        self.assertEqual(tel["shadow_partial"], 0.0)
        self.assertEqual(summary["scoring_mode"], "atomic_binary")
        self.assertEqual(compute_reference_espr_partial(summary), 0.0)

    def test_near_miss_requires_exclusive_static_unheld_goal_support(self) -> None:
        env, _d, sim, _p, tracker = self._reset()
        sim.set_contacts((2, 4), (3, 4))  # bowl body + child geom rest only on plate
        tel = tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]
        self.assertTrue(tel["C_near_miss"])
        self.assertEqual(tel["shadow_partial"], 0.025)
        self.assertEqual(tel["obj_contacts"], ["plate_1"])
        self.assertEqual(tel["robot_contact"], "none")

        cases = {
            "exclusive_support": ((2, 4), (2, 1)),  # also touches table
            "no_robot_contact": ((2, 4), (5, 2)),  # gripper still touching
            "goal_contact": ((2, 1),),
        }
        for cond, pairs in cases.items():
            with self.subTest(cond=cond):
                sim.set_contacts(*pairs)
                tel = tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]
                self.assertFalse(tel["C_near_miss"])
                self.assertFalse(tel["C_conditions"][cond])
                self.assertEqual(tel["shadow_partial"], 0.0)
        sim.set_contacts((2, 4), (6, 2))
        tel = tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]
        self.assertEqual(tel["robot_contact"], "arm")
        self.assertFalse(tel["C_near_miss"])

        sim.set_contacts((2, 4))
        sim.data.qvel[:3] = [0.05, 0.0, 0.0]  # still sliding at evaluation (no terminal settle)
        tel = tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]
        self.assertFalse(tel["C_conditions"]["static"])
        self.assertFalse(tel["C_near_miss"])

    def test_official_goal_or_success_is_never_near_miss(self) -> None:
        env, _d, sim, pv, tracker = self._reset()
        sim.set_contacts((2, 4))
        pv[self.ON_PLATE] = True
        tel = tracker.evaluate(env, task_success=True)["subgoal_summary"]["process_telemetry"]
        self.assertTrue(tel["official_goal"])
        self.assertFalse(tel["C_near_miss"])
        self.assertEqual(tel["shadow_partial"], 0.0)

    def test_site_goal_keeps_official_height_band(self) -> None:
        goal = ["On", "akita_black_bowl_1", "wooden_cabinet_1_top_side"]
        env, _d, sim, _p, tracker = self._reset(goal=goal)
        sim.set_contacts((2, 7))
        sim.data.body_xpos[2] = [0.0, 0.3, 1.05]  # dz=0.05 inside (size_z-0.005, size_z+0.10)
        self.assertTrue(tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]["C_near_miss"])
        sim.data.body_xpos[2] = [0.0, 0.3, 0.80]  # inside an (open) drawer below the top surface
        tel = tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]
        self.assertFalse(tel["C_conditions"]["z_band"])
        self.assertFalse(tel["C_near_miss"])

    def test_trajectory_samples_record_lift_and_near_miss_events(self) -> None:
        env, _d, sim, _p, tracker = self._reset()
        sim.set_contacts((2, 5))  # gripper only, lifted 5 cm
        sim.data.body_xpos[2] = [0.0, 0.0, 0.95]
        tracker.sample_process_telemetry(env, step=8)
        sim.set_contacts((2, 4))  # released onto plate, off-centre
        sim.data.body_xpos[2] = [0.12, 0.0, 0.91]
        tracker.sample_process_telemetry(env, step=12)
        sim.set_contacts((2, 4), (2, 1))  # nudged so it also touches the table
        tracker.sample_process_telemetry(env, step=16)
        tel = tracker.evaluate(env, task_success=False,
                               telemetry_context={"terminal_reason": "native_step_limit", "settle_applied": False,
                                                  "native_action_count": 1000})["subgoal_summary"]["process_telemetry"]
        self.assertTrue(tel["D_ever_lifted"])
        self.assertEqual(tel["D_first_lift_step"], 8)
        self.assertAlmostEqual(tel["D_max_lift_m"], 0.05, places=5)
        self.assertTrue(tel["C_ever_true"])
        self.assertEqual(tel["C_first_true_step"], 12)
        self.assertEqual(tel["C_true_steps_frac_after_first"], 0.5)
        self.assertEqual(tel["B2_first_true_step"], 12)
        self.assertEqual(tel["n_samples"], 3)
        self.assertEqual(tel["terminal_reason"], "native_step_limit")
        self.assertFalse(tel["settle_applied"])
        self.assertFalse(tel["C_near_miss"])  # terminal state also touches the table

    def test_out_of_scope_tasks_report_not_applicable(self) -> None:
        cab, sites = _wooden_cabinet_fixture()
        env_art, _dom, _sim, _p = _make_libero_domain(
            goal_state=[["Open", "wooden_cabinet_1_top_region"]],
            joint_qpos={"top_level": 0.0, "middle_level": 0.0, "bottom_level": 0.0},
            objects={"wooden_cabinet_1": cab},
            sites=sites,
        )
        env_multi, _dm, _sm, _pm = _make_libero_domain(
            goal_state=[["On", "a_1", "b_1"], ["On", "c_1", "d_1"]],
        )
        env_table, *_ = _make_telemetry_env(["On", "plate_1", "main_table_stove_front_region"])
        env_turnon, *_ = _make_telemetry_env(["Turnon", "plate_1"])
        env_static_goal, *_ = _make_telemetry_env(["On", "akita_black_bowl_1", "akita_black_bowl_1"])
        expected = {
            "articulation": (env_art, "not_atomic_single_clause"),
            "multi": (env_multi, "not_atomic_single_clause"),
            "table_region_goal": (env_table, "goal_entity_unresolved"),
            "unary_predicate": (env_turnon, "predicate:turnon"),
            "degenerate_goal": (env_static_goal, "goal_entity_unresolved"),
        }
        for label, (env, reason) in expected.items():
            with self.subTest(label=label):
                tracker = LiberoProgressTracker(task_name=label)
                tracker.on_reset(env, task_name=label)
                tracker.sample_process_telemetry(env, step=4)
                tel = tracker.evaluate(env, task_success=False)["subgoal_summary"]["process_telemetry"]
                self.assertEqual(tel, {"version": "proc_tel.v1", "applicable": False, "reason": reason})

        tracker = LiberoProgressTracker(task_name="bad")
        env_bad, *_ = _make_libero_domain(goal_state=[])
        tracker.on_reset(env_bad, task_name="bad")
        tel = tracker.evaluate(env_bad, task_success=False)["subgoal_summary"]["process_telemetry"]
        self.assertEqual(tel["reason"], "malformed_bddl")
        self.assertFalse(tel["applicable"])

    def test_telemetry_failures_never_change_scores(self) -> None:
        env, _d, sim, _p, _t = self._reset()
        sim.set_contacts((2, 4))
        with patch.dict(os.environ, {"NI_RUA_PROCESS_TELEMETRY": "0"}):
            off = LiberoProgressTracker(task_name="tel")
            off.on_reset(env, task_name="tel")
            off.sample_process_telemetry(env, step=4)
            ev_off = off.evaluate(env, task_success=False)
        self.assertEqual(ev_off["subgoal_summary"]["process_telemetry"],
                         {"version": "proc_tel.v1", "applicable": False, "reason": "disabled"})
        baseline = {k: v for k, v in ev_off["subgoal_summary"].items() if k != "process_telemetry"}

        from ni_rua.robot.scoring.specs import libero_telemetry as lt

        for hook in ("on_reset", "sample", "finalize"):
            with self.subTest(hook=hook):
                tracker = LiberoProgressTracker(task_name="tel")
                with patch.object(lt.LiberoNearMissTelemetry, hook, side_effect=ZeroDivisionError("boom")):
                    tracker.on_reset(env, task_name="tel")
                    tracker.sample_process_telemetry(env, step=4)
                    ev = tracker.evaluate(env, task_success=False)
                tel = ev["subgoal_summary"]["process_telemetry"]
                self.assertEqual(tel, {"version": "proc_tel.v1", "applicable": False, "error": "ZeroDivisionError"})
                self.assertEqual({k: v for k, v in ev["subgoal_summary"].items() if k != "process_telemetry"}, baseline)
                self.assertEqual(ev["native_process_score"], ev_off["native_process_score"])
                self.assertEqual(ev["final_clause_mask"], ev_off["final_clause_mask"])

        from ni_rua.robot.scoring.specs import libero as libero_specs

        with patch.object(libero_specs, "build_libero_process_telemetry", side_effect=KeyError("x")):
            spec = get_libero_task_outcome_spec(env, task_name="tel")
        self.assertEqual(len(spec.goal_clauses), 1)
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(env)
        self.assertEqual(scorer.evaluate(env, task_success=False).process_telemetry["error"], "KeyError")

    def test_probe_is_read_only_and_never_a_goal_clause(self) -> None:
        env, _d, sim, _p, tracker = self._reset()
        self.assertEqual([c.name for c in tracker.spec.goal_clauses], ["on:akita_black_bowl_1:plate_1"])
        before_forward = sim.forward_calls
        for k in range(1, 6):
            tracker.sample_process_telemetry(env, step=4 * k)
        self.assertEqual(sim.forward_calls, before_forward)
        report = tracker.evaluate(env, task_success=False)["report"]
        self.assertEqual(report.clause_bits, "0")
        self.assertEqual(report.scoring_mode, "atomic_binary")

    def test_specs_without_probe_emit_no_telemetry_key(self) -> None:
        spec = TaskOutcomeSpec(task_name="robotwin_like", goal_clauses=(OutcomeClause("c", lambda _e: False),))
        scorer = OutcomeDecompositionScorer(spec)
        scorer.on_reset(object())
        self.assertNotIn("process_telemetry", scorer.evaluate(object(), task_success=False).to_subgoal_summary())

if __name__ == "__main__":
    unittest.main()
