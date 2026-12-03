"""Verbatim-aligned RoboTwin 2.0 task outcome decomposition specifications.

Every goal clause, tolerance, and maintenance guard is extracted directly from
official ``RoboTwin/envs/<task>.py::check_success()`` to guarantee 100% necessity
consistency (``check_success() == True => all goal_clauses == True``) and zero
reward-hacking heuristics.

Coverage (50 RoboTwin 2.0 tasks):
- 12 Compositional Multi-Goal Tasks:
  ``stack_blocks_three``, ``stack_bowls_three``, ``blocks_ranking_rgb``,
  ``blocks_ranking_size``, ``place_burger_fries``, ``place_cans_plasticbox``,
  ``place_dual_shoes``, ``pick_dual_bottles``, ``pick_diverse_bottles``,
  ``put_bottles_dustbin``, ``place_bread_basket`` (when ``len(env.bread) >= 2``),
  ``dump_bin_bigbin``.
- 2 State-Prerequisite Basket Tasks:
  ``place_can_basket``, ``place_object_basket``.
- 3 Low-Weight Single-DoF Articulation Tasks:
  ``open_microwave``, ``open_laptop``, ``turn_switch``.
- Remaining 33 Atomic Tasks: clean binary 0/1 fallback.

Pure Python 3.10+ stdlib + NumPy (Gate 0B compliant).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import (
    ArticulationProgressSpec,
    MaintenanceGuard,
    OutcomeClause,
    TaskOutcomeSpec,
)

COMPOSITIONAL_MULTI_GOAL_TASKS: frozenset[str] = frozenset(
    {
        "stack_blocks_three",
        "stack_bowls_three",
        "blocks_ranking_rgb",
        "blocks_ranking_size",
        "place_burger_fries",
        "place_cans_plasticbox",
        "place_dual_shoes",
        "pick_dual_bottles",
        "pick_diverse_bottles",
        "put_bottles_dustbin",
        "place_bread_basket",
        "dump_bin_bigbin",
    }
)

STATE_PREREQUISITE_BASKET_TASKS: frozenset[str] = frozenset(
    {
        "place_can_basket",
        "place_object_basket",
    }
)

ARTICULATION_TASKS: frozenset[str] = frozenset(
    {
        "open_microwave",
        "open_laptop",
        "turn_switch",
    }
)


# ------------------------------------------------------------------ helpers --
def _pose_p(actor: Any) -> np.ndarray:
    return np.asarray(actor.get_pose().p, dtype=np.float64).reshape(3)


def _pose_q(actor: Any) -> np.ndarray:
    q = np.asarray(actor.get_pose().q, dtype=np.float64).reshape(4).copy()
    if q[0] < 0.0:
        q = -q
    return q


def _functional_point_xyz(actor: Any, idx: int, *, mode: str | None = None) -> np.ndarray:
    res = actor.get_functional_point(idx, mode) if mode is not None else actor.get_functional_point(idx)
    if hasattr(res, "p"):
        res = res.p
    return np.asarray(res, dtype=np.float64).reshape(-1)[:3]


def _grippers_open(env: Any) -> bool:
    """Match official ``self.is_left_gripper_open() and self.is_right_gripper_open()`` (or ``self.robot.*``)."""
    left_fn = getattr(env, "is_left_gripper_open", None)
    right_fn = getattr(env, "is_right_gripper_open", None)
    if not callable(left_fn) or not callable(right_fn):
        robot = getattr(env, "robot", None)
        if robot is not None:
            left_fn = getattr(robot, "is_left_gripper_open", left_fn)
            right_fn = getattr(robot, "is_right_gripper_open", right_fn)
    if not callable(left_fn) or not callable(right_fn):
        return True
    return bool(left_fn() and right_fn())


_GRIPPERS_OPEN_GUARD = MaintenanceGuard("grippers_open", _grippers_open)


def _table_z_bias(env: Any) -> float:
    return float(getattr(env, "table_z_bias", 0.0) or 0.0)


# ---------------------------------------------------- 12 Compositional specs --
def _spec_stack_blocks_three() -> TaskOutcomeSpec:
    eps = np.array([0.025, 0.025, 0.012], dtype=np.float64)

    def _b2_on_b1(env: Any) -> bool:
        b1 = _pose_p(env.block1)
        b2 = _pose_p(env.block2)
        target = np.array([b1[0], b1[1], b1[2] + 0.05], dtype=np.float64)
        return bool(np.all(np.abs(b2 - target) < eps))

    def _b3_on_b2(env: Any) -> bool:
        b2 = _pose_p(env.block2)
        b3 = _pose_p(env.block3)
        target = np.array([b2[0], b2[1], b2[2] + 0.05], dtype=np.float64)
        return bool(np.all(np.abs(b3 - target) < eps))

    return TaskOutcomeSpec(
        task_name="stack_blocks_three",
        goal_clauses=(
            OutcomeClause("block2_on_block1", _b2_on_b1),
            OutcomeClause("block3_on_block2", _b3_on_b2),
        ),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes="Verbatim stack_blocks_three.check_success() eps=[0.025, 0.025, 0.012], dz=0.05 + grippers_open.",
    )


def _spec_stack_bowls_three() -> TaskOutcomeSpec:
    def _sorted_bowls(env: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        poses = sorted(
            [_pose_p(env.bowl1), _pose_p(env.bowl2), _pose_p(env.bowl3)],
            key=lambda x: float(x[2]),
        )
        bias = _table_z_bias(env)
        target_height = [0.74 + bias, 0.77 + bias, 0.81 + bias]
        return poses[0], poses[1], poses[2], target_height

    def _any_two_stacked(env: Any) -> bool:
        b1, b2, b3, th = _sorted_bowls(env)
        bias = _table_z_bias(env)
        min_table_z = 0.72 + bias
        ordered = (b1, b2, b3)
        for i in range(3):
            for j in range(i + 1, 3):
                lo, hi = ordered[i], ordered[j]
                if (
                    bool(np.all(np.abs(lo[:2] - hi[:2]) < 0.04))
                    and (float(lo[2]) >= min_table_z)
                    and ((float(hi[2]) - float(lo[2])) >= 0.015)
                    and (float(lo[2]) - th[0] < 0.02)
                    and (float(hi[2]) - th[1] < 0.02)
                ):
                    return True
        return False

    def _all_three_stacked(env: Any) -> bool:
        b1, b2, b3, th = _sorted_bowls(env)
        return bool(
            np.all(np.abs(b1[:2] - b2[:2]) < 0.04)
            and np.all(np.abs(b2[:2] - b3[:2]) < 0.04)
            and np.all(np.array([b1[2], b2[2], b3[2]], dtype=np.float64) - np.array(th, dtype=np.float64) < 0.02)
        )

    return TaskOutcomeSpec(
        task_name="stack_bowls_three",
        goal_clauses=(
            OutcomeClause("any_two_bowls_stacked", _any_two_stacked),
            OutcomeClause("all_three_bowls_stacked", _all_three_stacked),
        ),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes="Verbatim stack_bowls_three.check_success() eps2=0.04, eps=0.02, target_height=[0.74,0.77,0.81]+bias.",
    )


def _spec_blocks_ranking(task_name: str) -> TaskOutcomeSpec:
    eps = np.array([0.13, 0.03], dtype=np.float64)

    def _pair_12(env: Any) -> bool:
        b1 = _pose_p(env.block1)
        b2 = _pose_p(env.block2)
        return bool(np.all(np.abs(b1[:2] - b2[:2]) < eps) and b1[0] < b2[0])

    def _pair_23(env: Any) -> bool:
        b2 = _pose_p(env.block2)
        b3 = _pose_p(env.block3)
        return bool(np.all(np.abs(b2[:2] - b3[:2]) < eps) and b2[0] < b3[0])

    return TaskOutcomeSpec(
        task_name=task_name,
        goal_clauses=(
            OutcomeClause("blocks_12_ordered", _pair_12),
            OutcomeClause("blocks_23_ordered", _pair_23),
        ),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes=f"Verbatim {task_name}.check_success() eps=[0.13, 0.03], b1.x < b2.x < b3.x + grippers_open.",
    )


def _spec_place_burger_fries() -> TaskOutcomeSpec:
    threshold = 0.08

    def _burger_on_tray(env: Any) -> bool:
        t0 = _functional_point_xyz(env.tray, 0, mode="pose")[:2]
        h0 = _functional_point_xyz(env.hamburg, 0, mode="pose")[:2]
        return bool(float(np.linalg.norm(t0 - h0)) < threshold)

    def _fries_on_tray(env: Any) -> bool:
        t1 = _functional_point_xyz(env.tray, 1, mode="pose")[:2]
        f0 = _functional_point_xyz(env.frenchfries, 0, mode="pose")[:2]
        return bool(float(np.linalg.norm(t1 - f0)) < threshold)

    return TaskOutcomeSpec(
        task_name="place_burger_fries",
        goal_clauses=(
            OutcomeClause("hamburg_on_tray", _burger_on_tray),
            OutcomeClause("frenchfries_on_tray", _fries_on_tray),
        ),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes="Verbatim place_burger_fries.check_success() dis1<0.08, dis2<0.08 + grippers_open.",
    )


def _spec_place_cans_plasticbox() -> TaskOutcomeSpec:
    threshold = 0.04

    def _can_in_box(attr: str):
        def _check(env: Any) -> bool:
            fp0 = _functional_point_xyz(env.plasticbox, 0)[:2]
            fp1 = _functional_point_xyz(env.plasticbox, 1)[:2]
            p = _pose_p(getattr(env, attr))[:2]
            dis = min(float(np.linalg.norm(p - fp0)), float(np.linalg.norm(p - fp1)))
            return bool(dis < threshold)

        return _check

    return TaskOutcomeSpec(
        task_name="place_cans_plasticbox",
        goal_clauses=(
            OutcomeClause("object1_in_plasticbox", _can_in_box("object1")),
            OutcomeClause("object2_in_plasticbox", _can_in_box("object2")),
        ),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes="Verbatim place_cans_plasticbox.check_success() dis1<0.04, dis2<0.04 + grippers_open.",
    )


def _spec_place_dual_shoes() -> TaskOutcomeSpec:
    target_pose_p = np.array([0.0, -0.13], dtype=np.float64)
    target_pose_q = np.array([0.5, 0.5, -0.5, -0.5], dtype=np.float64)
    eps_xy = np.array([0.05, 0.05], dtype=np.float64)
    eps_q = np.array([0.07, 0.07, 0.07, 0.07], dtype=np.float64)

    def _left_shoe(env: Any) -> bool:
        lp = _pose_p(env.left_shoe)
        lq = _pose_q(env.left_shoe)
        box_z = float(_pose_p(env.shoe_box)[2])
        return bool(
            np.all(np.abs(lp[:2] - (target_pose_p - np.array([0.0, 0.04]))) < eps_xy)
            and np.all(np.abs(lq - target_pose_q) < eps_q)
            and abs(float(lp[2]) - (box_z + 0.01)) < 0.03
        )

    def _right_shoe(env: Any) -> bool:
        rp = _pose_p(env.right_shoe)
        rq = _pose_q(env.right_shoe)
        box_z = float(_pose_p(env.shoe_box)[2])
        return bool(
            np.all(np.abs(rp[:2] - (target_pose_p + np.array([0.0, 0.04]))) < eps_xy)
            and np.all(np.abs(rq - target_pose_q) < eps_q)
            and abs(float(rp[2]) - (box_z + 0.01)) < 0.03
        )

    return TaskOutcomeSpec(
        task_name="place_dual_shoes",
        goal_clauses=(
            OutcomeClause("left_shoe_placed", _left_shoe),
            OutcomeClause("right_shoe_placed", _right_shoe),
        ),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes="Verbatim place_dual_shoes.check_success() xy/quat/z tolerances + grippers_open.",
    )


def _spec_pick_two_bottles(task_name: str) -> TaskOutcomeSpec:
    eps = 0.1

    def _bottle1(env: Any) -> bool:
        tgt = np.asarray(env.left_target_pose, dtype=np.float64)[:2]
        p = _functional_point_xyz(env.bottle1, 0)
        return bool(abs(float(p[0] - tgt[0])) < eps and abs(float(p[1] - tgt[1])) < eps and float(p[2]) > 0.89)

    def _bottle2(env: Any) -> bool:
        tgt = np.asarray(env.right_target_pose, dtype=np.float64)[:2]
        p = _functional_point_xyz(env.bottle2, 0)
        return bool(abs(float(p[0] - tgt[0])) < eps and abs(float(p[1] - tgt[1])) < eps and float(p[2]) > 0.89)

    return TaskOutcomeSpec(
        task_name=task_name,
        goal_clauses=(
            OutcomeClause("bottle1_picked_to_target", _bottle1),
            OutcomeClause("bottle2_picked_to_target", _bottle2),
        ),
        maintenance_guards=(),
        notes=f"Verbatim {task_name}.check_success() xy<0.1, z>0.89 for bottle1 & bottle2.",
    )


def _spec_put_bottles_dustbin(env: Any = None) -> TaskOutcomeSpec:
    target_pose = np.array([-0.45, 0.0], dtype=np.float64)
    eps = np.array([0.221, 0.325], dtype=np.float64)
    n_bottles = 3
    if env is not None:
        raw_n = getattr(env, "bottle_num", None)
        if raw_n is None:
            bottles = getattr(env, "bottles", None)
            if isinstance(bottles, (list, tuple)):
                raw_n = len(bottles)
        if raw_n is not None and int(raw_n) >= 1:
            n_bottles = int(raw_n)

    def _make_clause(idx: int) -> OutcomeClause:
        def _check(e: Any) -> bool:
            p = _pose_p(e.bottles[idx])
            return bool(np.all(np.abs(p[:2] - target_pose) < eps) and (0.2 < float(p[2]) < 0.7))

        return OutcomeClause(f"bottle_{idx}_in_dustbin", _check)

    return TaskOutcomeSpec(
        task_name="put_bottles_dustbin",
        goal_clauses=tuple(_make_clause(i) for i in range(n_bottles)),
        maintenance_guards=(),
        notes="Verbatim put_bottles_dustbin.check_success() target=[-0.45,0], eps=[0.221,0.325], 0.2<z<0.7.",
    )


def _spec_place_bread_basket(env: Any = None) -> TaskOutcomeSpec:
    bread_list = getattr(env, "bread", None) if env is not None else None
    n_bread = len(bread_list) if isinstance(bread_list, (list, tuple)) else 0
    if n_bread < 2:
        # Single-bread randomized episode -> atomic binary 0/1 fallback.
        return TaskOutcomeSpec(
            task_name="place_bread_basket",
            goal_clauses=(),
            maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
            notes="Single-bread episode falls back cleanly to binary 0/1.",
        )

    eps1 = np.array([0.05, 0.05], dtype=np.float64)

    def _make_clause(idx: int) -> OutcomeClause:
        def _check(e: Any) -> bool:
            basket_p = _pose_p(e.breadbasket)
            p = _pose_p(e.bread[idx])
            return bool(np.all(np.abs(p[:2] - basket_p[:2]) < eps1) and float(p[2]) > 0.73 + _table_z_bias(e))

        return OutcomeClause(f"bread_{idx}_in_basket", _check)

    return TaskOutcomeSpec(
        task_name="place_bread_basket",
        goal_clauses=tuple(_make_clause(i) for i in range(n_bread)),
        maintenance_guards=(_GRIPPERS_OPEN_GUARD,),
        notes="Verbatim place_bread_basket.check_success() eps1=0.05, z>0.73+bias + grippers_open (len(bread)>=2).",
    )


def _spec_dump_bin_bigbin(env: Any = None) -> TaskOutcomeSpec:
    n_garbage = 5
    if env is not None:
        raw_n = getattr(env, "garbage_num", None)
        if raw_n is None:
            spheres = getattr(env, "sphere_lst", None)
            if isinstance(spheres, (list, tuple)):
                raw_n = len(spheres)
        if raw_n is not None and int(raw_n) >= 1:
            n_garbage = int(raw_n)

    def _deskbin_raised(e: Any) -> bool:
        if float(_pose_p(e.deskbin)[2]) < 1.0:
            return False
        return any(0.13 <= float(_pose_p(e.sphere_lst[i])[2]) <= 0.25 for i in range(n_garbage))

    def _make_sphere_clause(idx: int) -> OutcomeClause:
        def _check(e: Any) -> bool:
            z = float(_pose_p(e.sphere_lst[idx])[2])
            return bool(0.13 <= z <= 0.25)

        return OutcomeClause(f"garbage_{idx}_in_bigbin", _check)

    clauses = tuple(_make_sphere_clause(i) for i in range(n_garbage)) + (
        OutcomeClause("deskbin_raised", _deskbin_raised),
    )
    return TaskOutcomeSpec(
        task_name="dump_bin_bigbin",
        goal_clauses=clauses,
        maintenance_guards=(),
        notes="Verbatim dump_bin_bigbin.check_success() deskbin.z>=1.0 and 0.13<=sphere.z<=0.25.",
    )


# ------------------------------------------- 2 State-Prerequisite Basket specs
def _spec_place_can_basket() -> TaskOutcomeSpec:
    def _can_in_basket(env: Any) -> bool:
        can_p = _pose_p(env.can)
        basket_p = _pose_p(env.basket)
        not_table = not bool(env.check_actors_contact("071_can", "table"))
        on_basket = bool(env.check_actors_contact("071_can", "110_basket"))
        dist_l1 = float(np.sum(np.sqrt(np.power(can_p - basket_p, 2))))
        return bool(not_table and on_basket and dist_l1 < 0.15)

    def _lifted_upright(env: Any) -> bool:
        if not _can_in_basket(env):
            return False
        can_p = _pose_p(env.can)
        basket_p = _pose_p(env.basket)
        rot = np.asarray(env.basket.get_pose().to_transformation_matrix(), dtype=np.float64)[:3, :3]
        basket_axis = (rot @ np.array([[0.0, 1.0, 0.0]], dtype=np.float64).T).reshape(3)
        return bool(
            (float(basket_p[2]) - float(env.start_height) > 0.02)
            and (float(can_p[2]) - float(env.object_start_height) > 0.02)
            and (float(np.dot(basket_axis, np.array([0.0, 0.0, 1.0]))) > 0.5)
        )

    return TaskOutcomeSpec(
        task_name="place_can_basket",
        goal_clauses=(
            OutcomeClause("can_in_basket", _can_in_basket),
            OutcomeClause("basket_and_can_lifted_upright", _lifted_upright),
        ),
        maintenance_guards=(),
        notes="Verbatim place_can_basket.check_success() state-prerequisite 2-clause decomposition.",
    )


def _spec_place_object_basket() -> TaskOutcomeSpec:
    def _obj_in_basket(env: Any) -> bool:
        toy_p = _pose_p(env.object)
        basket_p = _pose_p(env.basket)
        not_table = not bool(env.check_actors_contact(env.object_name, "table"))
        on_basket = bool(env.check_actors_contact(env.object_name, env.basket_name))
        dist_l1 = float(np.sum(np.sqrt((toy_p - basket_p) ** 2)))
        return bool(not_table and on_basket and dist_l1 < 0.15)

    def _lifted_upright(env: Any) -> bool:
        if not _obj_in_basket(env):
            return False
        toy_p = _pose_p(env.object)
        basket_p = _pose_p(env.basket)
        rot = np.asarray(env.basket.get_pose().to_transformation_matrix(), dtype=np.float64)[:3, :3]
        basket_axis = (rot @ np.array([[0.0, 1.0, 0.0]], dtype=np.float64).T).reshape(3)
        return bool(
            (float(basket_p[2]) - float(env.start_height) > 0.02)
            and (float(toy_p[2]) - float(env.object_start_height) > 0.02)
            and (float(np.dot(basket_axis, np.array([0.0, 0.0, 1.0]))) > 0.5)
        )

    return TaskOutcomeSpec(
        task_name="place_object_basket",
        goal_clauses=(
            OutcomeClause("object_in_basket", _obj_in_basket),
            OutcomeClause("basket_and_object_lifted_upright", _lifted_upright),
        ),
        maintenance_guards=(),
        notes="Verbatim place_object_basket.check_success() state-prerequisite 2-clause decomposition.",
    )


# -------------------------------------- 3 Low-Weight Single-DoF Articulation
def _spec_open_microwave() -> TaskOutcomeSpec:
    target = 0.6

    def _ratio(env: Any) -> float:
        limits = env.microwave.get_qlimits()
        qpos = env.microwave.get_qpos()
        denom = float(limits[0][1]) * target
        if denom <= 1e-8:
            return 0.0
        return float(max(0.0, min(1.0, float(qpos[0]) / denom)))

    def _goal(env: Any) -> bool:
        limits = env.microwave.get_qlimits()
        qpos = env.microwave.get_qpos()
        return bool(float(qpos[0]) >= float(limits[0][1]) * target)

    return TaskOutcomeSpec(
        task_name="open_microwave",
        goal_clauses=(OutcomeClause("microwave_opened", _goal),),
        maintenance_guards=(),
        articulation_spec=ArticulationProgressSpec(
            name="microwave_door_ratio",
            read_ratio_fn=_ratio,
            deadzone=0.15,
            low_weight=0.25,
        ),
        notes="Verbatim open_microwave.check_success() qpos[0] >= limits[0][1] * 0.6.",
    )


def _spec_open_laptop() -> TaskOutcomeSpec:
    target = 0.4

    def _ratio(env: Any) -> float:
        limit = env.laptop.get_qlimits()[0]
        qpos = env.laptop.get_qpos()
        denom = (float(limit[1]) - float(limit[0])) * target
        if denom <= 1e-8:
            return 0.0
        return float(max(0.0, min(1.0, (float(qpos[0]) - float(limit[0])) / denom)))

    def _goal(env: Any) -> bool:
        limit = env.laptop.get_qlimits()[0]
        qpos = env.laptop.get_qpos()
        rotate_pose = env.laptop.get_contact_point(1)
        arm_tag = getattr(env, "arm_tag", "left")
        tip_pose = env.robot.get_left_tcp_pose() if arm_tag == "left" else env.robot.get_right_tcp_pose()
        dis = float(np.sqrt(np.sum((np.asarray(tip_pose[:3], dtype=np.float64) - np.asarray(rotate_pose[:3], dtype=np.float64)) ** 2)))
        return bool(float(qpos[0]) >= float(limit[0]) + (float(limit[1]) - float(limit[0])) * target and dis < 0.1)

    return TaskOutcomeSpec(
        task_name="open_laptop",
        goal_clauses=(OutcomeClause("laptop_opened", _goal),),
        maintenance_guards=(),
        articulation_spec=ArticulationProgressSpec(
            name="laptop_lid_ratio",
            read_ratio_fn=_ratio,
            deadzone=0.15,
            low_weight=0.25,
        ),
        notes="Verbatim open_laptop.check_success() qpos[0] >= limit[0] + (limit[1]-limit[0])*0.4 & dis<0.1.",
    )


def _spec_turn_switch() -> TaskOutcomeSpec:
    def _ratio(env: Any) -> float:
        limit = env.switch.get_qlimits()[0]
        qpos = env.switch.get_qpos()
        denom = (float(limit[1]) - 0.05) - float(limit[0])
        if denom <= 1e-8:
            return 0.0
        return float(max(0.0, min(1.0, (float(qpos[0]) - float(limit[0])) / denom)))

    def _goal(env: Any) -> bool:
        limit = env.switch.get_qlimits()[0]
        qpos = env.switch.get_qpos()
        return bool(float(qpos[0]) >= float(limit[1]) - 0.05)

    return TaskOutcomeSpec(
        task_name="turn_switch",
        goal_clauses=(OutcomeClause("switch_turned", _goal),),
        maintenance_guards=(),
        articulation_spec=ArticulationProgressSpec(
            name="switch_angle_ratio",
            read_ratio_fn=_ratio,
            deadzone=0.15,
            low_weight=0.25,
        ),
        notes="Verbatim turn_switch.check_success() qpos[0] >= limit[1] - 0.05.",
    )


# --------------------------------------------------------------- dispatcher --
def get_robotwin_task_outcome_spec(task_name: str, env: Any = None) -> TaskOutcomeSpec:
    """Return verbatim-aligned ``TaskOutcomeSpec`` for any of the 50 RoboTwin 2.0 tasks."""
    raw = str(task_name or "").strip()
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1].strip()
    elif ":" in raw:
        raw = raw.rsplit(":", 1)[-1].strip()

    if raw == "stack_blocks_three":
        return _spec_stack_blocks_three()
    if raw == "stack_bowls_three":
        return _spec_stack_bowls_three()
    if raw in ("blocks_ranking_rgb", "blocks_ranking_size"):
        return _spec_blocks_ranking(raw)
    if raw == "place_burger_fries":
        return _spec_place_burger_fries()
    if raw == "place_cans_plasticbox":
        return _spec_place_cans_plasticbox()
    if raw == "place_dual_shoes":
        return _spec_place_dual_shoes()
    if raw in ("pick_dual_bottles", "pick_diverse_bottles"):
        return _spec_pick_two_bottles(raw)
    if raw == "put_bottles_dustbin":
        return _spec_put_bottles_dustbin(env)
    if raw == "place_bread_basket":
        return _spec_place_bread_basket(env)
    if raw == "dump_bin_bigbin":
        return _spec_dump_bin_bigbin(env)
    if raw == "place_can_basket":
        return _spec_place_can_basket()
    if raw == "place_object_basket":
        return _spec_place_object_basket()
    if raw == "open_microwave":
        return _spec_open_microwave()
    if raw == "open_laptop":
        return _spec_open_laptop()
    if raw == "turn_switch":
        return _spec_turn_switch()

    # Remaining 33 atomic RoboTwin tasks: clean binary 0/1 fallback.
    return TaskOutcomeSpec(
        task_name=raw or "unknown_robotwin_task",
        goal_clauses=(),
        maintenance_guards=(),
        articulation_spec=None,
        notes="Atomic single-goal RoboTwin task (strict 0.0 on failure).",
    )


__all__ = [
    "ARTICULATION_TASKS",
    "COMPOSITIONAL_MULTI_GOAL_TASKS",
    "STATE_PREREQUISITE_BASKET_TASKS",
    "get_robotwin_task_outcome_spec",
]
