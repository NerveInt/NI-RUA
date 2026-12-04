"""Unit tests for Shard S1: Robot Backends, 3D Directional Receipts, PREHENSILE(k) Guard & Ergonomic Solvers.

Covers:
1. LIBERO ``_measure_table_z_m()`` real MuJoCo tabletop collision top ``gpos_b[2] + gsize[2]`` (fixing
   ``living_room_table`` ``-26.8 mm`` & ``study_table`` ``-85.1 mm`` bugs + ``mjGEOM_PLANE`` floor ``z=0``)
   and strict anti-cheat ``surface_id`` anonymization (``"table"``, ``"surf_1"``, ``"surf_2"``, ... sorted by
   ``(-z_m, x_m, y_m)`` with zero MuJoCo body/geom names).
2. Closed-jaw ``jaw_cur >= 0.5`` symmetry guard in ``_solve_stage_ik`` / ``_solve_pose_ik`` + ``planning_failed``
   ``saturated_joints`` & ``<1 ms`` counterfactual feasibility receipts.
3. Stage-0 ``observe`` before ``move`` stages proceeding without ``0``-step halt, signed ``[dx, dy, dz]``
   contact vectors on both ``angles_deg`` and ``quaternion_xyzw`` moves, and ``NaN``-safe Wiener ray shrinkage.
4. Approach-frame ``PREHENSILE(k)`` missed-grasp auto-abort (``status="stopped"``, ``stop_reason="grasp_missed"``,
   ``empty_grasp_warning=True``) vs uninterrupted closed-jaw button pokes, planar pushes, and ``grip_guard="none"``.
5. ``ergonomic_solvers.py`` across ``arx-x5``, ``libero-franka-panda``, ``so101``, 4-DoF chains, and mobile
   ``T_world_base``: ``solve_grasp_pose_triad`` (Gram-Schmidt, ``collinear_triad_axes``, slanted cradle),
   ``compute_in_hand_rigid_offset`` + ``solve_coupled_offset_place_ik`` (``<1 mm`` accuracy across ``sym_idx in {0, 1}``
   with ``0`` ``88 mm`` twin error, ``q_10`` outlier guard, ``C_3``/yaw/axis symmetry gates), monotone ``1 - z_c . d_hat``
   ``solve_wrist_look_at_pose`` at ``180 deg`` anti-parallel & nadir, and ``resolve_compliance_preset`` + ``(I - P_c)e``.
6. Hard CI Gates 0A (zero legacy brand strings) and 0B (Python 3.10 AST + zero unconditional top-level imports of
   ``pinocchio``, ``coal``, ``pink``, ``ruckig``, or ``RigidTransform`` in ``ni_rua/robot/{ipc,backends,motion}``).
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ni_rua.core.specs.controller_spec import ControllerCapabilities
from ni_rua.core.specs.embodiment_spec import (
    EmbodimentSpec,
    EndEffectorSpec,
    KinematicChainSpec,
    ToolFrameBasis,
    quat_multiply_wxyz,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
)
from ni_rua.robot.backends.libero import contract as libero_contract
from ni_rua.robot.backends.libero.worker import LiberoAdapter
from ni_rua.robot.embodiments.arx_x5.profile import arx_x5_spec
from ni_rua.robot.embodiments.libero_franka_panda import grasp_contact as panda_grasp_contact
from ni_rua.robot.embodiments.libero_franka_panda.profile import (
    PANDA_EMPTY_CLOSE_APERTURE_M,
    PANDA_SUPPORTS,
    TCP_LINK as PANDA_TCP_LINK,
    fk as panda_fk,
    libero_franka_panda_profile,
    libero_franka_panda_spec,
    load_model as load_panda_model,
)
from ni_rua.robot.embodiments.so101 import gripper_cad as so101_cad
from ni_rua.robot.embodiments.so101.profile import so101_spec
from ni_rua.robot.model.spatial_proxy import EmbodimentSpatialProxy
from ni_rua.robot.motion.batch_scheduler import ArmLayout, BatchScheduler
from ni_rua.robot.motion.compliance_tracker import (
    ComplianceTracker,
    decompose_compliant_residual,
)
from ni_rua.robot.motion.contact_diagnostics import (
    build_contact_block_summary,
    compute_wiener_shrunk_directional_nudge,
)
from ni_rua.robot.motion.ergonomic_solvers import (
    compute_in_hand_rigid_offset,
    plan_interaction_waypoints_stages,
    resolve_compliance_preset,
    solve_coupled_offset_place_ik,
    solve_grasp_pose_triad,
    solve_wrist_look_at_pose,
    wrist_look_at_objective_loss,
)
from ni_rua.robot.motion.grip_guard import (
    empty_grasp_aperture_threshold_m,
    evaluate_prehensile_empty_grasp,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_mock_libero_adapter(
    *,
    base_z_world: float = 0.912,
    arena_table_offset_z: float = 0.900,
    arena_cls_name: str = "TableArena",
    geoms: list[dict] | None = None,
    free_body_ids: set[int] | None = None,
) -> LiberoAdapter:
    """Construct a pure-CPU ``LiberoAdapter`` with synthetic MuJoCo model/data tables."""
    from ni_rua.robot.embodiments.libero_franka_panda.profile import panda_defaults

    adapter = object.__new__(LiberoAdapter)
    adapter.arm = "arm0"
    adapter.control_hz = 20.0
    adapter.jaw_goal = 1.0
    adapter.jaw_servo_goal = 1.0
    adapter.motion_thresholds = dict(panda_defaults()["thresholds"])
    adapter.per_request_step_limit = None
    adapter.embodiment_spec = libero_franka_panda_spec()
    adapter.controller_capabilities = libero_contract.libero_controller_capabilities()
    adapter.model = load_panda_model()
    adapter._plans = {}
    adapter._active_preload_T_hold = None
    adapter.control_step = 0
    adapter.native_actions_dispatched = 0
    adapter.max_episode_steps = 500
    adapter._locked_terminal = None

    T_wb = np.eye(4, dtype=np.float64)
    T_wb[2, 3] = float(base_z_world)
    adapter._T_world_base = T_wb
    adapter._T_base_world = np.linalg.inv(T_wb)

    geom_list = geoms or []
    free_set = free_body_ids or set()
    body_names: dict[int, str] = {0: "world"}
    for idx, g in enumerate(geom_list):
        bid = int(g.get("body_id", idx + 1))
        body_names[bid] = str(g.get("body_name", f"fixture_{bid}"))

    class FakeModel:
        ngeom = len(geom_list)
        njnt = len(free_set)
        jnt_type = [0 for _ in free_set]
        jnt_bodyid = list(free_set)
        geom_bodyid = [int(g.get("body_id", i + 1)) for i, g in enumerate(geom_list)]
        geom_type = [int(g.get("type", 6)) for g in geom_list]
        geom_size = [np.asarray(g["size"], dtype=np.float64) for g in geom_list]
        geom_contype = [int(g.get("contype", 1)) for g in geom_list]
        geom_conaffinity = [int(g.get("conaffinity", 1)) for g in geom_list]

        @staticmethod
        def geom_id2name(gid: int) -> str:
            return str(geom_list[gid].get("name", f"g_{gid}"))

        @staticmethod
        def body_id2name(bid: int) -> str:
            return body_names.get(bid, "")

    class FakeData:
        geom_xpos = [np.asarray(g["xpos"], dtype=np.float64) for g in geom_list]
        geom_xmat = [
            np.asarray(g.get("xmat", np.eye(3, dtype=np.float64)), dtype=np.float64).reshape(-1)
            for g in geom_list
        ]

    ArenaCls = type(arena_cls_name, (), {"table_offset": (0.0, 0.0, float(arena_table_offset_z))})
    adapter.sim = SimpleNamespace(model=FakeModel(), data=FakeData(), forward=lambda: None)
    adapter.env = SimpleNamespace(env=SimpleNamespace(model=SimpleNamespace(mujoco_arena=ArenaCls())))
    return adapter


class Step1BackendFixesAndAntiCheatTests(unittest.TestCase):
    def test_measure_table_z_m_fixes_living_room_and_study_table_and_floor_plane(self) -> None:
        # 1. living_room_table: arena.table_offset[2]=0.800 while actual collision slab top is 0.8268 (+26.8 mm)
        ad_lr = _make_mock_libero_adapter(
            base_z_world=0.8368,
            arena_table_offset_z=0.800,
            geoms=[
                {"name": "table_visual", "body_name": "table", "type": 7, "contype": 0, "conaffinity": 0, "xpos": [0.0, 0.0, 0.40], "size": [1.0, 1.0, 1.0]},
                {"name": "table_collision", "body_name": "table", "type": 6, "contype": 1, "conaffinity": 1, "xpos": [0.35, 0.0, 0.8018], "size": [0.45, 0.60, 0.025]},
                {"name": "table_leg_1", "body_name": "table", "type": 6, "contype": 1, "conaffinity": 1, "xpos": [0.10, 0.40, 0.40], "size": [0.03, 0.03, 0.40]},
            ],
        )
        ad_lr.table_z_m = ad_lr._measure_table_z_m()
        # Top world Z = 0.8018 + 0.025 = 0.8268 -> in franka_base (0.8368) == -0.0100 m (NOT -0.0368 m!)
        self.assertAlmostEqual(ad_lr.table_z_m, -0.010, places=5)
        surfs_lr = ad_lr._extract_mujoco_support_surfaces()
        self.assertEqual(surfs_lr[0].surface_id, "table")
        self.assertAlmostEqual(surfs_lr[0].origin_m[2], -0.010, places=5)

        # 2. study_table: arena.table_offset[2]=0.740 while collision top is 0.8251 (+85.1 mm) + under-shelf at 0.65
        ad_study = _make_mock_libero_adapter(
            base_z_world=0.8371,
            arena_table_offset_z=0.740,
            geoms=[
                {"name": "study_table_under_shelf", "body_name": "table", "body_id": 1, "type": 6, "xpos": [0.35, 0.0, 0.640], "size": [0.40, 0.50, 0.015]},
                {"name": "study_table_top_collision", "body_name": "table", "body_id": 1, "type": 6, "xpos": [0.35, 0.0, 0.8051], "size": [0.45, 0.65, 0.020]},
            ],
        )
        ad_study.table_z_m = ad_study._measure_table_z_m()
        self.assertAlmostEqual(ad_study.table_z_m, 0.8251 - 0.8371, places=5)

        # 3. floor_arena: mjGEOM_PLANE (type=0) has size=[5.0, 5.0, 0.1] where size[2] is grid spacing, NOT thickness!
        ad_floor = _make_mock_libero_adapter(
            base_z_world=0.0,
            arena_table_offset_z=0.0,
            arena_cls_name="FloorArena",
            geoms=[
                {"name": "floor", "body_name": "floor", "body_id": 1, "type": 0, "xpos": [0.0, 0.0, 0.0], "size": [5.0, 5.0, 0.10]},
            ],
        )
        ad_floor.table_z_m = ad_floor._measure_table_z_m()
        self.assertAlmostEqual(ad_floor.table_z_m, 0.0, places=6)

    def test_extract_support_surfaces_strictly_anonymizes_and_sorts_ids(self) -> None:
        ad = _make_mock_libero_adapter(
            base_z_world=0.900,
            arena_table_offset_z=0.888,
            geoms=[
                {"name": "table_collision", "body_name": "table", "body_id": 1, "type": 6, "xpos": [0.35, 0.0, 0.868], "size": [0.50, 0.60, 0.020]},
                {"name": "wooden_cabinet_1_top", "body_name": "wooden_cabinet_1_main", "body_id": 2, "type": 6, "xpos": [0.45, -0.20, 1.05], "size": [0.15, 0.12, 0.010]},
                {"name": "wine_rack_1_shelf", "body_name": "wine_rack_1_main", "body_id": 3, "type": 6, "xpos": [0.40, 0.25, 0.96], "size": [0.12, 0.10, 0.010]},
                {"name": "akita_black_bowl_1_g0", "body_name": "akita_black_bowl_1_main", "body_id": 4, "type": 6, "xpos": [0.30, 0.0, 0.93], "size": [0.08, 0.08, 0.03]},
            ],
            free_body_ids={4},
        )
        ad.table_z_m = ad._measure_table_z_m()
        surfaces = ad._extract_mujoco_support_surfaces()
        ids = [s.surface_id for s in surfaces]
        self.assertEqual(ids, ["table", "surf_1", "surf_2"])
        # Sorted deterministically by (-z_m, x_m, y_m): cabinet top (z=0.16) before wine rack (z=0.07)
        self.assertGreater(surfaces[1].origin_m[2], surfaces[2].origin_m[2])
        serialized = json.dumps([s.__dict__ for s in surfaces])
        for leaked in ("wooden_cabinet", "wine_rack", "akita_black_bowl", "surf_main_table"):
            self.assertNotIn(leaked, serialized)
        for s in surfaces:
            self.assertIsNone(s.parent_entity_id)

    def test_panda_supports_and_contract_instructions_recommend_execute_if_clean(self) -> None:
        for cap in ("cross_view", "contact_top", "robot_occlusion", "clearance", "obstacle_object_ids"):
            self.assertIn(cap, PANDA_SUPPORTS)
        txt = libero_contract.actor_motion_instructions()
        self.assertIn("mode='execute_if_clean'", txt)
        self.assertIn("mode='preview'", txt)

    def test_closed_jaw_blocks_180_symmetry_flip_and_planning_failed_emits_counterfactuals(self) -> None:
        ad = _make_mock_libero_adapter()
        q_seed = [0.0, -0.161, 0.0, -2.445, 0.0, 2.227, 2.65]  # near upper joint7 limit (2.8973 rad)
        T_seed = panda_fk(ad.model, q_seed, link=PANDA_TCP_LINK)
        # Rotate target by +170 deg around local +Z: open jaw chooses 180-deg symmetry twin (-10 deg, ~0.17 rad travel),
        # whereas closed/holding jaw MUST block 180-deg flip and keep exact unflipped orientation (0.0 rad geodesic to pose)!
        q_seed_wxyz = rotmat_to_quat_wxyz(T_seed[:3, :3])
        q_rot_170 = np.array([math.cos(math.radians(85.0)), 0.0, 0.0, math.sin(math.radians(85.0))])
        q_target_wxyz = quat_multiply_wxyz(q_seed_wxyz, q_rot_170)
        R_target = quat_wxyz_to_rotmat(q_target_wxyz)
        pose = {
            "position_m": T_seed[:3, 3].tolist(),
            "quaternion_xyzw": [float(q_target_wxyz[1]), float(q_target_wxyz[2]), float(q_target_wxyz[3]), float(q_target_wxyz[0])],
        }
        tols = {
            "position_tolerance_m": 0.005,
            "orientation_tolerance_rad": 0.05,
            "allow_jaw_symmetry": True,
            "allow_approach_tilt": False,
        }
        # Open jaw (jaw_cur=1.0 >= 0.5): 180-deg symmetry twin succeeds with tiny wrist travel (~0.17 rad)!
        q_open, rec_open = ad._solve_pose_ik(pose, q_seed, tols, jaw_cur=1.0)
        self.assertTrue(rec_open["ok"], rec_open)
        self.assertEqual(rec_open.get("symmetry_index"), 1)
        self.assertLess(abs(q_open[6] - q_seed[6]), 0.35)

        # Closed/holding jaw (jaw_cur=0.1 < 0.5): 180-deg symmetry flip MUST be blocked (never picks symmetry_index=1)!
        q_closed, rec_closed = ad._solve_pose_ik(pose, q_seed, tols, jaw_cur=0.1)
        self.assertNotEqual(rec_closed.get("symmetry_index"), 1)
        if rec_closed["ok"]:
            T_closed_fk = panda_fk(ad.model, q_closed, link=PANDA_TCP_LINK)
            # Verified unflipped: matches exact R_target (< 0.05 rad), NOT flipped 180 deg!
            cos_z = float(np.trace(T_closed_fk[:3, :3].T @ R_target) - 1.0) * 0.5
            self.assertGreater(cos_z, 0.99)

        # Unreachable pose on planning_failed: emits saturated_joints + counterfactual feasibility fields!
        unreachable_pose = {
            "position_m": [0.92, 0.0, 0.55],
            "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
        }
        _, rec_fail = ad._solve_pose_ik(unreachable_pose, q_seed, dict(tols, allow_jaw_symmetry=False), jaw_cur=1.0)
        self.assertFalse(rec_fail["ok"])
        self.assertIn("saturated_joints", rec_fail)
        self.assertIn("feasible_alternatives", rec_fail)
        self.assertIn("jaw_symmetry_180_ok", rec_fail)
        self.assertIn("approach_tilt_15_ok", rec_fail)
        self.assertEqual(len(rec_fail["nearest_reachable_position_m"]), 3)

    def test_stage0_observe_before_move_proceeds_while_midbatch_observe_pauses(self) -> None:
        executed: list[str] = []
        paused_calls: list[list[str]] = []

        class StubCtrl:
            arm_layout = ArmLayout.from_specs({"arm0": 7})
            _batch_plans: dict = {}

            @staticmethod
            def observe():
                return {"obs_id": "obs_captured"}

            @staticmethod
            def hold():
                return {"confirmed": True}

        sched = BatchScheduler(StubCtrl())
        action = {
            "stages": [
                {"id": "obs0", "kind": "observe", "reason": "initial anchor"},
                {"id": "m1", "kind": "move", "arm": "arm0"},
                {"id": "obs1", "kind": "observe", "reason": "post-move check"},
                {"id": "m2", "kind": "move", "arm": "arm0"},
            ]
        }
        plan = {
            "order": ["obs0", "m1", "obs1", "m2"],
            "records": {
                "obs0": {"kind": "observe", "arm": None},
                "m1": {"kind": "move", "arm": "arm0"},
                "obs1": {"kind": "observe", "arm": None},
                "m2": {"kind": "move", "arm": "arm0"},
            },
            "index": 0,
            "cursor": 0,
            "completed": [],
            "jaw_pauses": {},
        }
        receipt: dict = {"stage_results": {}}

        def _run_stage(sid, _st, _rec, _res, _mon):
            executed.append(sid)
            plan["cursor"] += 10
            return True, None, {"jaw": 1.0}, {"jaw": 1.0}

        sched.run_stage_plan(
            plan_id="p_test",
            plan=plan,
            action=action,
            receipt=receipt,
            default_arm="arm0",
            failed_reasons=("tracking_error",),
            on_stage_progress=lambda _sid: None,
            on_pause=lambda sids, *_a, **_kw: paused_calls.append(list(sids)),
            on_carry_slip_hold=lambda: ({"confirmed": True}, lambda: None),
            run_stage=_run_stage,
            compute_facts=lambda _b, _e: {"measured_aperture_m": 0.08, "jaw_delta": 0.0},
            is_downward_move=lambda _r, _b: False,
            post_grasp_recheck=True,
            guard_parameters={"empty_close_aperture_m": 0.001, "max_aperture_m": 0.08},
        )
        # Stage-0 obs0 did NOT halt at 0 steps: m1 executed, then mid-batch obs1 paused cleanly!
        self.assertEqual(executed, ["m1"])
        self.assertEqual(paused_calls, [["obs1"]])
        self.assertEqual(plan["completed"], ["obs0", "m1", "obs1"])
        self.assertTrue(receipt["stage_results"]["obs0"].get("observation_captured"))


class Step2PrehensileGuardAndDirectionalReceiptsTests(unittest.TestCase):
    def test_prehensile_guard_stops_missed_top_and_side_grasps_and_passes_pokes_and_pushes(self) -> None:
        thresh = empty_grasp_aperture_threshold_m(0.0010, w_min_m=0.004, sigma_aperture_m=0.0003)
        self.assertAlmostEqual(thresh, 0.0030, places=6)

        # 1. Missed top-down grasp (descended 8 cm along a_w=[0,0,-1], closed to 1.1 mm, next stage lifts +10 cm)
        ev_top_miss = evaluate_prehensile_empty_grasp(
            goal_k=0.0,
            aperture_before_m=0.075,
            measured_aperture_m=0.0011,
            empty_close_aperture_m=0.0010,
            p_k_m=[0.40, 0.0, 0.04],
            p_open_run_start_m=[0.40, 0.0, 0.12],
            approach_axis_world=[0.0, 0.0, -1.0],
            next_stage_goal_normalized=None,
            next_stage_compliance_mode="free_space",
            next_stage_target_pos_m=[0.40, 0.0, 0.14],
        )
        self.assertTrue(ev_top_miss["prehensile"])
        self.assertTrue(ev_top_miss["should_abort"])
        self.assertEqual(ev_top_miss["stop_reason"], "grasp_missed")
        self.assertTrue(ev_top_miss["empty_grasp_warning"])

        # 2. Missed horizontal side-grasp (approached +5 cm along +X, closed empty, next stage pulls -8 cm along -X)
        ev_side_miss = evaluate_prehensile_empty_grasp(
            goal_k=0.0,
            aperture_before_m=0.060,
            measured_aperture_m=0.0012,
            empty_close_aperture_m=0.0010,
            p_k_m=[0.45, 0.10, 0.15],
            p_open_run_start_m=[0.40, 0.10, 0.15],
            approach_axis_world=[1.0, 0.0, 0.0],
            next_stage_goal_normalized=None,
            next_stage_compliance_mode="free_space",
            next_stage_target_pos_m=[0.37, 0.10, 0.15],
        )
        self.assertTrue(ev_side_miss["should_abort"])
        self.assertEqual(ev_side_miss["stop_reason"], "grasp_missed")

        # 3. Closed-jaw downward button poke (dp along +a_w = [0,0,-1] -> dp.a_w == 1.0*||dp|| >= 0.8*||dp||) -> PASS!
        ev_poke = evaluate_prehensile_empty_grasp(
            goal_k=0.0,
            aperture_before_m=0.080,
            measured_aperture_m=0.0010,
            empty_close_aperture_m=0.0010,
            p_k_m=[0.40, 0.0, 0.10],
            p_open_run_start_m=[0.40, 0.0, 0.15],
            approach_axis_world=[0.0, 0.0, -1.0],
            next_stage_goal_normalized=0.0,
            next_stage_compliance_mode="free_space",
            next_stage_target_pos_m=[0.40, 0.0, 0.05],
        )
        self.assertFalse(ev_poke["prehensile"])
        self.assertFalse(ev_poke["should_abort"])

        # 4. Planar compliant push -> PASS!
        ev_push = evaluate_prehensile_empty_grasp(
            goal_k=0.0,
            aperture_before_m=0.080,
            measured_aperture_m=0.0010,
            empty_close_aperture_m=0.0010,
            p_k_m=[0.40, 0.0, 0.03],
            p_open_run_start_m=[0.40, 0.0, 0.12],
            approach_axis_world=[0.0, 0.0, -1.0],
            next_stage_goal_normalized=0.0,
            next_stage_compliance_mode="compliant_push",
            next_stage_target_pos_m=[0.52, 0.0, 0.03],
        )
        self.assertFalse(ev_push["prehensile"])
        self.assertFalse(ev_push["should_abort"])

        # 5. Explicit grip_guard_preset="none" -> honored without abort!
        ev_opt_out = evaluate_prehensile_empty_grasp(
            goal_k=0.0,
            aperture_before_m=0.080,
            measured_aperture_m=0.0010,
            empty_close_aperture_m=0.0010,
            p_k_m=[0.40, 0.0, 0.04],
            p_open_run_start_m=[0.40, 0.0, 0.12],
            approach_axis_world=[0.0, 0.0, -1.0],
            next_stage_goal_normalized=None,
            next_stage_compliance_mode="free_space",
            next_stage_target_pos_m=[0.40, 0.0, 0.14],
            grip_guard_preset="none",
        )
        self.assertFalse(ev_opt_out["should_abort"])

    def test_batch_scheduler_prehensile_abort_sets_stopped_and_grasp_missed(self) -> None:
        class StubCtrl:
            arm_layout = ArmLayout.from_specs({"arm0": 7})
            _batch_plans: dict = {}

            @staticmethod
            def hold():
                return {"confirmed": True}

        sched = BatchScheduler(StubCtrl())
        action = {
            "stages": [
                {"id": "descend", "kind": "move", "arm": "arm0"},
                {"id": "close", "kind": "gripper", "arm": "arm0"},
                {"id": "lift", "kind": "move", "arm": "arm0"},
            ]
        }
        plan = {
            "order": ["descend", "close", "lift"],
            "records": {
                "descend": {"kind": "move", "arm": "arm0"},
                "close": {"kind": "gripper", "arm": "arm0", "goal_normalized": 0.0},
                "lift": {"kind": "move", "arm": "arm0"},
            },
            "index": 0,
            "cursor": 0,
            "completed": [],
            "jaw_pauses": {},
        }
        receipt: dict = {"stage_results": {}}
        ran: list[str] = []

        def _run_stage(sid, _st, _rec, _res, _mon):
            ran.append(sid)
            return True, None, {}, {}

        def _eval_pre(sid, *_args):
            if sid == "close":
                return evaluate_prehensile_empty_grasp(
                    goal_k=0.0,
                    aperture_before_m=PANDA_EMPTY_CLOSE_APERTURE_M + 0.05,
                    measured_aperture_m=PANDA_EMPTY_CLOSE_APERTURE_M + 0.0005,
                    empty_close_aperture_m=PANDA_EMPTY_CLOSE_APERTURE_M,
                    p_k_m=[0.4, 0.0, 0.02],
                    p_open_run_start_m=[0.4, 0.0, 0.10],
                    approach_axis_world=[0.0, 0.0, -1.0],
                    next_stage_target_pos_m=[0.4, 0.0, 0.15],
                )
            return None

        sched.run_stage_plan(
            plan_id="p_miss",
            plan=plan,
            action=action,
            receipt=receipt,
            default_arm="arm0",
            failed_reasons=("tracking_error",),
            on_stage_progress=lambda _sid: None,
            on_pause=lambda *_a, **_kw: None,
            on_carry_slip_hold=lambda: ({"confirmed": True}, lambda: None),
            run_stage=_run_stage,
            compute_facts=lambda _b, _e: {"measured_aperture_m": 0.0015, "jaw_delta": -0.95},
            is_downward_move=lambda _r, _b: False,
            post_grasp_recheck=True,
            guard_parameters={"empty_close_aperture_m": PANDA_EMPTY_CLOSE_APERTURE_M, "max_aperture_m": 0.08},
            evaluate_prehensile=_eval_pre,
        )
        self.assertEqual(ran, ["descend", "close"])  # lift was NEVER executed!
        self.assertEqual(receipt["status"], "stopped")
        self.assertEqual(receipt["stop_reason"], "grasp_missed")
        self.assertEqual(receipt["reason"], "grasp_missed")
        self.assertTrue(receipt["empty_grasp_warning"])
        self.assertEqual(receipt["stage_results"]["lift"]["status"], "pending")

    def test_signed_3d_contact_vectors_on_quaternion_and_angles_and_wiener_shrinkage(self) -> None:
        robot_state = {
            "arms": {
                "arm0": {
                    "ee_pose": {
                        "source_kind": "measurement",
                        "tcp_config_id": "libero-panda-grip-site-v1",
                        "frame_id": "franka_base",
                        "position_m": [0.412, -0.018, 0.055],
                        "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
                    }
                }
            }
        }
        quat_action = {
            "frame_id": "franka_base",
            "path": {
                "waypoints": [
                    {"arm0": {"position_m": [0.400, 0.000, 0.030], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}}
                ]
            },
        }
        fb_quat = panda_grasp_contact.contact_target_feedback(quat_action, robot_state)
        self.assertTrue(fb_quat["arms"]["arm0"]["available"])
        np.testing.assert_allclose(
            fb_quat["arms"]["arm0"]["position_error_vector_m"], [0.012, -0.018, 0.025], atol=1e-6
        )
        summary = build_contact_block_summary(
            "m1",
            "arm0",
            {"position_m": [0.400, 0.000, 0.030]},
            {"position_m": [0.412, -0.018, 0.055]},
            fb_quat,
        )
        self.assertEqual(summary["signed_offset_m"], [0.012, -0.018, 0.025])

        # NaN-safe Wiener/Stein ray shrinkage (Astra A-1): zero division & NaN safe + 2-strike zoom
        nudge_zero = compute_wiener_shrunk_directional_nudge([0.3, 0.1, 0.05], [0.3, 0.1, 0.05])
        self.assertEqual(nudge_zero["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])
        self.assertFalse(nudge_zero["recommend_wrist_zoom"])

        nudge_nan = compute_wiener_shrunk_directional_nudge([float("nan"), 0.1, 0.05], [0.3, 0.1, 0.05])
        self.assertEqual(nudge_nan["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])
        self.assertTrue(nudge_nan["recommend_wrist_zoom"])

        nudge_unscaled = compute_wiener_shrunk_directional_nudge(
            [0.35, 0.10, 0.12],
            [0.30, 0.10, 0.05],
            depth_scale_source="unscaled_relative",
        )
        self.assertEqual(nudge_unscaled["shrinkage_gains_camera"][2], 0.0)

        nudge_2strike = compute_wiener_shrunk_directional_nudge(
            [0.35, 0.10, 0.05], [0.30, 0.10, 0.05], consecutive_misses_on_object=2
        )
        self.assertTrue(nudge_2strike["recommend_wrist_zoom"])
        self.assertEqual(nudge_2strike["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])


class Step3ErgonomicSolversTests(unittest.TestCase):
    def test_solve_grasp_pose_triad_gram_schmidt_collinear_cradle_and_pose_forms(self) -> None:
        # Collinear triad axes must raise ValueError("collinear_triad_axes...")
        with self.assertRaisesRegex(ValueError, "collinear_triad_axes"):
            solve_grasp_pose_triad(
                embodiment_spec="libero-franka-panda",
                contact_point_m=[0.40, 0.0, 0.10],
                approach_axis_world=[0.0, 0.0, -1.0],
                closing_axis_world=[0.0, 0.0, -2.0],
            )

        # Non-unit, non-orthogonal vectors auto-orthonormalize via Gram-Schmidt across Panda, X5, and SO-101
        for rid, target_pt in (
            ("libero-franka-panda", [0.42, 0.05, 0.12]),
            ("arx-x5", [0.32, 0.10, 0.15]),
            ("so101", [0.22, 0.0, 0.08]),
        ):
            spec = {"libero-franka-panda": libero_franka_panda_spec, "arx-x5": arx_x5_spec, "so101": so101_spec}[rid]()
            res = solve_grasp_pose_triad(
                embodiment_spec=spec,
                contact_point_m=target_pt,
                approach_axis_world=[0.0, 0.0, -2.5],
                closing_axis_world=[1.5, 0.2, -0.4],  # non-unit & non-orthogonal!
                object_width_m=0.032,
            )
            self.assertTrue(res["ok"], f"{rid} failed triad IK: {res}")
            R_tcp = np.asarray(res["R_world_tcp"], dtype=np.float64)
            np.testing.assert_allclose(R_tcp.T @ R_tcp, np.eye(3), atol=1e-6)
            self.assertAlmostEqual(float(np.linalg.det(R_tcp)), 1.0, places=6)
            if "grasp_angles" in spec.pose_input_forms:
                self.assertIn("angles_deg", res["pose"])
            if "jaw_grasp_centre" in spec.pose_input_forms:
                self.assertIn("grasp_centre_m", res["pose"])
                self.assertNotIn("angles_deg", res["pose"])

        # Slanted cradle coupling: axial bottle grasp (held_axis_local || a_local) rejected; side-body grasp succeeds!
        cradle_normal = [0.0, -math.sin(math.radians(25.0)), math.cos(math.radians(25.0))]
        bad_cradle = solve_grasp_pose_triad(
            embodiment_spec="libero-franka-panda",
            contact_point_m=[0.42, 0.0, 0.18],
            approach_axis_world=[0.0, 0.0, -1.0],
            closing_axis_world=[1.0, 0.0, 0.0],
            cradle_plane_normal=cradle_normal,
            held_axis_local=[0.0, 0.0, 1.0],  # collinear with Panda a_local=(0,0,1)
        )
        self.assertFalse(bad_cradle["ok"])
        self.assertTrue(bad_cradle["cradle_axial_grasp_incompatible"])

        ok_cradle = solve_grasp_pose_triad(
            embodiment_spec="libero-franka-panda",
            contact_point_m=[0.42, 0.0, 0.18],
            approach_axis_world=[0.0, 0.0, -1.0],
            closing_axis_world=[1.0, 0.0, 0.0],
            cradle_plane_normal=cradle_normal,
            held_axis_local=[0.0, 1.0, 0.0],  # side-body grasp perpendicular to a_local!
        )
        self.assertTrue(ok_cradle["ok"], ok_cradle)

    def test_coupled_offset_place_ik_zero_88mm_twin_error_across_panda_x5_so101_and_mobile(self) -> None:
        # 1. 7-DoF Panda with 44 mm bowl-rim lever arm + single flying-pixel outlier + forced 180-deg wrist twin!
        panda = libero_franka_panda_spec()
        model = load_panda_model()
        q_grasp = [0.0, -0.161, 0.0, -2.445, 0.0, 2.227, 0.7854]
        T_closed = panda_fk(model, q_grasp, link=PANDA_TCP_LINK)
        p_rim = T_closed[:3, 3].copy()
        p_bowl_cen = p_rim + np.array([0.044, 0.0, -0.020])  # 44 mm lateral rim offset, center 20 mm below rim

        # Generate 50 bowl bottom points at z = p_bowl_cen[2] - 0.030 PLUS 1 flying-pixel outlier 90 mm lower!
        rng = np.random.default_rng(42)
        xy_ring = rng.uniform(-0.04, 0.04, size=(50, 2))
        bowl_pts = np.column_stack([p_bowl_cen[0] + xy_ring[:, 0], p_bowl_cen[1] + xy_ring[:, 1], np.full(50, p_bowl_cen[2] - 0.030)])
        bowl_pts = np.vstack([bowl_pts, [[p_bowl_cen[0], p_bowl_cen[1], p_bowl_cen[2] - 0.120]]])  # 1 outlier!

        off = compute_in_hand_rigid_offset(
            p_obj_pre_m=p_bowl_cen,
            p_contact_pre_m=p_rim,
            T_world_tcp_closed=T_closed,
            embodiment_spec=panda,
            object_points_world_m=bowl_pts,
        )

        # Force IK seed near joint7 = 2.65 rad and request nominal R rotated +170 deg so sym_idx=1 (180-deg twin!) wins!
        q_seed_near_lim = [0.0, -0.161, 0.0, -2.445, 0.0, 2.227, 2.65]
        T_seed = panda_fk(model, q_seed_near_lim, link=PANDA_TCP_LINK)
        q_nom_170 = quat_multiply_wxyz(
            rotmat_to_quat_wxyz(T_seed[:3, :3]),
            np.array([math.cos(math.radians(85.0)), 0.0, 0.0, math.sin(math.radians(85.0))]),
        )
        R_nom_170 = quat_wxyz_to_rotmat(q_nom_170)
        plate_target = [0.42, 0.08, 0.020]

        place_twin = solve_coupled_offset_place_ik(
            embodiment_spec=panda,
            target_point_m=plate_target,
            surface_normal_world=(0.0, 0.0, 1.0),
            nominal_rot_world_tcp=R_nom_170,
            r_local_m=off["r_local_m"],
            held_points_local_m=off["held_points_local_m"],
            release_clearance_m=0.005,
            preserve_held_yaw=False,
            held_symmetry_order=0,
            seed_q_rad=q_seed_near_lim,
        )
        self.assertTrue(place_twin["ok"], place_twin)
        self.assertEqual(place_twin["selected_symmetry_index"], 1)  # 180-deg twin selected!
        # ZERO 88 mm twin error: tangent alignment < 1 mm AND q_10 bottom clearance == 5 mm (immune to 1 outlier!)
        self.assertLess(place_twin["tangent_alignment_error_m"], 0.001, place_twin)
        self.assertAlmostEqual(place_twin["placed_bottom_clearance_m"], 0.005, delta=0.001)

        # Verify symmetry is strictly BLOCKED when preserve_held_yaw=True, n_sym=3 (odd C_3!), or horizontal axis!
        blocked_yaw = solve_coupled_offset_place_ik(
            embodiment_spec=panda,
            target_point_m=plate_target,
            nominal_rot_world_tcp=R_nom_170,
            r_local_m=off["r_local_m"],
            preserve_held_yaw=True,
            seed_q_rad=q_seed_near_lim,
        )
        self.assertFalse(blocked_yaw["allow_place_symmetry"])

        blocked_c3 = solve_coupled_offset_place_ik(
            embodiment_spec=panda,
            target_point_m=plate_target,
            nominal_rot_world_tcp=R_nom_170,
            r_local_m=off["r_local_m"],
            preserve_held_yaw=False,
            held_symmetry_order=3,
            seed_q_rad=q_seed_near_lim,
        )
        self.assertFalse(blocked_c3["allow_place_symmetry"])

        blocked_horiz = solve_coupled_offset_place_ik(
            embodiment_spec=panda,
            target_point_m=plate_target,
            nominal_rot_world_tcp=R_nom_170,
            r_local_m=off["r_local_m"],
            preserve_held_yaw=False,
            held_symmetry_axis_world=(1.0, 0.0, 0.0),  # perpendicular to top-down a_w!
            seed_q_rad=q_seed_near_lim,
        )
        self.assertFalse(blocked_horiz["allow_place_symmetry"])

        # 2. Tilted surface normal + mobile T_world_base on 6-DoF ARX-X5 (< 1 mm tangent error!)
        x5 = arx_x5_spec()
        T_wb_mobile = np.array(
            [[1.0, 0.0, 0.0, 0.50], [0.0, 1.0, 0.0, -0.25], [0.0, 0.0, 1.0, 0.10], [0.0, 0.0, 0.0, 1.0]]
        )
        tilted_n = [0.0, -math.sin(math.radians(12.0)), math.cos(math.radians(12.0))]
        R_x5 = x5.chain("left").end_effector.tool_basis.top_down_rot_world_tcp(
            world_down=(-tilted_n[0], -tilted_n[1], -tilted_n[2]),
            world_closing_ref=(1.0, 0.0, 0.0),
        )
        place_x5 = solve_coupled_offset_place_ik(
            embodiment_spec=x5,
            arm="left",
            target_point_m=[0.82, -0.15, 0.25],
            surface_normal_world=tilted_n,
            nominal_rot_world_tcp=R_x5,
            r_local_m=[0.1501, 0.035, 0.0],
            release_clearance_m=0.006,
            T_world_base=T_wb_mobile,
        )
        self.assertTrue(place_x5["ok"], place_x5)
        self.assertLess(place_x5["tangent_alignment_error_m"], 0.001)
        self.assertAlmostEqual(place_x5["placed_bottom_clearance_m"], 0.006, delta=0.001)

        # 3. 5-DoF SO-101 asymmetric rotary jaw sweep compensation (< 1 mm accuracy!)
        so101 = so101_spec()
        T_so_closed = np.eye(4, dtype=np.float64)
        T_so_closed[:3, :3] = so101.chain("right").end_effector.tool_basis.top_down_rot_world_tcp()
        T_so_closed[:3, 3] = [0.23, 0.0, 0.05]
        off_so = compute_in_hand_rigid_offset(
            p_obj_pre_m=[0.20, 0.0, 0.05],
            p_contact_pre_m=[0.20, 0.0, 0.05],
            T_world_tcp_closed=T_so_closed,
            embodiment_spec=so101,
            arm="right",
            measured_aperture_m=0.040,
        )
        expected_anchor_x = 0.23 - float(so101_cad.grasp_centre_tcp_offset_m(0.040)[0])
        self.assertAlmostEqual(off_so["p_obj_closed_world_m"][0], expected_anchor_x, places=4)
        place_so = solve_coupled_offset_place_ik(
            embodiment_spec=so101,
            arm="right",
            target_point_m=[0.21, 0.02, 0.04],
            nominal_rot_world_tcp=T_so_closed[:3, :3],
            r_local_m=off_so["r_local_m"],
            release_clearance_m=0.005,
        )
        self.assertTrue(place_so["ok"], place_so)
        self.assertFalse(place_so["allow_place_symmetry"])
        self.assertLess(place_so["tangent_alignment_error_m"], 0.001)

    def test_solve_wrist_look_at_pose_monotone_180_antiparallel_and_nadir_across_embodiments(self) -> None:
        # 1. Verify objective loss is strictly monotone from 180 deg -> 90 deg -> 0 deg (Astra A-2)
        target = np.array([0.40, 0.0, 0.05])
        T_0 = np.eye(4)
        T_0[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])  # z_c = [0,0,-1] == +d_hat
        T_0[:3, 3] = [0.40, 0.0, 0.23]
        T_90 = T_0.copy()
        T_90[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # z_c = [1,0,0] (90 deg)
        T_180 = np.eye(4)  # z_c = [0,0,+1] == -d_hat (exact 180 deg anti-parallel!)
        T_180[:3, 3] = [0.40, 0.0, 0.23]

        loss_0, meta_0 = wrist_look_at_objective_loss(T_0, target, standoff_m=0.18)
        loss_90, _ = wrist_look_at_objective_loss(T_90, target, standoff_m=0.18)
        loss_180, meta_180 = wrist_look_at_objective_loss(T_180, target, standoff_m=0.18)
        self.assertGreater(loss_180, loss_90)
        self.assertGreater(loss_90, loss_0)
        self.assertTrue(meta_0["nadir_up_ref_used"])  # |d_hat . z_w| == 1.0 > 0.98!
        self.assertAlmostEqual(meta_180["optical_axis_error_deg"], 180.0, places=4)

        # 2. Solve from an exact 180-deg anti-parallel camera mount (looking straight UP at home!) + nadir target
        T_lc_eye = np.eye(4, dtype=np.float64)
        T_lc_eye[:3, 3] = [0.03, 0.0, 0.02]
        # On Panda at q=[0, -0.2, 0, -2.2, 0, 2.0, 0], panda_hand +Z points down; flip T_lc so z_c points UP (+Z_world = -d_hat!)
        T_lc_anti = np.array(
            [[1.0, 0.0, 0.0, 0.03], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.02], [0.0, 0.0, 0.0, 1.0]]
        )
        res_panda = solve_wrist_look_at_pose(
            embodiment_spec="libero-franka-panda",
            target_point_m=[0.42, 0.0, 0.05],
            T_link_camera=T_lc_anti,
            standoff_m=0.18,
            seed_q_rad=[0.0, -0.2, 0.0, -2.2, 0.0, 2.0, 0.0],
        )
        self.assertTrue(res_panda["ok"], res_panda)
        self.assertLessEqual(res_panda["optical_axis_error_deg"], 3.0)
        self.assertEqual(len(res_panda["stages"]), 2)
        self.assertEqual(res_panda["stages"][1]["kind"], "observe")

        # 3. Solve on 6-DoF ARX-X5 and 5-DoF SO-101!
        res_x5 = solve_wrist_look_at_pose(
            embodiment_spec="arx-x5",
            arm="left",
            target_point_m=[0.35, 0.05, 0.04],
            T_link_camera=np.array([[0.0, 0.0, 1.0, 0.05], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.03], [0.0, 0.0, 0.0, 1.0]]),
            standoff_m=0.18,
        )
        self.assertTrue(res_x5["ok"], res_x5)
        self.assertLessEqual(res_x5["optical_axis_error_deg"], 3.0)

        res_so101 = solve_wrist_look_at_pose(
            embodiment_spec="so101",
            arm="right",
            target_point_m=[0.24, 0.0, 0.02],
            T_link_camera=T_lc_eye,
            standoff_m=0.16,
        )
        self.assertTrue(res_so101["ok"], res_so101)
        self.assertLessEqual(res_so101["optical_axis_error_deg"], 3.0)

    def test_wrist_look_at_objective_is_continuous_where_the_optical_axis_meets_the_roll_reference(self) -> None:
        # Nadir view (target straight below) with z_c antiparallel to the roll reference x_base: u_ref has no
        # image-plane component there, so the upright-roll term must fade continuously instead of jumping with
        # 1e-4 rad rotations (a jump stalls the finite-difference L-BFGS-B look-at solve at its seed).
        target = np.array([0.24, 0.0, 0.0])
        base = np.eye(4)
        base[:3, :3] = np.column_stack([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # z_c = -x_base
        base[:3, 3] = target + np.array([0.0, 0.0, 0.16])
        loss0, meta0 = wrist_look_at_objective_loss(base, target, standoff_m=0.16)
        self.assertTrue(meta0["nadir_up_ref_used"])

        def rotated(axis, angle_rad):
            k = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
            skew = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
            rot = np.eye(3) + math.sin(angle_rad) * skew + (1.0 - math.cos(angle_rad)) * skew @ skew
            out = base.copy()
            out[:3, :3] = rot @ base[:3, :3]
            return out

        # The smooth terms move by at most ~(w_a + 2.5 w_psi) * angle ~ 1e-4 here; a roll-term jump is ~0.1 at any angle.
        for axis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.7, 0.2]):
            for angle in (1e-5, -1e-5):
                loss, _ = wrist_look_at_objective_loss(rotated(axis, angle), target, standoff_m=0.16)
                self.assertLess(abs(loss - loss0), 1e-3, (axis, angle, loss, loss0))

    def test_look_at_aims_the_calibrated_so101_wrist_camera_and_fails_typed_without_one(self) -> None:
        # The SO-101 wrist camera sits ~7 cm off gripper_link with its optical axis far from any link axis: aiming the
        # link (an identity mount) leaves the real camera >100 deg off target. Both look-at entry points must aim
        # FK(q) @ T_link_camera of the formal calibration, and refuse when they cannot.
        from ni_rua.core.tool_errors import ToolInputError
        from ni_rua.robot.model.kinematics import fk_manifest
        from ni_rua.robot.motion.motion_tolerance import LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG, LOOK_AT_MAX_STANDOFF_ERROR_M
        from ni_rua.runtime.actions.unified_actions import compile_request
        from support.embodiment_golden import compile_harness

        root = self.enterContext(tempfile.TemporaryDirectory())
        harness = compile_harness("so101", root)
        self.addCleanup(harness.robot.close)
        self.addCleanup(harness.store.close)
        latest = harness.latest
        obs_id = latest["observation_id"]
        calibration = harness.geometry.camera(harness.identity, obs_id, "wrist")["calibration"]
        model = harness.geometry.store.resolve_json(latest["robot_model_ref"])
        joints = list(so101_spec().chain("right").arm_joint_names)
        T_link_camera = np.asarray(calibration["T_link_camera"], dtype=float)
        target = np.array([0.24, 0.0, 0.02])

        def camera_axis_error_deg(q_rad):
            poses = fk_manifest(model, dict(zip(joints, q_rad)), require_source_kind=False)
            camera = poses[calibration["link_name"]] @ T_link_camera
            ray = (target - camera[:3, 3]) / np.linalg.norm(target - camera[:3, 3])
            return math.degrees(math.acos(float(np.clip(camera[:3, 2] @ ray, -1.0, 1.0))))

        def inspect(**request):
            return harness.invoke("geometry_query", {"request": dict(
                kind="wrist_inspect_pose", arm="right", target_point_m=target.tolist(), standoff_m=0.16, **request)},
                {"tool_call_id": "gq_look"}, role="actor")

        value = inspect().data["value"]
        self.assertTrue(value["ok"], value)
        self.assertEqual((value["camera_id"], value["camera_parent_link"]), ("wrist", calibration["link_name"]))
        self.assertLessEqual(camera_axis_error_deg(value["q_rad"]), LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG)
        self.assertAlmostEqual(camera_axis_error_deg(value["q_rad"]), value["optical_axis_error_deg"], delta=0.05)
        self.assertEqual(value["tolerances"], {"optical_axis_deg": LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG,
                                               "standoff_m": LOOK_AT_MAX_STANDOFF_ERROR_M})

        def look_at(position_m):
            return compile_request(harness, {"observation_id": obs_id, "stages": [
                {"id": "v1", "kind": "look_at", "arm": "right", "position_m": position_m, "standoff_m": 0.16}]})

        stages = {stage["id"]: stage for stage in look_at(target.tolist())["stages"]}
        self.assertEqual(set(stages), {"v1/move", "v1/observe"})
        waypoint = stages["v1/move"]["action"]["path"]["waypoints"][0]["right"]
        np.testing.assert_allclose(waypoint["position_m"], value["position_m"], atol=2e-3)  # same seed, same solve
        with self.assertRaisesRegex(ValueError, "^look_at_unsolved:v1:camera=wrist,.*,standoff_requested_m=0.160,"
                                                f".*,max_optical_axis_error_deg={LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG:g},"
                                                f"max_standoff_error_m={LOOK_AT_MAX_STANDOFF_ERROR_M:g}$"):
            look_at([1.5, 0.0, 0.02])  # beyond SO-101 reach: no pose is emitted
        with self.assertRaises(ToolInputError) as refused:
            inspect(camera_id="fixed")  # the fixed scene camera has no link mount on the arm
        self.assertEqual(refused.exception.code, "wrist_look_at_camera_has_no_link_mount:fixed")

    def test_4dof_submanifold_and_compliance_presets_and_orthogonal_residual(self) -> None:
        # 1. Construct a synthetic 4-DoF chain (like Metaworld sawyer-xyz: 4 joints) on Panda's URDF
        panda = libero_franka_panda_spec()
        ch7 = panda.chain("arm0")
        ch4 = KinematicChainSpec(
            chain_id="arm0",
            arm_joint_names=ch7.arm_joint_names[:4],
            continuous_roll_joint_indices=(),
            home_q_rad=ch7.home_q_rad[:4],
            joint_lower_rad=ch7.joint_lower_rad[:4],
            joint_upper_rad=ch7.joint_upper_rad[:4],
            velocity_limit_rad_s=ch7.velocity_limit_rad_s[:4],
            end_effector=EndEffectorSpec(
                ee_id="sawyer-4dof-ee",
                kind="parallel_jaw_symmetric",
                tool_basis=ToolFrameBasis(
                    tcp_link=ch7.end_effector.tool_basis.tcp_link,
                    tcp_config_id="sawyer-4dof-tcp",
                    approach_axis_local=(0.0, 0.0, 1.0),
                    closing_axis_local=(1.0, 0.0, 0.0),
                    rotational_symmetry_order=2,
                ),
                actuator_joint_names=ch7.end_effector.actuator_joint_names,
                grasp_reference_mode="tcp_offset",
                empty_close_aperture_m=0.0,
                full_open_aperture_m=0.08,
            ),
            collision_links=ch7.collision_links,
        )
        spec_4dof = EmbodimentSpec(
            robot_model_id="synthetic-4dof",
            display_name="Synthetic 4-DoF",
            urdf_package_dir=panda.urdf_package_dir,
            urdf_archive_member=panda.urdf_archive_member,
            base_mobility="fixed",
            chains=(ch4,),
            max_simultaneous_chains=1,
            pose_input_forms=frozenset({"position_only"}),
            speed_scale_bounds=panda.speed_scale_bounds,
            gripper_speed_scale_bounds=panda.gripper_speed_scale_bounds,
            tolerance_presets=panda.tolerance_presets,
            default_tolerance_preset=panda.default_tolerance_preset,
            max_position_tolerance_m=panda.max_position_tolerance_m,
            max_orientation_tolerance_rad=panda.max_orientation_tolerance_rad,
            stall_guard_presets_m=panda.stall_guard_presets_m,
            tracking_divergence_range_m=panda.tracking_divergence_range_m,
            default_motion_thresholds=panda.default_motion_thresholds,
        )
        # Request an impossible upside-down orientation on 4-DoF -> explicit infeasible_approach_for_embodiment!
        infeas_4dof = solve_grasp_pose_triad(
            embodiment_spec=spec_4dof,
            contact_point_m=[0.35, 0.0, 0.25],
            approach_axis_world=[0.0, 1.0, 0.0],
            closing_axis_world=[0.0, 0.0, 1.0],
            allow_tilt=False,
        )
        if not infeas_4dof["ok"]:
            self.assertEqual(infeas_4dof["reason"], "infeasible_approach_for_embodiment")

        # 2. Compliance presets: touchdown NEVER uses diagonal dp/||dp||!
        td = resolve_compliance_preset(
            "touchdown",
            delta_pos_m=[0.12, 0.08, -0.10],  # 55-deg diagonal descent!
            support_normal_world=[0.0, 0.0, 1.0],
        )
        self.assertEqual(td.mode, "directional_contact")
        np.testing.assert_allclose(td.contact_direction_world, (0.0, 0.0, -1.0), atol=1e-9)

        with self.assertRaisesRegex(ValueError, "ambiguous_compliance_direction"):
            resolve_compliance_preset("touchdown", delta_pos_m=[0.10, 0.0, -0.10])

        pp = resolve_compliance_preset(
            "push_planar",
            delta_pos_m=[0.10, 0.0, -0.05],
            support_normal_world=[0.0, 0.0, 1.0],
        )
        self.assertEqual(pp.mode, "compliant_push")
        np.testing.assert_allclose(pp.contact_direction_world, (1.0, 0.0, 0.0), atol=1e-9)

        # (I - P_c)e decomposition: 25 mm axial lag + 2 mm lateral error -> ||e_orth|| == 2 mm!
        e_comp, e_orth, n_lag = decompose_compliant_residual(
            np.array([0.002, 0.0, -0.025]),
            td,
            d_hat_world=np.array([0.0, 0.0, -1.0]),
        )
        self.assertAlmostEqual(n_lag, 0.025, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(e_orth)), 0.002, places=6)

        # ComplianceTracker normal lag cap (<= 35 mm) + orthogonal divergence immunity
        T_s = np.eye(4)
        T_s[:3, 3] = [0.40, 0.0, 0.10]
        T_g = np.eye(4)
        T_g[:3, 3] = [0.40, 0.0, 0.02]
        tracker = ComplianceTracker(
            T_start_world=T_s,
            T_nom_world=T_g,
            compliance=td,
            controller=libero_contract.libero_controller_capabilities(),
            pos_tol_m=0.010,
            ori_tol_rad=0.15,
            max_tracking_divergence_m=0.015,
        )
        # Even if planned x_ref is 60 mm below T_s, prepare_step_command caps normal lag at <= 35 mm!
        _, x_ref_capped, _, _ = tracker.prepare_step_command(T_s, np.array([0.40, 0.0, 0.04]), np.eye(3))
        self.assertGreaterEqual(float(x_ref_capped[2]), 0.10 - 0.035 - 1e-9)

        # 3. plan_interaction_waypoints_stages: OSC_POSE vs position-controlled guarded substeps
        plan_panda = plan_interaction_waypoints_stages(
            embodiment_spec="libero-franka-panda",
            interaction_kind="linear_push",
            start_point_m=[0.38, -0.05, 0.04],
            direction_world=[0.0, 1.0, 0.0],
            stroke_m=0.10,
        )
        self.assertTrue(plan_panda["ok"], plan_panda)
        self.assertEqual(plan_panda["execution_strategy"], "osc_pose_compliant_servo")
        self.assertEqual(len(plan_panda["stages"]), 2)

        pos_ctrl = ControllerCapabilities(
            control_mode="joint_position",
            execution_semantics="direct_joint_servo",
            supports_variable_stiffness=False,
            nominal_translational_kp_n_per_m=None,
            max_step_pos_delta_m=0.02,
            max_step_ori_delta_rad=0.2,
            has_gravity_sag=False,
            native_action_hz=20.0,
        )
        plan_so = plan_interaction_waypoints_stages(
            embodiment_spec="so101",
            arm="right",
            interaction_kind="prismatic_pull",
            start_point_m=[0.24, 0.0, 0.06],
            direction_world=[-1.0, 0.0, 0.0],
            stroke_m=0.08,
            controller_capabilities=pos_ctrl,
        )
        self.assertTrue(plan_so["ok"], plan_so)
        self.assertEqual(plan_so["execution_strategy"], "guarded_position_substeps")
        self.assertGreater(len(plan_so["stages"]), 2)

    def test_spatial_proxy_planning_failed_counterfactuals(self) -> None:
        proxy = EmbodimentSpatialProxy("libero-franka-panda")
        T_far = np.eye(4, dtype=np.float64)
        T_far[:3, 3] = [2.5, 0.0, 1.8]  # unreachable outside arm span
        sol = proxy.solve_ik("arm0", T_far, [0.0, -0.2, 0.0, -2.2, 0.0, 2.0, 0.78])
        self.assertFalse(sol["converged"])
        self.assertIn("saturated_joints", sol)
        self.assertIn("feasible_alternatives", sol)
        self.assertEqual(len(sol["nearest_reachable_position_m"]), 3)

    def test_council_premerge_regressions_schema_roll_nan_and_open_run_origin(self) -> None:
        from dataclasses import replace
        import jsonschema
        from ni_rua.apps.evaluation.robot_matrix import build_registered_run_contracts
        from ni_rua.runtime.actions.robot_action_schema import build as build_robot_action_schema

        contracts = build_registered_run_contracts(allow_shell=False, include_compliance=True)
        by_robot = {robot_id: (profile, contract) for (_env_id, robot_id), (profile, contract) in contracts.items()}

        # 1. Stage schema validation across Panda (impedance), ARX-X5 (position), and SO-101 (position)
        panda_prof, panda_contract = by_robot["libero-franka-panda"]
        panda_schema = build_robot_action_schema(panda_prof, contract=panda_contract).tool["inputSchema"]
        plan_panda = plan_interaction_waypoints_stages(
            embodiment_spec=panda_contract.embodiment,
            interaction_kind="prismatic_pull",
            start_point_m=[0.42, 0.0, 0.14],
            direction_world=[-1.0, 0.0, 0.0],
            stroke_m=0.08,
            grasp_handle=True,
        )
        self.assertTrue(plan_panda["ok"], plan_panda)
        self.assertIn("task_stiffness_scale", plan_panda["compliance"])
        self.assertIn("max_preload_hold_m", plan_panda["compliance"])
        stroke_stage = plan_panda["stages"][-1]
        self.assertIn("compliance", stroke_stage)
        self.assertNotIn("task_stiffness_scale", stroke_stage["compliance"])
        self.assertNotIn("max_preload_hold_m", stroke_stage["compliance"])
        jsonschema.validate({"mode": "execute_if_clean", "stages": plan_panda["stages"]}, panda_schema)

        # Tight max_position_tolerance_m clamps slide_hinge lateral_tolerance_m (0.035 -> 0.020)
        tight_panda = replace(panda_contract.embodiment, max_position_tolerance_m=0.020)
        plan_tight = plan_interaction_waypoints_stages(
            embodiment_spec=tight_panda,
            interaction_kind="prismatic_pull",
            start_point_m=[0.42, 0.0, 0.14],
            direction_world=[-1.0, 0.0, 0.0],
            stroke_m=0.06,
        )
        self.assertLessEqual(plan_tight["stages"][-1]["compliance"]["lateral_tolerance_m"], 0.020)

        x5_prof, x5_contract = by_robot["arx-x5"]
        x5_schema = build_robot_action_schema(x5_prof, contract=x5_contract).tool["inputSchema"]
        plan_x5 = plan_interaction_waypoints_stages(
            embodiment_spec=x5_contract.embodiment,
            arm="left",
            interaction_kind="prismatic_pull",
            start_point_m=[0.32, 0.12, 0.14],
            direction_world=[-1.0, 0.0, 0.0],
            stroke_m=0.06,
        )
        self.assertTrue(plan_x5["ok"], plan_x5)
        for st in plan_x5["stages"]:
            self.assertNotIn("compliance", st)
        jsonschema.validate({"mode": "execute_if_clean", "stages": plan_x5["stages"]}, x5_schema)

        so_prof, so_contract = by_robot["so101"]
        so_schema = build_robot_action_schema(so_prof, contract=so_contract).tool["inputSchema"]
        plan_so = plan_interaction_waypoints_stages(
            embodiment_spec=so_contract.embodiment,
            arm="right",
            interaction_kind="prismatic_pull",
            start_point_m=[0.22, 0.0, 0.06],
            direction_world=[-1.0, 0.0, 0.0],
            stroke_m=0.05,
        )
        self.assertTrue(plan_so["ok"], plan_so)
        for st in plan_so["stages"]:
            self.assertNotIn("compliance", st)
        jsonschema.validate({"mode": "execute_if_clean", "stages": plan_so["stages"]}, so_schema)

        # 2. Upright 0-deg wrist camera roll strictly beats upside-down 180-deg roll
        T_upright = np.eye(4, dtype=np.float64)
        # Camera at [0.2, 0, 0.2] looking along +X ([1, 0, 0]) toward [0.38, 0, 0.2]:
        # Upright OpenCV camera: z_c = +X, x_c = -Y, y_c = -Z (so -y_c = +Z = u_ref)
        T_upright[:3, 0] = [0.0, -1.0, 0.0]
        T_upright[:3, 1] = [0.0, 0.0, -1.0]
        T_upright[:3, 2] = [1.0, 0.0, 0.0]
        T_upright[:3, 3] = [0.20, 0.0, 0.20]
        T_inverted = T_upright.copy()
        T_inverted[:3, 0] = [0.0, 1.0, 0.0]
        T_inverted[:3, 1] = [0.0, 0.0, 1.0]  # -y_c = -Z (upside-down!)
        loss_up, meta_up = wrist_look_at_objective_loss(T_upright, [0.38, 0.0, 0.20], standoff_m=0.18)
        loss_inv, meta_inv = wrist_look_at_objective_loss(T_inverted, [0.38, 0.0, 0.20], standoff_m=0.18)
        self.assertAlmostEqual(meta_up["image_roll_deg"], 0.0, places=4)
        self.assertAlmostEqual(abs(meta_inv["image_roll_deg"]), 180.0, places=4)
        self.assertLess(loss_up, loss_inv)

        # 3. NaN noise_std_camera_m forces gain=0 & recommend_wrist_zoom=True; NaN target includes camera_frame_delta_m
        nudge_nan_target = compute_wiener_shrunk_directional_nudge([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0])
        self.assertEqual(nudge_nan_target["camera_frame_delta_m"], [0.0, 0.0, 0.0])
        nudge_nan_noise = compute_wiener_shrunk_directional_nudge(
            [0.35, 0.10, 0.05],
            [0.30, 0.10, 0.05],
            noise_std_camera_m=(float("nan"), 0.008, 0.018),
        )
        self.assertEqual(nudge_nan_noise["shrinkage_gains_camera"][0], 0.0)
        self.assertTrue(nudge_nan_noise["recommend_wrist_zoom"])
        self.assertEqual(nudge_nan_noise["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])

    def test_plan_interaction_waypoints_hinge_arc_and_aliases_schema_parity(self) -> None:
        import jsonschema
        from ni_rua.apps.evaluation.robot_matrix import build_registered_run_contracts
        from ni_rua.runtime.actions.robot_action_schema import build as build_robot_action_schema

        contracts = build_registered_run_contracts(allow_shell=False, include_compliance=True)
        by_robot = {robot_id: (profile, contract) for (_env_id, robot_id), (profile, contract) in contracts.items()}

        # Circular hinge_arc & articulated_arc on Panda (impedance), ARX-X5 (position), and SO-101 (position)
        test_rows = [
            ("libero-franka-panda", "arm0", [0.42, 0.0, 0.14], [0.42, -0.18, 0.14], True),
            ("arx-x5", "left", [0.32, 0.12, 0.14], [0.32, -0.04, 0.14], False),
            ("so101", "right", [0.22, 0.0, 0.06], [0.22, -0.10, 0.06], False),
        ]
        for robot_id, arm_id, p_start, p_pivot, expect_compliance in test_rows:
            prof, contract = by_robot[robot_id]
            ra_schema = build_robot_action_schema(prof, contract=contract).tool["inputSchema"]
            for kind in ("hinge_arc", "articulated_arc"):
                plan = plan_interaction_waypoints_stages(
                    embodiment_spec=contract.embodiment,
                    arm=arm_id,
                    interaction_kind=kind,
                    start_point_m=p_start,
                    hinge_axis_world=[0.0, 0.0, 1.0],
                    hinge_pivot_m=p_pivot,
                    arc_angle_rad=math.radians(30.0),
                    controller_capabilities=contract.backend.controller,
                    implemented_stage_fields=contract.backend.implemented_stage_fields,
                    grasp_handle=True,
                )
                self.assertTrue(plan["ok"], (robot_id, kind, plan))
                self.assertEqual(plan["compliance_preset"], "slide_hinge")
                self.assertEqual(plan["compliance"]["mode"], "articulated_arc")
                self.assertGreaterEqual(len(plan["waypoints_m"]), 3)
                # Every circular arc waypoint preserves constant distance to hinge_pivot_m
                pivot_arr = np.asarray(p_pivot, dtype=np.float64)
                r0 = float(np.linalg.norm(np.asarray(p_start, dtype=np.float64) - pivot_arr))
                for wp in plan["waypoints_m"]:
                    self.assertAlmostEqual(float(np.linalg.norm(np.asarray(wp) - pivot_arr)), r0, delta=2e-3)
                arc_stages = [s for s in plan["stages"] if s["id"].startswith("interact_arc_")]
                self.assertGreaterEqual(len(arc_stages), 2)
                for st in arc_stages:
                    if expect_compliance:
                        self.assertIn("compliance", st)
                        self.assertEqual(st["compliance"]["mode"], "articulated_arc")
                        self.assertLessEqual(
                            set(st["compliance"]),
                            {
                                "mode",
                                "contact_direction_world",
                                "max_overshoot_past_nominal_m",
                                "max_early_shortfall_m",
                                "lateral_tolerance_m",
                                "impedance_overdrive_m",
                                "retain_contact_preload_on_hold",
                            },
                        )
                    else:
                        self.assertNotIn("compliance", st)
                jsonschema.validate({"mode": "execute_if_clean", "stages": plan["stages"]}, ra_schema)

            # Aliases: linear_pull, planar_push, and hinge_arc with hinge_axis_world ONLY (no hinge_pivot_m)
            for alias_kind, extra in (
                ("linear_pull", {"direction_world": [-1.0, 0.0, 0.0], "stroke_m": 0.05}),
                ("planar_push", {"direction_world": [0.0, 1.0, 0.0], "stroke_m": 0.05}),
                ("hinge_arc", {"hinge_axis_world": [0.0, 0.0, 1.0], "direction_world": [-1.0, 0.0, 0.0], "stroke_m": 0.05}),
            ):
                plan_a = plan_interaction_waypoints_stages(
                    embodiment_spec=contract.embodiment,
                    arm=arm_id,
                    interaction_kind=alias_kind,
                    start_point_m=p_start,
                    controller_capabilities=contract.backend.controller,
                    implemented_stage_fields=contract.backend.implemented_stage_fields,
                    **extra,
                )
                self.assertTrue(plan_a["ok"], (robot_id, alias_kind, plan_a))
                jsonschema.validate({"mode": "execute_if_clean", "stages": plan_a["stages"]}, ra_schema)


class HardGates0AAnd0BTests(unittest.TestCase):
    def test_gate_0a_zero_legacy_brand_matches_in_robot_and_tests(self) -> None:
        # Build legacy regex via char codes so this test file itself contains zero literal matches!
        forbidden_re = re.compile(
            r"(?i)("
            + "".join(map(chr, (99, 97, 112, 101, 108, 108, 97)))
            + "|"
            + "".join(map(chr, (97, 117, 114, 105, 103, 97)))
            + "|"
            + "".join(map(chr, (109, 117, 122, 101, 97, 105)))
            + "|"
            + "".join(map(chr, (116, 111, 107, 101, 110, 114, 104, 121, 116, 104, 109)))
            + r")"
        )
        hits: list[str] = []
        for folder in (REPO_ROOT / "ni_rua" / "robot", REPO_ROOT / "tests" / "robot"):
            for p in folder.rglob("*.py"):
                text = p.read_text(encoding="utf-8")
                m = forbidden_re.search(text)
                if m:
                    hits.append(f"{p.relative_to(REPO_ROOT)}:{m.group(0)}")
        self.assertEqual(hits, [])

    def test_gate_0b_python310_ast_and_zero_heavy_toplevel_imports(self) -> None:
        for folder in ("ipc", "backends", "motion"):
            for p in (REPO_ROOT / "ni_rua" / "robot" / folder).rglob("*.py"):
                src = p.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(p), feature_version=(3, 10))
                for node in tree.body:
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            root = alias.name.split(".")[0]
                            self.assertNotIn(root, {"pinocchio", "coal", "pink", "ruckig"}, f"{p}: {alias.name}")
                    elif isinstance(node, ast.ImportFrom):
                        root = (node.module or "").split(".")[0]
                        self.assertNotIn(root, {"pinocchio", "coal", "pink", "ruckig"}, f"{p}: {node.module}")
                        for alias in node.names:
                            self.assertNotEqual(alias.name, "RigidTransform", f"{p}: RigidTransform")

        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import builtins, importlib\n"
                    "_orig = builtins.__import__\n"
                    "def _block(name, *a, **kw):\n"
                    "    if name.split('.')[0] in {'pinocchio', 'coal', 'pink', 'ruckig'}:\n"
                    "        raise ModuleNotFoundError(name)\n"
                    "    return _orig(name, *a, **kw)\n"
                    "builtins.__import__ = _block\n"
                    "for mod in (\n"
                    "    'ni_rua.robot.ipc',\n"
                    "    'ni_rua.robot.backends.libero.contract',\n"
                    "    'ni_rua.robot.backends.libero.worker',\n"
                    "    'ni_rua.robot.motion.ergonomic_solvers',\n"
                    "    'ni_rua.robot.motion.batch_scheduler',\n"
                    "    'ni_rua.robot.motion.compliance_tracker',\n"
                    "    'ni_rua.robot.motion.grip_guard',\n"
                    "):\n"
                    "    importlib.import_module(mod)\n"
                    "print('SUBPROC_0B_OK')\n"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("SUBPROC_0B_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
