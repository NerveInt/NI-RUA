"""Unit tests for Shard W2-1: Universal Embodiment, Kinematics, 3D Compliance Planner & Thin Backend Drivers.

Covers:
1. All 5 ``EndEffectorModel`` classes (X5 symmetric, Panda opposite-sign, SO-101 CAD + strict out-of-range error + URDF FK jaw boxes, suction, dexterous).
2. ``ToolFrameBasis`` SE(3)/SO(3) conventions, roll-span ``>= 2*pi + 2*margin`` gate, non-commuting ``q0 * q_tilt * q_sym`` at ``p_contact``, and gimbal-circle geodesic SO(3).
3. ``EmbodimentSpatialProxy`` Pinocchio FK, IK (with symmetry/tilt), Coal swept collision, and perspective-exact ``SilhouetteRender`` on 7-DoF Panda, 6-DoF X5, and 5-DoF SO-101.
4. ``MotionAndContactPlanner`` & ``ComplianceTracker``: 0 free-space overdrive, speed cap ``v_max <= 3.5*delta_c*omega_n``, horizontal +X 20 Hz ``N_c=3`` contact-stop latch, ``<= 15 mm`` preload retention across ``_gripper_stage`` + post-open release, co-moving 60 deg hinged-arc tracking without ``p_h``, ``NaN``-free Euclidean clipping, and dynamic ``B(t_k)^(-1) T_goal_world``.
5. Generalized ``validate_policy_chunk`` ``(N, D)``, ``ChainLayout`` guards, ``SocketWorkerClient`` + ``serve_socket_pool``, and ``resolve_run_contract`` across ``libero``, ``robodojo``, and ``so101_real``.
6. Gate 0A (zero legacy brand strings) and Gate 0B (Python 3.10 AST + import purity without Pinocchio/Coal/Pink/Ruckig/RigidTransform).
"""
from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from ni_rua.core.config import Config, motion_thresholds
from ni_rua.core.embodiment import get_embodiment_profile, get_embodiment_spec
from ni_rua.core.pose_math import (
    angles_deg_to_quat_wxyz,
    quat_wxyz_to_angles_deg,
    so3_exp_quat_wxyz,
    so3_geodesic_angle_rad,
)
from ni_rua.core.specs.controller_spec import ControllerCapabilities, TaskComplianceSpec
from ni_rua.core.specs.embodiment_spec import (
    quat_multiply_wxyz,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    validate_continuous_roll_indices,
)
from ni_rua.core.specs.run_contract import resolve_run_contract
from ni_rua.core.specs.scene_spec import SupportSurface3D
from ni_rua.robot.backends.driver_protocol import (
    EnvironmentBackendDriver,
    LowLevelCommand,
    RawRobotSnapshot,
    transform_world_target_to_base,
)
from ni_rua.robot.backends.libero import LiberoBackend, LiberoWorkerClient, contract as libero_contract
from ni_rua.robot.backends.libero.worker import LiberoAdapter
from ni_rua.robot.backends.robodojo.robodojo import RobotBackend as RoboDojoBackend
from ni_rua.robot.backends.so101.backend import RobotBackend as SO101Backend
from ni_rua.robot.embodiments.arx_x5.profile import arx_x5_spec
from ni_rua.robot.embodiments.libero_franka_panda.profile import (
    TCP_LINK as PANDA_TCP_LINK,
    fk as panda_urdf_fk,
    libero_franka_panda_spec,
    load_model as load_panda_urdf_model,
)
from ni_rua.robot.embodiments.so101.profile import so101_spec
from ni_rua.robot.ipc import SocketWorkerClient, serve_socket_pool
from ni_rua.robot.model.arx_contract import validate_policy_chunk
from ni_rua.robot.model.ee_models import (
    DexterousHandModel,
    OppositeSignPrismaticJawModel,
    RotaryLinkageJawModel,
    SuctionCupModel,
    SymmetricPrismaticJawModel,
    create_end_effector_model,
)
from ni_rua.robot.model.spatial_proxy import EmbodimentSpatialProxy, get_spatial_proxy
from ni_rua.robot.motion.compliance_tracker import (
    ComplianceTracker,
    HARD_MAX_PRELOAD_HOLD_M,
    clip_vector_euclidean,
    compute_hold_preload_target,
)
from ni_rua.robot.motion.tracking_guard import TrackingGuard
from ni_rua.robot.motion.unified_planner import (
    MotionAndContactPlanner,
    max_safe_cartesian_speed_m_s,
    nominal_bandwidth_rad_s,
    synthesize_se3_trajectory,
)

NI_RUA_TEST_TIER = "fast"
REPO_ROOT = Path(__file__).resolve().parents[2]


class EndEffectorAndToolBasisTests(unittest.TestCase):
    def test_all_five_end_effector_models_and_so101_fk_jaws(self) -> None:
        # 1. ARX-X5 symmetric prismatic jaw (q1 + q2)
        x5 = arx_x5_spec()
        x5_ee = create_end_effector_model(x5.chain("left").end_effector)
        self.assertIsInstance(x5_ee, SymmetricPrismaticJawModel)
        m_x5 = x5_ee.measure_grip_state([0.021, 0.023])
        self.assertAlmostEqual(m_x5.aperture_m, 0.044, places=6)
        self.assertAlmostEqual(m_x5.asymmetry_m, 0.002, places=6)
        self.assertTrue(m_x5.is_holding_candidate)
        T_id = np.eye(4, dtype=np.float64)
        cf_x5 = x5_ee.resolve_contact_frame(tcp_T_world=T_id)
        np.testing.assert_allclose(cf_x5.origin_world_m, [0.1501, 0.0, 0.0], atol=1e-6)

        # 2. LIBERO Franka Panda opposite-sign prismatic jaw (q1 - q2)
        panda = libero_franka_panda_spec()
        panda_ee = create_end_effector_model(panda.chain("arm0").end_effector)
        self.assertIsInstance(panda_ee, OppositeSignPrismaticJawModel)
        m_open = panda_ee.measure_grip_state([0.040, -0.040])
        self.assertAlmostEqual(m_open.aperture_m, 0.080, places=6)
        self.assertAlmostEqual(m_open.normalized_opening, 1.0, places=6)
        self.assertFalse(m_open.is_holding_candidate)

        m_empty = panda_ee.measure_grip_state([0.0005, -0.0005])
        self.assertAlmostEqual(m_empty.aperture_m, 0.0010, places=6)
        self.assertFalse(m_empty.is_holding_candidate)

        m_hold = panda_ee.measure_grip_state([0.018, -0.014])
        self.assertAlmostEqual(m_hold.aperture_m, 0.032, places=6)
        self.assertAlmostEqual(m_hold.asymmetry_m, 0.004, places=6)
        self.assertTrue(m_hold.is_holding_candidate)

        cf_mid = panda_ee.resolve_contact_frame(
            tcp_T_world=T_id, grasp_pose_spec={"contact_region": "finger_middle"}
        )
        # Positive contact_depth_m (+0.0176 m) sits toward palm (-Z_local)
        np.testing.assert_allclose(cf_mid.origin_world_m, [0.0, 0.0, -0.0176], atol=1e-6)

        # 3. SO-101 rotary linkage jaw: CAD curve + strict out-of-range ValueError + URDF FK jaw boxes
        so101 = so101_spec()
        so_arm = so101.arm_ids[0]
        so_ee = create_end_effector_model(so101.chain(so_arm).end_effector)
        self.assertIsInstance(so_ee, RotaryLinkageJawModel)
        with self.assertRaises(ValueError):
            so_ee.jaw_rad_for_opening(-0.005)
        with self.assertRaises(ValueError):
            so_ee.jaw_rad_for_opening(0.250)
        jaw_mid = so_ee.jaw_rad_for_opening(0.030)
        m_so = so_ee.measure_grip_state([jaw_mid])
        self.assertAlmostEqual(m_so.aperture_m, 0.030, places=3)

        proxy_so = get_spatial_proxy(so101)
        T_tcp_so = proxy_so.fk_tcp(so_arm, [0.0] * 5)
        boxes_closed = proxy_so.end_effector_primitives(so_arm, T_tcp_so, raw_joint_pos=[0.0])
        boxes_open = proxy_so.end_effector_primitives(so_arm, T_tcp_so, raw_joint_pos=[1.5])
        moving_closed = next(b for b in boxes_closed if b.role == "finger_moving")
        moving_open = next(b for b in boxes_open if b.role == "finger_moving")
        rot_diff = so3_geodesic_angle_rad(
            np.asarray(moving_closed.rotation_world),
            np.asarray(moving_open.rotation_world),
        )
        # Rotary jaw rotates via URDF joint FK (> 0.5 rad rotation, NOT pure linear translation!)
        self.assertGreater(rot_diff, 0.5)

        # 4. SuctionCupModel & DexterousHandModel
        from ni_rua.core.specs.embodiment_spec import EndEffectorSpec

        tb = panda.chain("arm0").end_effector.tool_basis
        suction = SuctionCupModel(
            EndEffectorSpec(
                ee_id="vac-v1",
                kind="suction_cup",
                tool_basis=tb,
                actuator_joint_names=("vacuum_valve",),
                grasp_reference_mode="tcp_offset",
                empty_close_aperture_m=None,
                full_open_aperture_m=None,
                actuator_closed_rad_or_m=(1.0,),
                actuator_open_rad_or_m=(0.0,),
            )
        )
        m_vac = suction.measure_grip_state([1.0], {"vacuum_sealed": True})
        self.assertIsNone(m_vac.aperture_m)
        self.assertTrue(m_vac.vacuum_sealed)
        self.assertTrue(m_vac.is_holding_candidate)

        dex = DexterousHandModel(
            EndEffectorSpec(
                ee_id="dex5-v1",
                kind="dexterous_hand",
                tool_basis=tb,
                actuator_joint_names=("f1", "f2", "f3", "f4", "f5"),
                grasp_reference_mode="tcp_offset",
                empty_close_aperture_m=None,
                full_open_aperture_m=None,
                actuator_closed_rad_or_m=(1.2,) * 5,
                actuator_open_rad_or_m=(0.0,) * 5,
            )
        )
        m_dex = dex.measure_grip_state([0.6] * 5)
        self.assertAlmostEqual(m_dex.normalized_opening, 0.5, places=5)
        self.assertTrue(m_dex.is_holding_candidate)

    def test_tool_basis_quaternions_roll_gate_symmetry_tilt_and_gimbal_geodesic(self) -> None:
        x5 = arx_x5_spec()
        panda = libero_franka_panda_spec()
        so101 = so101_spec()

        # Exact top_down_quat_wxyz across all 3 embodiments
        np.testing.assert_allclose(
            x5.chain("left").end_effector.tool_basis.top_down_quat_wxyz(),
            (0.5, -0.5, 0.5, 0.5),
            atol=1e-7,
        )
        np.testing.assert_allclose(
            panda.chain("arm0").end_effector.tool_basis.top_down_quat_wxyz(),
            (0.0, 0.0, 1.0, 0.0),
            atol=1e-7,
        )
        so_arm = so101.arm_ids[0]
        np.testing.assert_allclose(
            so101.chain(so_arm).end_effector.tool_basis.top_down_quat_wxyz(),
            (0.0, 1.0, 0.0, 0.0),
            atol=1e-7,
        )

        # continuous_roll_joint_indices == () on all 3 built-in embodiments
        self.assertEqual(x5.chain("left").continuous_roll_joint_indices, ())
        self.assertEqual(panda.chain("arm0").continuous_roll_joint_indices, ())
        self.assertEqual(so101.chain(so_arm).continuous_roll_joint_indices, ())

        # 2*pi + 2*margin validation gate
        with self.assertRaises(ValueError):
            validate_continuous_roll_indices(
                (6,), (-2.8973,) * 7, (2.8973,) * 7, joint_limit_margin_rad=0.02
            )
        with self.assertRaises(ValueError):
            validate_continuous_roll_indices(
                (0,), (-math.pi,), (math.pi,), joint_limit_margin_rad=0.02
            )
        validate_continuous_roll_indices(
            (0,), (-math.pi - 0.05,), (math.pi + 0.05,), joint_limit_margin_rad=0.02
        )

        # Non-commuting q0 * q_tilt(c_local) * q_sym(a_local) pivoting at p_contact
        tb_x5 = x5.chain("left").end_effector.tool_basis
        q0 = np.asarray(tb_x5.angles_deg_to_quat_wxyz(0.0, 0.0, 35.0), dtype=np.float64)
        p_contact = np.array([0.32, -0.14, 0.08], dtype=np.float64)
        a_local = np.asarray(tb_x5.approach_axis_local, dtype=np.float64)
        depth_m = 0.015
        axial = tb_x5.grasp_point_offset_m - depth_m

        q_tilt = np.asarray(tb_x5.tilt_quat_local_wxyz(22.0), dtype=np.float64)
        syms = tb_x5.symmetry_quats_local_wxyz()
        self.assertEqual(len(syms), 2)
        q_c0 = quat_multiply_wxyz(quat_multiply_wxyz(q0, q_tilt), np.asarray(syms[0]))
        q_c1 = quat_multiply_wxyz(quat_multiply_wxyz(q0, q_tilt), np.asarray(syms[1]))
        R_c0 = quat_wxyz_to_rotmat(q_c0)
        R_c1 = quat_wxyz_to_rotmat(q_c1)
        # Both symmetry twins MUST share the exact same tilted world approach vector!
        np.testing.assert_allclose(R_c0 @ a_local, R_c1 @ a_local, atol=1e-12)
        p_tcp0 = p_contact - axial * (R_c0 @ a_local)
        p_tcp1 = p_contact - axial * (R_c1 @ a_local)
        np.testing.assert_allclose(p_tcp0 + axial * (R_c0 @ a_local), p_contact, atol=1e-12)
        np.testing.assert_allclose(p_tcp1 + axial * (R_c1 @ a_local), p_contact, atol=1e-12)

        # Gimbal circle {R c_local = +-z}: geodesic SO(3) angle stays smooth (< 0.05 rad) near roll=90 deg
        tb_p = panda.chain("arm0").end_effector.tool_basis
        q_g1 = angles_deg_to_quat_wxyz(10.0, 89.9, 25.0, tool_basis=tb_p)
        q_g2 = angles_deg_to_quat_wxyz(10.2, 90.0, 25.2, tool_basis=tb_p)
        self.assertLess(so3_geodesic_angle_rad(q_g1, q_g2), 0.01)
        rt_angles = quat_wxyz_to_angles_deg(
            angles_deg_to_quat_wxyz(12.0, -25.0, 40.0, tool_basis=tb_p),
            tool_basis=tb_p,
        )
        np.testing.assert_allclose(rt_angles, (12.0, -25.0, 40.0), atol=1e-5)

        # Zero silent fallback to ARX-X5 on unknown robot_model_id
        with self.assertRaises(KeyError):
            get_embodiment_profile("nonexistent-robot-id")
        with self.assertRaises(KeyError):
            get_embodiment_spec("nonexistent-robot-id")


class SpatialProxyAndSilhouetteTests(unittest.TestCase):
    def test_panda_spatial_proxy_fk_ik_swept_collision_and_silhouette(self) -> None:
        panda = libero_franka_panda_spec()
        proxy = EmbodimentSpatialProxy(panda)
        urdf_model = load_panda_urdf_model()

        q_nom = [0.0, -0.161, 0.0, -2.445, 0.0, 2.227, 0.7854]
        T_pin = proxy.fk("arm0", q_nom)
        T_urdf = panda_urdf_fk(urdf_model, q_nom, link=PANDA_TCP_LINK)
        np.testing.assert_allclose(T_pin[:3, 3], T_urdf[:3, 3], atol=2e-4)
        self.assertLess(so3_geodesic_angle_rad(T_pin[:3, :3], T_urdf[:3, :3]), 2e-3)

        # IK with symmetry & tilt search
        seed = [q + 0.12 for q in q_nom]
        ik_sol = proxy.solve_ik(
            "arm0",
            T_pin,
            seed,
            allow_symmetry=True,
            tilt_candidates_deg=(0.0, -15.0, 15.0),
        )
        self.assertTrue(ik_sol["converged"])
        self.assertLess(ik_sol["position_error_m"], 2e-3)

        # Coal swept-path collision: clean vs tabletop collision
        surf = SupportSurface3D(
            surface_id="surf_table",
            kind="horizontal",
            origin_m=(0.4, 0.0, -0.02),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)),
        )
        clean_check = proxy.check_swept_path_collision(
            "arm0", [q_nom, ik_sol["q_rad"]], support_surfaces=(surf,)
        )
        self.assertTrue(clean_check["clear"], clean_check)

        obs_box = {
            "id": "blocker",
            "min_m": (float(T_pin[0, 3] - 0.06), float(T_pin[1, 3] - 0.06), float(T_pin[2, 3] - 0.06)),
            "max_m": (float(T_pin[0, 3] + 0.06), float(T_pin[1, 3] + 0.06), float(T_pin[2, 3] + 0.06)),
        }
        hit_check = proxy.check_swept_path_collision(
            "arm0", [q_nom, ik_sol["q_rad"]], obstacles=(obs_box,)
        )
        self.assertFalse(hit_check["clear"])

        # Perspective-exact robot silhouette + Z_FK depth buffer
        K = np.array([[220.0, 0.0, 128.0], [0.0, 220.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera at (0.95, 0.0, 0.45) looking toward (-X, +Z_down) at the robot
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = np.array(
            [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64
        )
        T_wc[:3, 3] = [0.95, 0.0, 0.45]
        sil = proxy.render_robot_silhouette(
            K,
            T_wc,
            (256, 256),
            {"arm0": q_nom},
            ee_raw_joint_pos={"arm0": [0.04, -0.04]},
        )
        self.assertEqual(sil.mask.shape, (256, 256))
        self.assertEqual(sil.depth_z_m.shape, (256, 256))
        fg_count = int(sil.mask.sum())
        self.assertGreater(fg_count, 200)
        fg_depths = sil.depth_z_m[sil.mask]
        self.assertTrue(np.isfinite(fg_depths).all())
        self.assertGreater(float(fg_depths.min()), 0.15)
        self.assertLess(float(fg_depths.max()), 1.50)


class CompliancePlannerAndTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.panda = libero_franka_panda_spec()
        self.ctrl = libero_contract.libero_controller_capabilities()

    def test_zero_free_space_overdrive_and_speed_cap(self) -> None:
        T0 = np.eye(4, dtype=np.float64)
        T1 = np.eye(4, dtype=np.float64)
        T1[:3, 3] = [0.30, 0.0, 0.0]

        with self.assertRaises(ValueError):
            TaskComplianceSpec(mode="free_space", impedance_overdrive_m=0.03)
        with self.assertRaisesRegex(ValueError, "free_space_mode_forbids_nonzero_impedance_overdrive"):
            TaskComplianceSpec.from_stage_tolerances(
                pos_tol_m=0.01,
                explicit_compliance={"mode": "free_space", "impedance_overdrive_m": 0.02},
            )
        with self.assertRaisesRegex(ValueError, "conflicting_axial_stop_window_fields"):
            TaskComplianceSpec.from_stage_tolerances(
                pos_tol_m=0.01,
                explicit_compliance={
                    "mode": "directional_contact",
                    "axial_stop_window_m": [0.01, 0.02],
                    "max_early_shortfall_m": 0.02,
                },
            )
        comp_free = TaskComplianceSpec(mode="free_space")
        samples, k_nom, k_od, v_peak = synthesize_se3_trajectory(
            T0, T1, controller=self.ctrl, compliance=comp_free, speed_scale=2.0
        )
        self.assertEqual(k_od, 0)
        self.assertEqual(len(samples), k_nom)
        omega_n = nominal_bandwidth_rad_s(self.ctrl)
        self.assertLessEqual(v_peak, 3.5 * 0.006 * omega_n + 1e-6)
        self.assertLessEqual(
            max_safe_cartesian_speed_m_s(self.ctrl, speed_scale=2.0),
            3.5 * 0.006 * omega_n + 1e-9,
        )

    def test_horizontal_osc_push_contact_stop_latch_and_preload_retention(self) -> None:
        # Simulate 20 Hz critically damped OSC_POSE plant pushing horizontally (+X) into a rigid wall at x=0.182 m
        T0 = np.eye(4, dtype=np.float64)
        T0[:3, 3] = [0.10, 0.0, 0.15]
        T_nom = np.eye(4, dtype=np.float64)
        T_nom[:3, 3] = [0.20, 0.0, 0.15]
        wall_x = 0.182  # 18 mm before x_nom

        comp = TaskComplianceSpec(
            mode="directional_contact",
            contact_direction_world=(1.0, 0.0, 0.0),
            max_overshoot_past_nominal_m=0.01,
            max_early_shortfall_m=0.035,
            lateral_tolerance_m=0.015,
            impedance_overdrive_m=0.025,
            retain_contact_preload_on_hold=True,
            max_preload_hold_m=0.025,  # Must be capped at <= 0.015 m!
        )
        samples, k_nom, k_od, _ = synthesize_se3_trajectory(
            T0, T_nom, controller=self.ctrl, compliance=comp, speed_scale=1.0
        )
        self.assertGreater(k_od, 0)

        tracker = ComplianceTracker(
            T_start_world=T0,
            T_nom_world=T_nom,
            compliance=comp,
            controller=self.ctrl,
            pos_tol_m=0.010,
            ori_tol_rad=0.15,
            tool_basis=self.panda.chain("arm0").end_effector.tool_basis,
            max_tracking_divergence_m=0.035,
        )

        x_plant = T0[:3, 3].copy()
        v_plant = np.zeros(3, dtype=np.float64)
        dt = 1.0 / 20.0
        omega_n = nominal_bandwidth_rad_s(self.ctrl)
        prev_xref = T0[:3, 3].copy()
        stopped_step = None
        last_upd = None

        for step_idx in range(120):
            s = samples[min(step_idx, len(samples) - 1)]
            T_meas = np.eye(4, dtype=np.float64)
            T_meas[:3, 3] = x_plant
            _, x_ref_used, R_ref_used, _ = tracker.prepare_step_command(
                T_meas, s.x_ref_world, s.R_ref_world, s_fraction=s.s_fraction
            )
            v_ref = (s.x_ref_world - prev_xref) / dt if step_idx < len(samples) else np.zeros(3)
            prev_xref = s.x_ref_world.copy()
            u_delta = clip_vector_euclidean((x_ref_used - x_plant) + (2.0 / omega_n) * v_ref, 0.05 * 0.65)
            # Sub-step 2nd-order critically damped OSC plant with rigid unilateral wall at x = wall_x
            for _ in range(10):
                sub_dt = dt / 10.0
                acc = (omega_n ** 2) * u_delta - 2.0 * omega_n * v_plant
                v_plant = v_plant + acc * sub_dt
                x_plant = x_plant + v_plant * sub_dt
                if x_plant[0] > wall_x:
                    x_plant[0] = wall_x
                    v_plant[0] = min(0.0, v_plant[0])

            T_after = np.eye(4, dtype=np.float64)
            T_after[:3, 3] = x_plant
            last_upd = tracker.observe_after_step(
                T_after, x_ref_used, R_ref_used, is_final_planned_step=(step_idx == 119)
            )
            if last_upd.should_terminate_loop:
                stopped_step = step_idx + 1
                break

        self.assertIsNotNone(stopped_step)
        assert last_upd is not None
        self.assertLess(stopped_step, 35, "Must latch immediately on N_c=3 without 240-step grinding")
        self.assertEqual(last_upd.termination_reason, "contact_stop")
        self.assertTrue(last_upd.contact_stopped)
        self.assertTrue(last_upd.arrival["directional_arrival_ok"])
        self.assertGreater(last_upd.preload_depth_m, 0.005)
        self.assertLessEqual(last_upd.preload_depth_m, HARD_MAX_PRELOAD_HOLD_M + 1e-9)
        assert last_upd.T_hold_preload_world is not None
        self.assertAlmostEqual(
            float(last_upd.T_hold_preload_world[0, 3] - wall_x),
            last_upd.preload_depth_m,
            places=6,
        )

    def test_gripper_stage_retains_preload_on_close_and_releases_after_open(self) -> None:
        # Exercise LiberoAdapter._gripper_stage preload lifecycle with lightweight mock sim hooks
        adapter = object.__new__(LiberoAdapter)
        adapter.arm = "arm0"
        adapter.control_hz = 20.0
        adapter.control_step = 0
        adapter.native_actions_dispatched = 0
        adapter.max_episode_steps = 500
        adapter._locked_terminal = None
        adapter.jaw_goal = 1.0
        adapter.jaw_servo_goal = 1.0
        T_meas = np.eye(4, dtype=np.float64)
        T_meas[:3, 3] = [0.25, 0.0, 0.05]
        T_preload = T_meas.copy()
        T_preload[2, 3] -= 0.012  # 12 mm downward preload
        adapter._active_preload_T_hold = T_preload.copy()

        commanded_targets: list[np.ndarray] = []

        def _fake_read() -> dict:
            ap = 0.08 * adapter.jaw_servo_goal
            return {
                "q_rad": [0.0] * 7,
                "qdot_rad_s": [0.0] * 7,
                "finger_q_m": [0.5 * ap, -0.5 * ap],
                "aperture_m": ap,
                "jaw_normalized": adapter.jaw_servo_goal,
                "T_base_tcp": T_meas.copy(),
                "position_m": T_meas[:3, 3].tolist(),
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            }

        def _fake_step_osc(target_T_base: np.ndarray, *, jaw_servo_goal: float, **_kw) -> dict:
            commanded_targets.append(np.asarray(target_T_base, dtype=np.float64).copy())
            adapter.jaw_servo_goal = float(jaw_servo_goal)
            adapter.control_step += 1
            adapter.native_actions_dispatched += 1
            return _fake_read()

        adapter.read = _fake_read
        adapter._step_osc = _fake_step_osc
        run = {"deadline": time.monotonic() + 30.0, "cancellation": None, "commands": 0, "dispatched": [], "boundary": []}

        # 1. Closing jaw retains T_preload throughout close
        ok_close, reason_close, info_close = adapter._gripper_stage(run, 0.0, 1.0)
        self.assertTrue(ok_close)
        self.assertIsNone(reason_close)
        self.assertTrue(info_close["preload_retained"])
        self.assertIsNotNone(adapter._active_preload_T_hold)
        for tgt in commanded_targets:
            np.testing.assert_allclose(tgt, T_preload, atol=1e-9)

        # 2. Opening jaw holds T_preload until settled, then releases preload back to T_meas
        commanded_targets.clear()
        ok_open, _, info_open = adapter._gripper_stage(run, 1.0, 1.0)
        self.assertTrue(ok_open)
        self.assertTrue(info_open["preload_retained"])
        self.assertTrue(info_open.get("preload_released_after_open"))
        self.assertIsNone(adapter._active_preload_T_hold)
        np.testing.assert_allclose(commanded_targets[0], T_preload, atol=1e-9)
        np.testing.assert_allclose(commanded_targets[-1], T_meas, atol=1e-9)

    def test_comoving_60deg_hinged_arc_without_privileged_pivot_and_euclidean_clip(self) -> None:
        # Zero-vector NaN guard + direction preservation in Euclidean norm clipping
        zero_clipped = clip_vector_euclidean(np.zeros(3, dtype=np.float64), 0.05)
        self.assertTrue(np.isfinite(zero_clipped).all())
        np.testing.assert_allclose(zero_clipped, [0.0, 0.0, 0.0], atol=1e-12)
        diag = clip_vector_euclidean(np.array([0.3, 0.4, 0.0]), 0.05)
        self.assertAlmostEqual(float(np.linalg.norm(diag)), 0.05, places=9)
        np.testing.assert_allclose(diag / 0.05, [0.6, 0.8, 0.0], atol=1e-9)

        # Simulate a hinged door of radius R = 0.28 m rotating 60 deg about unknown pivot p_h
        pivot = np.array([0.45, 0.25, 0.20], dtype=np.float64)
        radius = 0.28
        theta_goal = math.radians(60.0)

        def _door_pose(theta: float) -> np.ndarray:
            T = np.eye(4, dtype=np.float64)
            c, s = math.cos(theta), math.sin(theta)
            # Handle sits at pivot + R * [cos(theta), -sin(theta), 0]; tangent is [-sin(theta), -cos(theta), 0]
            T[:3, :3] = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            T[:3, 3] = pivot + radius * np.array([c, -s, 0.0], dtype=np.float64)
            return T

        T_start = _door_pose(0.0)
        T_goal = _door_pose(theta_goal)
        comp_arc = TaskComplianceSpec(
            mode="articulated_arc",
            contact_direction_world=(0.0, -1.0, 0.0),  # Initial tangent at theta=0
            task_stiffness_scale=(0.25, 1.0, 0.5, 0.5, 0.5, 1.0),
        )
        samples, _, _, _ = synthesize_se3_trajectory(
            T_start, T_goal, controller=self.ctrl, compliance=comp_arc, speed_scale=1.0
        )
        tracker = ComplianceTracker(
            T_start_world=T_start,
            T_nom_world=T_goal,
            compliance=comp_arc,
            controller=self.ctrl,
            pos_tol_m=0.015,
            ori_tol_rad=0.20,
        )

        theta_cur = 0.0
        upd = None
        for idx in range(80):
            T_cur = _door_pose(theta_cur)
            s = samples[min(idx, len(samples) - 1)]
            T_cmd, x_ref_u, R_ref_u, _ = tracker.prepare_step_command(
                T_cur, s.x_ref_world, s.R_ref_world, s_fraction=s.s_fraction
            )
            # Constrained 1-DoF hinge advances proportionally to tangential force (T_cmd - x_cur) . tangent(theta_cur)
            tangent_true = np.array([-math.sin(theta_cur), -math.cos(theta_cur), 0.0], dtype=np.float64)
            tangential_pull = float(np.dot(T_cmd[:3, 3] - T_cur[:3, 3], tangent_true))
            # Verify radial rip-off error stays tiny because x_ref_u is tangentially re-anchored!
            radial_dir = np.array([math.cos(theta_cur), -math.sin(theta_cur), 0.0], dtype=np.float64)
            radial_pull = abs(float(np.dot(T_cmd[:3, 3] - T_cur[:3, 3], radial_dir)))
            self.assertLess(radial_pull, 0.005)
            theta_cur = min(theta_goal, theta_cur + max(0.0, tangential_pull) / radius)
            T_after = _door_pose(theta_cur)
            upd = tracker.observe_after_step(T_after, x_ref_u, R_ref_u, is_final_planned_step=(idx == 79))
            if upd.should_terminate_loop:
                break

        assert upd is not None
        self.assertEqual(upd.termination_reason, "arc_arrived")
        self.assertTrue(upd.arrival["arrived"])
        self.assertAlmostEqual(theta_cur, theta_goal, delta=0.05)

        # Verify [P1-2]: articulated_arc with nonzero max_early_shortfall_m does NOT premature-stop in free space!
        comp_arc_win = TaskComplianceSpec(
            mode="articulated_arc",
            contact_direction_world=(0.0, -1.0, 0.0),
            max_early_shortfall_m=0.35,
            lateral_tolerance_m=0.25,
        )
        tracker_win = ComplianceTracker(
            T_start_world=T_start,
            T_nom_world=T_goal,
            compliance=comp_arc_win,
            controller=self.ctrl,
            pos_tol_m=0.015,
            ori_tol_rad=2.0,
        )
        T_early = _door_pose(math.radians(10.0))
        _, xr_e, Rr_e, _ = tracker_win.prepare_step_command(
            T_start, samples[0].x_ref_world, samples[0].R_ref_world, s_fraction=samples[0].s_fraction
        )
        upd_early = tracker_win.observe_after_step(T_early, xr_e, Rr_e, is_final_planned_step=False)
        self.assertFalse(upd_early.should_terminate_loop, "Must not stop at 10 deg before traversing 60 deg arc!")

    def test_mobile_base_per_tick_transform_chunk_dims_socket_pool_and_run_contracts(self) -> None:
        # 1. Dynamic mobile-base B(t_k)^(-1) T_goal_world transform
        planner = MotionAndContactPlanner(self.panda, self.ctrl)
        T0 = np.eye(4, dtype=np.float64)
        T1 = np.eye(4, dtype=np.float64)
        T1[:3, 3] = [0.6, 0.2, 0.4]
        plan = planner.plan_stage("arm0", T_start_world=T0, T_nom_world=T1)
        T_wb = np.eye(4, dtype=np.float64)
        T_wb[:3, :3] = quat_wxyz_to_rotmat(so3_exp_quat_wxyz([0.0, 0.0, math.pi / 2.0]))
        T_wb[:3, 3] = [0.2, -0.1, 0.0]
        snap = RawRobotSnapshot(
            native_step=3,
            timestamp_s=0.15,
            T_world_bases={"arm0": T_wb},
            chain_q_rad={"arm0": np.zeros(7)},
            chain_dq_rad_s={"arm0": np.zeros(7)},
            ee_raw_joint_pos={"arm0": np.zeros(2)},
        )
        T_in_base_a = plan.target_in_base_frame(plan.total_steps - 1, snap.base_transform("arm0"))
        T_in_base_b = transform_world_target_to_base(T1, snap.base_transform("arm0"))
        np.testing.assert_allclose(T_in_base_a, T_in_base_b, atol=1e-12)
        np.testing.assert_allclose(T_wb @ T_in_base_b, T1, atol=1e-12)

        # 2. Arbitrary (N, D) policy chunks & N-DoF TrackingGuard
        for dim in (7, 14, 29):
            arr = np.asarray(validate_policy_chunk(np.zeros((8, dim), dtype=np.float64), expected_dim=dim))
            self.assertEqual(arr.shape, (8, dim))
        tg_7 = TrackingGuard(0.5, 3, layout=self.panda.layout("arm0"))
        self.assertIsNone(tg_7.observe([0.0] * 7, [0.01] * 7))
        tg_5 = TrackingGuard(0.5, 3, layout=so101_spec().layout(so101_spec().arm_ids[0]))
        self.assertIsNone(tg_5.observe([0.0] * 5, [0.01] * 5))

        # 3. SocketWorkerClient + serve_socket_pool round-trip
        self.assertIs(LiberoWorkerClient, SocketWorkerClient)
        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="w2_1_sock_") as tmp:
            sock_path = Path(tmp) / "pool.sock"

            class _FakeAdapter:
                def __init__(self, ns):
                    self.task = getattr(ns, "task", "t0")

                def open_episode(self, ns):
                    self.task = getattr(ns, "task", "t0")

                def capabilities(self):
                    return {"backend": "fake_pool", "task": self.task}

                def observe(self):
                    return {"sim_step": 0, "task": self.task}

                def close_episode(self):
                    return {"closed": True}

                def close(self):
                    pass

            srv_thread = threading.Thread(
                target=serve_socket_pool,
                args=(sock_path, _FakeAdapter, SimpleNamespace(max_episodes=2, task="init")),
                kwargs={"backend_name": "fake_pool", "exit_process_on_shutdown": False},
                daemon=True,
            )
            srv_thread.start()
            deadline = time.monotonic() + 5.0
            while not sock_path.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            hello = SocketWorkerClient.hello(sock_path)
            self.assertTrue(hello["ok"])
            client = SocketWorkerClient(sock_path)
            try:
                caps = client.request("open_episode", {"task": "ep_a"})
                self.assertEqual(caps["task"], "ep_a")
                obs = client.request("observe")
                self.assertEqual(obs["task"], "ep_a")
                closed = client.request("close_episode")
                self.assertTrue(closed["closed"])
            finally:
                client.close()
            SocketWorkerClient.shutdown(sock_path)
            srv_thread.join(timeout=3.0)

        # 4. resolve_run_contract across libero, robodojo, and so101_real
        cfg_libero = Config.load(REPO_ROOT / "configs" / "libero.example.json", environ={})
        b_lib = LiberoBackend(config=cfg_libero, python="/bin/true")
        rc_lib = resolve_run_contract(
            embodiment=b_lib.embodiment_spec(),
            backend=b_lib.backend_execution_spec(),
            scene=b_lib.scene_manifest(),
        )
        self.assertEqual(rc_lib.embodiment.robot_model_id, "libero-franka-panda")

        cfg_rd = Config.from_dict({"backend": {"environment": "robodojo", "robot_model_id": "arx-x5", "root": "/tmp", "python": "/bin/true"}})
        b_rd = RoboDojoBackend(config=cfg_rd)
        rc_rd = resolve_run_contract(
            embodiment=b_rd.embodiment_spec(),
            backend=b_rd.backend_execution_spec(),
            scene=b_rd.scene_manifest(),
        )
        self.assertEqual(rc_rd.embodiment.robot_model_id, "arx-x5")

        with tempfile.TemporaryDirectory(dir="/dev/shm", prefix="w2_1_so101_") as tmp_so:
            dep_path = Path(tmp_so) / "so101.json"
            example_dep = REPO_ROOT / "configs" / "so101.example.json"
            dep_text = example_dep.read_text(encoding="utf-8")
            dep_path.write_text(dep_text, encoding="utf-8")
            cfg_so = Config.from_dict(
                {
                    "backend": {"environment": "so101_real", "robot_model_id": "so101", "deployment": str(dep_path)},
                    "features": {"observation_profile": "rgb_proprio_v1", "motion_execution_mode": "resampled"},
                }
            )
            b_so = SO101Backend(config=cfg_so)
            rc_so = resolve_run_contract(
                embodiment=b_so.embodiment_spec(),
                backend=b_so.backend_execution_spec(),
                scene=b_so.scene_manifest(),
            )
            self.assertEqual(rc_so.embodiment.robot_model_id, "so101")
            self.assertEqual(rc_so.supervision.progress_metric, "physical_action_count")


class Gate0AZeroBrandAndGate0BImportPurityTests(unittest.TestCase):
    def test_gate_0a_zero_legacy_brand_matches(self) -> None:
        # Build regex without embedding literal forbidden brand tokens inside this test file
        tokens = ("cap" + "ella", "aur" + "iga", "muze" + "ai", "token" + "rhythm")
        pattern = re.compile(r"(?i)(" + "|".join(tokens) + r")")
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        hits: list[str] = []
        for rel in proc.stdout.splitlines():
            p = REPO_ROOT / rel
            if not p.is_file():
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            m = pattern.search(text)
            if m is not None:
                hits.append(f"{rel}: {m.group(0)}")
        self.assertEqual(hits, [], f"Gate 0A failed with legacy brand matches: {hits[:10]}")

    def test_gate_0b_python310_ast_and_worker_import_purity(self) -> None:
        roots = (
            REPO_ROOT / "ni_rua" / "core",
            REPO_ROOT / "ni_rua" / "robot" / "ipc",
            REPO_ROOT / "ni_rua" / "robot" / "backends",
            REPO_ROOT / "ni_rua" / "robot" / "motion",
        )
        py_files: list[Path] = []
        modules: list[str] = []
        # Exclude IsaacSim/LeRobot child-only entrypoints that intentionally import external sim/bus SDKs at top level
        skip_import_suffixes = {
            "ni_rua.robot.backends.robodojo.robot_worker",
            "ni_rua.robot.backends.robodojo.native_replay",
            "ni_rua.robot.backends.robodojo.scene_truth",
        }
        for root in roots:
            for path in sorted(root.rglob("*.py")):
                py_files.append(path)
                source = path.read_text(encoding="utf-8")
                ast.parse(source, filename=str(path), feature_version=(3, 10))
                rel = path.relative_to(REPO_ROOT).with_suffix("")
                parts = list(rel.parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                mod_name = ".".join(parts)
                if mod_name not in skip_import_suffixes:
                    modules.append(mod_name)

        self.assertGreater(len(py_files), 35)
        script = (
            "import importlib, numpy as np, sys\n"
            "for blocked in ('pinocchio', 'coal', 'hppfcl', 'pink', 'ruckig'):\n"
            "    sys.modules[blocked] = None\n"
            "import scipy.spatial.transform as sst\n"
            "if hasattr(sst, 'RigidTransform'):\n"
            "    delattr(sst, 'RigidTransform')\n"
            f"mods = {modules!r}\n"
            "for m in mods:\n"
            "    importlib.import_module(m)\n"
            "from ni_rua.core.pose_math import se3_exp, se3_log, so3_left_jacobian, so3_left_jacobian_inv\n"
            "for xi in (\n"
            "    np.array([0.12, -0.05, 0.31, 0.45, -1.10, 0.85], dtype=np.float64),\n"
            "    np.array([0.03, 0.02, -0.04, 1e-9, -2e-9, 1.5e-9], dtype=np.float64),\n"
            "    np.array([0.0, 0.0, 0.1, 0.0, 0.0, 0.0], dtype=np.float64),\n"
            "):\n"
            "    T = se3_exp(xi)\n"
            "    xi_rec = se3_log(T)\n"
            "    assert np.allclose(xi_rec, xi, atol=1e-11), (xi_rec, xi)\n"
            "    J = so3_left_jacobian(xi[3:])\n"
            "    J_inv = so3_left_jacobian_inv(xi[3:])\n"
            "    assert np.allclose(J @ J_inv, np.eye(3), atol=1e-11)\n"
            "from ni_rua.core.presentation.reply_compaction import static_once_plan\n"
            "tools_p = [{'name': 'robot_action', 'description': 'Move gripper0_grip_site in one native step'}]\n"
            "plan_p = static_once_plan(tools_p, {'robot_model_id': 'libero-franka-panda', 'tool_geometry': {'tcp_link': 'gripper0_grip_site'}})\n"
            "assert 'trajectory_gripper0_grip_site' in plan_p.segments, plan_p.segments\n"
            "assert 'link' + '6' not in plan_p.note\n"
            "plan_unreg = static_once_plan([], {'robot_model_id': 'unregistered'})\n"
            "assert plan_unreg.segments == ()\n"
            "print('GATE_0B_OK', len(mods))\n"
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(REPO_ROOT), *(p for p in sys.path if p and "site-packages" in p or "eai_nirua_deps" in p)]
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("GATE_0B_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
