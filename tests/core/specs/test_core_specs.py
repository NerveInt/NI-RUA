"""Unit tests for Wave 2A foundational contracts (`ni_rua.core.specs`)."""
from __future__ import annotations

import ast
import importlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import scipy.spatial.transform as _real_sst

from ni_rua.core.specs import (
    SANDBOX_CONTRACT_FILENAME,
    BackendExecutionSpec,
    ChainLayout,
    ContactSectionSpec,
    ControllerCapabilities,
    EmbodimentSpec,
    EndEffectorSpec,
    IkCapabilitySpec,
    KinematicChainSpec,
    PrimitiveBoxLocal,
    QueryIntent,
    SceneArenaManifest,
    SupportSurface3D,
    SupportSurfaceGraph,
    TaskComplianceSpec,
    TaskSupervisionSpec,
    ToolFrameBasis,
    compute_contract_sha256,
    load_sandbox_contract_dict,
    quat_multiply_wxyz,
    quat_wxyz_to_rotmat,
    resolve_run_contract,
    so3_exp_quat_wxyz,
    so3_geodesic_angle_rad,
)
from support.paths import REPO_ROOT, short_tmp_dir

NI_RUA_TEST_TIER = "fast"


def _x5_basis() -> ToolFrameBasis:
    return ToolFrameBasis(
        tcp_link="link6",
        tcp_config_id="arx-x5-link6-v1",
        approach_axis_local=(1.0, 0.0, 0.0),
        closing_axis_local=(0.0, 1.0, 0.0),
        rotational_symmetry_order=2,
        grasp_point_offset_m=0.1501,
    )


def _panda_basis() -> ToolFrameBasis:
    return ToolFrameBasis(
        tcp_link="gripper0_grip_site",
        tcp_config_id="libero-panda-grip-site-v1",
        approach_axis_local=(0.0, 0.0, 1.0),
        closing_axis_local=(1.0, 0.0, 0.0),
        rotational_symmetry_order=2,
        grasp_point_offset_m=0.0,
    )


def _so101_basis() -> ToolFrameBasis:
    return ToolFrameBasis(
        tcp_link="gripper_frame_link",
        tcp_config_id="so101-Fixed_Jaw-urdf-v1",
        approach_axis_local=(0.0, 0.0, 1.0),
        closing_axis_local=(-1.0, 0.0, 0.0),
        rotational_symmetry_order=1,
        grasp_point_offset_m=0.0,
    )


def _sample_panda_embodiment() -> EmbodimentSpec:
    ee = EndEffectorSpec(
        ee_id="panda_hand",
        kind="parallel_jaw_opposite_sign",
        tool_basis=_panda_basis(),
        actuator_joint_names=("panda_finger_joint1", "panda_finger_joint2"),
        grasp_reference_mode="tcp_offset",
        empty_close_aperture_m=0.0,
        full_open_aperture_m=0.08,
        actuator_closed_rad_or_m=(0.0, 0.0),
        actuator_open_rad_or_m=(0.04, -0.04),
        contact_sections=ContactSectionSpec(
            default_region="pad_center",
            presets_m=(("pad_center", 0.0), ("finger_middle", 0.0176), ("fingertip", -0.0093)),
            min_depth_m=-0.0093,
            max_depth_m=0.0445,
            fingertip_protrusion_beyond_pad_m=0.0093,
        ),
    )
    chain = KinematicChainSpec(
        chain_id="arm0",
        arm_joint_names=tuple(f"panda_joint{i}" for i in range(1, 8)),
        continuous_roll_joint_indices=(),
        home_q_rad=(0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785),
        joint_lower_rad=(-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973),
        joint_upper_rad=(2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973),
        velocity_limit_rad_s=(2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61),
        end_effector=ee,
        collision_links=tuple(f"panda_link{i}" for i in range(8)),
    )
    return EmbodimentSpec(
        robot_model_id="libero-franka-panda",
        display_name="LIBERO Franka Emika Panda",
        urdf_package_dir="franka_panda",
        urdf_archive_member="panda.urdf",
        base_mobility="fixed",
        chains=(chain,),
        max_simultaneous_chains=1,
        pose_input_forms=frozenset({"cartesian_quat", "grasp_angles"}),
        speed_scale_bounds=(0.5, 1.5, 1.0),
        gripper_speed_scale_bounds=(0.5, 1.0, 1.0),
        tolerance_presets=(("normal", (0.01, 0.08, None)), ("compliant", (0.02, 0.15, 0.04))),
        default_tolerance_preset="normal",
        max_position_tolerance_m=0.05,
        max_orientation_tolerance_rad=round(math.pi, 5),
        stall_guard_presets_m=(("off", None), ("contact_stop", 0.03), ("strict", 0.015)),
        tracking_divergence_range_m=(0.01, 0.10),
        default_motion_thresholds=(("default_position_tolerance_m", 0.01),),
    )


class CoreSpecsTests(unittest.TestCase):
    def test_tool_frame_basis_validation_and_exact_top_down_quaternions(self) -> None:
        # Non-unit and non-orthogonal basis vectors are rejected strictly.
        with self.assertRaises(ValueError):
            ToolFrameBasis("tcp", "id", (2.0, 0.0, 0.0), (0.0, 1.0, 0.0), 2)
        with self.assertRaises(ValueError):
            ToolFrameBasis("tcp", "id", (1.0, 0.0, 0.0), (1e-4, math.sqrt(1.0 - 1e-8), 0.0), 2)

        x5 = _x5_basis()
        panda = _panda_basis()
        so101 = _so101_basis()

        self.assertEqual(x5.lateral_axis_local, (0.0, 0.0, 1.0))
        self.assertEqual(panda.lateral_axis_local, (0.0, 1.0, 0.0))
        self.assertEqual(so101.lateral_axis_local, (0.0, -1.0, 0.0))

        np.testing.assert_allclose(x5.top_down_quat_wxyz(), (0.5, -0.5, 0.5, 0.5), atol=1e-12)
        np.testing.assert_allclose(panda.top_down_quat_wxyz(), (0.0, 0.0, 1.0, 0.0), atol=1e-12)
        np.testing.assert_allclose(so101.top_down_quat_wxyz(), (0.0, 1.0, 0.0, 0.0), atol=1e-12)

        # Verify ARX-X5 closing=(0, -1, 0) sign trap yields (0.5, +0.5, 0.5, -0.5) and flips lateral/tilt!
        x5_wrong = ToolFrameBasis(
            tcp_link="link6",
            tcp_config_id="arx-x5-wrong",
            approach_axis_local=(1.0, 0.0, 0.0),
            closing_axis_local=(0.0, -1.0, 0.0),
            rotational_symmetry_order=2,
            grasp_point_offset_m=0.1501,
        )
        np.testing.assert_allclose(x5_wrong.top_down_quat_wxyz(), (0.5, 0.5, 0.5, -0.5), atol=1e-12)
        self.assertEqual(x5_wrong.lateral_axis_local, (0.0, 0.0, -1.0))
        self.assertAlmostEqual(
            so3_geodesic_angle_rad(x5.top_down_quat_wxyz(), x5_wrong.top_down_quat_wxyz()),
            math.pi,
            places=12,
        )

    def test_contact_point_pivot_bijection_and_non_commuting_level_finger_tilt(self) -> None:
        p_contact = np.array([0.42, -0.13, 0.085], dtype=np.float64)
        for basis, depths in (
            (_x5_basis(), (-0.0075, 0.0, 0.0275, 0.0625)),
            (_panda_basis(), (-0.0093, 0.0, 0.0176, 0.0445)),
        ):
            sym_quats = basis.symmetry_quats_local_wxyz()
            self.assertEqual(len(sym_quats), 2)
            base_q = basis.angles_deg_to_quat_wxyz(0.0, 0.0, 35.0)
            p_tcp_0, q_cand_0 = basis.compose_candidate_pose(
                p_contact,
                base_q,
                tilt_deg=25.0,
                symmetry_quat_local_wxyz=sym_quats[0],
                contact_depth_m=depths[2],
            )
            p_tcp_pi, q_cand_pi = basis.compose_candidate_pose(
                p_contact,
                base_q,
                tilt_deg=25.0,
                symmetry_quat_local_wxyz=sym_quats[1],
                contact_depth_m=depths[2],
            )

            for d_c in depths:
                p_tcp = basis.tcp_position_from_contact_point(p_contact, q_cand_0, contact_depth_m=d_c)
                recovered_contact = basis.contact_point_from_tcp_pose(p_tcp, q_cand_0, contact_depth_m=d_c)
                self.assertLess(float(np.linalg.norm(recovered_contact - p_contact)), 1e-12)
                recovered_tcp = basis.tcp_position_from_contact_point(recovered_contact, q_cand_0, contact_depth_m=d_c)
                self.assertLess(float(np.linalg.norm(recovered_tcp - p_tcp)), 1e-12)

            # Both 180-deg symmetry twins pivot at exact p_contact, tilt in the SAME world direction,
            # and keep both fingertips level in world Z!
            c_rec_0 = basis.contact_point_from_tcp_pose(p_tcp_0, q_cand_0, contact_depth_m=depths[2])
            c_rec_pi = basis.contact_point_from_tcp_pose(p_tcp_pi, q_cand_pi, contact_depth_m=depths[2])
            self.assertLess(float(np.linalg.norm(c_rec_0 - p_contact)), 1e-12)
            self.assertLess(float(np.linalg.norm(c_rec_pi - p_contact)), 1e-12)

            r_0 = quat_wxyz_to_rotmat(q_cand_0)
            r_pi = quat_wxyz_to_rotmat(q_cand_pi)
            a_local = np.asarray(basis.approach_axis_local)
            c_local = np.asarray(basis.closing_axis_local)
            np.testing.assert_allclose(r_0 @ a_local, r_pi @ a_local, atol=1e-12)
            np.testing.assert_allclose(r_0 @ c_local, -(r_pi @ c_local), atol=1e-12)
            # Finger closing line stays strictly horizontal (world Z component == 0 -> level fingertips!).
            self.assertAlmostEqual(float((r_0 @ c_local)[2]), 0.0, places=12)
            self.assertAlmostEqual(float((r_pi @ c_local)[2]), 0.0, places=12)

            # Prove reversed order q0 * q_sym * q_tilt tilts the 180-deg twin in the OPPOSITE world direction!
            q_tilt = basis.tilt_quat_local_wxyz(25.0)
            q_wrong = quat_multiply_wxyz(quat_multiply_wxyz(base_q, sym_quats[1]), q_tilt)
            r_wrong = quat_wxyz_to_rotmat(q_wrong)
            self.assertGreater(float(np.linalg.norm((r_wrong @ a_local) - (r_0 @ a_local))), 0.5)

    def test_continuous_roll_joint_limit_margin_and_gimbal_circle_geodesic(self) -> None:
        # Panda joint7 (span 5.7946 < 2*pi) and exact [-pi, +pi] (span == 2*pi < 2*pi + 2*0.02) MUST be rejected!
        with self.assertRaises(ValueError):
            ChainLayout(
                chain_id="arm0",
                dof=1,
                arm_joint_names=("j0",),
                ee_joint_names=(),
                packed_arm_slice=slice(0, 1),
                packed_ee_slice=None,
                continuous_roll_joint_indices=(0,),
                joint_lower_rad=(-2.8973,),
                joint_upper_rad=(2.8973,),
                joint_limit_margin_rad=0.02,
            )
        with self.assertRaises(ValueError):
            ChainLayout(
                chain_id="arm0",
                dof=1,
                arm_joint_names=("j0",),
                ee_joint_names=(),
                packed_arm_slice=slice(0, 1),
                packed_ee_slice=None,
                continuous_roll_joint_indices=(0,),
                joint_lower_rad=(-math.pi,),
                joint_upper_rad=(math.pi,),
                joint_limit_margin_rad=0.02,
            )
        # Span >= 2*pi + 2*margin passes cleanly.
        valid_layout = ChainLayout(
            chain_id="arm0",
            dof=1,
            arm_joint_names=("j0",),
            ee_joint_names=(),
            packed_arm_slice=slice(0, 1),
            packed_ee_slice=None,
            continuous_roll_joint_indices=(0,),
            joint_lower_rad=(-math.pi - 0.025,),
            joint_upper_rad=(math.pi + 0.025,),
            joint_limit_margin_rad=0.02,
        )
        self.assertEqual(valid_layout.continuous_roll_joint_indices, (0,))

        # Verify zero-vector safety of so3_exp_quat_wxyz and geodesic SO(3) invariance on gimbal circle {R c = +-z}!
        np.testing.assert_allclose(so3_exp_quat_wxyz((0.0, 0.0, 0.0)), (1.0, 0.0, 0.0, 0.0), atol=1e-15)
        for basis in (_x5_basis(), _panda_basis(), _so101_basis()):
            c_local = np.asarray(basis.closing_axis_local)
            for yaw_deg in (-135.0, -45.0, 0.0, 60.0, 150.0):
                for sign in (1.0, -1.0):
                    # Construct pose directly on the gimbal circle {R c_local = +-z_world}.
                    q_gimbal = basis.angles_deg_to_quat_wxyz(20.0, sign * 90.0, yaw_deg)
                    r_gimbal = quat_wxyz_to_rotmat(q_gimbal)
                    self.assertAlmostEqual(abs(float((r_gimbal @ c_local)[2])), 1.0, places=12)
                    p_rec, r_rec, y_rec = basis.quat_wxyz_to_angles_deg(q_gimbal)
                    q_roundtrip = basis.angles_deg_to_quat_wxyz(p_rec, r_rec, y_rec)
                    self.assertLess(so3_geodesic_angle_rad(q_gimbal, q_roundtrip), 1e-11)

    def test_task_compliance_spec_from_stage_tolerances(self) -> None:
        free = TaskComplianceSpec.from_stage_tolerances(pos_tol_m=0.01)
        self.assertEqual(free.mode, "free_space")
        self.assertEqual(free.impedance_overdrive_m, 0.0)
        with self.assertRaises(ValueError):
            TaskComplianceSpec(mode="free_space", impedance_overdrive_m=0.02)

        down_touch = TaskComplianceSpec.from_stage_tolerances(
            pos_tol_m=0.015,
            max_upward_dz_m=0.04,
            max_downward_dz_m=0.0,
            stall_guard_preset="contact_stop",
            control_mode="cartesian_impedance",
        )
        self.assertEqual(down_touch.mode, "directional_contact")
        self.assertEqual(down_touch.contact_direction_world, (0.0, 0.0, -1.0))
        self.assertEqual(down_touch.max_overshoot_past_nominal_m, 0.0)
        self.assertEqual(down_touch.max_early_shortfall_m, 0.04)
        self.assertEqual(down_touch.axial_stop_window_m, (0.0, 0.04))
        self.assertAlmostEqual(down_touch.impedance_overdrive_m, 0.020, places=12)

        capped_od = TaskComplianceSpec.from_stage_tolerances(
            pos_tol_m=0.015,
            max_upward_dz_m=0.02,
            max_downward_dz_m=0.03,
            stall_guard_preset="contact_stop",
            control_mode="cartesian_impedance",
        )
        self.assertAlmostEqual(capped_od.impedance_overdrive_m, 0.035, places=12)

        joint_pos = TaskComplianceSpec.from_stage_tolerances(
            pos_tol_m=0.015,
            max_upward_dz_m=0.04,
            stall_guard_preset="contact_stop",
            control_mode="joint_position",
        )
        self.assertEqual(joint_pos.impedance_overdrive_m, 0.0)

    def test_support_surface_graph_and_query_intent(self) -> None:
        self.assertEqual(QueryIntent.ARTICULATED_PART.value, "articulated_part")
        table = SupportSurface3D(
            surface_id="surf_main_table",
            kind="horizontal",
            origin_m=(0.0, 0.0, 0.0),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)),
        )
        shelf = SupportSurface3D(
            surface_id="surf_cabinet_top",
            kind="horizontal",
            origin_m=(0.1, 0.2, 0.18),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)),
        )
        wall = SupportSurface3D(
            surface_id="vertical_backsplash",
            kind="sloped",
            origin_m=(0.5, 0.0, 0.2),
            normal_world=(-0.99, 0.0, 0.14106736),
            axis_u_world=(0.0, 1.0, 0.0),
            axis_v_world=(0.14106736, 0.0, 0.99),
            polygon_uv_m=None,
        )
        self.assertIsNone(wall.plane_z_at_xy(0.5, 0.0))

        graph = SupportSurfaceGraph(surfaces=(table, shelf, wall), scale_source="calibrated_rgbd")
        hit_shelf = graph.local_support_under([0.12, 0.22, 0.22])
        self.assertIsNotNone(hit_shelf)
        assert hit_shelf is not None
        self.assertEqual(hit_shelf.surface_id, "surf_cabinet_top")

        # Point underneath the elevated shelf resolves to main_table, never the shelf above it!
        hit_under = graph.local_support_under([0.12, 0.22, 0.05])
        self.assertIsNotNone(hit_under)
        assert hit_under is not None
        self.assertEqual(hit_under.surface_id, "surf_main_table")

        # Point outside table XY bounds + margin returns None.
        self.assertIsNone(graph.local_support_under([0.80, 0.80, 0.05]))

    def test_resolved_run_contract_sandbox_wire_roundtrip_and_tamper_detection(self) -> None:
        emb = _sample_panda_embodiment()
        ctrl = ControllerCapabilities(
            control_mode="cartesian_impedance",
            execution_semantics="closed_loop_cartesian_servo",
            supports_variable_stiffness=True,
            nominal_translational_kp_n_per_m=150.0,
            max_step_pos_delta_m=0.05,
            max_step_ori_delta_rad=0.50,
            has_gravity_sag=False,
            native_action_hz=20.0,
        )
        backend = BackendExecutionSpec(
            environment_id="libero",
            display_name="LIBERO",
            controller=ctrl,
            ik_capabilities=IkCapabilitySpec(
                solver_kind="pinocchio_pink_dls",
                supports_jaw_symmetry=True,
                supports_approach_tilt=True,
                reach_pose_forms=frozenset({"cartesian_quat", "grasp_angles"}),
            ),
            supported_modes=("preview", "preflight", "execute", "execute_if_clean", "reach"),
            implemented_batch_fields=frozenset({"mode", "stages"}),
            implemented_stage_fields=frozenset({"id", "kind", "arm", "grasp_position_m", "angles_deg"}),
            emitted_receipt_fields=frozenset({"grasp_contact_feedback"}),
        )
        scene = SceneArenaManifest(
            environment_id="libero",
            display_name="LIBERO",
            planning_frame_id="franka_base",
            workspace_min_m=(-0.6, -0.6, -0.05),
            workspace_max_m=(0.6, 0.6, 0.85),
            prior_support_surfaces=(),
            cameras={"agentview": {"resolution": [256, 256], "has_metric_depth": False}},
            clock="real_time",
            control_hz=20.0,
            step_domain="sim_step",
            per_request_step_limit=None,
            episode_horizon_steps=300,
        )
        contract = resolve_run_contract(embodiment=emb, backend=backend, scene=scene)
        self.assertEqual(contract.supervision.progress_metric, "physical_action_count")
        self.assertNotIn("direct", contract.supervision.evidence_producing_modes)
        self.assertEqual(compute_contract_sha256(contract.to_canonical_dict()), contract.contract_sha256)

        wire = contract.to_sandbox_contract_dict()
        self.assertEqual(
            set(wire.keys()),
            {
                "schema_version",
                "contract_sha256",
                "robot_model_id",
                "planning_frame_id",
                "arm_ids",
                "max_simultaneous_chains",
                "chains",
            },
        )
        self.assertEqual(wire["robot_model_id"], "libero-franka-panda")
        self.assertEqual(wire["planning_frame_id"], "franka_base")
        self.assertEqual(wire["arm_ids"], ["arm0"])
        arm0 = wire["chains"]["arm0"]
        self.assertEqual(arm0["top_down_quat_wxyz"], [0.0, 0.0, 1.0, 0.0])
        self.assertEqual(arm0["contact_sections"]["presets_m"]["fingertip"], -0.0093)

        with tempfile.TemporaryDirectory(prefix="rua-spec-", dir=short_tmp_dir()) as tmp_dir:
            contract_path = Path(tmp_dir) / SANDBOX_CONTRACT_FILENAME
            contract_path.write_text(contract.to_sandbox_contract_json(), encoding="utf-8")
            loaded = load_sandbox_contract_dict(contract_path)
            self.assertEqual(loaded, wire)

            # Tampering with any field fails SHA-256 verification immediately.
            tampered = dict(wire)
            tampered["planning_frame_id"] = "tampered_frame"
            contract_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_sandbox_contract_dict(contract_path)

        # Rotary linkage jaw forbids linear aperture_shift_coeff.
        with self.assertRaises(ValueError):
            EndEffectorSpec(
                ee_id="so101_jaw",
                kind="rotary_linkage_jaw",
                tool_basis=_so101_basis(),
                actuator_joint_names=("gripper",),
                grasp_reference_mode="asymmetric_fixed_jaw",
                empty_close_aperture_m=0.0,
                full_open_aperture_m=0.08,
                collision_boxes_local=(
                    PrimitiveBoxLocal(
                        name="moving_jaw",
                        role="finger_moving",
                        center_at_zero_aperture_m=(0.0, 0.0, 0.02),
                        extents_xyz_m=(0.01, 0.02, 0.04),
                        aperture_shift_coeff=(-1.0, 0.0, 0.0),
                    ),
                ),
            )

    def test_gate0a_zero_brand_and_gate0b_py310_ast_and_worker_purity(self) -> None:
        specs_dir = REPO_ROOT / "ni_rua" / "core" / "specs"
        spec_files = sorted(specs_dir.glob("*.py"))
        self.assertEqual(
            [p.name for p in spec_files],
            ["__init__.py", "controller_spec.py", "embodiment_spec.py", "run_contract.py", "scene_spec.py"],
        )
        # Gate 0B: Python 3.10 AST compatibility + zero RigidTransform / upward / solver imports.
        for path in spec_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path), feature_version=(3, 10))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn(node.module.split(".")[0], {"pinocchio", "coal", "pink", "ruckig"})
                    for alias in node.names:
                        self.assertNotEqual(alias.name, "RigidTransform")

        # Execute fresh reload with pinocchio, coal, pink, ruckig, and RigidTransform blocked!
        older_sst = types.ModuleType("scipy.spatial.transform")
        older_sst.__dict__.update(
            {k: v for k, v in vars(_real_sst).items() if k != "RigidTransform"}
        )
        blocked = {
            "pinocchio": None,
            "coal": None,
            "pink": None,
            "ruckig": None,
            "scipy.spatial.transform": older_sst,
        }
        saved_specs = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith("ni_rua.core.specs")}
        try:
            with patch.dict(sys.modules, blocked):
                reloaded = importlib.import_module("ni_rua.core.specs")
                b = reloaded.ToolFrameBasis("gripper0_grip_site", "id", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 2)
                self.assertEqual(b.top_down_quat_wxyz(), (0.0, 0.0, 1.0, 0.0))
        finally:
            for k in list(sys.modules):
                if k.startswith("ni_rua.core.specs"):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_specs)

        # Gate 0A: hex-decoded legacy brand tokens so this test file itself stays 100% brand-free!
        forbidden_tokens = [
            bytes.fromhex(h).decode("ascii")
            for h in ("636170656c6c61", "617572696761", "6d757a656169", "746f6b656e72687974686d")
        ]
        pat = re.compile("|".join(forbidden_tokens), re.IGNORECASE)
        for path in (*spec_files, Path(__file__).resolve()):
            self.assertIsNone(pat.search(path.read_text(encoding="utf-8")), f"brand leak in {path}")


if __name__ == "__main__":
    unittest.main()
