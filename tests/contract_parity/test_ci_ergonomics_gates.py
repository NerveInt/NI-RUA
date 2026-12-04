"""Mandatory pure-CPU automated CI ergonomics & generality gates (Gates 7, 8, 9).

Enforces the Council Synthesis & Directive #109 invariants in <2s pure CPU:
- Gate 7: Anti-cheat surface ID anonymization, zero privileged ``qpos`` reads in
  ``actor_stall.py`` + ``manipulation_epoch`` view-credit cap, and multi-turn
  immutable ``tools_sha256`` prefix KV-cache invariance.
- Gate 8: Coupled SE(3) + support-normal + ``q_10`` placement accuracy (<1 mm,
  zero 88 mm 180-deg twin jump, symmetry/yaw/axis gates, SO-101 jaw shift,
  mobile-base invariance) across ``arx-x5``, ``libero-franka-panda``, ``so101``,
  synthetic ``4-DoF sawyer-xyz``, and mobile ``PandaOmron``; Escape-Hatch
  equivalence (``I-E1..I-E4``) + static ``stale_ref`` guard; ``compliance_preset``
  ``-n`` invariance; and ``NaN``-safe Wiener/Stein empty-grasp receipts.
- Gate 9: Zero net new top-level tools (20 tools, ``task_plan`` active), 100%
  capability superset preservation (18 ``geometry_query`` kinds, 7-field
  ``compliance`` + ``compliance_preset``), Codex 0.160.0 <5000 B schema budget
  (``passes_applied <= 1``), and >=20% net prompt char/token reduction on
  ``layered_v3`` vs ``@410cd05`` baselines (249,711 chars on Panda, 260,332 on SO-101).
"""
from __future__ import annotations

import ast
import dataclasses
import json
import math
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

import numpy as np

from ni_rua.apps.evaluation.robot_matrix import build_registered_run_contracts
from ni_rua.core.config import Config
from ni_rua.core.observation_policy import LEGACY_ACTOR_PROFILE
from ni_rua.core.specs import EmbodimentSpec
from ni_rua.core.storage.store import Store
from ni_rua.apps.evaluation.codex_fork import measure_codex_0160_dynamic_tool_schema
from ni_rua.cortex.supervision.actor_stall import ActorProgressTracker, recovery_fingerprints
from ni_rua.runtime.actions.action_state_ledger import (
    compute_wiener_shrunk_nudge_standalone as compute_empty_grasp_wiener_diagnosis,
)
from ni_rua.runtime.actions.robot_action_schema import build as build_robot_action_schema
from ni_rua.runtime.actions.unified_actions import (
    _is_verified_surface_id,
    _lookup_observation_affordances,
    compile_request,
    ergonomic_compute_in_hand_offset,
    ergonomic_resolve_compliance_preset,
    ergonomic_solve_coupled_place,
    ergonomic_solve_grasp_pose,
)
from ni_rua.runtime.harness import Harness
from ni_rua.runtime.tools.definitions import public_definitions
from ni_rua.runtime.tools.registry import validator_for
from contract_parity.test_ci_contract_gates import _make_pure_cpu_harness


def _approach_axis_wrist_mount(contract, arm):
    """Stand-in for ``wrist_look_at_inputs`` on fixture harnesses without a calibrated wrist camera: a camera at the TCP
    looking along the tool approach axis (image x along the jaw closing axis). Tests of the real calibration path use
    the golden harnesses (robot.so101 / X5)."""
    tb = contract.embodiment.chain(arm).end_effector.tool_basis
    z = np.asarray(tb.approach_axis_local, dtype=float)
    z /= np.linalg.norm(z)
    x = np.asarray(tb.closing_axis_local, dtype=float)
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    mount = np.eye(4)
    mount[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    inputs = dict(camera_id="fixture_wrist", seed_q_rad=None, T_world_base=None,
                  camera_mount=dict(link_name=tb.tcp_link, T_link_camera=mount.tolist()))
    return mock.patch("ni_rua.runtime.actions.unified_actions.wrist_look_at_inputs", lambda _harness, **_: inputs)

NI_RUA_TEST_TIER = "fast"

_BASELINE_410CD05_LAYERED_V3_CHARS = {
    "libero-franka-panda": 249_711,
    "so101": 260_332,
}


def _make_synthetic_sawyer_4dof_spec(panda_spec: EmbodimentSpec) -> EmbodimentSpec:
    ch0 = panda_spec.chains[0]
    chain_4dof = dataclasses.replace(
        ch0,
        arm_joint_names=ch0.arm_joint_names[:4],
        continuous_roll_joint_indices=(),
        home_q_rad=ch0.home_q_rad[:4],
        joint_lower_rad=ch0.joint_lower_rad[:4],
        joint_upper_rad=ch0.joint_upper_rad[:4],
        velocity_limit_rad_s=ch0.velocity_limit_rad_s[:4],
    )
    return dataclasses.replace(
        panda_spec,
        robot_model_id="sawyer-xyz-4dof",
        display_name="Sawyer XYZ 4-DoF",
        chains=(chain_4dof,),
        pose_input_forms=frozenset({"tcp_quaternion"}),
    )


def _make_synthetic_mobile_panda_omron_spec(panda_spec: EmbodimentSpec) -> EmbodimentSpec:
    return dataclasses.replace(
        panda_spec,
        robot_model_id="panda-omron-mobile",
        display_name="PandaOmron Mobile Manipulator",
        base_mobility="wheeled_se2",
    )


class CiErgonomicsGatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contracts = build_registered_run_contracts()

    # ------------------------------------------------------------------
    # Gate 7: Anti-Cheat Surface Anonymization, Zero qpos & KV-Cache Sha256
    # ------------------------------------------------------------------
    def test_gate7_surface_anonymization_zero_qpos_and_immutable_tools_sha256(self) -> None:
        # 1. Surface anti-cheat anonymization & min_inliers filtering
        self.assertTrue(_is_verified_surface_id("table"))
        self.assertTrue(_is_verified_surface_id("surf_1"))
        self.assertTrue(_is_verified_surface_id("surf_12"))
        for leaked in ("surf_0", "surf_cabinet_top", "surf_mug_body", "surf_wooden_tray_geom", "surf_-1"):
            self.assertFalse(_is_verified_surface_id(leaked), leaked)

        panda_profile, panda_contract = self.contracts[("libero", "libero-franka-panda")]
        harness = _make_pure_cpu_harness("libero", "libero-franka-panda", panda_profile, panda_contract)
        harness.latest = {
            "observation_id": "obs_1",
            "object_table": {
                "table_z_m": 0.80,
                "objects": [{"id": "o1", "centre_m": [0.15, 0.0, 0.84], "top_z": 0.87, "width_m": 0.05, "length_m": 0.05}],
                "support_surfaces": [
                    {"id": "surf_1", "z_m": 0.92, "centroid_m": [0.20, 0.10, 0.92], "normal_world": [0.0, 0.0, 1.0], "inlier_count": 25, "min_inliers": 12},
                    {"id": "surf_2", "z_m": 0.95, "centroid_m": [0.20, -0.10, 0.95], "normal_world": [0.0, 0.0, 1.0], "inlier_count": 4, "min_inliers": 12},
                    {"id": "surf_mujoco_shelf_body", "z_m": 0.98, "centroid_m": [0.20, 0.0, 0.98], "normal_world": [0.0, 0.0, 1.0], "inlier_count": 40, "min_inliers": 12},
                ],
            },
        }
        _, verified_surfaces, _ = _lookup_observation_affordances(harness, "obs_1")
        self.assertEqual(set(verified_surfaces), {"table", "surf_1"})
        for sid in verified_surfaces:
            self.assertIsNone(re.match(r"^surf_[A-Za-z_]", sid))

        with self.assertRaisesRegex(ValueError, "unverified_support_surface_id"):
            compile_request(
                harness,
                {
                    "mode": "preview",
                    "observation_id": "obs_1",
                    "stages": [{"id": "p1", "kind": "place_at", "target_ref": {"id": "surf_mujoco_shelf_body"}}],
                },
            )

        # 2. Zero privileged simulator qpos reads in actor_stall.py + manipulation_epoch cap
        actor_stall_path = Path(__file__).resolve().parents[2] / "ni_rua" / "cortex" / "supervision" / "actor_stall.py"
        src = actor_stall_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(actor_stall_path))
        qpos_tokens = [
            node
            for node in ast.walk(tree)
            if (isinstance(node, ast.Name) and "qpos" in node.id.lower())
            or (isinstance(node, ast.Attribute) and "qpos" in node.attr.lower())
            or (isinstance(node, ast.Constant) and isinstance(node.value, str) and "qpos" in node.value.lower())
        ]
        self.assertEqual(qpos_tokens, [], "actor_stall.py must contain ZERO privileged qpos references")

        tracker = ActorProgressTracker()
        # 2 distinct view credits in epoch 0 do NOT increment idle_finals; 3rd view call in same epoch DOES!
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_0",
            episode_id="ep_g7",
            native_action_count=0,
            activity=(),
            state_summary={"jaw_non_empty": {"right": False}, "object_centroids_m": {"o1": [0.15, 0.00, 0.84]}},
        )
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_1",
            episode_id="ep_g7",
            native_action_count=0,
            activity=recovery_fingerprints("robot_observe", {"focus_3d": {"object_id": "o1"}}),
        )
        self.assertEqual(tracker.idle_finals, 0)
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_2",
            episode_id="ep_g7",
            native_action_count=0,
            activity=recovery_fingerprints("depth_query", {"request": {"kind": "depth_points", "roi": [10, 10, 40, 40]}}),
        )
        self.assertEqual(tracker.idle_finals, 0)
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_3",
            episode_id="ep_g7",
            native_action_count=0,
            activity=recovery_fingerprints("robot_information", {"section": "default"}),
        )
        self.assertEqual(tracker.idle_finals, 1)
        self.assertEqual(tracker.manipulation_epoch, 0)

        # Advancing manipulation_epoch via jaw non-empty grasp resets per-epoch view credits (but prevents A<->B centroid oscillation)
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_4",
            episode_id="ep_g7",
            native_action_count=5,
            activity=(),
            state_summary={"jaw_non_empty": {"right": True}, "object_centroids_m": {"o1": [0.15, 0.00, 0.84]}},
        )
        self.assertGreaterEqual(tracker.manipulation_epoch, 1)
        epoch_after_grasp = tracker.manipulation_epoch
        # Moving o1 by 3 cm advances epoch; oscillating back to [0.15, 0.00, 0.84] does NOT advance epoch!
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_5",
            episode_id="ep_g7",
            native_action_count=6,
            activity=(),
            state_summary={"jaw_non_empty": {"right": True}, "object_centroids_m": {"o1": [0.18, 0.00, 0.84]}},
        )
        epoch_at_b = tracker.manipulation_epoch
        self.assertGreater(epoch_at_b, epoch_after_grasp)
        tracker.observe(
            thread_id="th_g7",
            turn_id="turn_6",
            episode_id="ep_g7",
            native_action_count=7,
            activity=(),
            state_summary={"jaw_non_empty": {"right": True}, "object_centroids_m": {"o1": [0.15, 0.00, 0.84]}},
        )
        self.assertEqual(tracker.manipulation_epoch, epoch_at_b)

        # 3. Immutable tools_sha256 & eager vision_compare / depth_query across turns
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/dev/shm")) as tmp:
            for idx, ((env_id, robot_id), (profile, contract)) in enumerate(self.contracts.items()):
                id_ep = {"run_id": f"r7_{idx}", "env_instance_id": f"e7_{idx}", "env_generation": 1, "episode_id": f"ep7_{idx}"}
                store = Store(Path(tmp) / f"s7_{idx}", id_ep)
                try:
                    arm = profile.arms[0]
                    raw_obs = {
                        "sim_step": 0,
                        "step_domain": contract.scene.step_domain,
                        "sim_time_s": 0.0,
                        "data_origin": f"{env_id}_runtime",
                        "cameras": [],
                        "robot_state": {
                            "arms": {
                                a: {
                                    "q_rad": [0.0] * len(profile.arm_joint_names[a]),
                                    "ee_pose": {
                                        "position_m": [0.25, 0.0, 0.20],
                                        "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0],
                                        "frame_id": profile.frame_id,
                                        "tcp_config_id": profile.tcp_config_id,
                                        "source_kind": "measurement",
                                    },
                                    "gripper": {"goal_normalized": 1.0, "goal_source_kind": "command"},
                                }
                                for a in profile.arms
                            }
                        },
                    }

                    class _StubRobot:
                        def embodiment_profile(self_inner):
                            return profile

                        def resolved_run_contract(self_inner):
                            return contract

                        def start(self_inner):
                            return {
                                "robot_model_id": robot_id,
                                "data_origin": f"{env_id}_runtime",
                                "arms": list(profile.arms),
                                "frame_id": profile.frame_id,
                                "tcp_config_id": profile.tcp_config_id,
                                "limits_profile": profile.limits_profiles[0],
                                "unified_action": {"available": True, "modes": list(contract.backend.supported_modes)},
                            }

                        def observe(self_inner):
                            return dict(raw_obs)

                    cfg = Config.from_dict({
                        "backend": {"environment": env_id, "robot_model_id": robot_id},
                        "features": {"observation_profile": LEGACY_ACTOR_PROFILE},
                    })
                    h = Harness(store, _StubRobot(), config=cfg)
                    h.start()
                    sha_turn0 = h.resolved_contract.tools_sha256
                    self.assertEqual(len(sha_turn0), 64)
                    defs0 = {d["name"]: d for d in h.tool_registry.catalog(h, role="actor")}
                    self.assertFalse(defs0["vision_compare"].get("deferLoading", False))
                    rgbd_defs = {
                        d["name"]: d
                        for d in public_definitions(profile=profile, contract=contract, allows_depth_override=True)
                    }
                    self.assertFalse(rgbd_defs["depth_query"].get("deferLoading", False))

                    # Simulate multiple turns and confirm tools_sha256 stays 100% invariant
                    for turn in range(1, 4):
                        h.invoke("robot_capabilities", {}, role="actor", correlation={"tool_call_id": f"c_{turn}"})
                        self.assertEqual(h.resolved_contract.tools_sha256, sha_turn0)
                        self.assertEqual(
                            [d["name"] for d in h.tool_registry.catalog(h, role="actor")],
                            list(defs0),
                        )
                finally:
                    store.close()

    # ------------------------------------------------------------------
    # Gate 8: Coupled SE(3) Offset, Prehensile/Wiener & Escape-Hatch Equivalence
    # ------------------------------------------------------------------
    def test_gate8_coupled_se3_offset_escape_hatches_and_wiener_receipts(self) -> None:
        _, x5_contract = self.contracts[("robodojo", "arx-x5")]
        _, panda_contract = self.contracts[("libero", "libero-franka-panda")]
        _, so101_contract = self.contracts[("so101_real", "so101")]
        sawyer_spec = _make_synthetic_sawyer_4dof_spec(panda_contract.embodiment)
        omron_spec = _make_synthetic_mobile_panda_omron_spec(panda_contract.embodiment)

        five_specs = [
            ("arx-x5", x5_contract.embodiment),
            ("libero-franka-panda", panda_contract.embodiment),
            ("so101", so101_contract.embodiment),
            ("sawyer-xyz-4dof", sawyer_spec),
            ("panda-omron-mobile", omron_spec),
        ]

        # (a) Coupled SE(3) + tilted surface normal + q_10 + zero 88 mm twin jump across all 5 embodiments
        bowl_ring_local = [[0.044 + 0.04 * math.cos(th), 0.04 * math.sin(th), 0.10] for th in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
        # Inject a single flying-pixel outlier 60 mm deeper than the real bowl bottom to verify q_10 robustness!
        bowl_pts_with_outlier = [*bowl_ring_local, [0.044, 0.0, 0.16]]

        tilted_n = np.asarray([0.0, -math.sin(math.radians(25.0)), math.cos(math.radians(25.0))], dtype=np.float64)
        for label, emb_spec in five_specs:
            with self.subTest(embodiment=label):
                ch = emb_spec.chains[0]
                a_loc = np.asarray(ch.end_effector.tool_basis.approach_axis_local, dtype=np.float64)
                c_loc = np.asarray(ch.end_effector.tool_basis.closing_axis_local, dtype=np.float64)
                a_loc /= np.linalg.norm(a_loc)
                c_loc = c_loc - np.dot(a_loc, c_loc) * a_loc
                c_loc /= np.linalg.norm(c_loc)
                L = np.column_stack([a_loc, c_loc, np.cross(a_loc, c_loc)])
                W_down = np.asarray([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
                # Columns of W_down: a_w=[0,0,-1], c_w=[-1,0,0], a_w x c_w = [0,1,0]
                W_down = np.column_stack([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                R_nom = W_down @ L.T
                r_local = (0.044 * c_loc + 0.10 * a_loc).tolist()
                pts_local = [(0.044 * c_loc + 0.04 * math.cos(th) * c_loc + 0.10 * a_loc).tolist() for th in np.linspace(0, 2 * math.pi, 20, endpoint=False)]
                pts_local.append((0.044 * c_loc + 0.16 * a_loc).tolist())  # single outlier

                for surf_n in (np.asarray([0.0, 0.0, 1.0]), tilted_n):
                    res = ergonomic_solve_coupled_place(
                        embodiment_spec=emb_spec,
                        target_point_m=[0.25, -0.05, 0.82],
                        surface_normal_world=surf_n.tolist(),
                        nominal_rot_world_tcp=R_nom,
                        r_local_m=r_local,
                        held_points_local_m=pts_local,
                        release_clearance_m=0.005,
                        preserve_held_yaw=False,
                        held_symmetry_axis_world=[0.0, 0.0, -1.0],
                        held_symmetry_order=0,
                        arm=ch.chain_id,
                    )
                    for cand in res["candidates"]:
                        self.assertLess(cand["tangent_error_m"], 1e-3, f"{label} tangent error >= 1mm on sym_idx={cand['sym_idx']}")
                        self.assertAlmostEqual(cand["q10_clearance_m"], 0.005, delta=1e-3)

                # Verify preserve_held_yaw=True, odd n_sym=3, and perpendicular bottle axis each block 180-deg wrist flip!
                res_yaw_locked = ergonomic_solve_coupled_place(
                    embodiment_spec=emb_spec,
                    target_point_m=[0.25, 0.0, 0.82],
                    nominal_rot_world_tcp=R_nom,
                    r_local_m=r_local,
                    preserve_held_yaw=True,
                    held_symmetry_order=2,
                    arm=ch.chain_id,
                )
                self.assertFalse(res_yaw_locked["allow_place_symmetry"])
                self.assertEqual([c["sym_idx"] for c in res_yaw_locked["candidates"]], [0])

                res_odd_sym = ergonomic_solve_coupled_place(
                    embodiment_spec=emb_spec,
                    target_point_m=[0.25, 0.0, 0.82],
                    nominal_rot_world_tcp=R_nom,
                    r_local_m=r_local,
                    preserve_held_yaw=False,
                    held_symmetry_order=3,
                    arm=ch.chain_id,
                )
                self.assertFalse(res_odd_sym["allow_place_symmetry"])

                res_horiz_bottle = ergonomic_solve_coupled_place(
                    embodiment_spec=emb_spec,
                    target_point_m=[0.25, 0.0, 0.82],
                    nominal_rot_world_tcp=R_nom,
                    r_local_m=r_local,
                    preserve_held_yaw=False,
                    held_symmetry_axis_world=[1.0, 0.0, 0.0],
                    held_symmetry_order=0,
                    arm=ch.chain_id,
                )
                self.assertFalse(res_horiz_bottle["allow_place_symmetry"])

        # SO-101 asymmetric fixed-jaw closure shift & PandaOmron mobile base invariance
        T_so101 = np.eye(4, dtype=np.float64)
        T_so101[:3, 3] = [0.22, 0.0, 0.05]
        off_so101 = ergonomic_compute_in_hand_offset(
            p_obj_pre_m=[0.22, 0.0, 0.05],
            p_contact_pre_m=[0.22, 0.0, 0.05],
            T_world_tcp_closed=T_so101,
            embodiment_spec=so101_contract.embodiment,
            measured_aperture_m=0.02,
        )
        self.assertGreater(np.linalg.norm(off_so101["jaw_closure_shift_local_m"]), 0.0)

        # 4-DoF Sawyer rejects horizontal side approach without silent projection
        with self.assertRaisesRegex(ValueError, "infeasible_approach_for_embodiment"):
            ergonomic_solve_grasp_pose(
                embodiment_spec=sawyer_spec,
                contact_point_m=[0.25, 0.0, 0.10],
                approach_axis_world=[1.0, 0.0, 0.0],
                arm=sawyer_spec.chains[0].chain_id,
            )

        # compliance_preset("touchdown") uses -support_normal, NEVER dp / ||dp||
        comp_td = ergonomic_resolve_compliance_preset(
            "touchdown",
            delta_pos_m=[0.25, 0.20, -0.04],
            support_normal_world=[0.0, 0.0, 1.0],
        )
        self.assertEqual(comp_td.mode, "directional_contact")
        self.assertEqual(comp_td.contact_direction_world, (0.0, 0.0, -1.0))

        # (b) Escape-Hatch equivalence (I-E1..I-E4) + CI Gate 1 bijection + static stale_ref guard
        for (env_id, robot_id), (profile, contract) in self.contracts.items():
            with self.subTest(escape_hatch=f"{env_id}/{robot_id}"):
                built = build_robot_action_schema(profile, contract=contract)
                universal_stage = {"id", "kind", "arm", "depends_on"}
                for skind, sschema in built.stage_schemas.items():
                    exposed = set(sschema["properties"]) - universal_stage
                    self.assertLessEqual(exposed, set(contract.backend.implemented_stage_fields))

                harness = _make_pure_cpu_harness(env_id, robot_id, profile, contract)
                arm = profile.arms[0]
                z_tbl = 0.78 if profile.frame_id == "env_origin" else 0.02
                harness.latest = {
                    "observation_id": "obs_1",
                    "robot_state": {"ee_poses": {arm: {"position_m": [0.15, -0.15, z_tbl + 0.06], "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0]}}},
                    "object_table": {
                        "table_z_m": z_tbl,
                        "objects": [
                            {"id": "o1", "centre_m": [0.22, 0.10, z_tbl + 0.03], "top_z": z_tbl + 0.06, "width_m": 0.03, "length_m": 0.03},
                            {"id": "o_bottle", "centre_m": [0.185, -0.025, z_tbl + 0.09], "top_z": z_tbl + 0.18, "width_m": 0.06, "length_m": 0.06},
                        ],
                        "support_surfaces": [
                            {"id": "surf_1", "z_m": z_tbl + 0.05, "centroid_m": [0.24, 0.12, z_tbl + 0.05], "normal_world": [0.0, 0.0, 1.0], "inlier_count": 30},
                        ],
                    },
                }
                req = {
                    "mode": "preview",
                    "observation_id": "obs_1",
                    "stages": [
                        {"id": "g1", "kind": "grasp_at", "arm": arm, "target_ref": {"id": "o1"}, "hover_dz_m": 0.06, "lift_dz_m": 0.06},
                        {"id": "p1", "kind": "place_at", "arm": arm, "depends_on": ["g1"], "target_ref": {"id": "surf_1"}, "hover_dz_m": 0.06, "lift_dz_m": 0.05},
                        {"id": "v1", "kind": "look_at", "arm": arm, "depends_on": ["p1"], "position_m": [0.24, 0.12, z_tbl + 0.05]},
                    ],
                }
                validator_for(built.tool["inputSchema"]).validate(req)
                with _approach_axis_wrist_mount(contract, arm):
                    compiled = compile_request(harness, req)
                stage_ids = [s["id"] for s in compiled["stages"]]
                for expected_sub in ("g1/descend", "g1/close", "g1/lift", "p1/transit", "p1/lower", "p1/open", "p1/retract", "v1/move", "v1/observe"):
                    self.assertIn(expected_sub, stage_ids)
                # I-E4: hover stage cleared o_bottle (top_z + 0.05 = z_tbl + 0.23)
                hover_st = next(s for s in compiled["stages"] if s["id"].startswith("g1/hover"))
                wp_hover = hover_st["action"]["path"]["waypoints"][-1][arm]["position_m"]
                self.assertGreaterEqual(wp_hover[2], z_tbl + 0.18)

                # Static stale_ref check rejects re-citing mutated o1 in a later grasp_at stage
                with self.assertRaisesRegex(ValueError, "stale_target_ref_after_stage_mutation:o1"):
                    compile_request(
                        harness,
                        {
                            "mode": "preview",
                            "observation_id": "obs_1",
                            "stages": [
                                {"id": "g1", "kind": "grasp_at", "arm": arm, "target_ref": {"id": "o1"}},
                                {"id": "g2", "kind": "grasp_at", "arm": arm, "target_ref": {"id": "o1"}},
                            ],
                        },
                    )

        # (c) NaN-safe Wiener/Stein empty-grasp diagnosis + 2-strike recommend_wrist_zoom
        diag_zero = compute_empty_grasp_wiener_diagnosis([0.2, 0.0, 0.8], [0.2, 0.0, 0.8])
        self.assertEqual(diag_zero["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])
        self.assertTrue(all(math.isfinite(v) for v in diag_zero["offset_in_planning_frame_m"]))

        diag_nan = compute_empty_grasp_wiener_diagnosis([float("nan"), 0.0, 0.8], [0.2, 0.0, 0.8])
        self.assertEqual(diag_nan["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])

        diag_unscaled = compute_empty_grasp_wiener_diagnosis(
            [0.20, 0.00, 0.85],
            [0.20, 0.00, 0.80],
            R_world_camera=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            depth_scale_source="unscaled_relative",
        )
        self.assertEqual(diag_unscaled["offset_in_planning_frame_m"][2], 0.0)

        diag_strike2 = compute_empty_grasp_wiener_diagnosis(
            [0.24, 0.0, 0.80],
            [0.20, 0.0, 0.80],
            consecutive_misses_on_object=2,
        )
        self.assertTrue(diag_strike2["recommend_wrist_zoom"])
        self.assertEqual(diag_strike2["offset_in_planning_frame_m"], [0.0, 0.0, 0.0])

    # ------------------------------------------------------------------
    # Gate 9: Prompt Token Budget Reduction (-25%..-35%) & Superset Invariant
    # ------------------------------------------------------------------
    def test_gate9_tool_prompt_token_budget_strictly_reduced(self) -> None:
        for (env_id, robot_id), (profile, contract) in self.contracts.items():
            with self.subTest(env=env_id, robot=robot_id):
                defs = public_definitions(
                    profile=profile,
                    contract=contract,
                    catalog_profile="layered_v3",
                    vggt_height="optional",
                    object_table=True,
                    scene3d=True,
                    observe3d=(True, True, False),
                )
                tool_names = [d["name"] for d in defs]
                # 0 net new top-level tools; task_plan remains 100% published & active (Directive #109)
                self.assertEqual(len(defs), 20)
                self.assertIn("task_plan", tool_names)
                task_plan_def = next(d for d in defs if d["name"] == "task_plan")
                self.assertFalse(task_plan_def.get("deferLoading", False))

                # 18 geometry_query kinds (14 existing + 4 new ergonomic kinds) + RGB-D compatibility branch
                gq_def = next(d for d in defs if d["name"] == "geometry_query")
                gq_branches = gq_def["inputSchema"]["properties"]["request"]["oneOf"]
                const_kinds = {
                    b["properties"]["kind"]["const"]
                    for b in gq_branches
                    if "const" in b.get("properties", {}).get("kind", {})
                }
                for required_kind in (
                    "help", "camera_pose", "fk", "pixel_ray", "pixel_plane", "project_points",
                    "preview_ee", "triangulate", "sparse_track", "build_scene", "ray_surface",
                    "project_geometry", "alignment", "batch",
                    "object_table", "reanchor_tracks", "scene3d",
                    "solve_grasp_pose", "placement_candidates", "plan_interaction_waypoints", "wrist_inspect_pose",
                ):
                    self.assertIn(required_kind, const_kinds)

                # Both low-level 7-field compliance AND 1-line compliance_preset preserved alongside all modes
                ra_built = build_robot_action_schema(profile, contract=contract)
                ra_props = ra_built.tool["inputSchema"]["properties"]
                self.assertIn("compliance", ra_props)
                self.assertIn("compliance_preset", ra_props)
                for mode_req in ("preview", "preflight", "execute", "inspect", "direct", "execute_if_clean"):
                    self.assertIn(mode_req, ra_props["mode"]["enum"])

                # Codex 0.160.0 dynamic tool schema <= 5000 B with passes_applied <= 1 (zero vector collapse)
                measured = measure_codex_0160_dynamic_tool_schema(ra_built.tool["inputSchema"])
                self.assertTrue(measured["within_limit"])
                self.assertLessEqual(measured["passes_applied"], 1)

                # >= 20% net prompt char/token reduction vs @410cd05 on Panda & SO-101
                if robot_id in _BASELINE_410CD05_LAYERED_V3_CHARS:
                    baseline_chars = _BASELINE_410CD05_LAYERED_V3_CHARS[robot_id]
                    current_chars = len(json.dumps(defs, separators=(",", ":"), sort_keys=True))
                    reduction_frac = (baseline_chars - current_chars) / baseline_chars
                    self.assertGreaterEqual(
                        reduction_frac,
                        0.20,
                        f"{robot_id} layered_v3 prompt chars {current_chars} vs baseline {baseline_chars} "
                        f"(reduction {reduction_frac:.1%} < 20%)",
                    )

    def test_ergonomic_geometry_query_dispatch_all_four_kinds_and_schema_validation(self) -> None:
        """Exercise geometry_query dispatch for all 4 ergonomic kinds across embodiments & validate stages."""
        import jsonschema
        from ni_rua.core.tool_errors import ToolInputError
        from ni_rua.perception.world_model import WorldObservation3D, record_world_observation

        contracts_full = build_registered_run_contracts(allow_shell=False, include_compliance=True)
        # Reachable points in each embodiment's planning frame
        workspace_pts = {
            "libero-franka-panda": (
                [0.42, 0.0, 0.14],
                [0.42, -0.18, 0.14],  # hinge_pivot_m (r=0.18m along +Y)
                [0.42, 0.0, 0.04],    # wrist look-at target
            ),
            "arx-x5": (
                [0.32, 0.12, 0.14],
                [0.32, -0.04, 0.14],
                [0.32, 0.12, 0.04],
            ),
            "so101": (
                [0.22, 0.0, 0.06],
                [0.22, -0.10, 0.06],
                [0.22, 0.0, 0.02],
            ),
        }

        for (env_id, robot_id), (profile, contract) in contracts_full.items():
            with self.subTest(env=env_id, robot=robot_id):
                arm = profile.arms[0]
                p_start, p_pivot, p_look = workspace_pts[robot_id]
                ra_schema = build_robot_action_schema(profile, contract=contract).tool["inputSchema"]
                ot_payload = {
                    "columns": ["id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support", "quality"],
                    "rows": [["o1", [p_start[0], p_start[1], p_start[2]], p_start[2] + 0.03, p_start[2] - 0.03, 0.06, 0.06, 0.0, 0.0, "table", "high"]],
                    "table_z": p_start[2] - 0.03,
                    "support_surfaces": [
                        {
                            "surface_id": "table",
                            "origin_m": [p_start[0], p_start[1], p_start[2] - 0.03],
                            "normal_world": [0.0, 0.0, 1.0],
                            "inlier_count": 64,
                            "span_xy_m": [0.30, 0.30],
                        },
                        {
                            "surface_id": "surf_1",
                            "origin_m": [p_start[0], p_start[1] + 0.06, p_start[2] + 0.04],
                            "normal_world": [0.0, 0.0, 1.0],
                            "inlier_count": 48,
                            "span_xy_m": [0.20, 0.20],
                        },
                    ],
                }
                raw_obs = {
                    "sim_step": 0,
                    "step_domain": contract.scene.step_domain,
                    "sim_time_s": 0.0,
                    "data_origin": f"{env_id}_runtime",
                    "observation_profile": "rgb_proprio_calibrated_v1",
                    "cameras": [],
                    "camera_calibration": {
                        "frame_id": profile.frame_id,
                        "cameras": {profile.overview_camera: {"width": 128, "height": 128, "K": [[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]}},
                    },
                    "camera_pose_sample": {
                        "frame_id": profile.frame_id,
                        "cameras": {profile.overview_camera: {"T_world_camera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]}},
                    },
                    "robot_model": {"robot_model_id": robot_id, "frame_id": profile.frame_id},
                    "robot_state": {
                        "arms": {
                            a: {
                                "q_rad": list(contract.embodiment.chain(a).home_q_rad),
                                "ee_pose": {
                                    "position_m": [p_start[0], p_start[1], p_start[2] + 0.12],
                                    "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0],
                                    "frame_id": profile.frame_id,
                                    "tcp_config_id": profile.tcp_config_id,
                                    "source_kind": "measurement",
                                },
                                "gripper": {"goal_normalized": 1.0, "goal_source_kind": "command"},
                            }
                            for a in profile.arms
                        }
                    },
                }

                class _ErgoStubRobot:
                    def embodiment_profile(self_inner):
                        return profile

                    def resolved_run_contract(self_inner):
                        return contract

                    def start(self_inner):
                        return {
                            "robot_model_id": robot_id,
                            "data_origin": f"{env_id}_runtime",
                            "arms": list(profile.arms),
                            "frame_id": profile.frame_id,
                            "tcp_config_id": profile.tcp_config_id,
                            "limits_profile": profile.limits_profiles[0],
                            "calibration": {"cameras": {profile.overview_camera: {"available": True}}},
                            "observation_profile": "rgb_proprio_calibrated_v1",
                            "unified_action": {"available": True, "modes": list(contract.backend.supported_modes)},
                        }

                    def observe(self_inner):
                        return dict(raw_obs)

                with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/dev/shm")) as tmp:
                    id_ep = {"run_id": f"r_gq_{robot_id}", "env_instance_id": "e_gq", "env_generation": 1, "episode_id": "ep_gq"}
                    store = Store(Path(tmp) / "store", id_ep)
                    try:
                        cfg = Config.from_dict({
                            "backend": {"environment": env_id, "robot_model_id": robot_id},
                            "features": {"observation_profile": "rgb_proprio_calibrated_v1"},
                        })
                        harness = Harness(store, _ErgoStubRobot(), config=cfg)
                        harness.start()
                        obs_id = harness.latest["observation_id"]
                        harness.latest["object_table"] = ot_payload
                        record_world_observation(
                            harness,
                            WorldObservation3D.from_parts(obs_id, table=ot_payload, robot_state=raw_obs["robot_state"]),
                        )

                        # 1. solve_grasp_pose
                        r_grasp = harness.invoke(
                            "geometry_query",
                            {"request": {"kind": "solve_grasp_pose", "arm": arm, "contact_point_m": p_start, "approach_axis_world": [0.0, 0.0, -1.0]}},
                            {"tool_call_id": f"gq_grasp_{robot_id}"},
                            role="actor",
                        )
                        self.assertTrue(r_grasp.success, r_grasp)
                        self.assertTrue(r_grasp.data["value"]["ok"], r_grasp.data)

                        # 2. placement_candidates (table, verified surf_1, object o1, and reject leaked MuJoCo surf_*)
                        for tid in ("table", "surf_1", "o1"):
                            r_place = harness.invoke(
                                "geometry_query",
                                {
                                    "request": {
                                        "kind": "placement_candidates",
                                        "observation_id": obs_id,
                                        "arm": arm,
                                        "target_surface_or_object_id": tid,
                                        "held_dims_m": [0.03, 0.03, 0.03],
                                        "max_candidates": 3,
                                    }
                                },
                                {"tool_call_id": f"gq_place_{robot_id}_{tid}"},
                                role="actor",
                            )
                            self.assertTrue(r_place.success, r_place)
                            self.assertEqual(r_place.data["value"]["status"], "ok", r_place.data)
                            self.assertGreaterEqual(len(r_place.data["value"]["candidates"]), 1)

                        with self.assertRaises(ToolInputError):
                            harness.invoke(
                                "geometry_query",
                                {"request": {"kind": "placement_candidates", "target_surface_or_object_id": "surf_cabinet_top"}},
                                {"tool_call_id": f"gq_place_bad_{robot_id}"},
                                role="actor",
                            )

                        # 3. plan_interaction_waypoints across linear_pull, planar_push, hinge_arc (with pivot+axis+angle),
                        #    and hinge_arc with hinge_axis_world ONLY (reproducing live cluster hvzff call!)
                        interaction_cases = [
                            {
                                "interaction_kind": "linear_pull",
                                "start_point_m": p_start,
                                "direction_world": [-1.0, 0.0, 0.0],
                                "stroke_m": 0.06,
                                "grasp_handle": True,
                            },
                            {
                                "interaction_kind": "planar_push",
                                "start_point_m": p_start,
                                "direction_world": [0.0, 1.0, 0.0],
                                "stroke_m": 0.06,
                            },
                            {
                                "interaction_kind": "hinge_arc",
                                "start_point_m": p_start,
                                "hinge_axis_world": [0.0, 0.0, 1.0],
                                "hinge_pivot_m": p_pivot,
                                "arc_angle_rad": math.radians(25.0),
                                "grasp_handle": True,
                            },
                            {
                                "interaction_kind": "hinge_arc",
                                "start_point_m": p_start,
                                "hinge_axis_world": [0.0, 0.0, 1.0],
                                "direction_world": [-1.0, 0.0, 0.0],
                                "stroke_m": 0.06,
                            },
                        ]
                        for c_idx, icase in enumerate(interaction_cases):
                            r_int = harness.invoke(
                                "geometry_query",
                                {"request": {"kind": "plan_interaction_waypoints", "arm": arm, **icase}},
                                {"tool_call_id": f"gq_int_{robot_id}_{c_idx}"},
                                role="actor",
                            )
                            self.assertTrue(r_int.success, r_int)
                            val = r_int.data["value"]
                            self.assertTrue(val["ok"], val)
                            self.assertGreaterEqual(len(val["stages"]), 2)
                            jsonschema.validate({"mode": "execute_if_clean", "stages": val["stages"]}, ra_schema)
                            if icase["interaction_kind"] == "hinge_arc" and "hinge_pivot_m" in icase:
                                self.assertEqual(val["compliance_preset"], "slide_hinge")
                                self.assertGreaterEqual(len(val["waypoints_m"]), 3)
                                pivot_arr = np.asarray(p_pivot, dtype=np.float64)
                                r0 = float(np.linalg.norm(np.asarray(p_start) - pivot_arr))
                                for wp in val["waypoints_m"]:
                                    self.assertAlmostEqual(float(np.linalg.norm(np.asarray(wp) - pivot_arr)), r0, delta=2e-3)

                        # 4. wrist_inspect_pose
                        with _approach_axis_wrist_mount(contract, arm):
                            r_wrist = harness.invoke(
                                "geometry_query",
                                {"request": {"kind": "wrist_inspect_pose", "arm": arm, "target_point_m": p_look, "standoff_m": 0.16}},
                                {"tool_call_id": f"gq_wrist_{robot_id}"},
                                role="actor",
                            )
                        self.assertTrue(r_wrist.success, r_wrist)
                        w_val = r_wrist.data["value"]
                        self.assertEqual(w_val["camera_id"], "fixture_wrist")
                        self.assertIn("stages", w_val)
                        jsonschema.validate({"mode": "execute_if_clean", "stages": w_val["stages"]}, ra_schema)
                    finally:
                        store.close()

    def test_workbench_and_harness_post_start_tools_sha256_invariance(self) -> None:
        """Post-start Workbench/Harness tools_sha256 matches actor_tools() and never mutates across Turn 0..N."""
        import asyncio
        from unittest import mock
        from ni_rua.apps.gateway.workbench import Workbench
        from ni_rua.core.specs.run_contract import compute_tools_sha256
        from support.fake_agent import FakeAgentSession

        panda_profile, panda_contract = build_registered_run_contracts(allow_shell=False, include_compliance=True)[
            ("libero", "libero-franka-panda")
        ]
        arm = panda_profile.arms[0]
        raw_obs = {
            "sim_step": 0,
            "step_domain": panda_contract.scene.step_domain,
            "sim_time_s": 0.0,
            "data_origin": "libero_runtime",
            "observation_profile": "rgb_proprio_calibrated_v1",
            "cameras": [],
            "camera_calibration": {
                "frame_id": panda_profile.frame_id,
                "cameras": {"agentview": {"width": 128, "height": 128, "K": [[100.0, 0.0, 64.0], [0.0, 100.0, 64.0], [0.0, 0.0, 1.0]]}},
            },
            "camera_pose_sample": {
                "frame_id": panda_profile.frame_id,
                "cameras": {"agentview": {"T_world_camera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]]}},
            },
            "robot_model": {"robot_model_id": "libero-franka-panda", "frame_id": panda_profile.frame_id},
            "robot_state": {
                "arms": {
                    arm: {
                        "q_rad": list(panda_contract.embodiment.chain(arm).home_q_rad),
                        "ee_pose": {
                            "position_m": [0.42, 0.0, 0.20],
                            "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0],
                            "frame_id": panda_profile.frame_id,
                            "tcp_config_id": panda_profile.tcp_config_id,
                            "source_kind": "measurement",
                        },
                        "gripper": {"goal_normalized": 1.0, "goal_source_kind": "command"},
                    }
                }
            },
        }

        class _LiveCapRobot:
            def embodiment_profile(self):
                return panda_profile

            def resolved_run_contract(self):
                return panda_contract

            def start(self):
                return {
                    "robot_model_id": "libero-franka-panda",
                    "data_origin": "libero_runtime",
                    "arms": list(panda_profile.arms),
                    "frame_id": panda_profile.frame_id,
                    "tcp_config_id": panda_profile.tcp_config_id,
                    "limits_profile": panda_profile.limits_profiles[0],
                    "path_kinds": ["backend_free", "hold"],
                    "collision_scope": "native robot self-collision only",
                    "calibration": {"cameras": {"agentview": {"available": True}}},
                    "observation_profile": "rgb_proprio_calibrated_v1",
                    "unified_action": {"available": True, "modes": list(panda_contract.backend.supported_modes)},
                }

            def observe(self):
                return dict(raw_obs)

            def preview_batch(self, action):
                return {
                    "status": "planned",
                    "plan_id": "native_plan_1",
                    "valid": True,
                    "physics_advanced": False,
                    "executed_native_steps": 0,
                    "planned_native_steps": 5,
                    "stage_costs": {"m1": {"planned_native_steps": 5}},
                    "motion_safety_checks": [],
                    "trajectory_data": {"planned_samples": [], "stages": []},
                }

            preview_motion = preview_batch

            def compile_action(self, kind, args, identity, capabilities=None):
                from ni_rua.robot.backends.libero import contract as libero_contract
                return libero_contract.compile_action(kind, args, identity, capabilities)

            def validate_action(self, action):
                from ni_rua.robot.backends.libero import contract as libero_contract
                return libero_contract.validate_action(action, profile=panda_profile)

            def close(self):
                return {"closed": True}

        async def _run_lifecycle() -> None:
            with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/dev/shm")) as tmp:
                run_dir = Path(tmp) / "wb_sha_run"
                cfg = Config.from_dict({
                    "backend": {"environment": "libero", "robot_model_id": "libero-franka-panda"},
                    "agent": {
                        "backend": "opencode",
                        "opencode": {
                            "tool_search": True,
                            "upstream": {
                                "wire_api": "openai_responses",
                                "base_url": "http://127.0.0.1:1/v1",
                                "api_key_env": "PATH",
                            },
                        },
                    },
                    "features": {
                        "observation_profile": "rgb_proprio_calibrated_v1",
                        "reply_static_once": True,
                        "tool_catalog_profile": "layered_v3",
                        "terminal": False,
                        "motion_review": False,
                        "grasp_memory_dir": str(Path(tmp) / "gm"),
                    },
                })
                fake_sess_holder: list[FakeAgentSession] = []

                def _fake_create_session(c, r, s, h_tool, **kw):
                    sess = FakeAgentSession(r, s, h_tool, backend_kind="opencode")
                    fake_sess_holder.append(sess)
                    return sess

                with (
                    mock.patch("ni_rua.apps.gateway.workbench.backend_requirements", return_value=None),
                    mock.patch("ni_rua.apps.gateway.workbench.create_session", side_effect=_fake_create_session),
                ):
                    wb = Workbench(run_dir, robot=_LiveCapRobot(), config=cfg)
                    try:
                        await wb.start("Test tools_sha256 post-start invariance", benchmark=False)
                        h = wb.harness
                        sha_post_start = wb.resolved_contract.tools_sha256
                        self.assertEqual(len(sha_post_start), 64)
                        self.assertEqual(h.resolved_contract.tools_sha256, sha_post_start)
                        self.assertEqual(compute_tools_sha256(wb.actor_tools()), sha_post_start)
                        self.assertEqual(
                            compute_tools_sha256(h.tool_registry.catalog(h, role="actor")),
                            sha_post_start,
                        )

                        # Multi-turn sequence: observe, geometry_query, robot_action(preview), tool_search, task_plan, program_run
                        calls = [
                            ("robot_observe", {"image_delivery": "none"}),
                            (
                                "geometry_query",
                                {
                                    "request": {
                                        "kind": "plan_interaction_waypoints",
                                        "interaction_kind": "hinge_arc",
                                        "start_point_m": [0.42, 0.0, 0.14],
                                        "hinge_axis_world": [0.0, 0.0, 1.0],
                                        "hinge_pivot_m": [0.42, -0.18, 0.14],
                                        "arc_angle_rad": 0.4,
                                    }
                                },
                            ),
                            ("tool_search", {"query": "robot_information"}),
                            ("task_plan", {"operation": "read"}),
                            (
                                "robot_action",
                                {
                                    "mode": "preview",
                                    "observation_id": h.latest["observation_id"],
                                    "stages": [
                                        {
                                            "id": "m1",
                                            "kind": "move",
                                            "arm": arm,
                                            "position_m": [0.42, 0.0, 0.18],
                                            "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0],
                                        }
                                    ],
                                },
                            ),
                            (
                                "program_run",
                                {
                                    "source": "print('ok')",
                                    "timeout_s": 5,
                                },
                            ),
                        ]
                        for turn_idx, (tname, targs) in enumerate(calls):
                            eff_args = dict(targs)
                            if tname == "robot_action":
                                eff_args["observation_id"] = h.latest["observation_id"]
                            corr = {
                                "thread_id": wb.session.thread_id or "th_test",
                                "turn_id": wb.session.turn_id or f"turn_{turn_idx}",
                                "tool_call_id": f"turn_{turn_idx}_{tname}",
                            }
                            h.invoke(tname, eff_args, corr, role="actor")
                            self.assertEqual(wb.resolved_contract.tools_sha256, sha_post_start, f"mutated after {tname}")
                            self.assertEqual(h.resolved_contract.tools_sha256, sha_post_start, f"mutated after {tname}")
                            self.assertEqual(compute_tools_sha256(wb.actor_tools()), sha_post_start, f"catalog mutated after {tname}")
                        # Verify tool_search actually unlocked a deferred tool without changing tools_sha256!
                        self.assertIn("robot_information", getattr(h, "unlocked_deferred_tools", set()))
                    finally:
                        if fake_sess_holder:
                            fake_sess_holder[0].complete()
                        await wb.close()

        asyncio.run(_run_lifecycle())


if __name__ == "__main__":
    unittest.main()
