"""Comprehensive pure-CPU tests for S2 perception upgrades:
1. Anti-Cheat support surface anonymization (`inlier_count >= min_inliers`, deterministic `(-z, x, y)` order, zero `surf_<mujoco>` leak) & `suppressed_parts` `parent_entity_id` mapping.
2. `>80 mm` hollow container `rim_grasp_anchors` + `cavity_aabb_m` across 7-DoF Panda, 6-DoF ARX-X5, 5-DoF SO-101, and 4-DoF constrained embodiments.
3. Universal N-DoF `ik_prefilter` (`check_reachability`, `solve_reachable_pose`), `s3` 2D region & leading-`Cloud` `radius=` fixes, `se3_screw` quaternion support, and `fit_surface_plane`.
4. Rim-Safe Hollow-Cavity Carving (`r_cav >= max(0.015 m, 0.5 * r_held)` vs narrow `<15 mm` cup solid-OBB guard + `+2*sigma_rim` outer rim inflation) & unified RGB-D / VGGT `compute_placement_candidates`.
5. Multi-ID (`object_ids: 1..8`), `<=320p` `scale=2..4`, normalized `image_delivery`/`camera_id` precedence, and display-only CLAHE raw-buffer immutability in `focus_3d`.
"""
from __future__ import annotations

NI_RUA_TEST_TIER = "fast"

import base64
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import math
from pathlib import Path
import re
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from ni_rua.core.config import Config
from ni_rua.core.contracts import canonical
from ni_rua.core.embodiment import RobotDescription, get_embodiment_profile
from ni_rua.core.specs import EmbodimentSpec, KinematicChainSpec
from ni_rua.core.storage.store import Store
from ni_rua.perception.external import object_table, obs3d, scene3d
from ni_rua.perception.external import scene3d_helpers as s3
from ni_rua.perception.external.pointcloud_field import PointCloudSpatialField
from ni_rua.perception.external.virtual_field import VirtualSpatialField
from ni_rua.perception.focus_3d import (
    apply_clahe_readonly_rgb,
    full_to_local_uv,
    local_to_full_uv,
    plan_focus_3d_views,
    validate_observation_view_args,
)
import ni_rua.robot.embodiments.libero_franka_panda.profile  # noqa: F401
from ni_rua.robot.model.embodiments import ARX_X5_PROFILE, SO101_PROFILE

PANDA_PROFILE = get_embodiment_profile("libero-franka-panda")
from ni_rua.runtime.actions.contract_builders import build_resolved_run_contract
from ni_rua.runtime.harness import Harness
from support.tool_fixture import install_registry

# Import service-side support_surfaces directly (pure numpy/Python 3.10+ compatible)
_VGGT_SVC_DIR = str(Path(__file__).resolve().parents[2] / "services" / "vggt_height")
if _VGGT_SVC_DIR not in sys.path:
    sys.path.insert(0, _VGGT_SVC_DIR)
import support_surfaces as svc_surfaces  # noqa: E402


MUJOCO_LEAK_RE = re.compile(r"surf_(?!\d+\b)[A-Za-z0-9_]+")


def _make_vessel_cloud_npz(
    *,
    center_xy=(0.22, -0.04),
    outer_size_m=0.140,
    wall_thickness_m=0.010,
    bottom_z=0.760,
    floor_thickness_m=0.006,
    top_z=0.830,
    track_num: int = 2,
) -> bytes:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    half = 0.5 * float(outer_size_m)
    inner_half = max(0.003, half - float(wall_thickness_m))
    floor_z = float(bottom_z) + float(floor_thickness_m)

    gx = np.arange(-0.05, 0.45, 0.020)
    gy = np.arange(-0.28, 0.22, 0.020)
    tx, ty = np.meshgrid(gx, gy)
    table_pts = np.column_stack([tx.ravel(), ty.ravel(), np.full(tx.size, bottom_z)])
    keep_t = (np.abs(table_pts[:, 0] - cx) > half + 0.005) | (np.abs(table_pts[:, 1] - cy) > half + 0.005)
    table_pts = table_pts[keep_t]

    fx = np.linspace(cx - inner_half + 0.002, cx + inner_half - 0.002, 7)
    fy = np.linspace(cy - inner_half + 0.002, cy + inner_half - 0.002, 7)
    fxx, fyy = np.meshgrid(fx, fy)
    floor_pts = np.column_stack([fxx.ravel(), fyy.ravel(), np.full(fxx.size, floor_z)])

    wall_list = []
    zs = np.linspace(bottom_z + 0.005, top_z, 8)
    span_1d = np.linspace(-half, half, 13)
    for zv in zs:
        for off in (0.0, float(wall_thickness_m)):
            wall_list.append(np.column_stack([np.full(len(span_1d), cx - half + off), cy + span_1d, np.full(len(span_1d), zv)]))
            wall_list.append(np.column_stack([np.full(len(span_1d), cx + half - off), cy + span_1d, np.full(len(span_1d), zv)]))
            wall_list.append(np.column_stack([cx + span_1d, np.full(len(span_1d), cy - half + off), np.full(len(span_1d), zv)]))
            wall_list.append(np.column_stack([cx + span_1d, np.full(len(span_1d), cy + half - off), np.full(len(span_1d), zv)]))
    vessel_pts = np.vstack([floor_pts, *wall_list])

    xyz = np.vstack([table_pts, vessel_pts]).astype(np.float32)
    n_tot = len(xyz)
    obj_id = np.zeros(n_tot, dtype=np.int16)
    obj_id[len(table_pts) :] = int(track_num)
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        xyz=xyz,
        conf=np.full(n_tot, 235, dtype=np.uint8),
        uv=np.zeros((n_tot, 2), dtype=np.uint16),
        count=np.ones(n_tot, dtype=np.uint16),
        robot=np.zeros(n_tot, dtype=bool),
        obj_id=obj_id,
        view_mask=np.ones(n_tot, dtype=np.uint8),
        support_z=np.float64(bottom_z),
        voxel_m=np.float64(0.004),
        image_size=np.asarray([256, 256], dtype=np.int32),
    )
    return buf.getvalue()


class _LowResCalibratedFixtureRobot:
    """256x256 (<=320p) calibrated synthetic robot with optional metric RGB-D depth."""

    def __init__(self, root: Path, *, with_depth: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.width = 256
        self.height = 256
        self.with_depth = with_depth
        self.k_mat = np.array([[240.0, 0.0, 128.0], [0.0, 240.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera at [0.0, 0.0, 1.35] looking straight down (-Z world -> +Z optical, +X world -> +X optical, -Y world -> +Y optical)
        self.t_head = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.35],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def start(self) -> dict:
        return dict(
            data_origin="synthetic_fixture",
            robot_model_id="arx-x5",
            observation_profile="rgbd_proprio_calibrated_v1" if self.with_depth else "rgb_proprio_calibrated_v1",
            frame_id="env_origin",
            tcp_config_id="link6",
            path_kinds=["backend_free"],
            max_waypoints=4,
            dual_arm=True,
            gripper_after_motion=True,
        )

    def observe(self) -> dict:
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        # Low-contrast grey gradient so CLAHE produces measurable contrast expansion
        grad = np.clip(110 + ((xx + yy) % 16), 0, 255).astype(np.uint8)
        rgb = np.stack([grad, grad, np.clip(grad + 4, 0, 255).astype(np.uint8)], axis=-1)
        png_path = self.root / "head_256.png"
        Image.fromarray(rgb, mode="RGB").save(png_path, format="PNG")

        cam_item = dict(
            camera_id="cam_head",
            png_path=str(png_path),
            width=self.width,
            height=self.height,
        )
        if self.with_depth:
            # Tabletop at z_world = 0.75m -> optical z = 1.35 - 0.75 = 0.60m
            depth_m = np.full((self.height, self.width), 0.60, dtype=np.float32)
            dbuf = io.BytesIO()
            np.savez_compressed(dbuf, depth=depth_m, valid=np.ones_like(depth_m, dtype=bool))
            depth_path = self.root / "head_256.depth.npz"
            depth_path.write_bytes(dbuf.getvalue())
            cam_item.update(
                depth_path=str(depth_path),
                depth_kind="z",
                depth_unit="m",
                depth_shape=[self.height, self.width],
                depth_clip_m=[0.05, 2.5],
            )

        return dict(
            data_origin="synthetic_fixture",
            world_kind="observed",
            observation_profile="rgbd_proprio_calibrated_v1" if self.with_depth else "rgb_proprio_calibrated_v1",
            clock_domain="fixture-env/generation-1",
            sim_step=0,
            step_domain="adapter_control_step",
            sim_time_s=0.0,
            captured_at="2026-11-30T08:00:00Z",
            cameras=[cam_item],
            camera_calibration=dict(
                profile_id="lowres_cal_v1",
                schema_version="0.1",
                reference_frame_id="env_origin",
                cameras=dict(
                    cam_head=dict(
                        K=self.k_mat.tolist(),
                        distortion=[0.0, 0.0, 0.0, 0.0, 0.0],
                        image_size=[self.width, self.height],
                        T_world_camera=self.t_head.tolist(),
                    )
                ),
            ),
            camera_pose_sample=dict(
                sim_step=0,
                step_domain="adapter_control_step",
                reference_frame_id="env_origin",
                cameras=dict(cam_head=dict(T_world_camera=self.t_head.tolist(), source_kind="fixed_calibration")),
            ),
            robot_model=dict(
                base_link="base",
                T_world_base=np.eye(4, dtype=np.float64).tolist(),
                joints=[],
            ),
            robot_state=dict(
                data_origin="synthetic_fixture",
                source_kind="measurement",
                sim_step=0,
                step_domain="adapter_control_step",
                arms=dict(
                    left=dict(
                        source_kind="measurement",
                        joint_names=["j1"],
                        q_rad=[0.0],
                        gripper=dict(joint_names=["g1", "g2"], position_m=[0.04, 0.04], position_source_kind="measurement"),
                        ee_pose=dict(
                            position_m=[-0.20, -0.20, 0.92],
                            quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
                            frame_id="env_origin",
                            tcp_config_id="link6",
                            source_kind="measurement",
                        ),
                    ),
                    right=dict(
                        source_kind="measurement",
                        joint_names=["j1"],
                        q_rad=[0.0],
                        gripper=dict(joint_names=["g1", "g2"], position_m=[0.04, 0.04], position_source_kind="measurement"),
                        ee_pose=dict(
                            position_m=[0.20, -0.20, 0.92],
                            quaternion_xyzw=[0.0, 0.0, 0.0, 1.0],
                            frame_id="env_origin",
                            tcp_config_id="link6",
                            source_kind="measurement",
                        ),
                    ),
                ),
            ),
        )


class AffordancesCavityAndAntiCheatTests(unittest.TestCase):
    def tearDown(self):
        s3.use(None)

    def test_1_anticheat_surface_anonymization_and_min_inliers_gate(self):
        """Gate 7: zero `surf_<mujoco>` body/geom leakage, `inlier_count >= min_inliers`, deterministic `(-z, x, y)` order."""
        # Build synthetic metric cloud with table at z=0.80m and one visible shelf at z=0.98m,
        # while a second MuJoCo prior shelf at z=1.12m has 0 points (`inlier_count == 0`).
        rng = np.random.default_rng(7)
        table_xy = rng.uniform([-0.20, -0.20], [0.20, 0.20], size=(120, 2))
        table_xyz = np.column_stack([table_xy, np.full(120, 0.80, dtype=np.float64)])
        shelf_xy = rng.uniform([0.05, -0.10], [0.25, 0.10], size=(60, 2))
        shelf_xyz = np.column_stack([shelf_xy, np.full(60, 0.98, dtype=np.float64)])
        pts_m = np.vstack([table_xyz, shelf_xyz])

        planes = [
            {"inliers_flat": np.arange(0, 120), "inlier_count": 120, "inlier_frac": 0.60, "normal": [0.0, 0.0, 1.0]},
            {"inliers_flat": np.arange(120, 180), "inlier_count": 60, "inlier_frac": 0.30, "normal": [0.0, 0.0, 1.0]},
            {"inliers_flat": np.arange(0, 5), "inlier_count": 0, "inlier_frac": 0.0, "normal": [0.0, 0.0, 1.0]},
        ]
        priors = [
            dict(
                surface_id="surf_wooden_cabinet_1_top_hidden",
                origin_m=[0.15, 0.0, 1.12],
                normal_world=[0.0, 0.0, 1.0],
                polygon_xy_m=[[0.05, -0.10], [0.25, -0.10], [0.25, 0.10], [0.05, 0.10]],
                z_m=1.12,
                area_m2=0.04,
            ),
            dict(
                surface_id="surf_wine_rack_1_shelf_geom",
                origin_m=[0.15, 0.0, 0.98],
                normal_world=[0.0, 0.0, 1.0],
                polygon_xy_m=[[0.05, -0.10], [0.25, -0.10], [0.25, 0.10], [0.05, 0.10]],
                z_m=0.98,
                area_m2=0.04,
            ),
            dict(
                surface_id="table",
                origin_m=[0.0, 0.0, 0.80],
                normal_world=[0.0, 0.0, 1.0],
                polygon_xy_m=[[-0.30, -0.30], [0.30, -0.30], [0.30, 0.30], [-0.30, 0.30]],
                z_m=0.80,
                area_m2=0.36,
            ),
        ]
        detected = svc_surfaces.build_detected_surfaces_from_metric_planes(
            planes,
            pts_m,
            prior_surfaces=priors,
            min_inliers=24,
            support_z_m=0.80,
        )
        ids = [d.surface_id for d in detected]
        # Hidden 0-inlier cabinet shelf MUST be dropped; remaining sorted by (-z, x, y) -> surf_1 (0.98m), table (0.80m)
        self.assertEqual(ids, ["surf_1", "table"])
        self.assertTrue(all(d.inlier_count >= 24 for d in detected))
        self.assertIsNone(MUJOCO_LEAK_RE.search(canonical([d.to_dict() for d in detected])))

        # Client-side defense-in-depth sanitizer also strips MuJoCo IDs & sorts deterministically by (-z, x, y)
        raw_server_surfaces = [
            {"surface_id": "surf_stove_burner_plate", "z_m": 0.84, "origin_m": [0.20, 0.10, 0.84], "normal_world": [0, 0, 1], "inlier_count": 42},
            {"surface_id": "surf_unseen_drawer_interior", "z_m": 0.91, "origin_m": [0.10, 0.0, 0.91], "normal_world": [0, 0, 1], "inlier_count": 5},
            {"surface_id": "surf_rack_upper_tier", "z_m": 0.96, "origin_m": [-0.10, 0.05, 0.96], "normal_world": [0, 0, 1], "inlier_count": 55},
            {"surface_id": "table", "z_m": 0.78, "origin_m": [0.0, 0.0, 0.78], "normal_world": [0, 0, 1], "inlier_count": 310},
        ]
        clean, _ = object_table.sanitize_support_surfaces_payload(raw_server_surfaces, min_inliers=24)
        self.assertEqual([s["surface_id"] for s in clean], ["surf_1", "surf_2", "table"])
        self.assertEqual([s["origin_m"][2] for s in clean], [0.96, 0.84, 0.78])
        self.assertIsNone(MUJOCO_LEAK_RE.search(canonical(clean)))

        # suppressed_parts parent_entity_id maps raw IDs to public o1..oN, enforces role/reason allowlists, and sorts by (-z, x, y)
        raw_parts = [
            {
                "entity_role": "part_knob",
                "submask_reason": "surf_stove_burner_knob_geom",
                "parent_entity_id": "raw_stove",
                "centre_m": [0.12, -0.05, 0.83],
                "length_m": 0.02,
                "width_m": 0.02,
            },
            {
                "entity_role": "surf_wooden_cabinet_1_handle",
                "submask_reason": "quadratic_collar_step",
                "parent_entity_id": "surf_wooden_cabinet_1",
                "centre_m": [-0.10, 0.15, 0.90],
            },
        ]
        clean_parts = object_table.sanitize_suppressed_parts_payload(
            raw_parts,
            valid_public_ids={"o4", "o7"},
            parent_id_map={"raw_stove": "o7", "surf_wooden_cabinet_1": "o4"},
        )
        # Sorted deterministically by (-z, x, y): z=0.90 (o4) first, z=0.83 (o7) second
        self.assertEqual([p["parent_entity_id"] for p in clean_parts], ["o4", "o7"])
        self.assertEqual(clean_parts[0]["entity_role"], "articulated_part")
        self.assertEqual(clean_parts[0]["submask_reason"], "quadratic_collar_step")
        self.assertEqual(clean_parts[1]["entity_role"], "part_knob")
        self.assertEqual(clean_parts[1]["submask_reason"], "control_element")
        self.assertIsNone(MUJOCO_LEAK_RE.search(canonical(clean_parts)))

        # NaN origin_m filtering + support_z_m miss fallback to horiz + (-inlier_count, tilt_deg) tie-break
        s_nan = svc_surfaces.DetectedSupportPlane("surf_bad", "horizontal", (float("nan"), 0.0, 0.8), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 0.001, 50, 0.5, 0.0)
        s_tie_low = svc_surfaces.DetectedSupportPlane("surf_a", "horizontal", (0.10, 0.00, 0.92), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 0.001, 30, 0.3, 2.0)
        s_tie_high = svc_surfaces.DetectedSupportPlane("surf_b", "horizontal", (0.10, 0.00, 0.92), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 0.001, 80, 0.5, 1.0)
        s_tbl = svc_surfaces.DetectedSupportPlane("surf_c", "horizontal", (0.00, 0.00, 0.78), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), None, 0.001, 120, 0.6, 0.5)
        san_list, san_map = svc_surfaces.sanitize_detected_surfaces(
            [s_nan, s_tie_low, s_tie_high, s_tbl],
            min_inliers=24,
            support_z_m=0.20,  # deliberately far from 0.78m to verify fallback to `if table_idx is None:`
        )
        self.assertEqual([s.surface_id for s in san_list], ["surf_1", "surf_2", "table"])
        self.assertEqual(san_map["surf_b"], "surf_1")
        self.assertEqual(san_map["surf_a"], "surf_2")
        self.assertEqual(san_map["surf_c"], "table")

    def test_2_wide_bowl_rim_grasp_anchors_across_7dof_6dof_5dof_and_4dof(self):
        """Kill `too_wide` blackout: `>80 mm` hollow container emits embodiment-valid `rim_grasp_anchors` + `cavity_aabb_m`."""
        bowl_item = dict(
            track_id="o1",
            centre_m=[0.22, 0.00, 0.805],
            top_z_m=0.845,
            bottom_z_m=0.765,
            length_m=0.112,
            width_m=0.112,
            yaw_deg=0.0,
            tilt_deg=None,
            support="table",
            quality="ok",
            cavity_depth_m=0.068,
            surface_slices_m=[
                {"z_m": 0.780, "hull_xy_m": [[0.164, -0.056], [0.276, -0.056], [0.276, 0.056], [0.164, 0.056]]},
                {"z_m": 0.842, "hull_xy_m": [[0.164, -0.056], [0.276, -0.056], [0.276, 0.056], [0.164, 0.056]]},
            ],
        )

        # 1. 7-DoF Franka Panda (`position_m` + `quaternion_xyzw` per Panda pose_inputs)
        panda_contract = build_resolved_run_contract(profile=PANDA_PROFILE)
        h_panda = object_table.grasp_hints_from(
            [bowl_item],
            0.765,
            PANDA_PROFILE,
            contract=panda_contract,
            robot_state={"arms": {"arm0": {"q_rad": [0.0, -0.3, 0.0, -2.1, 0.0, 1.8, 0.78]}}},
        )["o1"]
        self.assertEqual(h_panda["opening_check"], "too_wide")
        self.assertIn("cavity_aabb_m", h_panda)
        self.assertTrue(len(h_panda.get("rim_grasp_anchors", [])) >= 1)
        a_panda = h_panda["rim_grasp_anchors"][0]
        self.assertEqual(a_panda["arm"], "arm0")
        self.assertTrue("position_m" in a_panda or "grasp_position_m" in a_panda)
        self.assertNotIn("grasp_centre_m", a_panda)

        # 2. 6-DoF ARX-X5 (`grasp_position_m` + `angles_deg`)
        x5_contract = build_resolved_run_contract(profile=ARX_X5_PROFILE)
        h_x5 = object_table.grasp_hints_from(
            [bowl_item],
            0.765,
            ARX_X5_PROFILE,
            contract=x5_contract,
        )["o1"]
        self.assertTrue(len(h_x5.get("rim_grasp_anchors", [])) >= 1)
        self.assertIn("grasp_position_m", h_x5["rim_grasp_anchors"][0])
        self.assertIn("angles_deg", h_x5["rim_grasp_anchors"][0])

        # 3. 5-DoF SO-101 (`grasp_centre_m` + `object_width_m` + `fixed_jaw_yaw_deg`)
        so_bowl_item = dict(
            bowl_item,
            centre_m=[0.20, 0.00, 0.045],
            top_z_m=0.080,
            bottom_z_m=0.010,
            surface_slices_m=[
                {"z_m": 0.020, "hull_xy_m": [[0.145, -0.055], [0.255, -0.055], [0.255, 0.055], [0.145, 0.055]]},
                {"z_m": 0.078, "hull_xy_m": [[0.145, -0.055], [0.255, -0.055], [0.255, 0.055], [0.145, 0.055]]},
            ],
        )
        so_contract = build_resolved_run_contract(profile=SO101_PROFILE)
        h_so = object_table.grasp_hints_from(
            [so_bowl_item],
            0.010,
            SO101_PROFILE,
            contract=so_contract,
        )["o1"]
        self.assertTrue(len(h_so.get("rim_grasp_anchors", [])) >= 1)
        a_so = h_so["rim_grasp_anchors"][0]
        self.assertIn("grasp_centre_m", a_so)
        self.assertIn("object_width_m", a_so)
        self.assertIn("fixed_jaw_yaw_deg", a_so)
        self.assertNotIn("angles_deg", a_so)
        self.assertNotIn("quaternion_xyzw", a_so)

        # 4. 4-DoF position-only embodiment (`position_m` only)
        prof_4dof = replace(
            PANDA_PROFILE,
            robot=RobotDescription("sawyer-xyz-4dof", "env_origin", "tcp"),
        )
        base_panda_ee = panda_contract.embodiment.chains[0].end_effector
        ch_4d = KinematicChainSpec(
            chain_id="right",
            arm_joint_names=("j1", "j2", "j3", "j4"),
            continuous_roll_joint_indices=(),
            home_q_rad=(0.0, 0.0, 0.0, 0.0),
            joint_lower_rad=(-3.1, -3.1, -3.1, -3.1),
            joint_upper_rad=(3.1, 3.1, 3.1, 3.1),
            velocity_limit_rad_s=(2.0, 2.0, 2.0, 2.0),
            end_effector=base_panda_ee,
            collision_links=(),
        )
        spec_4dof = replace(
            panda_contract.embodiment,
            robot_model_id="sawyer-xyz-4dof",
            chains=(ch_4d,),
            urdf_package_dir=None,
            urdf_archive_member=None,
        )
        from types import SimpleNamespace
        contract_4dof = SimpleNamespace(embodiment=spec_4dof, to_sandbox_contract_dict=lambda: {})
        h_4d = object_table.grasp_hints_from(
            [bowl_item],
            0.765,
            prof_4dof,
            contract=contract_4dof,
        )["o1"]
        self.assertTrue(len(h_4d.get("rim_grasp_anchors", [])) >= 1)
        a_4d = h_4d["rim_grasp_anchors"][0]
        self.assertIn("position_m", a_4d)
        self.assertNotIn("angles_deg", a_4d)
        self.assertNotIn("quaternion_xyzw", a_4d)

    def test_3_ndof_ik_prefilter_s3_crash_fixes_and_fit_surface_plane(self):
        """7-DoF Panda & 5-DoF SO-101 `ik_prefilter`, 2D region + leading `Cloud` `radius=` fixes, `se3_screw` quat, `fit_surface_plane`."""
        self.assertTrue(scene3d.ik_prefilter_staged(PANDA_PROFILE))
        self.assertTrue(scene3d.ik_prefilter_staged(SO101_PROFILE))

        # 7-DoF Panda reachability & pose solving (`arm0` in `franka_base` frame)
        r_panda = s3.check_reachability("arm0", [0.45, 0.00, 0.25], [0.0, 0.0, 0.0], robot_model=PANDA_PROFILE)
        self.assertTrue(r_panda["reachable"], r_panda)
        self.assertEqual(len(r_panda["joint_q_rad"]), 7)
        s_panda = s3.solve_reachable_pose("arm0", [0.45, 0.00, 0.25], [0.0, 0.0, 30.0], robot_model=PANDA_PROFILE)
        self.assertTrue(s_panda["reachable"], s_panda)
        self.assertIsNotNone(s_panda["selected_angles_deg"])

        # 5-DoF SO-101 reachability, judged against the requested rot_tol_rad (no hidden floor): a straight-down tabletop
        # grasp is reachable at yaw 90 deg; at yaw 0 the needed wrist_roll lies past its limit, so the position is reached
        # with only a roll residual; high up, wrist_flex saturates and the approach axis cannot point straight down.
        so_arm = SO101_PROFILE.arms[0]
        r_so = s3.check_reachability(so_arm, [0.20, 0.00, 0.03], [0.0, 0.0, 90.0], robot_model=SO101_PROFILE)
        self.assertTrue(r_so["reachable"], r_so)
        self.assertEqual(len(r_so["joint_q_rad"]), 5)
        self.assertEqual(r_so["effective_tolerances"], {"pos_tol_m": 0.002, "rot_tol_rad": 0.02})
        self.assertIsNone(r_so["self_clearance_m"])  # no link collision geometry for N-DoF chains: not checked
        r_so_roll = s3.check_reachability(so_arm, [0.20, 0.00, 0.03], [0.0, 0.0, 0.0], robot_model=SO101_PROFILE)
        self.assertEqual(r_so_roll["reason"], "orientation_out_of_tolerance")
        self.assertLess(r_so_roll["pos_err_m"], 0.002)
        self.assertLess(r_so_roll["approach_err_rad"], 0.01)
        self.assertGreater(r_so_roll["roll_err_rad"], 0.2)
        r_so_free_roll = s3.check_reachability(so_arm, [0.20, 0.00, 0.03], [0.0, 0.0, 0.0], robot_model=SO101_PROFILE,
                                               roll_tol_rad=math.pi)
        self.assertTrue(r_so_free_roll["reachable"], r_so_free_roll)
        r_so_sat = s3.check_reachability(so_arm, [0.18, 0.00, 0.12], [0.0, 0.0, 90.0], robot_model=SO101_PROFILE)
        self.assertEqual(r_so_sat["reason"], "orientation_out_of_tolerance")
        self.assertGreater(r_so_sat["approach_err_rad"], 0.2)
        from ni_rua.perception.external.ik_prefilter import jaw_symmetric_angles_deg
        with self.assertRaisesRegex(ValueError, "^jaw_has_no_180deg_twin:"):  # one fixed and one moving jaw
            jaw_symmetric_angles_deg([0.0, 0.0, 30.0], so_arm, robot_model=SO101_PROFILE)

        # Build slanted-plane + bowl cloud for `s3` helper tests
        rng = np.random.default_rng(19)
        tilt_rad = math.radians(22.0)
        # Plane tilted 22 deg around Y axis: z = 0.85 + tan(22 deg) * (x - 0.10)
        xs = rng.uniform(0.02, 0.18, size=180)
        ys = rng.uniform(-0.10, 0.10, size=180)
        zs = 0.85 + math.tan(tilt_rad) * (xs - 0.10) + rng.normal(0.0, 0.0005, size=180)
        xyz = np.column_stack([xs, ys, zs]).astype(np.float32)
        uv = np.column_stack([
            np.clip(np.round(128 + 300 * xs), 0, 255),
            np.clip(np.round(128 - 300 * ys), 0, 255),
        ]).astype(np.uint16)
        cloud = s3.Cloud(
            dict(
                xyz=xyz,
                conf=np.full(len(xyz), 235, dtype=np.uint8),
                uv=uv,
                count=np.ones(len(xyz), dtype=np.uint16),
                robot=np.zeros(len(xyz), dtype=bool),
                support_z=0.76,
                voxel_m=0.004,
                image_size=[256, 256],
            )
        )
        s3.use(cloud)

        # (a) 2D region bounds ([x0,y0],[x1,y1]) and flat [x0,y0,x1,y1]
        tz_pair = s3.top_z(([0.02, -0.10], [0.18, 0.10]))
        tz_flat = s3.top_z([0.02, -0.10, 0.18, 0.10])
        self.assertAlmostEqual(tz_pair, tz_flat, places=5)
        ext_2d = s3.surface_extrema(([0.02, -0.10], [0.18, 0.10]))
        self.assertGreater(ext_2d["n"], 50)

        # (b) Optional leading `Cloud` + keyword `radius=` NEVER raises TypeError
        u0, v0 = int(uv[0, 0]), int(uv[0, 1])
        cl_res = s3.cluster_at_pixel(cloud, u0, v0, radius=0.03)
        self.assertGreaterEqual(cl_res["n"], 1)
        cyl_res = s3.points_in_cylinder(cloud, [0.10, 0.00], radius=0.06)
        self.assertGreater(cyl_res["n"], 20)
        box_res = s3.points_in_box(cloud, [0.02, -0.10, 0.78], [0.18, 0.10, 0.95])
        self.assertEqual(box_res["n"], 180)
        ext_lead = s3.surface_extrema(cloud, [0.10, 0.00], radius=0.06)
        self.assertGreater(ext_lead["n"], 20)
        cav_lead = s3.cavity_profile(cloud, [0.10, 0.00], radius=0.06)
        self.assertIn("cavity_depth_m", cav_lead)

        # (c) `se3_screw` with `position_m + quaternion_xyzw`
        wps = s3.se3_screw(
            {"position_m": [0.18, -0.05, 0.86], "quaternion_xyzw": [0.0, 0.7071068, 0.0, 0.7071068]},
            [0.0, 0.0, 1.0],
            pivot_m=[0.18, 0.05, 0.86],
            angle_rad=0.5,
            n_steps=3,
        )
        self.assertEqual(len(wps), 3)
        self.assertIn("position_m", wps[-1])
        self.assertIn("quaternion_xyzw", wps[-1])

        # (d) `fit_surface_plane`
        plane = s3.fit_surface_plane(cloud, ([0.02, -0.10], [0.18, 0.10]))
        self.assertAlmostEqual(plane["tilt_deg"], 22.0, delta=1.2)
        self.assertGreater(plane["planarity_score"], 0.90)
        self.assertGreater(plane["normal_world"][2], 0.85)
        # Down-slope points toward -X since z increases with +X
        self.assertLess(plane["down_slope_axis_world"][0], -0.85)
        self.assertAlmostEqual(
            float(np.dot(plane["down_slope_axis_world"], plane["across_slope_axis_world"])),
            0.0,
            places=5,
        )

    def test_4_rim_safe_hollow_cavity_carving_and_unified_placement_candidates(self):
        """Rim-safe carving (`r_cav >= max(15mm, 0.5*r_held)` + `+2*sigma_rim` rim) vs narrow cup guard + RGB-D/VGGT placement."""
        # A. Wide hollow bowl (outer=140mm, wall=10mm -> r_rim_inner=60mm, r_cav ~ 51.5mm >= 15mm)
        wide_npz = _make_vessel_cloud_npz(center_xy=(0.22, 0.00), outer_size_m=0.140, wall_thickness_m=0.010, track_num=2)
        ot_wide = dict(
            columns=object_table.COLUMNS,
            table_z=0.760,
            rows=[
                ["o1", [0.00, -0.18, 0.900], 0.920, 0.880, 0.030, 0.030, 0.0, None, "held_right", "ok", [80, 180]],
                ["o2", [0.22, 0.00, 0.795], 0.830, 0.760, 0.140, 0.140, 0.0, None, "table", "ok", [150, 128]],
            ],
            grasp_hints={"o2": {"opening_check": "too_wide", "elongated": False, "cavity_depth_m": 0.064}},
        )
        rs_hold = {
            "arms": {
                "right": {
                    "grasp_pose": {"position_m": [0.00, -0.18, 0.900], "angles_deg": [0.0, 0.0, 0.0]},
                    "gripper": {"measured_aperture_m": 0.030},
                }
            }
        }
        descent_into_bowl = [
            {"id": "hover", "arm": "right", "kind": "move", "grasp_position_m": [0.22, 0.00, 0.900], "angles_deg": [0.0, 0.0, 0.0]},
            {"id": "lower", "arm": "right", "kind": "move", "grasp_position_m": [0.22, 0.00, 0.798], "angles_deg": [0.0, 0.0, 0.0]},
        ]
        # Both VirtualSpatialField (with cloud) and PointCloudSpatialField carve wide bowl interior cleanly
        vf_wide = VirtualSpatialField(objects=ot_wide, cloud=wide_npz, robot_state=rs_hold)
        self.assertTrue(vf_wide.evaluate_hollow_cavity("o2", r_held_m=0.015)["carved"])
        self.assertEqual(vf_wide.simulate_stages(descent_into_bowl)["status"], "clean")

        # Outer rim annulus inflated by +2*sigma_rim (+3mm beyond outer half=0.070m -> 0.293m) warns on rim grazing!
        # At x = 0.22 + 0.085 = 0.305m, held o1 (half=0.015m) reaches x = 0.290m (0mm outside uninflated 0.290m, -3mm inside inflated 0.293m).
        graze_outer_rim = [
            {"id": "hover_rim", "arm": "right", "kind": "move", "grasp_position_m": [0.22 + 0.085, 0.00, 0.900], "angles_deg": [0.0, 0.0, 90.0]},
            {"id": "graze_rim", "arm": "right", "kind": "move", "grasp_position_m": [0.22 + 0.085, 0.00, 0.825], "angles_deg": [0.0, 0.0, 90.0]},
        ]
        self.assertEqual(vf_wide.simulate_stages(graze_outer_rim)["status"], "risk_detected")

        # Oversized held item (`r_held = 0.110 m` -> `0.5 * r_held = 0.055 m > r_cav`) triggers guard!
        self.assertFalse(vf_wide.evaluate_hollow_cavity("o2", r_held_m=0.115)["carved"])

        # B. Narrow cup/mug (outer=42mm, wall=7mm -> r_rim_inner=14mm -> r_cav < 15mm) stays SOLID OBB (including under NaN r_held_m)!
        narrow_npz = _make_vessel_cloud_npz(center_xy=(0.22, 0.00), outer_size_m=0.042, wall_thickness_m=0.007, track_num=2)
        ot_narrow = deepcopy(ot_wide)
        ot_narrow["rows"][1] = ["o2", [0.22, 0.00, 0.795], 0.830, 0.760, 0.042, 0.042, 0.0, None, "table", "ok", [150, 128]]
        pc_narrow = PointCloudSpatialField(objects=ot_narrow, cloud_npz=narrow_npz, robot_state=rs_hold)
        cav_narrow = pc_narrow.evaluate_hollow_cavity("o2", r_held_m=0.010)
        self.assertFalse(cav_narrow["carved"])
        self.assertEqual(cav_narrow["reason"], "narrow_cavity_guard")
        self.assertFalse(pc_narrow.evaluate_hollow_cavity("o2", r_held_m=float("nan"))["carved"])
        self.assertEqual(pc_narrow.simulate_stages(descent_into_bowl)["status"], "risk_detected")

        # Placement into narrow cup returns 0 candidates with `narrow_cavity_guard`
        place_narrow = scene3d.compute_placement_candidates(
            runtime_or_cloud={"cloud": narrow_npz, "object_table": ot_narrow},
            target_surface_or_object_id="o2",
            held_dims_m=(0.025, 0.025, 0.030),
            profile=PANDA_PROFILE,
        )
        self.assertEqual(place_narrow["candidates"], [])
        self.assertEqual(place_narrow["cavity_guard_reason"], "narrow_cavity_guard")

        # C. Placement into wide hollow bowl (VGGT cloud) + 7-DoF Panda IK screening
        place_wide = scene3d.compute_placement_candidates(
            runtime_or_cloud={"cloud": wide_npz, "object_table": ot_wide, "cloud_source": "vggt_scene3d"},
            target_surface_or_object_id="o2",
            held_dims_m=(0.030, 0.030, 0.035),
            profile=PANDA_PROFILE,
            max_candidates=4,
        )
        self.assertEqual(place_wide["status"], "ok")
        self.assertTrue(place_wide["is_hollow_cavity"])
        self.assertGreaterEqual(place_wide["inner_safe_radius_m"], 0.015)
        self.assertTrue(len(place_wide["candidates"]) >= 1)
        self.assertTrue(place_wide["candidates"][0]["reachable"])
        self.assertAlmostEqual(place_wide["candidates"][0]["position_m"][2], 0.766, delta=0.008)
        self.assertIsNone(MUJOCO_LEAK_RE.search(canonical(place_wide)))

        # D. Placement on calibrated RGB-D runtime (`allows_depth=True`) + anti-cheat surface check
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_rgbd"
            run_dir.mkdir(parents=True, exist_ok=True)
            identity = dict(run_id="r-rgbd", episode_id="ep-1", env_instance_id="env-1", env_generation=1)
            store = Store(run_dir, identity)
            try:
                robot = _LowResCalibratedFixtureRobot(Path(tmp) / "cap_rgbd", with_depth=True)
                cfg = Config.from_dict(dict(features=dict(motion_review=False, object_table_observe=False, scene3d_observe=False)))
                h = Harness(store, robot, config=cfg, observation_profile="rgbd_proprio_calibrated_v1")
                install_registry(h, cfg)
                obs = h.start()
                ot_rgbd = dict(
                    columns=object_table.COLUMNS,
                    table_z=0.750,
                    rows=[["o1", [0.00, 0.00, 0.775], 0.800, 0.750, 0.050, 0.050, 0.0, None, "table", "ok", [128, 128]]],
                    support_surfaces=[
                        {"surface_id": "surf_cabinet_leak_attempt", "z_m": 0.750, "origin_m": [0.0, 0.0, 0.750], "normal_world": [0, 0, 1], "inlier_count": 150, "span_xy_m": [0.40, 0.40]},
                        {"surface_id": "surf_hidden_zero_inliers", "z_m": 0.950, "origin_m": [0.0, 0.0, 0.950], "normal_world": [0, 0, 1], "inlier_count": 0, "span_xy_m": [0.20, 0.20]},
                    ],
                )
                obs3d._remember(h, obs["observation_id"], "object_table", (ot_rgbd, None, {"status": "conditional"}), bundle=obs)
                place_rgbd = scene3d.compute_placement_candidates(
                    runtime_or_cloud=h,
                    target_surface_or_object_id="table",
                    held_dims_m=(0.040, 0.040, 0.040),
                    observation_id=obs["observation_id"],
                    max_candidates=3,
                )
                self.assertEqual(place_rgbd["status"], "ok")
                self.assertEqual(place_rgbd["cloud_source"], "calibrated_rgbd")
                self.assertTrue(len(place_rgbd["candidates"]) >= 1)
                # Center [0, 0] is occupied by o1, so chosen candidate avoids [0, 0]
                c0 = place_rgbd["candidates"][0]["position_m"]
                self.assertGreater(math.hypot(c0[0], c0[1]), 0.040)
                self.assertIsNone(MUJOCO_LEAK_RE.search(canonical(place_rgbd)))

                # Raw MuJoCo surface ID request is rejected cleanly
                bad_req = scene3d.compute_placement_candidates(
                    runtime_or_cloud=h,
                    target_surface_or_object_id="surf_wooden_cabinet_1_shelf",
                )
                self.assertEqual(bad_req["status"], "invalid_target")
            finally:
                store.close()

    def test_5_focus_3d_multi_id_lowres_scale_precedence_and_clahe_immutability(self):
        """Multi-ID `object_ids`, `scale=2..4` on `256x256` (`<=320p`), normalized precedence, and CLAHE raw-buffer immutability."""
        # 1. Pure numpy immutability check on `apply_clahe_readonly_rgb`
        raw_patch = np.linspace(90, 140, 64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        raw_patch.setflags(write=False)  # Read-only buffer would raise ValueError if mutated in place!
        raw_digest_before = hashlib.sha256(raw_patch.tobytes()).hexdigest()
        clahe_out = apply_clahe_readonly_rgb(raw_patch)
        self.assertEqual(hashlib.sha256(raw_patch.tobytes()).hexdigest(), raw_digest_before)
        self.assertEqual(clahe_out.shape, raw_patch.shape)
        self.assertGreater(float(np.std(clahe_out)), float(np.std(raw_patch)))

        # 2. Precedence normalization: `image_delivery="head_only"` + `focus_3d` + `scale=2` normalizes cleanly
        mode, norm_spec = validate_observation_view_args(
            dict(
                image_delivery="head_only",
                scale=2,
                focus_3d=dict(object_ids=["o1", "o2", "o3"], enhance_contrast="auto"),
            ),
            overview_camera="cam_head",
        )
        self.assertEqual(mode, "focus_roi")
        self.assertEqual(norm_spec["cameras"], ["cam_head"])
        self.assertEqual(norm_spec["scale"], 2)
        self.assertEqual(norm_spec["enhance_contrast"], "auto")

        # 3. End-to-end 256x256 Harness delivery: multi-ID + scale=2 + CLAHE leaves stored raw sensor bytes 100% untouched
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_focus"
            run_dir.mkdir(parents=True, exist_ok=True)
            identity = dict(run_id="r-f3d", episode_id="ep-1", env_instance_id="env-1", env_generation=1)
            store = Store(run_dir, identity)
            try:
                robot = _LowResCalibratedFixtureRobot(Path(tmp) / "cap_256", with_depth=False)
                cfg = Config.from_dict(dict(features=dict(motion_review=False, object_table_observe=False, scene3d_observe=False)))
                h = Harness(store, robot, config=cfg, observation_profile="rgb_proprio_calibrated_v1")
                install_registry(h, cfg)
                obs = h.start()

                raw_ref = obs["cameras"][0]["rgb_ref"]
                _, raw_bytes_before = store.resolve_image(raw_ref, allowed_scopes=("actor",))
                sha_before = hashlib.sha256(raw_bytes_before).hexdigest()

                ot_multi = dict(
                    columns=object_table.COLUMNS,
                    table_z=0.750,
                    rows=[
                        ["o1", [-0.08, -0.05, 0.78], 0.81, 0.75, 0.04, 0.04, 0.0, None, "table", "ok", [96, 108]],
                        ["o2", [0.09, 0.06, 0.78], 0.81, 0.75, 0.04, 0.04, 0.0, None, "table", "ok", [164, 152]],
                        ["o3", [0.00, 0.02, 0.79], 0.83, 0.75, 0.05, 0.05, 0.0, None, "table", "ok", [128, 136]],
                    ],
                )
                obs3d._remember(h, obs["observation_id"], "object_table", (ot_multi, None, {"status": "conditional"}), bundle=obs)

                planned = plan_focus_3d_views(
                    h,
                    obs,
                    dict(object_ids=["o1", "o2", "o3"], patch_px=128, scale=2, enhance_contrast="auto"),
                )
                self.assertEqual(planned["object_ids"], ["o1", "o2", "o3"])
                self.assertEqual(planned["display_scale"], 2)
                self.assertEqual(planned["enhance_contrast"], "auto")
                crop_box = planned["views"][0]["crop_xywh_px"]

                # Reversible scaled pixel coordinate helpers
                local_uv = full_to_local_uv(crop_box, [128.0, 136.0], scale=2)
                self.assertEqual(local_to_full_uv(crop_box, local_uv, scale=2), [128.0, 136.0])

                resp = h.invoke(
                    "robot_observe",
                    dict(
                        image_delivery="head_only",
                        focus_3d=dict(object_ids=["o1", "o2", "o3"], patch_px=128, scale=2, enhance_contrast="auto"),
                    ),
                    dict(tool_call_id="call-multi-clahe"),
                    role="actor",
                )
                imgs = [p for p in resp.content if isinstance(p, dict) and p.get("type") == "inputImage"]
                self.assertEqual(len(imgs), 1)
                with Image.open(io.BytesIO(base64.b64decode(imgs[0]["imageUrl"].split(",", 1)[1]))) as delivered_pil:
                    self.assertEqual(delivered_pil.size, (crop_box[2] * 2, crop_box[3] * 2))

                # Raw sensor RGB bytes in Store MUST be bit-for-bit identical!
                _, raw_bytes_after = store.resolve_image(raw_ref, allowed_scopes=("actor",))
                self.assertEqual(hashlib.sha256(raw_bytes_after).hexdigest(), sha_before)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
