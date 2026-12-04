"""Regression tests for SupportSurface3D handling in unified_actions."""
from __future__ import annotations

import dataclasses
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ni_rua.core.specs.run_contract import resolve_run_contract
from ni_rua.core.specs.scene_spec import SupportSurface3D
from ni_rua.robot.backends.libero.backend import LiberoBackend
from ni_rua.robot.backends.libero.contract import libero_franka_panda_profile
from ni_rua.runtime.actions.contract_builders import build_resolved_run_contract
from ni_rua.runtime.actions.unified_actions import (
    _extract_surface_geometry,
    _lookup_observation_affordances,
    _resolve_target_ref_pose,
    compile_request,
)

NI_RUA_TEST_TIER = "fast"


def _make_libero_harness_with_prior_surfaces(prior_surfaces) -> SimpleNamespace:
    profile = libero_franka_panda_profile()
    base_contract = build_resolved_run_contract(profile=profile)
    scene = dataclasses.replace(
        base_contract.scene,
        prior_support_surfaces=tuple(prior_surfaces),
    )
    resolved_contract = resolve_run_contract(
        embodiment=base_contract.embodiment,
        backend=base_contract.backend,
        scene=scene,
        supervision=base_contract.supervision,
        tools_sha256=base_contract.tools_sha256,
    )
    capabilities = {
        "robot_model_id": profile.robot_model_id,
        "data_origin": "libero_runtime",
        "arms": list(profile.arms),
        "dual_arm": False,
        "frame_id": profile.frame_id,
        "tcp_config_id": profile.tcp_config_id,
        "limits_profile": profile.limits_profiles[0],
        "limits_profiles": list(profile.limits_profiles),
        "path_kinds": ["hold", "backend_free", "joint_cubic"],
        "orientation_modes": ["backend_free", "slerp"],
        "motion_execution_mode": "resampled",
        "gripper_after_motion": True,
        "gripper_phases": ["after_motion"],
        "default_timeout_s": profile.default_action_timeout_s,
        "max_timeout_s": profile.max_timeout_s,
        "motion_tolerance_defaults": {
            "position_tolerance_m": profile.default_tolerance.position_m,
            "orientation_tolerance_rad": profile.default_tolerance.orientation_rad,
        },
        "action_speed": {
            "available": True,
            "speed_scale": {
                "min": profile.speed_scale.min,
                "max": profile.speed_scale.max,
                "default": profile.speed_scale.default,
            },
        },
        "unified_action": {
            "available": True,
            "modes": list(resolved_contract.backend.supported_modes),
            "max_stages": profile.max_stages,
            "max_stages_per_arm": profile.stages_per_arm,
        },
    }
    identity = {
        "run_id": "run-libero",
        "env_instance_id": "env-libero",
        "env_generation": 1,
        "episode_id": "ep-libero",
    }
    carrier = SimpleNamespace(
        capabilities=capabilities,
        identity=identity,
        embodiment_profile=lambda p=profile: p,
    )
    robot = SimpleNamespace(
        compile_action=LiberoBackend.compile_action,
        validate_action=lambda act, c=carrier: LiberoBackend.validate_action(c, act),
    )
    return SimpleNamespace(
        embodiment=profile,
        capabilities=capabilities,
        identity=identity,
        resolved_contract=resolved_contract,
        latest={
            "observation_id": "obs_1",
            "robot_state": {
                "arms": {
                    "arm0": {
                        "ee_pose": {
                            "position_m": [0.25, 0.0, 0.30],
                            "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0],
                        }
                    }
                }
            },
        },
        robot=robot,
        config=SimpleNamespace(features=SimpleNamespace(default_motion_speed_scale=1.0)),
        lock=threading.Lock(),
        store=SimpleNamespace(record_sequence=lambda *a, **kw: 0),
        programs=None,
    )


class UnifiedActionsSupportSurfaceTests(unittest.TestCase):
    def test_prior_support_surface_3d_table_lookup_without_z_m_attribute(self) -> None:
        table_surf = SupportSurface3D(
            surface_id="table",
            kind="horizontal",
            origin_m=(0.35, -0.05, -0.012),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)),
        )
        self.assertFalse(hasattr(table_surf, "z_m"))
        harness = _make_libero_harness_with_prior_surfaces([table_surf])

        _, surfaces, _ = _lookup_observation_affordances(harness, "obs_1")

        self.assertIn("table", surfaces)
        tbl = surfaces["table"]
        self.assertAlmostEqual(tbl["z_m"], -0.012, places=6)
        self.assertEqual(tbl["origin_m"], [0.35, -0.05, -0.012])
        self.assertEqual(tbl["centroid_m"], [0.35, -0.05, -0.012])
        self.assertEqual(tbl["normal_world"], [0.0, 0.0, 1.0])

    def test_compile_request_place_at_table_from_prior_support_surface_3d(self) -> None:
        table_surf = SupportSurface3D(
            surface_id="table",
            kind="horizontal",
            origin_m=(0.35, 0.0, -0.012),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6)),
        )
        harness = _make_libero_harness_with_prior_surfaces([table_surf])

        compiled = compile_request(
            harness,
            {
                "mode": "preview",
                "observation_id": "obs_1",
                "stages": [
                    {
                        "id": "place_on_table",
                        "kind": "place_at",
                        "arm": "arm0",
                        "target_ref": {
                            "id": "table",
                            "offset_m": [0.05, 0.02, 0.0],
                        },
                        "release_clearance_m": 0.01,
                    }
                ],
            },
        )

        stages = {st["id"]: st for st in compiled["stages"]}
        self.assertIn("place_on_table/transit", stages)
        self.assertIn("place_on_table/lower", stages)
        self.assertIn("place_on_table/open", stages)
        lower_pos = stages["place_on_table/lower"]["action"]["path"]["waypoints"][0]["arm0"]["position_m"]
        self.assertAlmostEqual(lower_pos[0], 0.40, places=5)
        self.assertAlmostEqual(lower_pos[1], 0.02, places=5)
        # Table z is -0.012m + release_clearance 0.01m = -0.002m target contact.
        self.assertAlmostEqual(lower_pos[2], -0.002, places=5)

        # Verify shifting table elevation shifts compiled lower_pos[2] by the exact delta.
        elevated_surf = SupportSurface3D(
            surface_id="table",
            kind="horizontal",
            origin_m=(0.35, 0.0, 0.188),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=None,
        )
        harness_hi = _make_libero_harness_with_prior_surfaces([elevated_surf])
        compiled_hi = compile_request(
            harness_hi,
            {
                "mode": "preview",
                "observation_id": "obs_1",
                "stages": [
                    {
                        "id": "place_on_table",
                        "kind": "place_at",
                        "arm": "arm0",
                        "target_ref": {
                            "id": "table",
                            "offset_m": [0.05, 0.02, 0.0],
                        },
                        "release_clearance_m": 0.01,
                    }
                ],
            },
        )
        lower_hi = {st["id"]: st for st in compiled_hi["stages"]}["place_on_table/lower"]["action"]["path"]["waypoints"][0]["arm0"]["position_m"]
        self.assertAlmostEqual(lower_hi[2], 0.198, places=5)
        self.assertAlmostEqual(lower_hi[2] - lower_pos[2], 0.20, places=5)

    def test_world_observation_support_surface_3d_extracts_origin_z_and_normal(self) -> None:
        surf_horiz = SupportSurface3D(
            surface_id="surf_1",
            kind="horizontal",
            origin_m=(0.25, 0.12, 0.84),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=None,
        )
        surf_sloped = SupportSurface3D(
            surface_id="surf_2",
            kind="sloped",
            origin_m=(0.30, -0.10, 0.62),
            normal_world=(0.0, -0.2, 0.9797959),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 0.9797959, 0.2),
            polygon_uv_m=None,
        )
        surf_leaked = SupportSurface3D(
            surface_id="surf_mujoco_cabinet",
            kind="horizontal",
            origin_m=(0.40, 0.0, 0.95),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=None,
        )
        fake_wobs = SimpleNamespace(
            rows=(),
            table_z_m=None,
            support_surfaces=(surf_horiz, surf_sloped, surf_leaked),
            table_dict=lambda: None,
        )
        harness = _make_libero_harness_with_prior_surfaces(())

        with patch("ni_rua.perception.world_model.get_world_observation", return_value=fake_wobs):
            _, surfaces, _ = _lookup_observation_affordances(harness, "obs_1")

        self.assertEqual(set(surfaces), {"surf_1", "surf_2"})
        self.assertAlmostEqual(surfaces["surf_1"]["z_m"], 0.84, places=6)
        self.assertEqual(surfaces["surf_1"]["origin_m"], [0.25, 0.12, 0.84])
        self.assertEqual(surfaces["surf_1"]["centroid_m"], [0.25, 0.12, 0.84])
        self.assertAlmostEqual(surfaces["surf_2"]["z_m"], 0.62, places=6)
        self.assertAlmostEqual(surfaces["surf_2"]["normal_world"][1], surf_sloped.normal_world[1], places=5)
        self.assertAlmostEqual(surfaces["surf_2"]["normal_world"][2], surf_sloped.normal_world[2], places=5)

    def test_dict_legacy_and_malformed_surface_fallbacks(self) -> None:
        # 1. Dict with explicit None centroid_m/z_m and valid origin_m
        harness = _make_libero_harness_with_prior_surfaces(())
        harness.latest["object_table"] = {
            "support_surfaces": [
                {
                    "surface_id": "surf_1",
                    "origin_m": [0.22, -0.04, 0.77],
                    "centroid_m": None,
                    "z_m": None,
                    "normal_world": None,
                    "inlier_count": 20,
                }
            ]
        }
        _, surfaces, _ = _lookup_observation_affordances(harness, "obs_1")
        self.assertAlmostEqual(surfaces["surf_1"]["z_m"], 0.77, places=6)
        self.assertEqual(surfaces["surf_1"]["centroid_m"], [0.22, -0.04, 0.77])
        self.assertEqual(surfaces["surf_1"]["origin_m"], [0.22, -0.04, 0.77])
        self.assertEqual(surfaces["surf_1"]["normal_world"], [0.0, 0.0, 1.0])

        # 2. Malformed prior surface (no origin_m, no z_m) skipped in favor of legacy mock with z_m
        malformed_prior = SimpleNamespace(surface_id="table")
        legacy_prior = SimpleNamespace(surface_id="table", z_m=0.74)
        harness_legacy = SimpleNamespace(
            latest={"observation_id": "obs_1"},
            resolved_contract=SimpleNamespace(
                scene=SimpleNamespace(prior_support_surfaces=(malformed_prior, legacy_prior))
            ),
        )
        _, surfaces_legacy, _ = _lookup_observation_affordances(harness_legacy, "obs_1")
        self.assertAlmostEqual(surfaces_legacy["table"]["z_m"], 0.74, places=6)
        self.assertEqual(surfaces_legacy["table"]["origin_m"], [0.0, 0.0, 0.74])
        self.assertEqual(surfaces_legacy["table"]["centroid_m"], [0.0, 0.0, 0.74])

    def test_resolve_target_ref_pose_uses_origin_m_fallback(self) -> None:
        profile = libero_franka_panda_profile()
        base_contract = build_resolved_run_contract(profile=profile)
        _, meta = _resolve_target_ref_pose(
            {"id": "table", "offset_m": [0.02, -0.03, 0.01]},
            default_anchor="top_surface",
            arm="arm0",
            entities={},
            surfaces={
                "table": {
                    "surface_id": "table",
                    "origin_m": [0.35, 0.05, 0.12],
                    "normal_world": [0.0, 0.0, 1.0],
                }
            },
            embodiment_spec=base_contract.embodiment,
            profile=profile,
        )
        self.assertEqual(meta["entity_id"], "table")
        self.assertAlmostEqual(meta["target_point_m"][0], 0.37, places=6)
        self.assertAlmostEqual(meta["target_point_m"][1], 0.02, places=6)
        self.assertAlmostEqual(meta["target_point_m"][2], 0.13, places=6)
        self.assertEqual(meta["surface_normal_world"], [0.0, 0.0, 1.0])

    def test_extract_surface_geometry_rejects_booleans_and_non_finite(self) -> None:
        bad = SimpleNamespace(z_m=True, origin_m=(0.0, float("nan"), 0.5), normal_world=(True, False, 1.0))
        z_val, origin_vec, cen_vec, norm_vec = _extract_surface_geometry(bad)
        self.assertIsNone(z_val)
        self.assertIsNone(origin_vec)
        self.assertIsNone(cen_vec)
        self.assertEqual(norm_vec, [0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
