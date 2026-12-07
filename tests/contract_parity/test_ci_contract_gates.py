"""Mandatory pure-CPU automated CI contract gates (Gates 0A, 0B, 1, 2, 3, 4, 5).

Enforces single-source ``ResolvedRunContract`` invariants across all registered
``(environment_id, robot_model_id)`` pairs without simulators, GPUs, or hardware:

- Gate 0A: Zero legacy brand tokens anywhere in tracked/source files.
- Gate 0B: Python 3.10 AST compatibility & worker import purity (pinocchio/coal/pink/ruckig blocked).
- Gate 1: Schema <-> Backend bijection and [min, mid, max] numeric bound compilation/validation.
- Gate 2: Mode equivalence across schema/contract/capabilities and step-budget prose gating.
- Gate 3: Zero cross-embodiment or un-emitted receipt field leaks on non-X5 embodiments (allow_shell=False).
- Gate 4: Sandbox ``_embodiment_contract.json`` CWD-immune (``os.chdir('/')``) geodesic FK round-trip + tamper guard.
- Gate 5: Multi-regime supervision (real_time physical_action_count, all 5 diagnostic modes, contact_stop probing exemption).
"""
from __future__ import annotations

import ast
import json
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

from jsonschema import validate as jsonschema_validate
import numpy as np

from ni_rua.apps.evaluation.robot_matrix import (
    REGISTERED_CONTRACT_PAIRS,
    build_registered_run_contracts,
)
from ni_rua.apps.gateway.workbench import default_prompt
from ni_rua.core.config import Config, bundled_config_path
from ni_rua.core.observation_policy import LEGACY_ACTOR_PROFILE
from ni_rua.robot.backends.so101.deployment import validate_deployment
from ni_rua.core.specs import (
    SANDBOX_CONTRACT_FILENAME,
    ToolFrameBasis,
    load_sandbox_contract_dict,
    resolve_run_contract,
    so3_geodesic_angle_rad,
)
from ni_rua.core.specs.embodiment_spec import quat_multiply_wxyz
from ni_rua.core.storage.store import Store
from ni_rua.cortex.context.actor_instructions import (
    CALIBRATED_OBSERVATION_INSTRUCTIONS,
    instructions as render_actor_instructions,
    operation_notes,
    task_notes,
)
from ni_rua.cortex.context.task_notes import resolve_task_notes
from ni_rua.cortex.supervision.actor_stall import ActorProgressTracker, ActorStallTracker
from ni_rua.cortex.supervision.recovery_evidence import completed_turn_evidence
from ni_rua.robot.backends.libero.backend import LiberoBackend
from ni_rua.robot.backends.so101.backend import SO101Backend
from ni_rua.runtime.actions.action_state_ledger import (
    _ledger,
    attach_preview_ledger,
    record_execution_outcome,
)
from ni_rua.runtime.actions.robot_action_schema import build as build_robot_action_schema
from ni_rua.runtime.actions.unified_actions import compile_request
from ni_rua.runtime.harness import Harness
from ni_rua.runtime.tools.catalog_guide import PROFILES, reference_document
from ni_rua.runtime.tools.definitions import public_definitions
from ni_rua.runtime.tools.registry import validator_for
from support.paths import REPO_ROOT

NI_RUA_TEST_TIER = "fast"

_BINARY_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".zip", ".gz", ".tar", ".xz", ".bz2",
    ".stl", ".glb", ".obj", ".dae", ".ply", ".npy", ".npz",
    ".pyc", ".pyo", ".so", ".dylib", ".dll", ".whl", ".sqlite", ".db", ".pdf",
})


def _make_pure_cpu_harness(env_id: str, robot_id: str, profile, contract):
    """Build a zero-subprocess pure-CPU harness double wired to real backend compilers."""
    capabilities = {
        "robot_model_id": robot_id,
        "data_origin": f"{env_id}_runtime",
        "arms": list(profile.arms),
        "dual_arm": len(profile.arms) > 1,
        "frame_id": profile.frame_id,
        "tcp_config_id": profile.tcp_config_id,
        "limits_profile": profile.limits_profiles[0],
        "limits_profiles": list(profile.limits_profiles),
        "path_kinds": ["hold", "backend_free", "joint_cubic"],
        "orientation_modes": ["backend_free", "slerp"],
        "motion_execution_mode": "resampled",
        "gripper_after_motion": True,
        "gripper_phases": [
            "after_motion",
            *(["during_motion"] if "gripper_motion" in profile.supports else []),
        ],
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
            "gripper_speed_scale": {
                "min": profile.gripper_speed_scale.min,
                "max": profile.gripper_speed_scale.max,
                "default": profile.gripper_speed_scale.default,
            },
        },
        "unified_action": {
            "available": True,
            "modes": list(contract.backend.supported_modes),
            "max_stages": profile.max_stages,
            "max_stages_per_arm": profile.stages_per_arm,
        },
    }
    identity = {
        "run_id": f"run-{env_id}",
        "env_instance_id": f"env-{env_id}",
        "env_generation": 1,
        "episode_id": f"ep-{env_id}",
    }
    if robot_id == "arx-x5":
        robot = None
    elif robot_id == "libero-franka-panda":
        carrier = SimpleNamespace(
            capabilities=capabilities,
            identity=identity,
            embodiment_profile=lambda p=profile: p,
        )
        robot = SimpleNamespace(
            compile_action=LiberoBackend.compile_action,
            validate_action=lambda act, c=carrier: LiberoBackend.validate_action(c, act),
        )
    elif robot_id == "so101":
        so101_tpl = bundled_config_path("so101.example.json")
        so101_doc = json.loads(so101_tpl.read_text(encoding="utf-8"))
        so101_doc["gripper"]["empty_close_aperture_m"] = 0.0045
        so101_dep = validate_deployment(so101_doc, base=so101_tpl.parent)
        carrier = SimpleNamespace(
            capabilities=capabilities,
            identity=identity,
            deployment=so101_dep,
            embodiment_profile=lambda p=profile: p,
        )
        robot = SimpleNamespace(
            compile_action=SO101Backend.compile_action,
            validate_action=lambda act, c=carrier: SO101Backend.validate_action(c, act),
        )
    else:
        raise AssertionError(f"unexpected_robot_id:{robot_id}")
    seq = {"n": 0}

    def _next_seq(*_args):
        seq["n"] += 1
        return seq["n"]

    return SimpleNamespace(
        embodiment=profile,
        resolved_contract=contract,
        robot=robot,
        identity=identity,
        capabilities=capabilities,
        config=Config.from_dict({"backend": {"environment": env_id, "robot_model_id": robot_id}}),
        lock=threading.RLock(),
        store=SimpleNamespace(record_sequence=_next_seq),
    )


def _numeric_triples(prop_schema: dict) -> list[float | int]:
    """Return representative [min, mid, max] values within JSON Schema numeric bounds."""
    is_int = prop_schema.get("type") == "integer"
    eps = 1 if is_int else 1e-4
    if "minimum" in prop_schema:
        lo = prop_schema["minimum"]
    elif "exclusiveMinimum" in prop_schema:
        lo = prop_schema["exclusiveMinimum"] + eps
    else:
        lo = 1 if is_int else 0.05

    if "maximum" in prop_schema:
        hi = prop_schema["maximum"]
    elif "exclusiveMaximum" in prop_schema:
        hi = prop_schema["exclusiveMaximum"] - eps
    else:
        hi = max(lo + (2 if is_int else 1.0), 2 if is_int else 1.0)

    if is_int:
        lo_i, hi_i = int(math.ceil(lo)), int(math.floor(hi))
        mid_i = (lo_i + hi_i) // 2
        return sorted({lo_i, mid_i, hi_i})
    lo_f, hi_f = float(lo), float(hi)
    mid_f = round(0.5 * (lo_f + hi_f), 6)
    return [lo_f, mid_f, hi_f]


class CiContractGatesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.contracts = build_registered_run_contracts(allow_shell=False, include_compliance=True)

    # ------------------------------------------------------------------
    # Gate 0A: Zero Legacy Brand Strings
    # ------------------------------------------------------------------
    def test_gate0a_zero_legacy_brand_strings(self) -> None:
        # Hex-encoded legacy brand tokens so this test file itself carries zero literal matches.
        legacy_tokens = [
            bytes.fromhex(h).decode("ascii")
            for h in (
                "636170656c6c61",        # legacy token 1
                "617572696761",          # legacy token 2
                "6d757a656169",          # legacy token 3
                "746f6b656e72687974686d",  # legacy token 4
            )
        ]
        pattern = re.compile("|".join(re.escape(tok) for tok in legacy_tokens), re.IGNORECASE)

        proc = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        hits: list[str] = []
        for rel in proc.stdout.splitlines():
            if not rel:
                continue
            path = REPO_ROOT / rel
            if path.suffix.lower() in _BINARY_SUFFIXES or not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            match = pattern.search(text)
            if match is not None:
                lineno = text.count("\n", 0, match.start()) + 1
                hits.append(f"{rel}:{lineno}:{match.group(0)}")
        self.assertEqual(hits, [], f"Legacy brand strings detected: {hits[:10]}")

    # ------------------------------------------------------------------
    # Gate 0B: Python 3.10 AST & Worker Import Purity
    # ------------------------------------------------------------------
    def test_gate0b_py310_ast_and_worker_import_purity(self) -> None:
        target_roots = (
            REPO_ROOT / "ni_rua" / "core",
            REPO_ROOT / "ni_rua" / "robot" / "ipc",
            REPO_ROOT / "ni_rua" / "robot" / "backends",
            REPO_ROOT / "ni_rua" / "robot" / "motion",
        )
        module_names: list[str] = []
        for folder in target_roots:
            self.assertTrue(folder.is_dir(), str(folder))
            for py_file in sorted(folder.rglob("*.py")):
                src = py_file.read_text(encoding="utf-8")
                ast.parse(src, filename=str(py_file), feature_version=(3, 10))
                parts = list(py_file.relative_to(REPO_ROOT).with_suffix("").parts)
                if parts[-1] == "__init__":
                    parts = parts[:-1]
                module_names.append(".".join(parts))

        probe_code = (
            "import importlib, json, sys\n"
            "for blocked in ('pinocchio', 'coal', 'pink', 'ruckig'):\n"
            "    sys.modules[blocked] = None\n"
            "for mod in json.loads(sys.argv[1]):\n"
            "    importlib.import_module(mod)\n"
        )
        tmp_dir = os.environ.get("TMPDIR", "/dev/shm")
        env = dict(os.environ, TMPDIR=tmp_dir)
        res = subprocess.run(
            [sys.executable, "-c", probe_code, json.dumps(module_names)],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"Worker import purity failed:\n{res.stderr}")

    # ------------------------------------------------------------------
    # Gate 1: Schema <-> Backend Bijection & [min, mid, max] Bounds
    # ------------------------------------------------------------------
    def test_gate1_schema_backend_bijection_and_numeric_bounds(self) -> None:
        self.assertEqual(set(self.contracts), set(REGISTERED_CONTRACT_PAIRS))
        universal_stage_keys = {"id", "kind", "arm", "depends_on"}
        universal_batch_keys = {
            "mode", "image_delivery", "plan_update", "observation_id", "action_id", "plan_id",
            "source_plan_id", "start_from_stage_id", "stage_overrides", "skip_failed_stage",
            "expected_cursor", "expected_revision", "trajectory_ref", "path_kind", "stages",
            "timeout_s", "camera_id", "detail", "native_steps", "start_native_step", "max_samples",
        }

        for (env_id, robot_id), (profile, contract) in self.contracts.items():
            with self.subTest(env=env_id, robot=robot_id):
                built = build_robot_action_schema(profile, contract=contract)
                tool_schema = built.tool["inputSchema"]
                schema_validator = validator_for(tool_schema)
                move_props = built.stage_schemas["move"]["properties"]
                grip_props = built.stage_schemas["gripper"]["properties"]

                exposed_stage = (set(move_props) | set(grip_props)) - universal_stage_keys
                self.assertLessEqual(
                    exposed_stage,
                    set(contract.backend.implemented_stage_fields),
                    f"{robot_id} exposed unimplemented stage fields: {exposed_stage - set(contract.backend.implemented_stage_fields)}",
                )

                exposed_batch = set(tool_schema["properties"]) - universal_batch_keys
                self.assertLessEqual(
                    exposed_batch,
                    set(contract.backend.implemented_batch_fields),
                    f"{robot_id} exposed unimplemented batch fields: {exposed_batch - set(contract.backend.implemented_batch_fields)}",
                )

                harness = _make_pure_cpu_harness(env_id, robot_id, profile, contract)
                arm = profile.arms[0]
                has_grasp_angles = "grasp_angles" in profile.pose_inputs
                base_move_pose = (
                    {"grasp_position_m": [0.25, 0.0, 0.15], "angles_deg": [0.0, 0.0, 0.0]}
                    if has_grasp_angles
                    else {"position_m": [0.22, 0.0, 0.08], "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0]}
                )

                # Test [min, mid, max] of every scalar numeric move-stage property
                for prop_name, prop_schema in move_props.items():
                    if prop_schema.get("type") not in ("number", "integer"):
                        continue
                    for val in _numeric_triples(prop_schema):
                        stage: dict = {"id": "m1", "kind": "move", "arm": arm, **base_move_pose}
                        if prop_name in ("object_width_m", "fixed_jaw_clearance_m", "grasp_depth_m", "fixed_jaw_yaw_deg"):
                            stage = {
                                "id": "m1",
                                "kind": "move",
                                "arm": arm,
                                "grasp_centre_m": [0.22, 0.0, 0.15],
                                "object_width_m": 0.02,
                                "fixed_jaw_yaw_deg": 0.0,
                            }
                            if prop_name in ("object_width_m", "fixed_jaw_clearance_m"):
                                # Respect coupled sum object_width_m + fixed_jaw_clearance_m <= max_gap_m
                                max_gap = float(profile.gripper.jaw_grasp.max_gap_m)
                                capped = min(float(val), max_gap)
                                if prop_name == "object_width_m":
                                    stage["object_width_m"] = capped
                                    stage["fixed_jaw_clearance_m"] = 0.0
                                else:
                                    stage["object_width_m"] = 0.0
                                    stage["fixed_jaw_clearance_m"] = capped
                            else:
                                stage[prop_name] = val
                        elif prop_name in ("gripper_speed_scale", "grip_squeeze_rad", "min_aperture_m", "max_aperture_m"):
                            stage["gripper_goal_normalized"] = 0.0
                            stage[prop_name] = val
                        elif prop_name == "slip_consecutive_steps":
                            stage["gripper_goal_normalized"] = 0.0
                            stage["min_aperture_m"] = 0.005
                            stage["carry_slip_guard"] = True
                            stage[prop_name] = val
                        else:
                            stage[prop_name] = val

                        req = {"mode": "preview", "observation_id": "obs_1", "stages": [stage]}
                        schema_validator.validate(req)
                        compiled = compile_request(harness, req)
                        self.assertEqual(compiled["type"], "BatchAction")

                # Test [min, mid, max] of 3D compliance numeric sub-fields
                if "compliance" in move_props:
                    comp_props = move_props["compliance"]["properties"]
                    for sub_name, sub_schema in comp_props.items():
                        if sub_schema.get("type") not in ("number", "integer"):
                            continue
                        for val in _numeric_triples(sub_schema):
                            comp_obj = {
                                "mode": "directional_contact",
                                "contact_direction_world": [0.0, 0.0, -1.0],
                                sub_name: val,
                            }
                            req = {
                                "mode": "preview",
                                "observation_id": "obs_1",
                                "stages": [{"id": "m_comp", "kind": "move", "arm": arm, **base_move_pose, "compliance": comp_obj}],
                            }
                            schema_validator.validate(req)
                            compiled = compile_request(harness, req)
                            self.assertIn("compliance", compiled["stages"][0]["action"]["path"])

                # Explicitly verify Panda fingertip negative contact_depth_m (-0.0093) compiles without X5 -0.0075 rejection
                if robot_id == "libero-franka-panda":
                    req_tip = {
                        "mode": "preview",
                        "observation_id": "obs_1",
                        "stages": [{
                            "id": "panda_tip",
                            "kind": "move",
                            "arm": arm,
                            "grasp_position_m": [0.20, 0.0, 0.12],
                            "angles_deg": [0.0, 0.0, 0.0],
                            "contact_depth_m": -0.0093,
                        }],
                    }
                    schema_validator.validate(req_tip)
                    compiled_tip = compile_request(harness, req_tip)
                    self.assertAlmostEqual(
                        compiled_tip["stages"][0]["action"]["input_grasp_pose"]["contact_depth_m"],
                        -0.0093,
                        places=6,
                    )

    # ------------------------------------------------------------------
    # Gate 2: Mode & Step-Budget Equivalence
    # ------------------------------------------------------------------
    def test_gate2_mode_and_step_budget_equivalence(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/dev/shm")) as tmp:
            for idx, ((env_id, robot_id), (profile, contract)) in enumerate(self.contracts.items()):
                with self.subTest(env=env_id, robot=robot_id):
                    built = build_robot_action_schema(profile, contract=contract)
                    schema_modes = list(built.tool["inputSchema"]["properties"]["mode"]["enum"])
                    self.assertEqual(
                        set(schema_modes) - {"inspect"},
                        set(contract.backend.supported_modes),
                    )

                    # Start a lightweight Harness with a driver exposing resolved_run_contract
                    id_gate2 = {
                        "run_id": f"run_g2_{idx}",
                        "env_instance_id": f"env_g2_{idx}",
                        "env_generation": 1,
                        "episode_id": f"ep_g2_{idx}",
                    }
                    store = Store(Path(tmp) / f"store_{idx}", id_gate2)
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
                                            "position_m": [0.25, 0.0, 0.15],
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

                        from ni_rua.robot.backends.robodojo.robot_worker import RoboDojoAdapter
                        from ni_rua.runtime.actions.unified_actions import _default_action_mode

                        def _real_robodojo_ua_cap(motion_mode: str = "resampled") -> dict:
                            """直接调用真实 RoboDojoAdapter.capabilities()，取消对 arx-x5 的静默豁免。"""
                            adapter = object.__new__(RoboDojoAdapter)
                            adapter.__dict__.update(
                                motion_execution_mode=motion_mode,
                                motion_safety_guard_enabled=True,
                                trajectory_preview_enabled=True,
                                observation_profile=LEGACY_ACTOR_PROFILE,
                                np=np,
                                env=SimpleNamespace(step_lim=700, dt=0.004),
                                control_hz=25.0,
                                native_step_ticks=10,
                                arm_step_limits={a: np.full(6, 0.05) for a in ("left", "right")},
                                arm_joint_limits={a: [[-3.14, 3.14]] * 6 for a in ("left", "right")},
                                arm_joint_names={a: [f"joint{i}" for i in range(1, 7)] for a in ("left", "right")},
                                gripper_step_limit=0.25,
                                eef_gripper_dwell_step=0.18,
                                versions={"fixture": "gate2"},
                            )
                            return RoboDojoAdapter.capabilities(adapter)["unified_action"]

                        if robot_id == "arx-x5":
                            ua_cap_start = _real_robodojo_ua_cap("resampled")
                            fb_ua_cap = _real_robodojo_ua_cap("feedback")
                            self.assertFalse(fb_ua_cap["available"])
                            self.assertNotIn("execute_if_clean", fb_ua_cap["modes"])
                        else:
                            ua_cap_start = {
                                "available": True,
                                "modes": ["preview", "execute", "inspect", "direct"],
                            }

                        class _DriverStub:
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
                                    "unified_action": ua_cap_start,
                                }

                            def observe(self_inner):
                                return raw_obs

                        cfg = Config.from_dict({
                            "backend": {"environment": env_id, "robot_model_id": robot_id},
                            "features": {"observation_profile": LEGACY_ACTOR_PROFILE},
                        })
                        h = Harness(store, _DriverStub(), config=cfg)
                        h.start()
                        cap_modes = h.capabilities["unified_action"]["modes"]
                        self.assertEqual(schema_modes, cap_modes)
                        self.assertEqual(set(cap_modes) - {"inspect"}, set(contract.backend.supported_modes))
                        expected_default = (
                            "execute_if_clean"
                            if ("execute_if_clean" in contract.backend.supported_modes and profile.clock == "simulated_steps")
                            else "preview"
                        )
                        self.assertEqual(_default_action_mode(h), expected_default)
                    finally:
                        store.close()

                    desc = built.tool["description"]
                    self.assertNotIn("200-step", desc)
                    if contract.scene.per_request_step_limit is None:
                        self.assertNotIn("-step budget", desc)
                    else:
                        self.assertIn(f"{contract.scene.per_request_step_limit}-step budget", desc)

    # ------------------------------------------------------------------
    # Gate 3: Zero Cross-Embodiment & Un-Emitted Receipt Leak
    # ------------------------------------------------------------------
    def test_gate3_zero_cross_embodiment_and_unemitted_receipt_leak(self) -> None:
        known_optional_receipt_fields = {
            "actual_contact_position_m",
            "approach_shortfall_m",
            "endpoint_residual_m",
            "first_divergence",
            "in_hand_tracking_error",
            "contact_block_summary",
            "grasp_contact_feedback",
            "path_check",
        }
        expected_display = {
            "robodojo": "RoboDojo",
            "libero": "LIBERO",
            "so101_real": "SO-101",
        }
        for (env_id, robot_id), (profile, contract) in self.contracts.items():
            self.assertEqual(contract.scene.display_name, expected_display[env_id])
            prompt_txt = default_prompt(profile, scene_display_name=contract.scene.display_name)
            if env_id != "robodojo":
                self.assertNotIn("RoboDojo", prompt_txt)

            if robot_id == "arx-x5":
                continue

            with self.subTest(env=env_id, robot=robot_id):
                motion_override = (
                    None
                    if "grasp_angles" in profile.pose_inputs
                    else f"## Motion planning\nUse robot_action on {profile.arms[0]}.\n## Coordinates and timing\nPositions use {profile.frame_id} metres."
                )
                inst_md = render_actor_instructions(
                    CALIBRATED_OBSERVATION_INSTRUCTIONS,
                    embodiment_motion=motion_override,
                    profile=profile,
                    source_root="/dev/shm/actor-source",
                    allow_shell=False,
                    allow_external_read=False,
                    contract=contract,
                )
                op_md = operation_notes(profile, contract=contract)
                resolved_notes = task_notes(
                    resolve_task_notes(default_enabled=True),
                    profile=profile,
                    contract=contract,
                )["text"] or ""

                catalog_texts: list[str] = []
                for cat_prof in PROFILES:
                    defs = public_definitions(
                        profile=profile,
                        contract=contract,
                        catalog_profile=cat_prof,
                        allow_shell=False,
                    )
                    catalog_texts.append(json.dumps(defs))
                    ref_doc = reference_document(defs, robot_id)
                    if ref_doc:
                        catalog_texts.append(ref_doc)

                full_corpus = "\n".join([inst_md, op_md, resolved_notes, *catalog_texts])
                unemitted_receipt_fields = known_optional_receipt_fields - set(contract.backend.emitted_receipt_fields)
                forbidden_substrings = (
                    "link6",
                    "0.088",
                    "-0.0075",
                    "0.0625",
                    "27.5 mm",
                    "RoboDojo",
                    "arms.left",
                    "arms.right",
                    "tool +x",
                    "grep -n",
                    *sorted(unemitted_receipt_fields),
                )
                for forbidden in forbidden_substrings:
                    self.assertNotIn(
                        forbidden,
                        full_corpus,
                        f"{robot_id} ({env_id}) leaked forbidden token {forbidden!r}",
                    )

    # ------------------------------------------------------------------
    # Gate 4: Sandbox _embodiment_contract.json Geodesic FK Round-Trip
    # ------------------------------------------------------------------
    def test_gate4_sandbox_contract_geodesic_fk_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/dev/shm")) as tmp:
            workspace_dirs: dict[str, str] = {}
            for (_, robot_id), (_, contract) in self.contracts.items():
                ws = Path(tmp) / f"ws_{robot_id}"
                ws.mkdir(parents=True, exist_ok=True)
                contract_path = ws / SANDBOX_CONTRACT_FILENAME
                contract_path.write_text(contract.to_sandbox_contract_json(), encoding="utf-8")
                contract_path.chmod(0o444)
                workspace_dirs[robot_id] = str(ws)

                # Verify tamper detection rejects modified payload while SHA stays unchanged
                tampered_dir = Path(tmp) / f"tampered_{robot_id}"
                tampered_dir.mkdir(parents=True, exist_ok=True)
                doc = json.loads(contract.to_sandbox_contract_json())
                doc["planning_frame_id"] = "tampered_frame"
                bad_file = tampered_dir / SANDBOX_CONTRACT_FILENAME
                bad_file.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_sandbox_contract_dict(bad_file)

            # Subprocess stress test with os.chdir("/") proving CWD-immunity & geodesic SE(3) accuracy
            child_script = """
import json, math, os, sys
import numpy as np
from ni_rua.core.specs import ToolFrameBasis, load_sandbox_contract_dict, so3_geodesic_angle_rad
from ni_rua.core.specs.embodiment_spec import quat_multiply_wxyz

workspaces = json.loads(sys.argv[1])
for robot_id, ws_dir in workspaces.items():
    os.environ["NI_RUA_ACTOR_WORKSPACE"] = ws_dir
    os.environ["NI_RUA_CONTRACT_PATH"] = os.path.join(ws_dir, "_embodiment_contract.json")
    os.chdir(os.sep)
    doc = load_sandbox_contract_dict(os.environ["NI_RUA_CONTRACT_PATH"])
    assert doc["robot_model_id"] == robot_id
    for chain_id, ch in doc["chains"].items():
        tb = ToolFrameBasis(
            tcp_link=ch["tcp_link"],
            tcp_config_id=ch["tcp_config_id"],
            approach_axis_local=tuple(ch["approach_axis_local"]),
            closing_axis_local=tuple(ch["closing_axis_local"]),
            rotational_symmetry_order=int(ch["rotational_symmetry_order"]),
            grasp_point_offset_m=float(ch["grasp_point_offset_m"]),
        )
        assert np.allclose(tb.top_down_quat_wxyz(), ch["top_down_quat_wxyz"], atol=1e-9)
        cs = ch.get("contact_sections")
        depths = [0.0] if cs is None else [cs["min_depth_m"], 0.0, cs["max_depth_m"]]
        for angles in ([0.0, 0.0, 0.0], [15.0, -20.0, 65.0], [-25.0, 10.0, -135.0]):
            q0 = tb.angles_deg_to_quat_wxyz(*angles)
            recovered = tb.quat_wxyz_to_angles_deg(q0)
            q_rec = tb.angles_deg_to_quat_wxyz(*recovered)
            deg_err = math.degrees(so3_geodesic_angle_rad(q0, q_rec))
            assert deg_err < 0.05, f"{robot_id}: geodesic angle round-trip {deg_err} >= 0.05 deg"
            for tilt_deg in (0.0, -15.0, 15.0):
                q_tilt = tb.tilt_quat_local_wxyz(tilt_deg)
                for q_sym in tb.symmetry_quats_local_wxyz():
                    q_cand = quat_multiply_wxyz(quat_multiply_wxyz(q0, q_tilt), q_sym)
                    for d in depths:
                        p_contact = np.array([0.24, -0.07, 0.11], dtype=np.float64)
                        p_tcp = tb.tcp_position_from_contact_point(p_contact, q_cand, contact_depth_m=d)
                        p_back = tb.contact_point_from_tcp_pose(p_tcp, q_cand, contact_depth_m=d)
                        pos_err = float(np.linalg.norm(p_back - p_contact))
                        assert pos_err < 1e-4, f"{robot_id}: pivot round-trip error {pos_err} >= 1e-4 m"
"""
            res = subprocess.run(
                [sys.executable, "-c", child_script, json.dumps(workspace_dirs)],
                cwd=REPO_ROOT,
                env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)),
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(res.returncode, 0, f"Gate 4 subprocess failed:\n{res.stderr}")

    # ------------------------------------------------------------------
    # Gate 5: Multi-Regime Supervision & Contact Probing
    # ------------------------------------------------------------------
    def test_gate5_multi_regime_supervision_and_contact_probing(self) -> None:
        # Part A: real_time clock turns (native_action_count stays 0 while physical_action_count advances)
        tracker = ActorProgressTracker(
            evidence_aware=True,
            clock="real_time",
            progress_metric="physical_action_count",
        )
        legacy_stall = ActorStallTracker()
        for turn_idx in range(1, 9):
            obs = tracker.observe(
                thread_id="th_rt",
                turn_id=f"turn_{turn_idx}",
                episode_id="ep_rt",
                native_action_count=0,
                physical_action_count=turn_idx,
            )
            self.assertIsNotNone(obs)
            self.assertFalse(obs["triggered"])
            self.assertTrue(obs["baseline"])
            self.assertEqual(obs["idle_count"], 0)

            s_obs = legacy_stall.observe(
                thread_id="th_rt",
                turn_id=f"turn_{turn_idx}",
                episode_id="ep_rt",
                native_action_count=0,
                physical_action_count=turn_idx,
                clock="real_time",
                text="I cannot continue right now.",
            )
            self.assertFalse(s_obs["triggered"])
            self.assertEqual(s_obs["count"], 1)

        # Part B: All 5 evidence_producing_modes credit completed_turn_evidence without false stalls
        with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/dev/shm")) as tmp:
            ep_id = "ep_diag"
            store = Store(
                Path(tmp) / "ev_store",
                {"run_id": "run_diag", "env_instance_id": "env_diag", "env_generation": 1, "episode_id": ep_id},
            )
            try:
                obs_id = "obs_diag_1"
                store.save("observation", obs_id, {
                    "observation_id": obs_id,
                    "episode_id": ep_id,
                    "robot_state_ref": "artifact:state_sha_1",
                    "sim_step": 10,
                    "step_domain": "adapter_control_step",
                })
                diag_Tracker = ActorProgressTracker(evidence_aware=True)
                # Baseline turn at native_action_count=10
                base_ev = completed_turn_evidence(
                    store,
                    thread_id="th_d",
                    turn_id="t0",
                    episode_id=ep_id,
                    native_action_count=10,
                    native_steps_remaining=200,
                )
                diag_Tracker.observe(
                    thread_id="th_d",
                    turn_id="t0",
                    episode_id=ep_id,
                    native_action_count=10,
                    evidence=base_ev,
                )

                modes_to_test = [
                    ("preflight", "planned", None, {}),
                    ("reach", "solved", None, {"reachable_stage_count": 1, "stage_count": 1}),
                    ("execute_if_clean", "planned", None, {"downgrade_reasons": ["motion_safety_reject"]}),
                    ("preview", "planned", None, {}),
                    ("direct", "failed", "path_infeasible", {
                        "zero_step_check_passed": True,
                        "state_binding": {
                            "observation_id": obs_id,
                            "robot_state_ref": "artifact:state_sha_1",
                            "sim_step": 10,
                            "step_domain": "adapter_control_step",
                        },
                    }),
                ]
                for idx, (mode_name, ev_status, reason, extra_payload) in enumerate(modes_to_test, start=1):
                    turn_id = f"t_diag_{idx}"
                    call_id = f"call_{idx}"
                    corr = {"thread_id": "th_d", "turn_id": turn_id, "tool_call_id": call_id}
                    args = {
                        "mode": mode_name,
                        "observation_id": obs_id,
                        "stages": [{
                            "id": "s1",
                            "kind": "move",
                            "arm": "arm0",
                            "position_m": [0.20 + 0.01 * idx, 0.0, 0.12],
                            "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0],
                        }],
                    }
                    store.save("tool_call", call_id, {
                        "correlation": corr,
                        "params": {"tool": "robot_action", "callId": call_id, "arguments": args},
                    })
                    store.event(
                        "action.batch_preview",
                        {
                            "plan_id": f"p_{idx}",
                            "observation_id": obs_id,
                            "status": ev_status,
                            "reason": reason,
                            "physics_advanced": False,
                            "executed_native_steps": 0,
                            "planned_native_steps": 18 + idx,
                            "action_budget": {"native_steps_used": 10, "native_steps_remaining": 200},
                            **extra_payload,
                        },
                        corr,
                        world_kind="internal",
                    )
                    ev = completed_turn_evidence(
                        store,
                        thread_id="th_d",
                        turn_id=turn_id,
                        episode_id=ep_id,
                        native_action_count=10,
                        native_steps_remaining=200,
                    )
                    self.assertEqual(len(ev["candidates"]), 1, f"mode={mode_name} produced no candidate evidence")
                    verdict = diag_Tracker.observe(
                        thread_id="th_d",
                        turn_id=turn_id,
                        episode_id=ep_id,
                        native_action_count=10,
                        evidence=ev,
                    )
                    self.assertFalse(verdict["triggered"], f"mode={mode_name} falsely stalled")
                    self.assertEqual(verdict["idle_count"], 0, f"mode={mode_name} did not reset idle_count")
            finally:
                store.close()

        # Part C: contact_stop / compliance probing under articulated_manipulation & non_prehensile_pushing
        panda_prof, panda_contract = self.contracts[("libero", "libero-franka-panda")]
        for regime in ("articulated_manipulation", "non_prehensile_pushing"):
            sup = panda_contract.supervision.__class__(
                interaction_regime=regime,
                require_task_plan=True,
                progress_metric="native_steps",
                exploratory_contact_exempt=True,
                allow_shell=False,
            )
            regime_contract = resolve_run_contract(
                embodiment=panda_contract.embodiment,
                backend=panda_contract.backend,
                scene=panda_contract.scene,
                supervision=sup,
            )
            h_probe = SimpleNamespace(
                embodiment=panda_prof,
                resolved_contract=regime_contract,
                _action_state_ledger={"actions_executed": 0, "recent_outcomes": [], "failed_hotspots": []},
            )
            probe_action = {
                "type": "BatchAction",
                "based_on_observation_id": "obs_1",
                "stages": [{
                    "id": "probe_handle",
                    "kind": "move",
                    "arm": "arm0",
                    "action": {
                        "input_grasp_pose": {"position_m": [0.15, 0.05, 0.18], "angles_deg": [0.0, 0.0, 0.0]},
                        "path": {
                            "stall_guard_preset": "contact_stop",
                            "waypoints": [{"arm0": {"position_m": [0.15, 0.05, 0.08], "quaternion_xyzw": [1.0, 0.0, 0.0, 0.0]}}],
                        },
                    },
                }],
            }
            for attempt in range(3):
                record_execution_outcome(
                    h_probe,
                    f"plan_probe_{attempt}",
                    probe_action,
                    {
                        "status": "stopped",
                        "stop_reason": "tracking_diverged_contact_stop",
                        "failed_stage_id": "probe_handle",
                        "completed_stage_ids": [],
                        "executed_native_steps": 12,
                    },
                )
            ledger = _ledger(h_probe)
            self.assertEqual(ledger["failed_hotspots"], [], f"{regime} blacklisted exploratory contact hotspot!")
            self.assertTrue(ledger["recent_outcomes"][-1].get("exploratory_contact"))
            preview_summary = attach_preview_ledger(h_probe, probe_action, {"status": "planned"})
            self.assertNotIn("hotspot_warnings", preview_summary)

    # ------------------------------------------------------------------
    # Camera Geometry Contract: GeometryTools.camera forwards prior_support_surfaces
    # ------------------------------------------------------------------
    def test_geometry_tools_camera_forwards_prior_support_surfaces(self) -> None:
        from ni_rua.robot.model.geometry import GeometryTools

        expected_surfaces = [
            {
                "surface_id": "table_top",
                "origin_m": [0.0, 0.0, 0.80],
                "normal_unit": [0.0, 0.0, 1.0],
                "is_primary": True,
            }
        ]
        cam_entry = {
            "K": [[400.0, 0.0, 128.0], [0.0, 400.0, 128.0], [0.0, 0.0, 1.0]],
            "distortion": {"model": "opencv", "coefficients": [0.0, 0.0, 0.0, 0.0, 0.0]},
            "image_size": [256, 256],
            "T_world_camera": [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.2],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
        state_obj = {
            "arms": {"arm0": {"source_kind": "measurement", "q_rad": [0.0] * 7}},
            "sim_step": 1,
            "step_domain": "adapter_control_step",
        }
        obs_base = {
            "observation_id": "obs_cam_1",
            "sim_step": 1,
            "step_domain": "adapter_control_step",
            "robot_state_ref": "ref:state",
            "cameras": [
                {
                    "camera_id": "agentview",
                    "frame_id": "f_1",
                    "width": 256,
                    "height": 256,
                    "calibration_ref": "ref:calib",
                    "sim_step": 1,
                    "step_domain": "adapter_control_step",
                }
            ],
        }

        class _StoreStub:
            def __init__(self, calib_payload):
                self._calib = calib_payload

            def observation(self, _identity, _obs_id):
                return dict(obs_base)

            def resolve_json(self, ref):
                if ref == "ref:calib":
                    return self._calib
                if ref == "ref:state":
                    return state_obj
                raise KeyError(ref)

        panda_prof, _ = self.contracts[("libero", "libero-franka-panda")]

        # Case 1: root_calibration carries prior_support_surfaces alongside multi-camera map
        tools_root = GeometryTools(
            _StoreStub(
                {
                    "reference_frame_id": "panda_link0",
                    "cameras": {"agentview": dict(cam_entry)},
                    "joint_calibration": {"table_z_m": 0.80},
                    "prior_support_surfaces": expected_surfaces,
                }
            ),
            profile=panda_prof,
        )
        cam_root = tools_root.camera({"session_id": "s1"}, "obs_cam_1", "agentview")
        self.assertEqual(cam_root["prior_support_surfaces"], expected_surfaces)
        self.assertEqual(cam_root["joint_calibration"], {"table_z_m": 0.80})

        # Case 2: per-camera calibration carries prior_support_surfaces fallback
        tools_per_cam = GeometryTools(
            _StoreStub(
                {
                    "reference_frame_id": "panda_link0",
                    "cameras": {
                        "agentview": {
                            **cam_entry,
                            "prior_support_surfaces": expected_surfaces,
                        }
                    },
                }
            ),
            profile=panda_prof,
        )
        cam_per = tools_per_cam.camera({"session_id": "s1"}, "obs_cam_1", "agentview")
        self.assertEqual(cam_per["prior_support_surfaces"], expected_surfaces)

        # Case 3: uncalibrated / no prior_support_surfaces yields None cleanly
        tools_none = GeometryTools(
            _StoreStub(
                {
                    "reference_frame_id": "panda_link0",
                    "cameras": {"agentview": dict(cam_entry)},
                }
            ),
            profile=panda_prof,
        )
        cam_none = tools_none.camera({"session_id": "s1"}, "obs_cam_1", "agentview")
        self.assertIsNone(cam_none["prior_support_surfaces"])


if __name__ == "__main__":
    unittest.main()
