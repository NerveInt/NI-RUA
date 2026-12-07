"""One actor action interface for complete cached motion batches and inspection."""
from copy import deepcopy
import math

from ...core.presentation.actor_payload import lean_action_result
from ...core.contracts import IDENTITY, canonical, validate_action
from ...core.embodiment import EmbodimentProfile, REACH_REQUEST_FIELDS, REACH_STAGE_FIELDS
from ...core.tool_errors import ToolInputError, _pointer
from ...robot.motion.grip_guard import (CARRY_SLIP_GUARD_FIELDS, CLOSING_JAW_GOAL_BELOW, GRIP_GUARD_FIELDS,
    GRIP_SQUEEZE_FIELD, jaw_goal, validate_batch_carry_slip_guard, validate_grip_guard_fields, validate_grip_squeeze)
from ...robot.motion.motion_safety import JOINT_TRAVEL_FIELDS, extract_joint_travel_options, joint_travel_presets
from ...robot.motion.motion_speed import resolve_action_speed
from ...robot.motion.motion_tolerance import (ARRIVAL_CORRECTION_FIELDS, STALL_GUARD_FIELDS, TOLERANCE_FIELDS,
    resolve_arrival_correction, resolve_stage_tolerance, resolve_stall_guard, validate_stall_guard_fields,
    validate_tolerance_fields)
from ...core.tool_output import ToolOutput, ToolResponse, output_contract_error
from ...robot.motion.action_compilation import compile_action, uses_arx_actions, validate_backend_action
from ...robot.motion.batch_contract import IMAGE_DELIVERY_MODES
from ...robot.motion.scene_obstacles import (
    CLEARANCE_PRESETS,
    DEFAULT_CLEARANCE_HEIGHT_M,
    OBSTACLE_CLEARANCE_FIELDS,
    STAGE_CLEARANCE_FIELDS,
    TARGET_EXEMPTION_PRESETS,
    resolve_stage_clearance,
)
from .inspection import embodiment_of
from .pose_alternatives import (
    attach_pose_alternatives_report,
    build_path_infeasible_reachability_grid,
    enrich_path_infeasible_feedback,
    plan_batch_with_pose_alternatives,
    resolve_reachability_probe_config,
    validate_pose_alternatives_in_args,
)
from .post_measure import run_post_measure, validate_post_measure
from .robot_action_schema import (
    SCHEMA_COMPLIANCE_PRESETS,
    SCHEMA_GRIP_GUARD_PRESETS,
    SCHEMA_STALL_GUARD_PRESETS,
    SCHEMA_TOLERANCE_PRESETS,
    _validate_stage,
    build as robot_action_contract,
)
from .stage_boundary_gate import (
    CONTINUE_IF_FIELD,
    extract_compiled_stage_continue_if,
    validate_stage_continue_if_args,
)
from ...core.action_validation import capability_arms, embodiment_or_default
from ...core.episode_state import StateSlot, slot_get, slot_peek, slot_set

UNIFIED_ACTION_PLANS_SLOT: StateSlot[dict] = StateSlot("unified_action_plans", dict, scope="run")
UNIFIED_PLAN_SEQ_SLOT: StateSlot = StateSlot("unified_plan_sequence", lambda: None, scope="run")
UNIFIED_ACTION_SEQ_SLOT: StateSlot = StateSlot("unified_action_sequence", lambda: None, scope="run")
UNIFIED_ACTION_CALL_IDS_SLOT: StateSlot[dict] = StateSlot("unified_action_call_ids", dict, scope="run")
UNIFIED_TOOL_RESULTS_SLOT: StateSlot[dict] = StateSlot("unified_tool_results", dict, scope="run")
UNIFIED_ACTION_FK_TASKS_SLOT: StateSlot[dict] = StateSlot("unified_action_fk_tasks", dict, scope="run")


def _records(harness):
    records = slot_get(harness, UNIFIED_ACTION_PLANS_SLOT, legacy_attr="unified_action_plans")
    if not isinstance(records, dict):
        records = {}
        slot_set(harness, UNIFIED_ACTION_PLANS_SLOT, records, legacy_attr="unified_action_plans")
    return records


def _fk_tasks(harness):
    tasks = slot_get(harness, UNIFIED_ACTION_FK_TASKS_SLOT, legacy_attr="_unified_action_fk_tasks")
    if not isinstance(tasks, dict):
        tasks = {}
        slot_set(harness, UNIFIED_ACTION_FK_TASKS_SLOT, tasks, legacy_attr="_unified_action_fk_tasks")
    return tasks


def _finalize_deferred_fk_evidence(harness, plan_id, *, raise_on_error=False):
    """在终态回执封存、降级预览或计划淘汰前显式汇合异步 FK 轨迹证据落盘并补写计划记录。"""
    if not isinstance(plan_id, str) or not plan_id:
        return None
    holder = _fk_tasks(harness).pop(plan_id, None)
    if holder is None:
        return None
    from ...robot.motion.batch_motion import join_plan_fk_evidence
    status = join_plan_fk_evidence(holder, timeout_s=10.0, raise_on_error=raise_on_error)
    artifact_ref = status.get('artifact_ref') if isinstance(status, dict) and status.get('status') == 'persisted' else None
    record = _records(harness).get(plan_id)
    if isinstance(record, dict):
        record['trajectory_ref'] = artifact_ref
        if isinstance(record.get('summary'), dict):
            record['summary']['trajectory_ref'] = artifact_ref
        if isinstance(status, dict):
            record['fk_evidence_persist'] = deepcopy(status)
        try:
            harness.store.save('unified_action_plan', plan_id, record)
            harness.store.event('action.batch_preview', record['summary'], holder.get('correlation'), world_kind='internal')
        except Exception:
            if raise_on_error:
                raise
    return status


def _next(harness, kind):
    slot = UNIFIED_PLAN_SEQ_SLOT if kind == 'plan' else UNIFIED_ACTION_SEQ_SLOT
    legacy_attr = '_unified_' + kind + '_sequence'
    prefix = 'p' if kind == 'plan' else 'a'
    record_kind = 'unified_action_plan' if kind == 'plan' else 'action_request'
    with harness.lock:
        current = slot_peek(harness, slot, None, legacy_attr=legacy_attr)
        if current is None:
            current = harness.store.record_sequence(record_kind, prefix)
        value = int(current) + 1
        slot_set(harness, slot, value, legacy_attr=legacy_attr)
        return prefix + str(value)


_STRING_BOOL_MAP = {"true": True, "True": True, "false": False, "False": False}
_ROBOT_ACTION_BOOL_KEYS = frozenset({
    "auto_execute_if_clean",
    "skip_failed_stage",
    "checkpoint_after_gripper",
    "allow_jaw_symmetry",
    "allow_approach_tilt",
    "carry_slip_guard",
    "preserve_held_yaw",
})


def coerce_schema_string_booleans(value, schema):
    """Coerce unambiguous string booleans ('True'/'False'/'true'/'false') on boolean schema fields."""
    if isinstance(schema, dict):
        s_type = schema.get("type")
        is_bool = s_type == "boolean" or (isinstance(s_type, list) and "boolean" in s_type and "string" not in s_type)
        if is_bool and isinstance(value, str) and value in _STRING_BOOL_MAP:
            return _STRING_BOOL_MAP[value]
        if isinstance(value, dict):
            props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
            add_props = schema.get("additionalProperties")
            out = dict(value)
            for k, v in value.items():
                if k in props:
                    out[k] = coerce_schema_string_booleans(v, props[k])
                elif isinstance(add_props, dict):
                    out[k] = coerce_schema_string_booleans(v, add_props)
            for comb in ("allOf", "anyOf", "oneOf"):
                for branch in schema.get(comb) or ():
                    if isinstance(branch, dict):
                        then_node = branch.get("then") if "then" in branch else branch
                        if isinstance(then_node, dict) and isinstance(then_node.get("properties"), dict):
                            for k, sub_s in then_node["properties"].items():
                                if k in out:
                                    out[k] = coerce_schema_string_booleans(out[k], sub_s)
            return out
        if isinstance(value, list) and isinstance(schema.get("items"), dict):
            item_schema = schema["items"]
            return [coerce_schema_string_booleans(item, item_schema) for item in value]
    return value


def _canonicalize_alias_pair(stage_dict: dict, canonical_key: str, alias_key: str, *, numeric: bool = False) -> None:
    if alias_key not in stage_dict:
        return
    alias_val = stage_dict.pop(alias_key)
    if canonical_key in stage_dict:
        canon_val = stage_dict[canonical_key]
        conflict = False
        if numeric and isinstance(canon_val, (int, float)) and not isinstance(canon_val, bool) and isinstance(alias_val, (int, float)) and not isinstance(alias_val, bool):
            conflict = not math.isclose(float(canon_val), float(alias_val), rel_tol=0.0, abs_tol=1e-9)
        else:
            conflict = canon_val != alias_val
        if conflict:
            raise ValueError(f"conflicting_stage_field_aliases:{canonical_key}_vs_{alias_key}")
    else:
        stage_dict[canonical_key] = alias_val


def normalize_robot_action_args(args, harness_or_profile=None):
    """Permissively canonicalize robot_action batch and stage arguments before validation/compilation."""
    if not isinstance(args, dict):
        return args
    profile = _resolve_profile(harness_or_profile)
    caps = getattr(harness_or_profile, "capabilities", None) if harness_or_profile is not None and not isinstance(harness_or_profile, EmbodimentProfile) else None
    valid_arms = list(capability_arms(caps, profile))
    single_arm = valid_arms[0] if len(valid_arms) == 1 else None

    out = deepcopy(args)
    for bkey in _ROBOT_ACTION_BOOL_KEYS:
        if bkey in out and isinstance(out[bkey], str) and out[bkey] in _STRING_BOOL_MAP:
            out[bkey] = _STRING_BOOL_MAP[out[bkey]]

    raw_stages = out.get("stages")
    if isinstance(raw_stages, list):
        norm_stages = []
        for st in raw_stages:
            if not isinstance(st, dict):
                norm_stages.append(st)
                continue
            s = dict(st)
            for bkey in _ROBOT_ACTION_BOOL_KEYS:
                if bkey in s and isinstance(s[bkey], str) and s[bkey] in _STRING_BOOL_MAP:
                    s[bkey] = _STRING_BOOL_MAP[s[bkey]]
            kind = s.get("kind")
            if kind != "observe" and "arm" not in s and single_arm is not None:
                s["arm"] = single_arm
            if kind == "move":
                _canonicalize_alias_pair(s, "gripper_goal_normalized", "goal_normalized", numeric=True)
            elif kind == "gripper":
                _canonicalize_alias_pair(s, "goal_normalized", "gripper_goal_normalized", numeric=True)
                _canonicalize_alias_pair(s, "gripper_speed_preset", "speed_preset", numeric=False)
                _canonicalize_alias_pair(s, "gripper_speed_scale", "speed_scale", numeric=True)
            elif kind in ("grasp_at", "place_at"):
                _canonicalize_alias_pair(s, "goal_normalized", "gripper_goal_normalized", numeric=True)
            elif kind == "look_at":
                _canonicalize_alias_pair(s, "position_m", "target_point_m", numeric=False)
            norm_stages.append(s)
        out["stages"] = norm_stages

    overrides = out.get("stage_overrides")
    if isinstance(overrides, dict):
        norm_ov = {}
        for sid, patch in overrides.items():
            if isinstance(patch, dict):
                p = dict(patch)
                for bkey in _ROBOT_ACTION_BOOL_KEYS:
                    if bkey in p and isinstance(p[bkey], str) and p[bkey] in _STRING_BOOL_MAP:
                        p[bkey] = _STRING_BOOL_MAP[p[bkey]]
                norm_ov[sid] = p
            else:
                norm_ov[sid] = patch
        out["stage_overrides"] = norm_ov
    return out


def _default_action_mode(harness_or_profile=None, *, correlation=None) -> str:
    """Resolve the default robot_action mode ('execute_if_clean' on simulated backends supporting it, else 'preview')."""
    profile = _resolve_profile(harness_or_profile)
    resolved_contract = getattr(harness_or_profile, "resolved_contract", None) if harness_or_profile is not None else None
    supported_modes = (
        set(resolved_contract.backend.supported_modes)
        if resolved_contract is not None
        else set(profile.supports)
    )
    if "execute_if_clean" not in supported_modes or profile.clock != "simulated_steps":
        return "preview"
    if harness_or_profile is not None and not isinstance(harness_or_profile, EmbodimentProfile):
        caps = getattr(harness_or_profile, "capabilities", None)
        if isinstance(caps, dict):
            if caps.get("data_origin") == "synthetic_fixture" and "unified_action" not in caps:
                return "preview"
            ua = caps.get("unified_action")
            if isinstance(ua, dict) and isinstance(ua.get("modes"), (list, tuple)) and "execute_if_clean" not in ua["modes"]:
                return "preview"
        programs = getattr(harness_or_profile, "programs", None)
        prog_id = (correlation or {}).get("program_id") if isinstance(correlation, dict) else None
        if programs is not None and prog_id:
            entry = getattr(programs, "entries", {}).get(prog_id)
            if isinstance(entry, dict) and not entry.get("allow_direct_actions"):
                return "preview"
    return "execute_if_clean"


_VERIFIED_SURFACE_ID_RE = None


def _is_verified_surface_id(surface_id: str, verified_ids: set[str] | None = None) -> bool:
    import re
    global _VERIFIED_SURFACE_ID_RE
    if _VERIFIED_SURFACE_ID_RE is None:
        _VERIFIED_SURFACE_ID_RE = re.compile(r"^surf_[1-9][0-9]*$")
    sid = str(surface_id or "").strip()
    if not sid:
        return False
    if sid == "table":
        return True
    if sid.startswith("surf_"):
        if not _VERIFIED_SURFACE_ID_RE.match(sid):
            return False
        if verified_ids is not None and sid not in verified_ids:
            return False
        return True
    return False


def _rot_from_quat_xyzw_np(quat_xyzw):
    import numpy as np
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if not math.isfinite(n) or n <= 1e-9:
        raise ValueError("invalid_quaternion_norm")
    x, y, z, w = q / n
    return np.asarray([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _quat_xyzw_from_rot_np(rot):
    import numpy as np
    R = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.asarray([x, y, z, w], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    if q[3] < 0.0:
        q = -q
    return [float(v) for v in q]


def _axis_angle_rot_np(axis, angle_rad: float):
    import numpy as np
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(a))
    if n <= 1e-12 or abs(angle_rad) <= 1e-12:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = a / n
    K = np.asarray([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    c, s = math.cos(float(angle_rad)), math.sin(float(angle_rad))
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _chain_for_arm(embodiment_spec, arm: str | None = None):
    chains = getattr(embodiment_spec, "chains", ()) or ()
    if not chains:
        return None
    if arm is not None:
        for ch in chains:
            if ch.chain_id == arm:
                return ch
    return chains[0]


def ergonomic_solve_grasp_pose(
    *,
    embodiment_spec,
    contact_point_m,
    approach_axis_world=(0.0, 0.0, -1.0),
    closing_axis_world=None,
    arm: str | None = None,
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    seed_q_rad=None,
    T_world_base=None,
    cradle_plane_normal=None,
    held_axis_local=None,
    object_width_m: float | None = None,
    allow_symmetry: bool = True,
    allow_tilt: bool = True,
) -> dict:
    """Solve embodiment-general grasp pose from world triad via ToolFrameBasis bijection (§1.2.3)."""
    try:
        from ...robot.motion.ergonomic_solvers import solve_grasp_pose_triad
        solved = solve_grasp_pose_triad(
            embodiment_spec=embodiment_spec,
            contact_point_m=contact_point_m,
            approach_axis_world=approach_axis_world,
            closing_axis_world=closing_axis_world,
            arm=arm,
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            seed_q_rad=seed_q_rad,
            T_world_base=T_world_base,
            cradle_plane_normal=cradle_plane_normal,
            held_axis_local=held_axis_local,
            object_width_m=object_width_m,
            allow_symmetry=allow_symmetry,
            allow_tilt=allow_tilt,
        )
        if isinstance(solved, dict) and not solved.get("ok") and solved.get("reason") == "infeasible_approach_for_embodiment":
            detail = solved.get("detail") or "approach_infeasible"
            raise ValueError(f"infeasible_approach_for_embodiment:{detail}")
        return solved
    except ImportError:
        pass

    import numpy as np
    from ...robot.model.roboprobe_pose import quat_to_angles

    ch = _chain_for_arm(embodiment_spec, arm)
    ee = ch.end_effector if ch is not None else None
    tb = ee.tool_basis if ee is not None else None
    a_local = np.asarray(tb.approach_axis_local if tb is not None else (0.0, 0.0, 1.0), dtype=np.float64)
    c_local = np.asarray(tb.closing_axis_local if tb is not None else (-1.0, 0.0, 0.0), dtype=np.float64)
    a_local /= max(float(np.linalg.norm(a_local)), 1e-12)
    c_local = c_local - float(np.dot(a_local, c_local)) * a_local
    c_local /= max(float(np.linalg.norm(c_local)), 1e-12)
    L = np.column_stack([a_local, c_local, np.cross(a_local, c_local)])

    p_contact = np.asarray(contact_point_m, dtype=np.float64).reshape(3)
    if cradle_plane_normal is not None:
        n_surf = np.asarray(cradle_plane_normal, dtype=np.float64).reshape(3)
        n_norm = float(np.linalg.norm(n_surf))
        if not math.isfinite(n_norm) or n_norm < 1e-6:
            raise ValueError("collinear_triad_axes")
        n_surf = n_surf / n_norm
        g_hat = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
        if float(np.dot(n_surf, g_hat)) > 0.0:
            n_surf = -n_surf
        a_hat = -n_surf
        tilt_rad = math.acos(max(-1.0, min(1.0, float(n_surf[2]))))
        if tilt_rad > math.radians(5.0):
            u_slot = g_hat - float(np.dot(n_surf, g_hat)) * n_surf
            u_slot = u_slot / max(float(np.linalg.norm(u_slot)), 1e-12)
        else:
            u_slot = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        c_hat = np.cross(a_hat, u_slot)
        c_hat = c_hat / max(float(np.linalg.norm(c_hat)), 1e-12)
    else:
        a_raw = np.asarray(approach_axis_world if approach_axis_world is not None else (0.0, 0.0, -1.0), dtype=np.float64).reshape(3)
        a_norm = float(np.linalg.norm(a_raw))
        if not math.isfinite(a_norm) or a_norm < 1e-6:
            raise ValueError("collinear_triad_axes")
        a_hat = a_raw / a_norm
        if closing_axis_world is None:
            cand_c = np.asarray([-1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(np.dot(a_hat, cand_c))) > 0.98:
                cand_c = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
            c_raw = cand_c
        else:
            c_raw = np.asarray(closing_axis_world, dtype=np.float64).reshape(3)
        c_proj = c_raw - float(np.dot(a_hat, c_raw)) * a_hat
        if not np.all(np.isfinite(c_proj)) or float(np.linalg.norm(c_proj)) < 1e-3:
            raise ValueError("collinear_triad_axes")
        c_hat = c_proj / float(np.linalg.norm(c_proj))

    chain_dof = int(ch.dof) if ch is not None else 6
    if chain_dof <= 4:
        # 4-DoF XYZ+yaw arms require near-vertical top-down approach (-z) with zero silent projection.
        tilt_from_down = math.acos(max(-1.0, min(1.0, float(np.dot(a_hat, np.asarray([0.0, 0.0, -1.0]))))))
        if tilt_from_down > math.radians(12.0):
            raise ValueError("infeasible_approach_for_embodiment:4dof_requires_top_down_approach_[0,0,-1]")
    elif chain_dof == 5 and T_world_base is not None:
        pass

    cs = ee.contact_sections if ee is not None else None
    depth_m = float(contact_depth_m) if contact_depth_m is not None else (
        float(cs.presets_dict().get(contact_region, 0.0)) if cs is not None else 0.0
    )
    grasp_off = float(tb.grasp_point_offset_m) if tb is not None else 0.0
    cad = ee.jaw_grasp_cad if (ee is not None and isinstance(ee.jaw_grasp_cad, dict)) else None
    signs = (1.0, -1.0) if allow_symmetry else (1.0,)
    best_cand = None
    for sgn in signs:
        c_try = sgn * c_hat
        W = np.column_stack([a_hat, c_try, np.cross(a_hat, c_try)])
        R_wt = W @ L.T
        if cad is not None:
            w_obj = float(object_width_m if object_width_m is not None else 0.03)
            fix_x = float(cad.get("fixed_face_x_m", 0.0) or 0.0)
            local_shift = np.asarray([0.5 * w_obj - fix_x, 0.0, depth_m], dtype=np.float64)
            p_tcp = p_contact + R_wt @ local_shift
        else:
            p_tcp = p_contact - (grasp_off - depth_m) * a_hat
        cand = {
            "ok": True,
            "arm": ch.chain_id if ch is not None else (arm or "right"),
            "position_m": [float(v) for v in p_tcp],
            "quaternion_xyzw": _quat_xyzw_from_rot_np(R_wt),
            "R_world_tcp": [[float(x) for x in row] for row in R_wt],
            "contact_point_m": [float(v) for v in p_contact],
            "approach_axis_world": [float(v) for v in a_hat],
            "closing_axis_world": [float(v) for v in c_try],
            "symmetry_sign": int(sgn),
        }
        pose_forms = set(getattr(embodiment_spec, "pose_input_forms", ()))
        if "grasp_angles" in pose_forms:
            qx, qy, qz, qw = cand["quaternion_xyzw"]
            # Map arbitrary tool_basis approach +x reference if needed; roboprobe_pose expects +x flange reference:
            # R_x5_equiv = R_wt @ L @ L_x5^T where L_x5 = [[1,0,0],[0,-1,0],[0,0,-1]]
            L_x5 = np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            R_equiv = R_wt @ L @ L_x5.T
            q_eq_xyzw = _quat_xyzw_from_rot_np(R_equiv)
            ang = quat_to_angles(np.asarray([q_eq_xyzw[3], q_eq_xyzw[0], q_eq_xyzw[1], q_eq_xyzw[2]], dtype=np.float64))
            cand["grasp_position_m"] = [float(v) for v in p_contact]
            cand["angles_deg"] = [round(float(v), 4) for v in ang]
        if "jaw_grasp_centre" in pose_forms:
            cand["grasp_centre_m"] = [float(v) for v in p_contact]
            cand["object_width_m"] = float(object_width_m if object_width_m is not None else 0.03)
            if abs(float(a_hat[2]) + 1.0) < 1e-3:
                fixed_dir = -c_try
                cand["fixed_jaw_yaw_deg"] = round(math.degrees(math.atan2(float(fixed_dir[1]), float(fixed_dir[0]))), 4)
        best_cand = cand
        break
    return best_cand


def ergonomic_compute_in_hand_offset(
    *,
    p_obj_pre_m,
    p_contact_pre_m,
    T_world_tcp_closed,
    embodiment_spec,
    arm: str | None = None,
    measured_aperture_m: float | None = None,
    object_points_world_m=None,
) -> dict:
    """Compute TCP-local rigid lever-arm offset r_local & {q_i} with SO-101 jaw-closure compensation (§1.2.2)."""
    try:
        from ...robot.motion.ergonomic_solvers import compute_in_hand_rigid_offset
        return compute_in_hand_rigid_offset(
            p_obj_pre_m=p_obj_pre_m,
            p_contact_pre_m=p_contact_pre_m,
            T_world_tcp_closed=T_world_tcp_closed,
            embodiment_spec=embodiment_spec,
            arm=arm,
            measured_aperture_m=measured_aperture_m,
            object_points_world_m=object_points_world_m,
        )
    except ImportError:
        pass

    import numpy as np
    T_wt = np.asarray(T_world_tcp_closed, dtype=np.float64).reshape(4, 4)
    R_c = T_wt[:3, :3]
    p_c = T_wt[:3, 3]
    p_obj_pre = np.asarray(p_obj_pre_m, dtype=np.float64).reshape(3)
    p_con_pre = np.asarray(p_contact_pre_m, dtype=np.float64).reshape(3)

    ch = _chain_for_arm(embodiment_spec, arm)
    ee = ch.end_effector if ch is not None else None
    tb = ee.tool_basis if ee is not None else None
    c_local = np.asarray(tb.closing_axis_local if tb is not None else (-1.0, 0.0, 0.0), dtype=np.float64)
    c_local = c_local / max(float(np.linalg.norm(c_local)), 1e-12)
    a_local = np.asarray(tb.approach_axis_local if tb is not None else (0.0, 0.0, 1.0), dtype=np.float64)
    a_local = a_local / max(float(np.linalg.norm(a_local)), 1e-12)
    grasp_off = float(tb.grasp_point_offset_m) if tb is not None else 0.0

    cad = ee.jaw_grasp_cad if (ee is not None and isinstance(ee.jaw_grasp_cad, dict)) else None
    is_asymmetric = (ee is not None and ee.kind in ("asymmetric_jaw", "rotary_linkage_jaw")) or cad is not None
    if is_asymmetric:
        d_fix = abs(float((cad or {}).get("fixed_face_x_m", 0.0) or 0.0))
        w_meas = float(measured_aperture_m if measured_aperture_m is not None else 0.03)
        s_jaw = (d_fix - 0.5 * w_meas) * c_local
        p_anchor = p_c + R_c @ s_jaw
    else:
        s_jaw = np.zeros(3, dtype=np.float64)
        p_anchor = p_c + grasp_off * (R_c @ a_local)

    u_c = R_c @ c_local
    jaw_sweep_world = np.outer(u_c, u_c) @ (p_anchor - p_con_pre)
    p_obj_c = p_obj_pre + jaw_sweep_world
    r_local = R_c.T @ (p_obj_c - p_c)

    held_pts_local = None
    if object_points_world_m is not None:
        pts_w = np.asarray(object_points_world_m, dtype=np.float64)
        if pts_w.ndim == 2 and pts_w.shape[1] == 3 and pts_w.shape[0] > 0:
            pts_shifted = pts_w + jaw_sweep_world[None, :]
            held_pts_local = ((pts_shifted - p_c[None, :]) @ R_c).tolist()

    return {
        "r_local_m": [float(v) for v in r_local],
        "p_obj_closed_world_m": [float(v) for v in p_obj_c],
        "jaw_closure_shift_local_m": [float(v) for v in s_jaw],
        "held_points_local_m": held_pts_local,
    }


def ergonomic_solve_coupled_place(
    *,
    embodiment_spec,
    target_point_m,
    surface_normal_world=(0.0, 0.0, 1.0),
    nominal_rot_world_tcp,
    r_local_m,
    held_points_local_m=None,
    release_clearance_m: float = 0.005,
    preserve_held_yaw: bool = True,
    held_symmetry_axis_world=None,
    held_symmetry_order: int = 0,
    seed_q_rad=None,
    T_world_base=None,
    arm: str | None = None,
    allow_tilt: bool = False,
    object_width_m: float | None = None,
) -> dict:
    """Coupled (sym_idx, tilt) SE(3) + support-normal + q_10 placement solver (§1.2.2, zero 88 mm twin jump)."""
    try:
        from ...robot.motion.ergonomic_solvers import solve_coupled_offset_place_ik
        return solve_coupled_offset_place_ik(
            embodiment_spec=embodiment_spec,
            target_point_m=target_point_m,
            surface_normal_world=surface_normal_world,
            nominal_rot_world_tcp=nominal_rot_world_tcp,
            r_local_m=r_local_m,
            held_points_local_m=held_points_local_m,
            release_clearance_m=release_clearance_m,
            preserve_held_yaw=preserve_held_yaw,
            held_symmetry_axis_world=held_symmetry_axis_world,
            held_symmetry_order=held_symmetry_order,
            seed_q_rad=seed_q_rad,
            T_world_base=T_world_base,
            arm=arm,
            allow_tilt=allow_tilt,
            object_width_m=object_width_m,
        )
    except ImportError:
        pass

    import numpy as np
    from ...robot.model.roboprobe_pose import quat_to_angles

    ch = _chain_for_arm(embodiment_spec, arm)
    ee = ch.end_effector if ch is not None else None
    tb = ee.tool_basis if ee is not None else None
    a_local = np.asarray(tb.approach_axis_local if tb is not None else (0.0, 0.0, 1.0), dtype=np.float64)
    a_local /= max(float(np.linalg.norm(a_local)), 1e-12)
    c_local = np.asarray(tb.closing_axis_local if tb is not None else (-1.0, 0.0, 0.0), dtype=np.float64)
    c_local = c_local - float(np.dot(a_local, c_local)) * a_local
    c_local /= max(float(np.linalg.norm(c_local)), 1e-12)

    p_t = np.asarray(target_point_m, dtype=np.float64).reshape(3)
    n_vec = np.asarray(surface_normal_world, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n_vec))
    if not math.isfinite(n_norm) or n_norm < 1e-6:
        n_vec = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n_vec = n_vec / n_norm

    R_nom = np.asarray(nominal_rot_world_tcp, dtype=np.float64).reshape(3, 3)
    r_local = np.asarray(r_local_m, dtype=np.float64).reshape(3)
    c_n = float(release_clearance_m)

    tool_sym_order = int(tb.rotational_symmetry_order) if tb is not None else 2
    eff_sym_order = int(held_symmetry_order)
    even_obj_sym = (eff_sym_order == 0) or (eff_sym_order >= 2 and eff_sym_order % 2 == 0)
    even_tool_sym = (tool_sym_order == 0) or (tool_sym_order >= 2 and tool_sym_order % 2 == 0)

    a_w = R_nom @ a_local
    if held_symmetry_axis_world is not None:
        s_obj = np.asarray(held_symmetry_axis_world, dtype=np.float64).reshape(3)
        s_norm = float(np.linalg.norm(s_obj))
        s_aligned = s_norm > 1e-6 and abs(float(np.dot(s_obj / s_norm, a_w))) >= math.cos(math.radians(15.0))
    else:
        s_aligned = abs(float(np.dot(n_vec, a_w))) >= math.cos(math.radians(15.0))

    allow_place_symmetry = bool(even_obj_sym and even_tool_sym and s_aligned and (not preserve_held_yaw))
    sym_indices = (0, 1) if allow_place_symmetry else (0,)
    tilt_degs = (0.0, -15.0, 15.0, -30.0, 30.0) if allow_tilt else (0.0,)

    q_pts = None
    if held_points_local_m is not None:
        arr = np.asarray(held_points_local_m, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] > 0:
            mask = np.all(np.isfinite(arr), axis=1)
            if np.any(mask):
                q_pts = arr[mask]

    P_tang = np.eye(3, dtype=np.float64) - np.outer(n_vec, n_vec)
    candidates = []
    for sym_idx in sym_indices:
        R_sym = R_nom @ (_axis_angle_rot_np(a_local, math.pi) if sym_idx == 1 else np.eye(3, dtype=np.float64))
        for tilt_deg in tilt_degs:
            if abs(tilt_deg) > 1e-9:
                c_w = R_sym @ c_local
                R_cand = _axis_angle_rot_np(c_w, math.radians(tilt_deg)) @ R_sym
            else:
                R_cand = R_sym
            r_world = R_cand @ r_local
            if q_pts is not None:
                proj = (q_pts @ R_cand.T) @ n_vec
                q_10 = float(np.percentile(proj, 10.0))
            else:
                q_10 = float(np.dot(n_vec, r_world))
            p_tcp = p_t - (P_tang @ r_world) + (c_n - q_10) * n_vec
            p_obj_placed = p_tcp + r_world
            bottom_clearance = (
                float(np.percentile(((q_pts @ R_cand.T) + p_tcp[None, :] - p_t[None, :]) @ n_vec, 10.0))
                if q_pts is not None
                else float(np.dot(n_vec, p_obj_placed - p_t))
            )
            cand_entry = {
                "sym_idx": int(sym_idx),
                "tilt_deg": float(tilt_deg),
                "position_m": [float(v) for v in p_tcp],
                "quaternion_xyzw": _quat_xyzw_from_rot_np(R_cand),
                "R_world_tcp": [[float(x) for x in row] for row in R_cand],
                "placed_object_center_m": [float(v) for v in p_obj_placed],
                "q10_clearance_m": float(bottom_clearance),
                "tangent_error_m": float(np.linalg.norm(P_tang @ (p_obj_placed - p_t))),
            }
            pose_forms = set(getattr(embodiment_spec, "pose_input_forms", ()))
            if "grasp_angles" in pose_forms:
                grasp_off = float(tb.grasp_point_offset_m) if tb is not None else 0.0
                p_grasp = p_tcp + grasp_off * (R_cand @ a_local)
                L = np.column_stack([a_local, c_local, np.cross(a_local, c_local)])
                L_x5 = np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
                q_eq = _quat_xyzw_from_rot_np(R_cand @ L @ L_x5.T)
                ang = quat_to_angles(np.asarray([q_eq[3], q_eq[0], q_eq[1], q_eq[2]], dtype=np.float64))
                cand_entry["grasp_position_m"] = [float(v) for v in p_grasp]
                cand_entry["angles_deg"] = [round(float(v), 4) for v in ang]
            candidates.append(cand_entry)

    selected = candidates[0]
    return {
        "ok": True,
        "allow_place_symmetry": allow_place_symmetry,
        "selected": selected,
        "candidates": candidates,
        "position_m": selected["position_m"],
        "quaternion_xyzw": selected["quaternion_xyzw"],
        **({k: selected[k] for k in ("grasp_position_m", "angles_deg") if k in selected}),
    }


def ergonomic_resolve_compliance_preset(
    preset_name: str,
    *,
    delta_pos_m=None,
    support_normal_world=None,
    ee_approach_world=None,
    supports_variable_stiffness: bool = True,
    max_position_tolerance_m: float = 0.05,
):
    """Resolve intent-level compliance_preset into TaskComplianceSpec (never dp/||dp|| on touchdown; §1.2.3)."""
    if preset_name == "none":
        return None
    max_lat = max(0.002, float(max_position_tolerance_m))
    try:
        from ...robot.motion.ergonomic_solvers import resolve_compliance_preset
        spec = resolve_compliance_preset(
            preset_name,
            delta_pos_m=delta_pos_m,
            support_normal_world=support_normal_world,
            ee_approach_world=ee_approach_world,
        )
        import dataclasses
        new_imp = 0.0 if not supports_variable_stiffness else float(getattr(spec, "impedance_overdrive_m", 0.0))
        new_lat = min(float(getattr(spec, "lateral_tolerance_m", 0.015)), max_lat)
        if new_imp != getattr(spec, "impedance_overdrive_m", 0.0) or new_lat != getattr(spec, "lateral_tolerance_m", 0.015):
            spec = dataclasses.replace(spec, impedance_overdrive_m=new_imp, lateral_tolerance_m=new_lat)
        return spec
    except ImportError:
        pass

    import numpy as np
    from ...core.specs import TaskComplianceSpec

    def _unit_or_none(v):
        if v is None:
            return None
        arr = np.asarray(v, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(arr)):
            return None
        nm = float(np.linalg.norm(arr))
        return (arr / nm) if nm >= 1e-4 else None

    n_hat = _unit_or_none(support_normal_world)
    a_hat = _unit_or_none(ee_approach_world)
    dp_vec = np.asarray(delta_pos_m, dtype=np.float64).reshape(3) if delta_pos_m is not None else None

    if preset_name in ("touchdown", "insert_seat"):
        # Strictly -support_normal_world or ee_approach_world — NEVER delta_pos_m / ||delta_pos_m||!
        d_c = (-n_hat) if n_hat is not None else a_hat
        if d_c is None:
            raise ValueError("ambiguous_compliance_direction")
        is_seat = preset_name == "insert_seat"
        return TaskComplianceSpec(
            mode="directional_contact",
            contact_direction_world=(float(d_c[0]), float(d_c[1]), float(d_c[2])),
            max_overshoot_past_nominal_m=0.025 if is_seat else 0.020,
            max_early_shortfall_m=0.030 if is_seat else 0.040,
            lateral_tolerance_m=min(0.010 if is_seat else 0.015, max_lat),
            impedance_overdrive_m=(0.015 if is_seat else 0.010) if supports_variable_stiffness else 0.0,
            retain_contact_preload_on_hold=bool(is_seat),
        )
    if preset_name == "push_planar":
        n_ref = n_hat if n_hat is not None else np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        raw_t = (dp_vec - float(np.dot(n_ref, dp_vec)) * n_ref) if dp_vec is not None else a_hat
        t_hat = _unit_or_none(raw_t)
        if t_hat is None:
            raise ValueError("ambiguous_compliance_direction")
        return TaskComplianceSpec(
            mode="compliant_push",
            contact_direction_world=(float(t_hat[0]), float(t_hat[1]), float(t_hat[2])),
            max_overshoot_past_nominal_m=0.030,
            max_early_shortfall_m=0.050,
            lateral_tolerance_m=min(0.025, max_lat),
            impedance_overdrive_m=0.015 if supports_variable_stiffness else 0.0,
            retain_contact_preload_on_hold=False,
        )
    if preset_name == "slide_hinge":
        t0 = _unit_or_none(dp_vec) if dp_vec is not None else (a_hat if a_hat is not None else np.asarray([1.0, 0.0, 0.0], dtype=np.float64))
        if t0 is None:
            raise ValueError("ambiguous_compliance_direction")
        return TaskComplianceSpec(
            mode="articulated_arc",
            contact_direction_world=(float(t0[0]), float(t0[1]), float(t0[2])),
            max_overshoot_past_nominal_m=0.030,
            max_early_shortfall_m=0.060,
            lateral_tolerance_m=min(0.035, max_lat),
            impedance_overdrive_m=0.010 if supports_variable_stiffness else 0.0,
            retain_contact_preload_on_hold=True,
        )
    raise ValueError(f"invalid_compliance_preset:{preset_name}")


def wrist_look_at_inputs(harness, *, arm: str, profile, emb_spec, observation_id=None, camera_id=None) -> dict:
    """What the wrist look-at solver needs about ``arm`` from one formal observation (default: the latest).

    Returns ``camera_id`` (``camera_id`` when given, else the arm's wrist camera ``profile.wrist_cameras[arm]``),
    ``camera_mount`` (``{'link_name', 'T_link_camera'}`` from that camera's formal calibration: the robot link it is
    rigidly fixed to and the 4x4 link-to-optical transform in metres, optical axes +x right / +y down / +z forward),
    ``seed_q_rad`` (the arm's measured joint angles in rad, chain order, matched by joint name when the state names
    them; None when the state does not report every chain joint)
    and ``T_world_base`` (4x4 arm base in the observation frame, None when the robot model gives none).

    Raises ``ValueError`` when calibration is not permitted or the camera is not a calibrated wrist camera of ``arm``:
    the solver never assumes a mount.
    """
    from ...core.observation_policy import has_calibration
    if not has_calibration(getattr(harness, "observation_profile", None)):
        raise ValueError("wrist_look_at_requires_permitted_calibration")
    latest = getattr(harness, "latest", None)
    obs_id = observation_id or (latest.get("observation_id") if isinstance(latest, dict) else None)
    if not obs_id:
        raise ValueError("wrist_look_at_requires_observation")
    obs_doc = latest if isinstance(latest, dict) and latest.get("observation_id") == obs_id else harness.store.read("observation", obs_id)
    cam_id = camera_id or dict(getattr(profile, "wrist_cameras", None) or {}).get(arm)
    if not cam_id:
        raise ValueError(f"wrist_look_at_arm_has_no_wrist_camera:{arm}")
    geometry = getattr(harness, "geometry", None)
    if geometry is None:
        raise ValueError("wrist_look_at_requires_camera_geometry")
    calibration = geometry.camera(harness.identity, obs_id, cam_id)["calibration"]
    if calibration.get("arm") not in (None, arm):
        raise ValueError(f"wrist_look_at_camera_not_on_arm:{cam_id}:{arm}")
    if not isinstance(calibration.get("link_name"), str) or calibration.get("T_link_camera") is None:
        raise ValueError(f"wrist_look_at_camera_has_no_link_mount:{cam_id}")
    seed_q = t_world_base = None
    state = _resolve_obs_artifact_dict(harness, obs_doc, "robot_state", "robot_state_ref")
    arm_state = (state.get("arms") or {}).get(arm) if isinstance(state, dict) else None
    q_rad = arm_state.get("q_rad") if isinstance(arm_state, dict) else None
    chain_joints = list(emb_spec.chain(arm).arm_joint_names)
    names = arm_state.get("joint_names") if isinstance(arm_state, dict) else None
    if isinstance(q_rad, (list, tuple)) and isinstance(names, (list, tuple)) and len(names) == len(q_rad):
        by_name = dict(zip(names, q_rad))  # the state may also list gripper joints after the arm joints
        if all(j in by_name for j in chain_joints):
            seed_q = [float(by_name[j]) for j in chain_joints]
    elif isinstance(q_rad, (list, tuple)) and len(q_rad) == len(chain_joints):
        seed_q = [float(v) for v in q_rad]
    model = _resolve_obs_artifact_dict(harness, obs_doc, "robot_model", "robot_model_ref")
    if isinstance(model, dict):
        bases = model.get("T_world_bases")
        t_world_base = bases[arm] if isinstance(bases, dict) and arm in bases else model.get("T_world_base")
    return dict(camera_id=cam_id, seed_q_rad=seed_q, T_world_base=t_world_base,
                camera_mount=dict(link_name=calibration["link_name"], T_link_camera=calibration["T_link_camera"]))


def ergonomic_solve_wrist_look_at(
    *,
    embodiment_spec,
    target_point_m,
    camera_mount,
    standoff_m: float = 0.18,
    seed_q_rad=None,
    T_world_base=None,
    arm: str | None = None,
) -> dict:
    """Joint-space wrist look-at for any chain length (4–7 DoF): ``solve_wrist_look_at_pose`` with the calibrated
    ``camera_mount`` (``{'link_name', 'T_link_camera'}``, see ``wrist_look_at_inputs``)."""
    from ...robot.motion.ergonomic_solvers import solve_wrist_look_at_pose
    return solve_wrist_look_at_pose(
        embodiment_spec=embodiment_spec,
        target_point_m=target_point_m,
        T_link_camera=camera_mount,
        standoff_m=standoff_m,
        seed_q_rad=seed_q_rad,
        T_world_base=T_world_base,
        arm=arm,
    )


def ergonomic_plan_interaction_waypoints(
    *,
    embodiment_spec,
    interaction_kind: str,
    start_point_m,
    end_point_m=None,
    direction_world=None,
    stroke_m: float = 0.10,
    support_normal_world=(0.0, 0.0, 1.0),
    hinge_axis_world=None,
    hinge_pivot_m=None,
    arc_angle_rad: float | None = None,
    approach_axis_world=None,
    closing_axis_world=None,
    controller_capabilities=None,
    implemented_stage_fields=None,
    arm: str | None = None,
    seed_q_rad=None,
    T_world_base=None,
    grasp_handle: bool = False,
    max_guarded_substeps: int = 6,
    supports_variable_stiffness: bool | None = None,
) -> dict:
    """Plan compliant planar-push or hinged-arc stage dicts across impedance vs position arms (§1.2.3)."""
    try:
        from ...robot.motion.ergonomic_solvers import plan_interaction_waypoints_stages
        return plan_interaction_waypoints_stages(
            embodiment_spec=embodiment_spec,
            interaction_kind=interaction_kind,
            start_point_m=start_point_m,
            end_point_m=end_point_m,
            direction_world=direction_world,
            stroke_m=stroke_m,
            support_normal_world=support_normal_world,
            hinge_axis_world=hinge_axis_world,
            hinge_pivot_m=hinge_pivot_m,
            arc_angle_rad=arc_angle_rad,
            approach_axis_world=approach_axis_world,
            closing_axis_world=closing_axis_world,
            controller_capabilities=controller_capabilities,
            implemented_stage_fields=implemented_stage_fields,
            supports_variable_stiffness=supports_variable_stiffness,
            arm=arm,
            seed_q_rad=seed_q_rad,
            T_world_base=T_world_base,
            grasp_handle=grasp_handle,
            max_guarded_substeps=max_guarded_substeps,
        )
    except ImportError:
        pass

    import numpy as np
    ch = _chain_for_arm(embodiment_spec, arm)
    arm_id = ch.chain_id if ch is not None else (arm or "right")
    p0 = np.asarray(start_point_m, dtype=np.float64).reshape(3)
    stages = []
    if grasp_handle:
        grasp_pose = ergonomic_solve_grasp_pose(
            embodiment_spec=embodiment_spec,
            contact_point_m=p0,
            arm=arm_id,
        )
        stages.append({
            "id": "grasp_handle",
            "kind": "move",
            "arm": arm_id,
            "position_m": grasp_pose["position_m"],
            "quaternion_xyzw": grasp_pose["quaternion_xyzw"],
            "gripper_goal_normalized": 0.0,
        })

    var_stiff = True if supports_variable_stiffness is None else bool(supports_variable_stiffness)
    n_sub = 1 if var_stiff else max(2, min(int(max_guarded_substeps), 6))
    kind_norm = str(interaction_kind).strip().lower()
    if kind_norm in ("hinge_arc", "articulated_arc", "revolute_arc") and hinge_pivot_m is not None and hinge_axis_world is not None:
        pivot = np.asarray(hinge_pivot_m, dtype=np.float64).reshape(3)
        h_axis = np.asarray(hinge_axis_world, dtype=np.float64).reshape(3)
        h_axis /= max(float(np.linalg.norm(h_axis)), 1e-12)
        total_ang = float(arc_angle_rad if arc_angle_rad is not None else math.radians(35.0))
        r_vec = p0 - pivot
        for k in range(1, n_sub + 1):
            ang_k = total_ang * (k / n_sub)
            R_k = _axis_angle_rot_np(h_axis, ang_k)
            pk = pivot + R_k @ r_vec
            pose_k = ergonomic_solve_grasp_pose(embodiment_spec=embodiment_spec, contact_point_m=pk, arm=arm_id)
            stages.append({
                "id": f"arc_{k}",
                "kind": "move",
                "arm": arm_id,
                "position_m": pose_k["position_m"],
                "quaternion_xyzw": pose_k["quaternion_xyzw"],
                "compliance_preset": "slide_hinge",
            })
    else:
        if end_point_m is not None:
            p1 = np.asarray(end_point_m, dtype=np.float64).reshape(3)
        else:
            d_vec = np.asarray(direction_world if direction_world is not None else (1.0, 0.0, 0.0), dtype=np.float64).reshape(3)
            d_vec /= max(float(np.linalg.norm(d_vec)), 1e-12)
            p1 = p0 + float(stroke_m) * d_vec
        for k in range(1, n_sub + 1):
            pk = p0 + (p1 - p0) * (k / n_sub)
            pose_k = ergonomic_solve_grasp_pose(embodiment_spec=embodiment_spec, contact_point_m=pk, arm=arm_id)
            stages.append({
                "id": f"push_{k}",
                "kind": "move",
                "arm": arm_id,
                "position_m": pose_k["position_m"],
                "quaternion_xyzw": pose_k["quaternion_xyzw"],
                "compliance_preset": "slide_hinge" if kind_norm in ("linear_pull", "prismatic_pull", "prismatic_push", "slide_hinge", "hinge_arc", "articulated_arc", "revolute_arc") else "push_planar",
            })
    return {"ok": True, "interaction_kind": interaction_kind, "stages": stages}


def _coerce_finite_scalar(val) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if math.isfinite(fval):
            return fval
    return None


def _coerce_finite_vec3(val) -> list[float] | None:
    if val is None or isinstance(val, (str, bytes, dict)):
        return None
    try:
        items = list(val)
    except TypeError:
        return None
    if len(items) != 3 or any(isinstance(v, bool) for v in items):
        return None
    try:
        vec = [float(v) for v in items]
    except (TypeError, ValueError):
        return None
    return vec if all(math.isfinite(v) for v in vec) else None


def _extract_surface_geometry(surf_obj) -> tuple[float | None, list[float] | None, list[float] | None, list[float]]:
    """Extract ``(z_m, origin_m, centroid_m, normal_world)`` from a ``SupportSurface3D``, dict, or surface-like object.

    Canonical ``SupportSurface3D`` stores elevation in ``origin_m[2]`` (no ``z_m`` attribute); legacy
    dicts or surface mocks may supply ``z_m`` and/or ``centroid_m``.
    """
    is_dict = isinstance(surf_obj, dict)
    origin_raw = surf_obj.get("origin_m") if is_dict else getattr(surf_obj, "origin_m", None)
    cen_raw = surf_obj.get("centroid_m") if is_dict else getattr(surf_obj, "centroid_m", None)
    z_raw = surf_obj.get("z_m") if is_dict else getattr(surf_obj, "z_m", None)
    norm_raw = surf_obj.get("normal_world") if is_dict else getattr(surf_obj, "normal_world", None)

    origin_vec = _coerce_finite_vec3(origin_raw)
    cen_vec = _coerce_finite_vec3(cen_raw)
    z_val = _coerce_finite_scalar(z_raw)
    if z_val is None:
        if origin_vec is not None:
            z_val = float(origin_vec[2])
        elif cen_vec is not None:
            z_val = float(cen_vec[2])
        elif not is_dict and callable(getattr(surf_obj, "plane_z_at_xy", None)):
            try:
                z_val = _coerce_finite_scalar(surf_obj.plane_z_at_xy(0.0, 0.0))
            except Exception:
                z_val = None

    norm_vec = _coerce_finite_vec3(norm_raw) or [0.0, 0.0, 1.0]
    return z_val, origin_vec, cen_vec, norm_vec


def _lookup_observation_affordances(harness, observation_id: str | None) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    """Return (entities_by_id, surfaces_by_id, obstacle_rows) from cached observation_id without re-running VGGT."""
    entities: dict[str, dict] = {}
    surfaces: dict[str, dict] = {}
    rows_out: list[dict] = []
    if harness is None:
        return entities, surfaces, rows_out

    def _ingest_surface(surf_obj) -> None:
        if isinstance(surf_obj, dict):
            sid = surf_obj.get("surface_id") or surf_obj.get("id")
            inliers = surf_obj.get("inlier_count")
            min_inliers = surf_obj.get("min_inliers", 12)
            if inliers is not None and int(inliers) < int(min_inliers):
                return
            if isinstance(sid, str) and _is_verified_surface_id(sid):
                entry = dict(surf_obj)
                entry["id"] = entry.get("id") or sid
                entry["surface_id"] = entry.get("surface_id") or sid
                z_val, origin_vec, cen_vec, norm_vec = _extract_surface_geometry(entry)
                primary_vec = cen_vec or origin_vec or ([0.0, 0.0, z_val] if z_val is not None else None)
                if primary_vec is not None:
                    entry["centroid_m"] = list(cen_vec or primary_vec)
                    entry["origin_m"] = list(origin_vec or primary_vec)
                if z_val is not None:
                    entry["z_m"] = z_val
                if _coerce_finite_vec3(entry.get("normal_world")) is None:
                    entry["normal_world"] = norm_vec
                surfaces[sid] = entry
        else:
            sid = getattr(surf_obj, "surface_id", None) or getattr(surf_obj, "id", None)
            inliers = getattr(surf_obj, "inlier_count", None)
            min_inliers = getattr(surf_obj, "min_inliers", 12)
            if inliers is not None and int(inliers) < int(min_inliers):
                return
            if isinstance(sid, str) and _is_verified_surface_id(sid):
                z_val, origin_vec, cen_vec, norm_vec = _extract_surface_geometry(surf_obj)
                if z_val is None:
                    z_val = 0.0
                cen_out = list(cen_vec or origin_vec or [0.0, 0.0, z_val])
                origin_out = list(origin_vec or cen_vec or [0.0, 0.0, z_val])
                surfaces[sid] = {
                    "id": sid,
                    "surface_id": sid,
                    "z_m": z_val,
                    "centroid_m": cen_out,
                    "origin_m": origin_out,
                    "normal_world": norm_vec,
                }

    def _ingest_table_payload(ot: dict) -> None:
        cols = list(ot.get("columns") or ())
        for r in ot.get("objects") or ot.get("rows") or ():
            if isinstance(r, (list, tuple)) and cols:
                r_dict = dict(zip(cols, r))
            elif isinstance(r, dict):
                r_dict = dict(r)
            else:
                continue
            rid = r_dict.get("id")
            if not isinstance(rid, str) or not rid:
                continue
            if "length_m" not in r_dict and r_dict.get("length") is not None:
                r_dict["length_m"] = r_dict["length"]
            if "width_m" not in r_dict and r_dict.get("width") is not None:
                r_dict["width_m"] = r_dict["width"]
            if "held" not in r_dict:
                sup = str(r_dict.get("support") or "")
                r_dict["held"] = bool(sup.startswith("held_") or r_dict.get("quality") == "held_fk_depth")
            existing = entities.get(rid)
            if existing is None:
                entities[rid] = r_dict
                rows_out.append(r_dict)
            else:
                for k, v in r_dict.items():
                    if existing.get(k) is None and v is not None:
                        existing[k] = v

        hints = ot.get("grasp_hints")
        if isinstance(hints, dict):
            for oid, hdict in hints.items():
                if isinstance(hdict, dict) and oid in entities:
                    for hk in ("rim_grasp_anchors", "cavity_aabb_m", "support_snapped_centre_m"):
                        if hdict.get(hk) is not None and entities[oid].get(hk) is None:
                            entities[oid][hk] = hdict[hk]
        snapped_map = ot.get("support_snapped_centres_m")
        if isinstance(snapped_map, dict):
            for oid, sc in snapped_map.items():
                if sc is not None and oid in entities and entities[oid].get("support_snapped_centre_m") is None:
                    entities[oid]["support_snapped_centre_m"] = sc

        for part in ot.get("suppressed_parts") or ():
            if not isinstance(part, dict):
                continue
            pid = part.get("id") or part.get("part_id")
            if isinstance(pid, str) and pid:
                entities.setdefault(pid, dict(part))
            parent_id = part.get("parent_entity_id")
            if isinstance(parent_id, str) and parent_id in entities:
                entities[parent_id].setdefault("suppressed_parts", []).append(dict(part))

        for s in ot.get("support_surfaces") or ():
            _ingest_surface(s)

        tz_raw = ot.get("table_z_m", ot.get("table_z", ot.get("support_z_m")))
        if "table" not in surfaces and isinstance(tz_raw, (int, float)):
            tz = float(tz_raw)
            surfaces["table"] = {
                "id": "table",
                "surface_id": "table",
                "z_m": tz,
                "centroid_m": [0.0, 0.0, tz],
                "origin_m": [0.0, 0.0, tz],
                "normal_world": [0.0, 0.0, 1.0],
            }

    try:
        from ...perception.world_model import get_world_observation
        wobs = get_world_observation(harness, observation_id)
    except Exception:
        wobs = None
    if wobs is not None:
        for row in getattr(wobs, "rows", ()) or ():
            rid = getattr(row, "id", None)
            if isinstance(rid, str) and rid:
                l_val = getattr(row, "length_m", None)
                if l_val is None:
                    l_val = getattr(row, "length", None)
                w_val = getattr(row, "width_m", None)
                if w_val is None:
                    w_val = getattr(row, "width", None)
                rdict = {
                    "id": rid,
                    "centre_m": list(row.centre_m) if getattr(row, "centre_m", None) is not None else None,
                    "top_z": getattr(row, "top_z", None),
                    "bottom_z": getattr(row, "bottom_z", None),
                    "length_m": l_val,
                    "width_m": w_val,
                    "yaw_deg": getattr(row, "yaw_deg", None),
                    "held": bool(getattr(row, "is_held", getattr(row, "held", False))),
                }
                for extra_k in ("rim_grasp_anchors", "suppressed_parts", "cavity_aabb_m", "support_snapped_centre_m"):
                    val = getattr(row, extra_k, None)
                    if val is not None:
                        rdict[extra_k] = val
                entities[rid] = rdict
                rows_out.append(rdict)
        if getattr(wobs, "table_z_m", None) is not None:
            tz = float(wobs.table_z_m)
            surfaces["table"] = {
                "id": "table",
                "surface_id": "table",
                "z_m": tz,
                "centroid_m": [0.0, 0.0, tz],
                "origin_m": [0.0, 0.0, tz],
                "normal_world": [0.0, 0.0, 1.0],
            }
        for surf in getattr(wobs, "support_surfaces", ()) or ():
            _ingest_surface(surf)
        tbl_fn = getattr(wobs, "table_dict", None)
        wobs_tbl = tbl_fn() if callable(tbl_fn) else None
        if isinstance(wobs_tbl, dict):
            _ingest_table_payload(wobs_tbl)

    obs_doc = getattr(harness, "latest", None)
    if isinstance(obs_doc, dict):
        ot = obs_doc.get("object_table")
        if isinstance(ot, dict):
            _ingest_table_payload(ot)

    rc = getattr(harness, "resolved_contract", None)
    scene = getattr(rc, "scene", None)
    if scene is not None and "table" not in surfaces:
        for ps in getattr(scene, "prior_support_surfaces", ()) or ():
            sid = (
                (ps.get("surface_id") or ps.get("id"))
                if isinstance(ps, dict)
                else (getattr(ps, "surface_id", None) or getattr(ps, "id", None))
            )
            if sid == "table":
                tz, origin_vec, cen_vec, norm_vec = _extract_surface_geometry(ps)
                if tz is None:
                    continue
                origin_out = list(origin_vec or cen_vec or [0.0, 0.0, tz])
                cen_out = list(cen_vec or origin_vec or [0.0, 0.0, tz])
                surfaces["table"] = {
                    "id": "table",
                    "surface_id": "table",
                    "z_m": tz,
                    "centroid_m": cen_out,
                    "origin_m": origin_out,
                    "normal_world": norm_vec,
                }
                break
    return entities, surfaces, rows_out


def _resolve_obs_artifact_dict(harness, obs_doc: dict | None, inline_key: str, ref_key: str) -> dict | None:
    """Resolve an inline dict or actor-scoped artifact ref from an ObservationBundle."""
    if not isinstance(obs_doc, dict):
        return None
    inline = obs_doc.get(inline_key)
    if isinstance(inline, dict):
        return inline
    ref = obs_doc.get(ref_key)
    if not isinstance(ref, str) or not ref:
        return None
    store = getattr(harness, "store", None)
    if store is not None and callable(getattr(store, "resolve_artifact", None)):
        try:
            import json as _json
            _, raw = store.resolve_artifact(ref, allowed_scopes=("actor",))
            parsed = _json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    resolve_json = getattr(getattr(harness, "scene", None), "resolve_json", None)
    if callable(resolve_json):
        try:
            parsed = resolve_json(ref)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


def _current_arm_tcp_pose_matrix(harness, arm: str, profile):
    """Extract current measured 4x4 T_world_tcp for arm from harness observation/robot_state."""
    import numpy as np
    T = np.eye(4, dtype=np.float64)
    latest = getattr(harness, "latest", None)
    resolved_rs = _resolve_obs_artifact_dict(harness, latest, "robot_state", "robot_state_ref")
    for src in (resolved_rs, latest, getattr(harness, "robot_state", None)):
        if not isinstance(src, dict):
            continue
        rs = src.get("robot_state") if isinstance(src.get("robot_state"), dict) else src
        pose = None
        if isinstance(rs, dict):
            arms_map = rs.get("arms")
            if isinstance(arms_map, dict) and isinstance(arms_map.get(arm), dict):
                pose = arms_map[arm].get("ee_pose")
            if not isinstance(pose, dict):
                ee_poses = rs.get("ee_poses")
                pose = ee_poses.get(arm) if isinstance(ee_poses, dict) else None
            if not isinstance(pose, dict):
                pose = rs.get(f"{arm}_ee_pose")
        if isinstance(pose, dict) and isinstance(pose.get("position_m"), (list, tuple)) and len(pose["position_m"]) == 3:
            T[:3, 3] = [float(v) for v in pose["position_m"]]
            q = pose.get("quaternion_xyzw")
            if isinstance(q, (list, tuple)) and len(q) == 4:
                T[:3, :3] = _rot_from_quat_xyzw_np(q)
            return T
    T[:3, 3] = [0.25, 0.0, 0.25]
    return T


def _safe_transit_z_m(
    start_pos_m,
    end_pos_m,
    hover_dz_m: float,
    obstacle_rows: list[dict],
    resolved_contract,
    exempt_ids: set[str],
) -> float:
    """Compute safe transit clearance apex z_safe (§1.2.1 I-E4)."""
    import numpy as np
    p0 = np.asarray(start_pos_m, dtype=np.float64).reshape(3)
    p1 = np.asarray(end_pos_m, dtype=np.float64).reshape(3)
    z_base = max(float(p0[2]), float(p1[2]) + float(hover_dz_m))
    chord_xy = p1[:2] - p0[:2]
    chord_len_sq = float(np.dot(chord_xy, chord_xy))
    max_obs_clear_z = z_base
    for row in obstacle_rows:
        rid = row.get("id")
        if rid in exempt_ids or row.get("held"):
            continue
        cen = row.get("centre_m")
        top_z = row.get("top_z")
        if not (isinstance(cen, (list, tuple)) and len(cen) == 3 and isinstance(top_z, (int, float))):
            continue
        c_xy = np.asarray([float(cen[0]), float(cen[1])], dtype=np.float64)
        if chord_len_sq > 1e-8:
            t = max(0.0, min(1.0, float(np.dot(c_xy - p0[:2], chord_xy)) / chord_len_sq))
            closest = p0[:2] + t * chord_xy
        else:
            closest = p0[:2]
        rad_obs = 0.5 * max(float(row.get("length_m") or 0.06), float(row.get("width_m") or 0.06)) + 0.04
        if float(np.linalg.norm(c_xy - closest)) <= rad_obs:
            max_obs_clear_z = max(max_obs_clear_z, float(top_z) + 0.05)
    z_max = (
        float(resolved_contract.scene.workspace_max_m[2]) - 0.02
        if resolved_contract is not None
        else max_obs_clear_z
    )
    return float(min(z_max, max(z_base, max_obs_clear_z)))


def _pose_fields_from_solved(solved: dict, profile) -> dict:
    if "grasp_angles" in profile.pose_inputs and "grasp_position_m" in solved and "angles_deg" in solved:
        return {
            "grasp_position_m": list(solved["grasp_position_m"]),
            "angles_deg": list(solved["angles_deg"]),
        }
    if "position_m" in solved and "quaternion_xyzw" in solved:
        return {
            "position_m": list(solved["position_m"]),
            "quaternion_xyzw": list(solved["quaternion_xyzw"]),
        }
    if (
        "jaw_grasp_centre" in profile.pose_inputs
        and "grasp_centre_m" in solved
        and "object_width_m" in solved
        and "fixed_jaw_yaw_deg" in solved
    ):
        return {
            "grasp_centre_m": list(solved["grasp_centre_m"]),
            "object_width_m": float(solved["object_width_m"]),
            "fixed_jaw_yaw_deg": float(solved["fixed_jaw_yaw_deg"]),
        }
    raise ValueError(str(solved.get("reason") or "unsolved_target_pose"))


def _resolve_target_ref_pose(
    target_ref: dict,
    *,
    default_anchor: str,
    arm: str,
    entities: dict[str, dict],
    surfaces: dict[str, dict],
    embodiment_spec,
    profile,
    object_width_override_m: float | None = None,
) -> tuple[dict, dict]:
    """Resolve compile-time target_ref against cached object_table / SupportSurfaceGraph (§1.2.1)."""
    import numpy as np
    ref_id = str(target_ref.get("id") or "").strip()
    if not ref_id:
        raise ValueError("invalid_target_ref_id")
    if ref_id.startswith("surf_") and not _is_verified_surface_id(ref_id, set(surfaces)):
        raise ValueError(f"unverified_support_surface_id:{ref_id}")
    anchor = str(target_ref.get("anchor") or default_anchor)
    offset = np.asarray(target_ref.get("offset_m") or (0.0, 0.0, 0.0), dtype=np.float64).reshape(3)
    a_world = target_ref.get("approach_axis_world")
    c_world = target_ref.get("closing_axis_world")

    if ref_id in surfaces:
        surf = surfaces[ref_id]
        cen = np.asarray(
            surf.get("centroid_m") or surf.get("origin_m") or (0.25, 0.0, float(surf.get("z_m", 0.0))),
            dtype=np.float64,
        ).reshape(3)
        n_world = np.asarray(surf.get("normal_world") or (0.0, 0.0, 1.0), dtype=np.float64).reshape(3)
        p_target = cen + offset
        solved = ergonomic_solve_grasp_pose(
            embodiment_spec=embodiment_spec,
            contact_point_m=p_target,
            approach_axis_world=a_world if a_world is not None else (-n_world).tolist(),
            closing_axis_world=c_world,
            arm=arm,
            cradle_plane_normal=n_world.tolist() if abs(float(n_world[2])) < 0.995 and a_world is None else None,
        )
        return solved, {"entity_id": ref_id, "anchor": anchor, "target_point_m": p_target.tolist(), "surface_normal_world": n_world.tolist()}

    if ref_id not in entities:
        raise ValueError(f"unknown_target_ref_entity:{ref_id}")
    ent = entities[ref_id]
    cen_raw = ent.get("support_snapped_centre_m") or ent.get("centre_m")
    if not (isinstance(cen_raw, (list, tuple)) and len(cen_raw) == 3):
        raise ValueError(f"target_ref_missing_3d_centre:{ref_id}")
    cen = np.asarray([float(v) for v in cen_raw], dtype=np.float64)
    w_est = object_width_override_m
    if w_est is None:
        dims = [float(ent[k]) for k in ("width_m", "length_m") if isinstance(ent.get(k), (int, float)) and float(ent[k]) > 0]
        w_est = min(dims) if dims else 0.03

    if anchor == "rim_nearest":
        rim_list = ent.get("rim_grasp_anchors")
        if isinstance(rim_list, list) and rim_list:
            r0 = rim_list[0]
            p_base = np.asarray(r0.get("grasp_position_m") or r0.get("grasp_centre_m") or r0.get("position_m") or cen, dtype=np.float64).reshape(3)
            p_target = p_base + offset
            if a_world is None and c_world is None and ("angles_deg" in r0 or "quaternion_xyzw" in r0):
                solved = dict(r0)
                if "grasp_position_m" in solved:
                    solved["grasp_position_m"] = p_target.tolist()
                if "position_m" in solved:
                    solved["position_m"] = (np.asarray(solved["position_m"], dtype=np.float64) + offset).tolist()
                return solved, {"entity_id": ref_id, "anchor": anchor, "target_point_m": p_target.tolist(), "object_centre_m": cen.tolist(), "object_width_m": w_est}
        else:
            rad = 0.5 * float(ent.get("width_m") or ent.get("length_m") or 0.08)
            top_z = float(ent.get("top_z") if isinstance(ent.get("top_z"), (int, float)) else cen[2] + 0.02)
            p_target = np.asarray([float(cen[0]) - rad, float(cen[1]), top_z - 0.008], dtype=np.float64) + offset
            if c_world is None:
                c_world = [1.0, 0.0, 0.0]
            w_est = min(w_est, 0.012)
    elif anchor == "part_handle":
        parts = ent.get("suppressed_parts")
        if isinstance(parts, list) and parts:
            p0 = parts[0]
            p_target = np.asarray(p0.get("centre_m") or cen, dtype=np.float64).reshape(3) + offset
        else:
            p_target = cen + offset
    elif anchor == "top_surface":
        top_z = float(ent.get("top_z") if isinstance(ent.get("top_z"), (int, float)) else cen[2] + 0.02)
        p_target = np.asarray([float(cen[0]), float(cen[1]), top_z], dtype=np.float64) + offset
    else:
        p_target = cen + offset

    solved = ergonomic_solve_grasp_pose(
        embodiment_spec=embodiment_spec,
        contact_point_m=p_target,
        approach_axis_world=a_world if a_world is not None else (0.0, 0.0, -1.0),
        closing_axis_world=c_world,
        arm=arm,
        object_width_m=w_est,
    )
    return solved, {
        "entity_id": ref_id,
        "anchor": anchor,
        "target_point_m": p_target.tolist(),
        "object_centre_m": cen.tolist(),
        "object_width_m": w_est,
        "surface_normal_world": [0.0, 0.0, 1.0],
    }


def _merge_allow_contact_ids(*sources) -> list[str]:
    """Validate and merge deduplicated entity IDs exempted for intended contact."""
    merged: list[str] = []
    seen: set[str] = set()
    for src in sources:
        if src is None:
            continue
        if isinstance(src, str) or not isinstance(src, (list, tuple, set)):
            raise ValueError("invalid_allow_contact_ids")
        for item in src:
            if not isinstance(item, str) or not item:
                raise ValueError("invalid_allow_contact_ids")
            if item not in seen:
                seen.add(item)
                merged.append(item)
    return merged


def _expand_compile_time_stages(harness, args: dict, profile, resolved_contract) -> dict:
    """Expand grasp_at / place_at / look_at / target_ref / align_held_center_to_m to primitive stages (§1.2.1–1.2.4)."""
    import numpy as np
    from .contract_builders import build_embodiment_spec_from_profile

    raw_stages = args.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        return args

    needs_expansion = any(
        isinstance(st, dict)
        and (
            st.get("kind") in ("grasp_at", "place_at", "look_at")
            or "target_ref" in st
            or "align_held_center_to_m" in st
        )
        for st in raw_stages
    )
    if not needs_expansion:
        return args

    emb_spec = (
        resolved_contract.embodiment
        if resolved_contract is not None
        else build_embodiment_spec_from_profile(profile, robot=getattr(harness, "robot", None))
    )
    entities, surfaces, obstacle_rows = _lookup_observation_affordances(harness, args.get("observation_id"))
    caller_ids = {st.get("id") for st in raw_stages if isinstance(st, dict) and isinstance(st.get("id"), str)}
    valid_arms = set(capability_arms(getattr(harness, "capabilities", None), profile))

    mutated_entities: set[str] = set()
    held_by_arm: dict[str, dict] = {}
    tail_id_by_stage: dict[str, str] = {}
    cur_tcp_by_arm: dict[str, np.ndarray] = {a: _current_arm_tcp_pose_matrix(harness, a, profile) for a in valid_arms}
    jaw_open_in_batch: set[str] = set()
    expanded_stages: list[dict] = []

    def _rewrite_deps(st_dict: dict) -> list[str] | None:
        deps = st_dict.get("depends_on")
        if not isinstance(deps, list):
            return None
        out_deps = []
        for d in deps:
            mapped = tail_id_by_stage.get(d, d)
            if mapped not in out_deps:
                out_deps.append(mapped)
        return out_deps

    def _check_sub_ids(sub_ids: list[str]) -> None:
        for sub_id in sub_ids:
            if sub_id in caller_ids:
                raise ValueError("batch_generated_stage_id_conflict")

    def _extract_stage_rot_matrix(st_dict: dict, arm_id: str) -> np.ndarray:
        if isinstance(st_dict.get("quaternion_xyzw"), (list, tuple)) and len(st_dict["quaternion_xyzw"]) == 4:
            return _rot_from_quat_xyzw_np(st_dict["quaternion_xyzw"])
        if isinstance(st_dict.get("angles_deg"), (list, tuple)) and len(st_dict["angles_deg"]) == 3:
            from ...robot.model.roboprobe_pose import angles_to_quat, quat_to_matrix
            qwxyz = angles_to_quat(*[float(x) for x in st_dict["angles_deg"]])
            return quat_to_matrix(qwxyz)
        if isinstance(st_dict.get("fixed_jaw_yaw_deg"), (int, float)):
            yaw_r = math.radians(float(st_dict["fixed_jaw_yaw_deg"]))
            return _rot_from_quat_xyzw_np([math.cos(0.5 * yaw_r), math.sin(0.5 * yaw_r), 0.0, 0.0])
        return cur_tcp_by_arm.get(arm_id, np.eye(4, dtype=np.float64))[:3, :3].copy()

    def _default_r_local_for_arm(arm_id: str) -> tuple[list[float], list[list[float]] | None]:
        if arm_id in held_by_arm:
            info = held_by_arm[arm_id]
            return list(info["r_local_m"]), info.get("held_points_local_m")
        obs_doc = getattr(harness, "latest", None)
        if isinstance(obs_doc, dict) and isinstance(obs_doc.get("held_perception"), dict):
            hp = obs_doc["held_perception"].get(arm_id) or obs_doc["held_perception"]
            if isinstance(hp, dict) and isinstance(hp.get("r_local_m"), (list, tuple)) and len(hp["r_local_m"]) == 3:
                return [float(v) for v in hp["r_local_m"]], hp.get("held_points_local_m")
        ch = _chain_for_arm(emb_spec, arm_id)
        ee = ch.end_effector if ch is not None else None
        tb = ee.tool_basis if ee is not None else None
        a_loc = np.asarray(tb.approach_axis_local if tb is not None else (0.0, 0.0, 1.0), dtype=np.float64)
        off = float(tb.grasp_point_offset_m) if tb is not None else 0.0
        return (off * a_loc).tolist(), None

    def _collect_parent_exempt_ids(eid: str) -> set[str]:
        found = {eid}
        ent = entities.get(eid)
        if isinstance(ent, dict):
            for pk in ("parent_entity_id", "support"):
                pv = ent.get(pk)
                if isinstance(pv, str) and pv in entities:
                    found.add(pv)
        return found

    _MOTION_PASS_KEYS = (
        "speed_scale", "speed_preset", "tolerance_preset", "position_tolerance_m", "orientation_tolerance_rad",
        "approach_tolerance_rad", "roll_tolerance_rad", "joint_travel_preset", "max_joint_travel_rad",
        "max_backtracking_rad", "compliance", "compliance_preset", "reason", "allow_contact_ids",
    )
    _GRIP_PASS_KEYS = (
        "gripper_speed_scale", "gripper_speed_preset", "checkpoint_after_gripper", "grip_guard_preset",
        "min_aperture_m", "max_aperture_m", "grip_squeeze_rad", "carry_slip_guard", "carry_slip_scope",
        "slip_consecutive_steps",
    )

    for raw_st in raw_stages:
        if not isinstance(raw_st, dict):
            expanded_stages.append(raw_st)
            continue
        st = deepcopy(raw_st)
        rewritten_deps = _rewrite_deps(st)
        if rewritten_deps is not None:
            st["depends_on"] = rewritten_deps
        kind = st.get("kind")
        sid = st["id"]
        arm = st.get("arm")

        if kind in ("grasp_at", "place_at", "look_at") or "target_ref" in st or "align_held_center_to_m" in st:
            if kind != "observe" and arm not in valid_arms:
                raise ValueError("robot_action_stage_requires_arm")
            _validate_stage(st, profile, contract=resolved_contract)

        tref = st.get("target_ref") if isinstance(st.get("target_ref"), dict) else None
        if tref is not None:
            ref_id = str(tref.get("id") or "").strip()
            if ref_id in mutated_entities:
                raise ValueError(f"stale_target_ref_after_stage_mutation:{ref_id}")

        if kind == "move":
            st_out = dict(st)
            st_out.pop("preserve_held_yaw", None)
            if tref is not None:
                st_out.pop("target_ref", None)
                solved, meta = _resolve_target_ref_pose(
                    tref,
                    default_anchor="grasp_center",
                    arm=arm,
                    entities=entities,
                    surfaces=surfaces,
                    embodiment_spec=emb_spec,
                    profile=profile,
                )
                st_out.update(_pose_fields_from_solved(solved, profile))
                if isinstance(st_out.get("gripper_goal_normalized"), (int, float)) and float(st_out["gripper_goal_normalized"]) < 0.5:
                    mutated_entities.add(meta["entity_id"])
            elif "align_held_center_to_m" in st_out:
                target_pt = st_out.pop("align_held_center_to_m")
                preserve_yaw = bool(st.get("preserve_held_yaw", True))
                for k_pose in ("position_m", "quaternion_xyzw", "grasp_position_m", "angles_deg", "grasp_centre_m", "object_width_m", "fixed_jaw_yaw_deg"):
                    st_out.pop(k_pose, None)
                R_nom = _extract_stage_rot_matrix(st, arm)
                r_loc, q_pts = _default_r_local_for_arm(arm)
                placed = ergonomic_solve_coupled_place(
                    embodiment_spec=emb_spec,
                    target_point_m=target_pt,
                    surface_normal_world=(0.0, 0.0, 1.0),
                    nominal_rot_world_tcp=R_nom,
                    r_local_m=r_loc,
                    held_points_local_m=q_pts,
                    release_clearance_m=0.005,
                    preserve_held_yaw=preserve_yaw,
                    arm=arm,
                )
                st_out.update(_pose_fields_from_solved(placed, profile))
            expanded_stages.append(st_out)
            tail_id_by_stage[sid] = sid
            continue

        if kind == "grasp_at":
            hover_dz = float(st.get("hover_dz_m", 0.08))
            lift_dz = float(st.get("lift_dz_m", 0.08))
            close_goal = float(st.get("goal_normalized", 0.0))
            exempt_ids: set[str] = set()
            obj_center_pre = None
            contact_pt = None
            if tref is not None:
                solved, meta = _resolve_target_ref_pose(
                    tref,
                    default_anchor="grasp_center",
                    arm=arm,
                    entities=entities,
                    surfaces=surfaces,
                    embodiment_spec=emb_spec,
                    profile=profile,
                    object_width_override_m=st.get("object_width_m"),
                )
                descend_pose = _pose_fields_from_solved(solved, profile)
                contact_pt = np.asarray(meta["target_point_m"], dtype=np.float64)
                obj_center_pre = np.asarray(meta.get("object_centre_m") or meta["target_point_m"], dtype=np.float64)
                exempt_ids.update(_collect_parent_exempt_ids(meta["entity_id"]))
                mutated_entities.add(meta["entity_id"])
            elif "grasp_position_m" in st:
                gp = [float(v) for v in st["grasp_position_m"]]
                ang = [float(v) for v in (st.get("angles_deg") or [0.0, 0.0, 0.0])]
                descend_pose = {"grasp_position_m": gp, "angles_deg": ang}
                for ck in ("contact_region", "contact_depth_m"):
                    if ck in st:
                        descend_pose[ck] = st[ck]
                contact_pt = np.asarray(gp, dtype=np.float64)
                obj_center_pre = contact_pt.copy()
            elif "grasp_centre_m" in st:
                gc = [float(v) for v in st["grasp_centre_m"]]
                descend_pose = {
                    "grasp_centre_m": gc,
                    "object_width_m": float(st.get("object_width_m", 0.03)),
                }
                if "quaternion_xyzw" in st:
                    descend_pose["quaternion_xyzw"] = [float(v) for v in st["quaternion_xyzw"]]
                else:
                    descend_pose["fixed_jaw_yaw_deg"] = float(st.get("fixed_jaw_yaw_deg", 0.0))
                for ck in ("fixed_jaw_clearance_m", "grasp_depth_m"):
                    if ck in st:
                        descend_pose[ck] = st[ck]
                contact_pt = np.asarray(gc, dtype=np.float64)
                obj_center_pre = contact_pt.copy()
            else:
                pm = [float(v) for v in st["position_m"]]
                qm = [float(v) for v in (st.get("quaternion_xyzw") or [1.0, 0.0, 0.0, 0.0])]
                descend_pose = {"position_m": pm, "quaternion_xyzw": qm}
                contact_pt = np.asarray(pm, dtype=np.float64)
                obj_center_pre = contact_pt.copy()

            pose_key = "grasp_position_m" if "grasp_position_m" in descend_pose else ("grasp_centre_m" if "grasp_centre_m" in descend_pose else "position_m")
            end_xyz = np.asarray(descend_pose[pose_key], dtype=np.float64)
            start_xyz = cur_tcp_by_arm[arm][:3, 3]
            z_hover = _safe_transit_z_m(start_xyz, end_xyz, hover_dz, obstacle_rows, resolved_contract, exempt_ids)
            hover_pose = deepcopy(descend_pose)
            hover_pose[pose_key] = [float(end_xyz[0]), float(end_xyz[1]), float(z_hover)]

            sub_ids = [f"{sid}/hover", f"{sid}/descend", f"{sid}/close"] + ([f"{sid}/lift"] if lift_dz > 0.0 else [])
            _check_sub_ids(sub_ids)

            hover_st = {
                "id": f"{sid}/hover",
                "kind": "move",
                "arm": arm,
                **({"depends_on": st["depends_on"]} if "depends_on" in st else {}),
                **hover_pose,
                **({"gripper_goal_normalized": 1.0} if arm not in jaw_open_in_batch else {}),
                "tolerance_preset": st.get("tolerance_preset", "coarse" if "coarse" in profile.tolerance_presets else profile.default_tolerance_preset),
            }
            for mk in ("speed_scale", "speed_preset", "allow_jaw_symmetry", "allow_approach_tilt"):
                if mk in st:
                    hover_st[mk] = deepcopy(st[mk])

            merged_allow_contact = _merge_allow_contact_ids(exempt_ids, st.get("allow_contact_ids"))

            descend_st = {
                "id": f"{sid}/descend",
                "kind": "move",
                "arm": arm,
                "depends_on": [f"{sid}/hover"],
                **descend_pose,
            }
            for mk in (*_MOTION_PASS_KEYS, "allow_jaw_symmetry", "allow_approach_tilt"):
                if mk in st:
                    descend_st[mk] = deepcopy(st[mk])
            if merged_allow_contact:
                descend_st["allow_contact_ids"] = list(merged_allow_contact)

            close_st = {
                "id": f"{sid}/close",
                "kind": "gripper",
                "arm": arm,
                "depends_on": [f"{sid}/descend"],
                "goal_normalized": close_goal,
            }
            for gk in _GRIP_PASS_KEYS:
                if gk in st:
                    close_st[gk] = deepcopy(st[gk])

            expanded_stages.extend([hover_st, descend_st, close_st])
            last_sub = f"{sid}/close"
            if lift_dz > 0.0:
                lift_pose = deepcopy(descend_pose)
                lift_pose[pose_key] = [float(end_xyz[0]), float(end_xyz[1]), float(end_xyz[2] + lift_dz)]
                lift_st = {
                    "id": f"{sid}/lift",
                    "kind": "move",
                    "arm": arm,
                    "depends_on": [f"{sid}/close"],
                    **lift_pose,
                }
                for mk in ("speed_scale", "speed_preset", "tolerance_preset", "position_tolerance_m", "orientation_tolerance_rad"):
                    if mk in st:
                        lift_st[mk] = deepcopy(st[mk])
                if merged_allow_contact:
                    lift_st["allow_contact_ids"] = list(merged_allow_contact)
                expanded_stages.append(lift_st)
                last_sub = f"{sid}/lift"

            # Record rigid in-hand offset for downstream place_at / align_held_center_to_m in the same batch!
            R_grasp = _extract_stage_rot_matrix(descend_pose, arm)
            T_closed = np.eye(4, dtype=np.float64)
            T_closed[:3, :3] = R_grasp
            if "position_m" in descend_pose:
                T_closed[:3, 3] = np.asarray(descend_pose["position_m"], dtype=np.float64)
            else:
                ch = _chain_for_arm(emb_spec, arm)
                tb = ch.end_effector.tool_basis if (ch is not None and ch.end_effector is not None) else None
                a_loc = np.asarray(tb.approach_axis_local if tb is not None else (0.0, 0.0, 1.0), dtype=np.float64)
                off = float(tb.grasp_point_offset_m) if tb is not None else 0.0
                T_closed[:3, 3] = contact_pt - off * (R_grasp @ (a_loc / max(float(np.linalg.norm(a_loc)), 1e-12)))
            in_hand = ergonomic_compute_in_hand_offset(
                p_obj_pre_m=obj_center_pre,
                p_contact_pre_m=contact_pt,
                T_world_tcp_closed=T_closed,
                embodiment_spec=emb_spec,
                arm=arm,
                measured_aperture_m=descend_pose.get("object_width_m"),
            )
            held_by_arm[arm] = in_hand
            cur_tcp_by_arm[arm] = T_closed.copy()
            cur_tcp_by_arm[arm][2, 3] += lift_dz
            jaw_open_in_batch.discard(arm)
            tail_id_by_stage[sid] = last_sub
            continue

        if kind == "place_at":
            hover_dz = float(st.get("hover_dz_m", 0.08))
            retract_dz = float(st.get("lift_dz_m", 0.08))
            open_goal = float(st.get("goal_normalized", 1.0))
            rel_clear = float(st.get("release_clearance_m", 0.005))
            preserve_yaw = bool(st.get("preserve_held_yaw", True))
            exempt_ids = set()

            if tref is not None or "align_held_center_to_m" in st:
                if tref is not None:
                    _, meta = _resolve_target_ref_pose(
                        tref,
                        default_anchor="top_surface",
                        arm=arm,
                        entities=entities,
                        surfaces=surfaces,
                        embodiment_spec=emb_spec,
                        profile=profile,
                    )
                    target_pt = meta["target_point_m"]
                    surf_normal = meta.get("surface_normal_world") or [0.0, 0.0, 1.0]
                    exempt_ids.update(_collect_parent_exempt_ids(meta["entity_id"]))
                    mutated_entities.add(meta["entity_id"])
                else:
                    target_pt = [float(v) for v in st["align_held_center_to_m"]]
                    surf_normal = [0.0, 0.0, 1.0]
                R_nom = _extract_stage_rot_matrix(st, arm)
                r_loc, q_pts = _default_r_local_for_arm(arm)
                placed = ergonomic_solve_coupled_place(
                    embodiment_spec=emb_spec,
                    target_point_m=target_pt,
                    surface_normal_world=surf_normal,
                    nominal_rot_world_tcp=R_nom,
                    r_local_m=r_loc,
                    held_points_local_m=q_pts,
                    release_clearance_m=rel_clear,
                    preserve_held_yaw=preserve_yaw,
                    arm=arm,
                )
                lower_pose = _pose_fields_from_solved(placed, profile)
            elif "grasp_position_m" in st:
                lower_pose = {
                    "grasp_position_m": [float(v) for v in st["grasp_position_m"]],
                    "angles_deg": [float(v) for v in (st.get("angles_deg") or [0.0, 0.0, 0.0])],
                }
            elif "grasp_centre_m" in st:
                lower_pose = {
                    "grasp_centre_m": [float(v) for v in st["grasp_centre_m"]],
                    "object_width_m": float(st.get("object_width_m", 0.03)),
                    **(
                        {"quaternion_xyzw": [float(v) for v in st["quaternion_xyzw"]]}
                        if "quaternion_xyzw" in st
                        else {"fixed_jaw_yaw_deg": float(st.get("fixed_jaw_yaw_deg", 0.0))}
                    ),
                }
            else:
                lower_pose = {
                    "position_m": [float(v) for v in st["position_m"]],
                    "quaternion_xyzw": [float(v) for v in (st.get("quaternion_xyzw") or [1.0, 0.0, 0.0, 0.0])],
                }

            pose_key = "grasp_position_m" if "grasp_position_m" in lower_pose else ("grasp_centre_m" if "grasp_centre_m" in lower_pose else "position_m")
            end_xyz = np.asarray(lower_pose[pose_key], dtype=np.float64)
            start_xyz = cur_tcp_by_arm[arm][:3, 3]
            z_transit = _safe_transit_z_m(start_xyz, end_xyz, hover_dz, obstacle_rows, resolved_contract, exempt_ids)
            transit_pose = deepcopy(lower_pose)
            transit_pose[pose_key] = [float(end_xyz[0]), float(end_xyz[1]), float(z_transit)]

            sub_ids = [f"{sid}/transit", f"{sid}/lower", f"{sid}/open"] + ([f"{sid}/retract"] if retract_dz > 0.0 else [])
            _check_sub_ids(sub_ids)

            transit_st = {
                "id": f"{sid}/transit",
                "kind": "move",
                "arm": arm,
                **({"depends_on": st["depends_on"]} if "depends_on" in st else {}),
                **transit_pose,
                "tolerance_preset": st.get("tolerance_preset", "coarse" if "coarse" in profile.tolerance_presets else profile.default_tolerance_preset),
            }
            for mk in ("speed_scale", "speed_preset"):
                if mk in st:
                    transit_st[mk] = deepcopy(st[mk])

            merged_allow_contact = _merge_allow_contact_ids(exempt_ids, st.get("allow_contact_ids"))

            lower_st = {
                "id": f"{sid}/lower",
                "kind": "move",
                "arm": arm,
                "depends_on": [f"{sid}/transit"],
                **lower_pose,
            }
            for mk in _MOTION_PASS_KEYS:
                if mk in st:
                    lower_st[mk] = deepcopy(st[mk])
            if merged_allow_contact:
                lower_st["allow_contact_ids"] = list(merged_allow_contact)
            if "tolerance_preset" not in lower_st and "relaxed" in profile.tolerance_presets:
                lower_st["tolerance_preset"] = "relaxed"

            open_st = {
                "id": f"{sid}/open",
                "kind": "gripper",
                "arm": arm,
                "depends_on": [f"{sid}/lower"],
                "goal_normalized": open_goal,
            }
            for gk in ("gripper_speed_scale", "gripper_speed_preset", "checkpoint_after_gripper"):
                if gk in st:
                    open_st[gk] = deepcopy(st[gk])

            expanded_stages.extend([transit_st, lower_st, open_st])
            last_sub = f"{sid}/open"
            if retract_dz > 0.0:
                retract_pose = deepcopy(lower_pose)
                retract_pose[pose_key] = [float(end_xyz[0]), float(end_xyz[1]), float(end_xyz[2] + retract_dz)]
                retract_st = {
                    "id": f"{sid}/retract",
                    "kind": "move",
                    "arm": arm,
                    "depends_on": [f"{sid}/open"],
                    **retract_pose,
                }
                for mk in ("speed_scale", "speed_preset", "tolerance_preset"):
                    if mk in st:
                        retract_st[mk] = deepcopy(st[mk])
                if merged_allow_contact:
                    retract_st["allow_contact_ids"] = list(merged_allow_contact)
                expanded_stages.append(retract_st)
                last_sub = f"{sid}/retract"

            held_by_arm.pop(arm, None)
            jaw_open_in_batch.add(arm)
            tail_id_by_stage[sid] = last_sub
            continue

        if kind == "look_at":
            standoff = float(st.get("standoff_m", 0.18))
            if tref is not None:
                _, meta = _resolve_target_ref_pose(
                    tref,
                    default_anchor="grasp_center",
                    arm=arm,
                    entities=entities,
                    surfaces=surfaces,
                    embodiment_spec=emb_spec,
                    profile=profile,
                )
                p_star = meta["target_point_m"]
            else:
                p_star = [float(v) for v in st["position_m"]]
            look_inputs = wrist_look_at_inputs(harness, arm=arm, profile=profile, emb_spec=emb_spec,
                                               observation_id=args.get("observation_id"), camera_id=st.get("camera_id"))
            solved_look = ergonomic_solve_wrist_look_at(
                embodiment_spec=emb_spec,
                target_point_m=p_star,
                camera_mount=look_inputs["camera_mount"],
                standoff_m=standoff,
                seed_q_rad=look_inputs["seed_q_rad"],
                T_world_base=look_inputs["T_world_base"],
                arm=arm,
            )
            if not solved_look["ok"]:
                # Fail before motion with the achieved residuals instead of moving to a view that misses the target.
                raise ValueError(
                    f"look_at_unsolved:{sid}:camera={look_inputs['camera_id']},"
                    f"optical_axis_error_deg={solved_look['optical_axis_error_deg']:.1f},"
                    f"standoff_achieved_m={solved_look['standoff_achieved_m']:.3f},"
                    f"standoff_requested_m={solved_look['standoff_requested_m']:.3f},"
                    f"collision_free={solved_look['collision_free']},"
                    f"max_optical_axis_error_deg={solved_look['tolerances']['optical_axis_deg']:g},"
                    f"max_standoff_error_m={solved_look['tolerances']['standoff_m']:g}")
            look_pose = _pose_fields_from_solved(solved_look, profile)
            sub_ids = [f"{sid}/move", f"{sid}/observe"]
            _check_sub_ids(sub_ids)
            move_st = {
                "id": f"{sid}/move",
                "kind": "move",
                "arm": arm,
                **({"depends_on": st["depends_on"]} if "depends_on" in st else {}),
                **look_pose,
            }
            for mk in ("speed_scale", "speed_preset", "tolerance_preset", "position_tolerance_m", "orientation_tolerance_rad"):
                if mk in st:
                    move_st[mk] = deepcopy(st[mk])
            obs_st = {
                "id": f"{sid}/observe",
                "kind": "observe",
                "arm": arm,
                "depends_on": [f"{sid}/move"],
                "reason": str(st.get("reason") or "").strip() or "wrist_zoom",
            }
            expanded_stages.extend([move_st, obs_st])
            tail_id_by_stage[sid] = f"{sid}/observe"
            continue

        expanded_stages.append(st)
        tail_id_by_stage[sid] = sid

    out_args = dict(args)
    out_args["stages"] = expanded_stages
    return out_args


def compile_request(harness, args, *, obstacle_report=None):
    """Compile one robot_action preview/direct/reach request into a validated ``BatchAction``.

    ``obstacle_report`` (dict or None): receives what converting ``obstacle_object_ids`` rows into boxes skipped or
    resized (``scene_obstacles.obstacles_from_object_table``); the action is the same either way."""
    from ...robot.motion.batch_contract import validate_batch_action
    from .plan_continuation import resolve_continuation_args
    from .stage_defaults import apply_stage_defaults
    args, _ = resolve_continuation_args(harness, args)
    args = normalize_robot_action_args(args, harness)
    profile = embodiment_of(harness)  # the run's EmbodimentProfile
    resolved_contract = getattr(harness, 'resolved_contract', None)
    contract = robot_action_contract(profile, contract=resolved_contract)
    args = apply_stage_defaults(args, contract.stage_schemas)
    stages = args.get('stages')
    if not isinstance(stages, list) or not stages:
        raise ValueError('robot_action_requires_stages')
    has_compliance = 'compliance' in contract.tool['inputSchema']['properties']
    if 'compliance' in args:
        if not has_compliance:
            raise ValueError('unsupported_robot_action_batch_compliance')
        if not isinstance(args['compliance'], dict):
            raise ValueError('invalid_compliance_spec')
        from ...core.specs import TaskComplianceSpec
        from ...core.specs.run_contract import _to_jsonable as _spec_to_dict
        ctrl_mode = (
            resolved_contract.backend.controller.control_mode
            if resolved_contract is not None
            else 'cartesian_impedance'
        )
        batch_compliance_obj = TaskComplianceSpec.from_stage_tolerances(
            pos_tol_m=float(profile.default_tolerance.position_m),
            control_mode=ctrl_mode,
            explicit_compliance=args['compliance'],
        )
    else:
        batch_compliance_obj = None
    # Request deadline when the caller omits timeout_s (s): the embodiment's (X5 120, SO-101 deployment default).
    timeout_s = args.get('timeout_s', profile.default_action_timeout_s)
    original_ids = [stage.get('id') if isinstance(stage, dict) else None for stage in stages]
    if any(not isinstance(identifier, str) or not identifier for identifier in original_ids) or len(set(original_ids)) != len(original_ids):
        raise ValueError('batch_requires_unique_stage_ids')
    args = _expand_compile_time_stages(harness, args, profile, resolved_contract)
    stages = args['stages']
    original_ids = [stage.get('id') if isinstance(stage, dict) else None for stage in stages]
    validate_stage_continue_if_args(args)
    has_compliance_preset = 'compliance_preset' in contract.tool['inputSchema']['properties']
    if 'compliance_preset' in args:
        if not has_compliance_preset and not has_compliance:
            raise ValueError('unsupported_robot_action_batch_compliance')
        if not isinstance(args['compliance_preset'], str) or args['compliance_preset'] not in SCHEMA_COMPLIANCE_PRESETS:
            raise ValueError('invalid_compliance_preset')
    validate_tolerance_fields(args, profile=profile)
    validate_stall_guard_fields(args, profile=profile)
    if any(k in args for k in STAGE_CLEARANCE_FIELDS):
        batch_clearance = resolve_stage_clearance(
            {k: args[k] for k in STAGE_CLEARANCE_FIELDS if k in args},
            DEFAULT_CLEARANCE_HEIGHT_M,
        )
    else:
        batch_clearance = None
    chain_sym_by_arm: dict[str, bool] = {}
    if resolved_contract is not None:
        for ch in resolved_contract.embodiment.chains:
            ee = ch.end_effector
            tb_sym = ee.tool_basis.rotational_symmetry_order if ee is not None else 1
            chain_sym_by_arm[ch.chain_id] = tb_sym == 0 or (tb_sym >= 2 and tb_sym % 2 == 0)
    else:
        sym_order = getattr(getattr(profile, 'gripper', None), 'rotational_symmetry_order', 2 if 'grasp_angles' in profile.pose_inputs else 1)
        for a_id in profile.arms:
            chain_sym_by_arm[a_id] = sym_order == 0 or (sym_order >= 2 and sym_order % 2 == 0)
    move_has_jaw_sym_prop = 'allow_jaw_symmetry' in contract.stage_schemas['move']['properties']
    raw_default_stall = getattr(getattr(getattr(harness, 'config', None), 'features', None), 'default_stall_guard_preset', None)
    default_stall_preset = raw_default_stall if isinstance(raw_default_stall, str) else None
    arm_closed_in_batch: set[str] = set()
    cur_tcp_pos_by_arm: dict[str, list[float]] = {}
    end_pos_by_stage: dict[str, tuple[str, list[float]]] = {}
    output = []
    for stage in stages:
        common = {key: deepcopy(stage[key]) for key in ('id', 'arm', 'kind', 'depends_on') if key in stage}
        fields = {key: value for key,value in stage.items() if key not in common}
        kind, arm = common.get('kind'), common.get('arm')
        stage_for_validation = (
            {k: v for k, v in stage.items() if k != 'allow_contact_ids'}
            if (kind == 'move' and isinstance(stage, dict) and 'allow_contact_ids' in stage)
            else stage
        )
        if kind == 'observe':
            if set(fields) != {'reason'}:
                raise ValueError('observe_requires_only_reason')
            if not isinstance(fields['reason'], str) or not fields['reason'].strip():
                raise ValueError('batch_observe_requires_reason')
            _validate_stage(stage_for_validation, profile, contract=resolved_contract)
            output.append(dict(common, reason=fields['reason']))
            continue
        if arm not in capability_arms(getattr(harness, 'capabilities', None), profile):
            raise ValueError('robot_action_stage_requires_arm')
        if kind not in ('move', 'gripper'):
            raise ValueError('unsupported_robot_action_stage_fields')
        stage_allow_contact = fields.pop('allow_contact_ids', None) if kind == 'move' else None
        normalized_allow_contact = _merge_allow_contact_ids(stage_allow_contact) if stage_allow_contact is not None else []
        allow_contact_field = {'allow_contact_ids': normalized_allow_contact} if normalized_allow_contact else {}
        allowed = set(contract.stage_schemas[kind]['properties']) - set(contract.stage_common) - {'kind'}
        if set(fields)-allowed:
            raise ValueError('unsupported_robot_action_stage_fields')
        stage_reason = fields.pop('reason', None)
        if stage_reason is not None and not isinstance(stage_reason, str):
            _validate_stage(stage_for_validation, profile, contract=resolved_contract)
            raise ValueError('invalid_stage_reason')
        fields.pop(CONTINUE_IF_FIELD, None)
        stage_continue_if = extract_compiled_stage_continue_if(stage, stage_kind=kind)
        continue_if_field = {CONTINUE_IF_FIELD: stage_continue_if} if stage_continue_if is not None else {}
        if 'allow_jaw_symmetry' in args and not isinstance(args['allow_jaw_symmetry'], bool):
            raise ValueError('invalid_allow_jaw_symmetry')
        if 'allow_approach_tilt' in args and not isinstance(args['allow_approach_tilt'], bool):
            raise ValueError('invalid_allow_approach_tilt')
        jaw_after = kind == 'move' and 'gripper_goal_normalized' in fields and 'gripper_motion' not in fields
        checkpoint_after_gripper = fields.pop('checkpoint_after_gripper', None)
        if checkpoint_after_gripper is not None:
            if not isinstance(checkpoint_after_gripper, bool):
                raise ValueError('invalid_checkpoint_after_gripper')
            if kind == 'move' and not jaw_after and 'gripper_goal_normalized' not in fields:
                _validate_stage(stage_for_validation, profile, contract=resolved_contract)
                raise ValueError('checkpoint_after_gripper_requires_gripper_event')
        allow_jaw_symmetry = fields.pop('allow_jaw_symmetry', None)
        if allow_jaw_symmetry is not None:
            if kind != 'move' or not isinstance(allow_jaw_symmetry, bool):
                _validate_stage(stage_for_validation, profile, contract=resolved_contract)
                raise ValueError('invalid_allow_jaw_symmetry')
        elif kind == 'move' and 'allow_jaw_symmetry' in args:
            allow_jaw_symmetry = args['allow_jaw_symmetry']
        allow_approach_tilt = fields.pop('allow_approach_tilt', None)
        if allow_approach_tilt is not None:
            if kind != 'move' or not isinstance(allow_approach_tilt, bool):
                _validate_stage(stage_for_validation, profile, contract=resolved_contract)
                raise ValueError('invalid_allow_approach_tilt')
        elif kind == 'move' and 'allow_approach_tilt' in args:
            allow_approach_tilt = args['allow_approach_tilt']
        sym_field = {'allow_jaw_symmetry': allow_jaw_symmetry} if allow_jaw_symmetry is not None else {}
        tilt_field = {'allow_approach_tilt': allow_approach_tilt} if allow_approach_tilt is not None else {}
        raw_stage_carry_slip = {k: fields.pop(k) for k in CARRY_SLIP_GUARD_FIELDS if k in fields}
        grip_guard_fields = {k: fields.pop(k) for k in GRIP_GUARD_FIELDS if k in fields}
        has_closing_jaw_on_stage = (
            (kind == 'gripper' and isinstance(fields.get('goal_normalized'), (int, float)) and float(fields['goal_normalized']) < CLOSING_JAW_GOAL_BELOW)
            or (kind == 'move' and isinstance(fields.get('gripper_goal_normalized'), (int, float)) and float(fields['gripper_goal_normalized']) < CLOSING_JAW_GOAL_BELOW)
        )
        if kind == 'move' and raw_stage_carry_slip.get('carry_slip_guard') is True and not has_closing_jaw_on_stage:
            # Permissive auto-bind (§1.2.4): bind move-stage carry_slip_guard to the arm's prior closing jaw stage or active held grasp.
            default_guard_patch = {}
            if not any(k in grip_guard_fields for k in ('min_aperture_m', 'grip_guard_preset')) and not any(
                k in args for k in ('min_aperture_m', 'grip_guard_preset')
            ):
                if profile.gripper.empty_close_aperture_m is not None and 'non_empty' in profile.gripper.preset_margins_m:
                    default_guard_patch['grip_guard_preset'] = 'non_empty'
                else:
                    default_guard_patch['min_aperture_m'] = min(0.0015, float(profile.gripper.full_open_aperture_m) * 0.5)
            prior_closing_stage = None
            for prev_st in reversed(output):
                if isinstance(prev_st, dict) and prev_st.get('arm') == arm and prev_st.get('kind') in ('gripper', 'move'):
                    prev_goal = jaw_goal(prev_st.get('action'))
                    if prev_goal is not None:
                        if prev_goal < CLOSING_JAW_GOAL_BELOW:
                            prior_closing_stage = prev_st
                        break
            if prior_closing_stage is not None:
                prior_closing_stage['carry_slip_guard'] = True
                prior_closing_stage['carry_slip_scope'] = str(raw_stage_carry_slip.get('carry_slip_scope') or 'until_release')
                if 'slip_consecutive_steps' in raw_stage_carry_slip:
                    prior_closing_stage['slip_consecutive_steps'] = raw_stage_carry_slip['slip_consecutive_steps']
                for gk, gv in (*default_guard_patch.items(), *grip_guard_fields.items()):
                    prior_closing_stage.setdefault(gk, gv)
                validate_grip_guard_fields(
                    {k: prior_closing_stage[k] for k in (*GRIP_GUARD_FIELDS, *CARRY_SLIP_GUARD_FIELDS) if k in prior_closing_stage},
                    profile=profile,
                )
                grip_guard_fields = {}
            else:
                args = dict(args)
                args['carry_slip_guard'] = True
                args.setdefault('carry_slip_scope', str(raw_stage_carry_slip.get('carry_slip_scope') or 'until_release'))
                if 'slip_consecutive_steps' in raw_stage_carry_slip:
                    args.setdefault('slip_consecutive_steps', raw_stage_carry_slip['slip_consecutive_steps'])
                for gk, gv in (*default_guard_patch.items(), *grip_guard_fields.items()):
                    args.setdefault(gk, gv)
                grip_guard_fields = {}
        else:
            if grip_guard_fields:
                validate_grip_guard_fields(grip_guard_fields, profile=profile)
            grip_guard_fields.update(raw_stage_carry_slip)
        if GRIP_SQUEEZE_FIELD in fields:
            # Holding squeeze of this jaw command (rad of the jaw joint); travels with the stage that commands the jaw.
            validate_grip_squeeze(fields, profile=profile)
            grip_guard_fields[GRIP_SQUEEZE_FIELD] = fields.pop(GRIP_SQUEEZE_FIELD)
        joint_travel_fields = {k: fields.pop(k) for k in JOINT_TRAVEL_FIELDS if k in fields}
        if joint_travel_fields:
            extract_joint_travel_options(joint_travel_fields)
        stage_tol_fields = {key: fields.pop(key) for key in TOLERANCE_FIELDS if key in fields}
        stage_compliance_raw = fields.pop('compliance', None)
        stage_compliance_preset = fields.pop('compliance_preset', None)
        stage_guard_fields = {key: fields.pop(key) for key in STALL_GUARD_FIELDS if key in fields}
        stage_correction_fields = {key: fields.pop(key) for key in ARRIVAL_CORRECTION_FIELDS if key in fields}
        stage_clearance_fields = {key: fields.pop(key) for key in STAGE_CLEARANCE_FIELDS if key in fields}
        resolved_compliance = None
        pending_comp_preset = None
        if kind == 'move':
            resolved_tol = resolve_stage_tolerance(stage_tol_fields, args, profile=profile)
            resolved_guard = resolve_stall_guard(
                stage_guard_fields, args, profile=profile, default_preset=default_stall_preset,
            )
            eff_comp_preset = stage_compliance_preset if stage_compliance_preset is not None else args.get('compliance_preset')
            eff_comp_raw = stage_compliance_raw if stage_compliance_raw is not None else args.get('compliance')
            if eff_comp_preset is not None and eff_comp_raw is None:
                if not isinstance(eff_comp_preset, str) or eff_comp_preset not in SCHEMA_COMPLIANCE_PRESETS:
                    _validate_stage(stage_for_validation, profile, contract=resolved_contract)
                    raise ValueError('invalid_compliance_preset')
                if eff_comp_preset != 'none':
                    pending_comp_preset = eff_comp_preset
            if eff_comp_raw is not None:
                if not isinstance(eff_comp_raw, dict):
                    _validate_stage(stage_for_validation, profile, contract=resolved_contract)
                    raise ValueError('invalid_compliance_spec')
                from ...core.specs import TaskComplianceSpec
                from ...core.specs.run_contract import _to_jsonable as _spec_to_dict
                ctrl_mode = (
                    resolved_contract.backend.controller.control_mode
                    if resolved_contract is not None
                    else 'cartesian_impedance'
                )
                resolved_compliance = TaskComplianceSpec.from_stage_tolerances(
                    pos_tol_m=float(resolved_tol['position_tolerance_m']),
                    max_upward_dz_m=float(resolved_tol.get('max_upward_dz_m') or 0.0),
                    max_downward_dz_m=float(resolved_tol.get('max_downward_dz_m') or 0.0),
                    stall_guard_preset=str(resolved_guard['stall_guard_preset']),
                    control_mode=ctrl_mode,
                    explicit_compliance=eff_comp_raw,
                )
            resolved_clearance = None
            if stage_clearance_fields or batch_clearance is not None:
                resolved_clearance = resolve_stage_clearance(
                    dict(stage_clearance_fields),
                    DEFAULT_CLEARANCE_HEIGHT_M if batch_clearance is None else batch_clearance,
                )
        jaw = {}
        if jaw_after:
            jaw = {key: fields.pop(key) for key in ('gripper_speed_scale', 'gripper_speed_preset') if key in fields}
            jaw['goal_normalized'] = fields.pop('gripper_goal_normalized')
        grasp = 'grasp_position_m' in fields or 'angles_deg' in fields
        if kind == 'move' and (grasp and ('position_m' in fields or 'quaternion_xyzw' in fields)):
            raise ValueError('batch_move_requires_one_pose_convention')
        if allow_jaw_symmetry is None and kind == 'move' and move_has_jaw_sym_prop and chain_sym_by_arm.get(arm, False):
            if grasp and 'grasp_angles' in profile.pose_inputs:
                allow_jaw_symmetry = True
            elif ('position_m' in fields or 'quaternion_xyzw' in fields) and arm not in arm_closed_in_batch:
                allow_jaw_symmetry = True
        sym_field = {'allow_jaw_symmetry': allow_jaw_symmetry} if allow_jaw_symmetry is not None else {}
        name = ('grasp' if grasp else 'move') if kind == 'move' else 'gripper'
        try:
            own = compile_action(getattr(harness, "robot", None), name,
                dict(fields, arm=arm, observation_id=args['observation_id'], timeout_s=timeout_s), harness.identity, harness.capabilities)
        except KeyError:
            # Missing public pose/goal fields must be input errors, while valid
            # stages still retain unrelated caller/runtime KeyError behavior.
            _validate_stage(stage_for_validation, profile, contract=resolved_contract)
            raise
        own = resolve_action_speed(own, harness.config.features.default_motion_speed_scale, profile=profile)
        if kind == 'move':
            # Chain move endpoints per arm so compliance_preset computes dp_m against the prior stage target, not pre-batch TCP.
            prior_pos = None
            for dep_id in common.get('depends_on') or ():
                dep_entry = end_pos_by_stage.get(dep_id)
                if dep_entry is not None and dep_entry[0] == arm:
                    prior_pos = dep_entry[1]
            if prior_pos is None:
                prior_pos = cur_tcp_pos_by_arm.get(arm)
            end_pos = None
            wps = ((own.get('path') or {}).get('waypoints')) if isinstance(own.get('path'), dict) else None
            if isinstance(wps, list) and wps and isinstance(wps[-1], dict):
                wp = wps[-1].get(arm)
                if isinstance(wp, dict) and isinstance(wp.get('position_m'), (list, tuple)) and len(wp['position_m']) == 3:
                    end_pos = [float(wp['position_m'][i]) for i in range(3)]
            if end_pos is None:
                tgt_raw = fields.get('grasp_position_m') or fields.get('grasp_centre_m') or fields.get('position_m')
                if isinstance(tgt_raw, (list, tuple)) and len(tgt_raw) == 3:
                    end_pos = [float(tgt_raw[i]) for i in range(3)]
            if pending_comp_preset is not None:
                from ...core.specs.run_contract import _to_jsonable as _spec_to_dict
                if prior_pos is None:
                    prior_pos = [float(v) for v in _current_arm_tcp_pose_matrix(harness, arm, profile)[:3, 3]]
                dp_m = (
                    [float(end_pos[i]) - float(prior_pos[i]) for i in range(3)]
                    if end_pos is not None
                    else None
                )
                var_stiff = (
                    bool(resolved_contract.backend.controller.supports_variable_stiffness)
                    if resolved_contract is not None
                    else True
                )
                resolved_compliance = ergonomic_resolve_compliance_preset(
                    pending_comp_preset,
                    delta_pos_m=dp_m,
                    support_normal_world=(0.0, 0.0, 1.0),
                    ee_approach_world=(0.0, 0.0, -1.0),
                    supports_variable_stiffness=var_stiff,
                    max_position_tolerance_m=float(profile.max_position_tolerance_m),
                )
            if end_pos is not None:
                cur_tcp_pos_by_arm[arm] = end_pos
                end_pos_by_stage[common['id']] = (arm, end_pos)
            own['path'].update(resolved_tol, stall_guard_preset=resolved_guard['stall_guard_preset'])
            if resolved_compliance is not None:
                own['path']['compliance'] = _spec_to_dict(resolved_compliance)
            if resolved_guard['max_tracking_divergence_m'] is not None:
                own['path']['max_tracking_divergence_m'] = resolved_guard['max_tracking_divergence_m']
            # Arrival-correction bounds (arrival_correction tag): only what the stage or the batch sets.
            own['path'].update(resolve_arrival_correction(stage_correction_fields, args, profile=profile))
            if resolved_clearance is not None:
                own['path']['clearance_height_m'] = resolved_clearance
        chk_field = {'checkpoint_after_gripper': checkpoint_after_gripper} if checkpoint_after_gripper is not None else {}
        if jaw_after:
            internal = common['id']+'/motion'
            if internal in original_ids:
                raise ValueError('batch_generated_stage_id_conflict')
            jaw_action = compile_action(getattr(harness, "robot", None), 'gripper', dict(jaw, arm=arm,
                observation_id=args['observation_id'], timeout_s=timeout_s), harness.identity, harness.capabilities)
            jaw_action = resolve_action_speed(jaw_action, harness.config.features.default_motion_speed_scale,
                                              profile=profile)
            _validate_stage(stage_for_validation, profile, contract=resolved_contract)
            output.append(dict(common, id=internal, action=own, **sym_field, **tilt_field, **joint_travel_fields, **allow_contact_field))
            output.append(dict(id=common['id'], arm=arm, kind='gripper', depends_on=[internal],
                action=jaw_action, **chk_field, **grip_guard_fields, **continue_if_field))
            jg_val = jaw_goal(jaw_action)
            if jg_val is not None:
                if jg_val < 0.5:
                    arm_closed_in_batch.add(arm)
                else:
                    arm_closed_in_batch.discard(arm)
        else:
            _validate_stage(stage_for_validation, profile, contract=resolved_contract)
            output.append(dict(common, action=own, **chk_field, **sym_field, **tilt_field, **grip_guard_fields, **joint_travel_fields, **allow_contact_field, **continue_if_field))
            jg_val = jaw_goal(own)
            if jg_val is not None:
                if jg_val < 0.5:
                    arm_closed_in_batch.add(arm)
                else:
                    arm_closed_in_batch.discard(arm)
    action = dict(schema_version='0.1', **harness.identity, world_kind='observed', type='BatchAction',
        action_id=args.get('action_id') or _next(harness, 'action'), based_on_observation_id=args['observation_id'],
        mode='absolute', frame_id=harness.capabilities['frame_id'], tcp_config_id=harness.capabilities['tcp_config_id'],
        limits_profile=harness.capabilities.get('limits_profile', 'simulation-slow-v1'),
        timeout_s=timeout_s, stages=output)
    if 'checkpoint_after_gripper' in args:
        if not isinstance(args['checkpoint_after_gripper'], bool):
            raise ValueError('invalid_checkpoint_after_gripper')
        action['checkpoint_after_gripper'] = args['checkpoint_after_gripper']
    if 'allow_jaw_symmetry' in args:
        if not isinstance(args['allow_jaw_symmetry'], bool):
            raise ValueError('invalid_allow_jaw_symmetry')
        action['allow_jaw_symmetry'] = args['allow_jaw_symmetry']
    if 'allow_approach_tilt' in args:
        if not isinstance(args['allow_approach_tilt'], bool):
            raise ValueError('invalid_allow_approach_tilt')
        action['allow_approach_tilt'] = args['allow_approach_tilt']
    if 'image_delivery' in args:
        if args['image_delivery'] not in IMAGE_DELIVERY_MODES:
            raise ValueError('invalid_image_delivery')
        action['image_delivery'] = args['image_delivery']
    for key in (*TOLERANCE_FIELDS, *STALL_GUARD_FIELDS, *GRIP_GUARD_FIELDS, *CARRY_SLIP_GUARD_FIELDS, *JOINT_TRAVEL_FIELDS):
        if key in args:
            action[key] = args[key]
    if any(k in action for k in GRIP_GUARD_FIELDS):
        validate_grip_guard_fields({k: action[k] for k in GRIP_GUARD_FIELDS if k in action}, profile=profile)
    validate_batch_carry_slip_guard(action, profile=profile)
    if 'visual_guard' in args and args['visual_guard'] is not None:
        from .visual_guard import validate_visual_guard
        action['visual_guard'] = validate_visual_guard(args['visual_guard'])
    from .obstacle_registry import merge_and_persist_obstacles
    args = merge_and_persist_obstacles(
        harness,
        args,
        output,
        report=obstacle_report,
    )
    proxy_fields = ('obstacles','held_objects','contact_entity_id','initial_contact','placement_contact')
    proxies = {key:deepcopy(args[key]) for key in proxy_fields if key in args}
    if 'held_object' in args:
        if 'held_objects' in args:
            raise ValueError('choose_held_object_or_held_objects')
        box=deepcopy(args['held_object']); arm=box.pop('arm',None)
        owners={stage['arm'] for stage in output if stage['kind']!='observe'}
        if arm is None:
            if len(owners)!=1:
                raise ValueError('dual_batch_held_object_requires_arm')
            arm=next(iter(owners))
        proxies['held_objects']={arm:box}
    if proxies:
        from ...robot.motion.batch_geometry import validate_proxies
        action['review_proxies']=validate_proxies(proxies)
    validate_batch_action(action, harness.capabilities, profile=profile)
    if not uses_arx_actions(harness.capabilities):
        try:
            validate_backend_action(harness.robot, action, harness.capabilities)
        except ValueError as exc:
            if has_compliance and str(exc).startswith('unsupported_capability: compliance'):
                stripped = deepcopy(action)
                for st in stripped.get('stages') or ():
                    if isinstance(st, dict) and isinstance(st.get('action'), dict) and isinstance(st['action'].get('path'), dict):
                        st['action']['path'].pop('compliance', None)
                validate_backend_action(harness.robot, stripped, harness.capabilities)
            else:
                raise
    return action


def _summarize_effective_tolerances(harness, action, raw=None):
    """提取每个 move 阶段经编译解析后的透明有效容差与停滞门禁配置（与 batch_motion 执行期一致）。"""
    profile = embodiment_of(harness)
    valid_arms = capability_arms(getattr(harness, 'capabilities', None) if harness is not None else None, profile)
    stages = (action or {}).get('stages') or []
    raw_costs = (raw or {}).get('stage_costs') if isinstance(raw, dict) else None
    summary = {}
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        arm = stage.get('arm')
        kind = stage.get('kind')
        if kind != 'move' or arm not in valid_arms:
            continue
        user_id = str(stage['id']).removesuffix('/motion')
        raw_tol = (
            (raw_costs.get(stage['id']) or {}).get('effective_tolerances')
            if isinstance(raw_costs, dict)
            else None
        )
        if isinstance(raw_tol, dict):
            summary[user_id] = deepcopy(raw_tol)
            continue
        own = stage.get('action') or {}
        path = own.get('path') if isinstance(own.get('path'), dict) else {}
        stage_tol_spec = (
            {k: path[k] for k in TOLERANCE_FIELDS if k in path}
            | {k: stage[k] for k in TOLERANCE_FIELDS if k in stage}
        )
        stage_guard_spec = (
            {k: path[k] for k in STALL_GUARD_FIELDS if k in path}
            | {k: stage[k] for k in STALL_GUARD_FIELDS if k in stage}
        )
        raw_default_stall = getattr(getattr(getattr(harness, 'config', None), 'features', None), 'default_stall_guard_preset', None)
        default_stall_preset = raw_default_stall if isinstance(raw_default_stall, str) else None
        resolved_tol = resolve_stage_tolerance(stage_tol_spec, action, profile=profile)
        resolved_guard = resolve_stall_guard(stage_guard_spec, action, profile=profile, default_preset=default_stall_preset)
        pos_tol = float(resolved_tol['position_tolerance_m'])
        ori_tol = float(resolved_tol['orientation_tolerance_rad'])
        preset = str(resolved_tol['tolerance_preset'])
        stall_preset = str(resolved_guard['stall_guard_preset'])
        if resolved_tol.get('max_upward_dz_m') is not None:
            raw_up = float(resolved_tol['max_upward_dz_m'])
            eff_dz = raw_up if raw_up > 0.0 else 0.0
        elif stall_preset == 'contact_stop' and 'max_upward_dz' in profile.supports and profile.clock == 'simulated_steps':
            eff_dz = max(pos_tol, 0.040)
        else:
            eff_dz = 0.0
        entry = dict(
            tolerance_preset=preset,
            position_tolerance_m=round(pos_tol, 5),
            orientation_tolerance_rad=round(ori_tol, 5),
            max_upward_dz_m=round(eff_dz, 5),
            stall_guard_preset=stall_preset,
        )
        if resolved_tol.get('max_downward_dz_m') is not None:
            raw_down = float(resolved_tol['max_downward_dz_m'])
            entry['max_downward_dz_m'] = round(raw_down if raw_down > 0.0 else 0.0, 5)
        if isinstance(path.get('compliance'), dict):
            entry['compliance'] = deepcopy(path['compliance'])
        if resolved_guard['max_tracking_divergence_m'] is not None:
            entry['max_tracking_divergence_m'] = round(float(resolved_guard['max_tracking_divergence_m']), 5)
        summary[user_id] = entry
    return summary


def _sample_ee_pos_m(arm_sample, tcp=None):
    if not isinstance(arm_sample, dict):
        return None
    keys = (*( (f'{tcp}_pose',) if tcp else () ), 'measured_ee_pose', 'ee_pose')
    for key in keys:
        pose = arm_sample.get(key)
        if isinstance(pose, dict) and isinstance(pose.get('position_m'), list) and len(pose['position_m']) == 3:
            return [round(float(v), 4) for v in pose['position_m']]
    return None


def _summarize_candidate_trajectory(trajectory, action, raw, *, profile=None):
    """提取零图像 preflight / preview 所需的紧凑数值关节与末端轨迹摘要。"""
    eff_profile = profile if profile is not None else embodiment_or_default(None)
    arms_order = eff_profile.arms
    tcp = eff_profile.tcp_link
    samples = trajectory.get('samples') if isinstance(trajectory, dict) and isinstance(trajectory.get('samples'), list) else []
    stages = (action or {}).get('stages') or []
    active_arms = [
        arm for arm in arms_order
        if any(isinstance(s, dict) and s.get('arm') == arm for s in stages)
    ]
    arm_costs = raw.get('arm_costs') if isinstance(raw, dict) and isinstance(raw.get('arm_costs'), dict) else {}
    arms_summary = {}
    for arm in active_arms:
        info = {}
        if samples:
            first_arm = (samples[0].get('arms') or {}).get(arm) or {}
            mid_arm = (samples[len(samples) // 2].get('arms') or {}).get(arm) or {}
            last_arm = (samples[-1].get('arms') or {}).get(arm) or {}
            if isinstance(first_arm.get('q_rad'), list):
                info['start_q_rad'] = [round(float(v), 4) for v in first_arm['q_rad']]
            if isinstance(last_arm.get('q_rad'), list):
                info['end_q_rad'] = [round(float(v), 4) for v in last_arm['q_rad']]
            start_pos = _sample_ee_pos_m(first_arm, tcp)
            mid_pos = _sample_ee_pos_m(mid_arm, tcp)
            end_pos = _sample_ee_pos_m(last_arm, tcp)
            if start_pos is not None:
                info[f'start_{tcp}_position_m'] = start_pos
            if mid_pos is not None and len(samples) > 2:
                info[f'mid_{tcp}_position_m'] = mid_pos
            if end_pos is not None:
                info[f'end_{tcp}_position_m'] = end_pos
            for prefix, src in (('start_jaw_goal_normalized', first_arm), ('end_jaw_goal_normalized', last_arm)):
                jaw_val = src.get('jaw_goal_normalized', src.get('jaw_command_normalized'))
                if isinstance(jaw_val, (int, float)):
                    info[prefix] = round(float(jaw_val), 4)
        cost = arm_costs.get(arm)
        if isinstance(cost, dict):
            if isinstance(cost.get('sum_joint_travel_rad'), (int, float)):
                info['sum_joint_travel_rad'] = round(float(cost['sum_joint_travel_rad']), 4)
            if isinstance(cost.get('joint_travel_rad'), list):
                info['joint_travel_rad'] = [round(float(v), 4) for v in cost['joint_travel_rad']]
        arms_summary[arm] = info

    stage_costs = raw.get('stage_costs') if isinstance(raw, dict) and isinstance(raw.get('stage_costs'), dict) else {}
    stage_entries = {}
    for st in stages:
        if not isinstance(st, dict) or not isinstance(st.get('id'), str):
            continue
        raw_id = st['id']
        user_id = raw_id.removesuffix('/motion')
        entry = stage_entries.setdefault(user_id, dict(arm=st.get('arm'), kind=st.get('kind'), native_steps=0))
        if raw_id.endswith('/motion'):
            entry['kind'] = 'move'
        sc = stage_costs.get(raw_id)
        if isinstance(sc, dict):
            if isinstance(sc.get('native_steps'), int):
                entry['native_steps'] += sc['native_steps']
            if isinstance(sc.get('planned_ik_residual_m'), (int, float)):
                entry['planned_ik_residual_m'] = round(float(sc['planned_ik_residual_m']), 5)
            if sc.get('jaw_symmetry_resolved') and isinstance(sc.get('resolved_angles_deg'), list):
                entry['jaw_symmetry_resolved'] = True
                entry['resolved_angles_deg'] = [round(float(v), 2) for v in sc['resolved_angles_deg']]
            if sc.get('approach_tilt_resolved'):
                entry['approach_tilt_resolved'] = True
                if isinstance(sc.get('resolved_angles_deg'), list):
                    entry['resolved_angles_deg'] = [round(float(v), 2) for v in sc['resolved_angles_deg']]
        own = st.get('action') or {}
        gp = own.get('input_grasp_pose')
        if isinstance(gp, dict) and st.get('arm') in gp:
            gp = gp[st['arm']]
        if isinstance(gp, dict) and isinstance(gp.get('position_m'), list) and isinstance(gp.get('angles_deg'), list):
            entry['target_grasp_position_m'] = [round(float(v), 4) for v in gp['position_m']]
            entry['target_angles_deg'] = [round(float(v), 2) for v in gp['angles_deg']]
        else:
            wps = ((own.get('path') or {}).get('waypoints')) if isinstance(own.get('path'), dict) else None
            if isinstance(wps, list) and wps and isinstance(wps[-1], dict):
                wp = wps[-1].get(st.get('arm'))
                if isinstance(wp, dict) and isinstance(wp.get('position_m'), list):
                    entry[f'target_{tcp}_position_m'] = [round(float(v), 4) for v in wp['position_m']]
        evs = own.get('gripper_events') or []
        if evs and isinstance(evs[-1].get('goal_normalized'), (int, float)):
            entry['jaw_goal_normalized'] = round(float(evs[-1]['goal_normalized']), 4)

    result = dict(
        total_samples=len(samples),
        planned_native_steps=raw.get('planned_native_steps', max(0, len(samples) - 1) if samples else 0),
        active_arms=active_arms,
        arms=arms_summary,
        stages=stage_entries,
    )
    if isinstance(raw.get('nominal_sim_time_s'), (int, float)):
        result['nominal_sim_time_s'] = round(float(raw['nominal_sim_time_s']), 4)
    return result


def _closed_jaw_before_grasp_arms(args, harness):
    """检测批次中是否存在未先开爪便直接指令闭爪抓取（goal_normalized <= 0.2）的已闭爪机械臂。"""
    if not (isinstance(args, dict) and isinstance(args.get('stages'), list) and harness is not None):
        return []
    profile = embodiment_of(harness)
    gripper = profile.gripper
    if gripper.empty_close_aperture_m is None:
        return []
    from ...core.config import motion_thresholds
    from ...robot.motion.grip_guard import _extract_jaw
    closed_thresh_m = gripper.empty_close_aperture_m + float(
        motion_thresholds(harness).get('grip_holding_threshold_mm', 3.0)) / 1000.0
    obs = getattr(harness, 'latest', None) or {}
    live_state = getattr(harness, 'robot_state', None)
    if not isinstance(obs, dict):
        return []
    valid_arms = capability_arms(getattr(harness, 'capabilities', None), profile)
    grip_facts = obs.get('grip_facts') if isinstance(obs.get('grip_facts'), dict) else {}
    r_state = obs.get('robot_state') if isinstance(obs.get('robot_state'), dict) else {}
    grip_pos = r_state.get('gripper_positions') if isinstance(r_state.get('gripper_positions'), dict) else {}
    opened_in_batch = set()
    flagged = []
    for st in args['stages']:
        if not isinstance(st, dict):
            continue
        arm = st.get('arm')
        if arm not in valid_arms:
            continue
        goal = st.get('goal_normalized') if st.get('kind') == 'gripper' else st.get('gripper_goal_normalized')
        if isinstance(goal, (int, float)):
            if float(goal) >= 0.5:
                opened_in_batch.add(arm)
            elif float(goal) <= 0.2 and arm not in opened_in_batch and arm not in flagged:
                arm_gf = grip_facts.get(arm)
                ap = arm_gf.get('measured_aperture_m') if isinstance(arm_gf, dict) else None
                if ap is None:
                    ap = grip_pos.get(arm)
                if ap is None and isinstance(live_state, dict):
                    jaw = _extract_jaw(live_state, arm)
                    ap = None if jaw is None else float(jaw) * gripper.full_open_aperture_m
                if isinstance(ap, (int, float)) and float(ap) < closed_thresh_m:
                    flagged.append(arm)
    return flagged


def _is_blocking_geometry_risk(item):
    """仅将未声明接触的显式场景障碍碰撞（scene_proxy_intersection）判定为硬阻断风险。"""
    return (
        isinstance(item, dict)
        and item.get('kind') == 'scene_proxy_intersection'
        and not item.get('contact_declaration')
    )


def _extract_measured_support_z_m(harness, observation_id=None) -> float | None:
    """仅从当前观测已缓存的公开 3D 感知结果 (`WorldObservation3D`) 中提取实测支撑台面高度 `table_z_m`（无缓存时返回 `None`，绝不注入硬编码默认高度）。"""
    from ...perception.world_model import get_world_observation
    wobs = get_world_observation(harness, observation_id)
    if wobs is not None:
        # 保持与 scene3d.table_z 优先、其次行实测 bottom_z 中位数的严格语义一致
        if wobs.cloud_table_z_m is not None:
            return float(wobs.cloud_table_z_m)
        table_bzs = sorted(
            float(r.bottom_z)
            for r in wobs.rows
            if r.support == 'table' and r.bottom_z is not None and math.isfinite(r.bottom_z)
        )
        if table_bzs:
            return table_bzs[len(table_bzs) // 2]
        if wobs.table_z_m is not None:
            return float(wobs.table_z_m)
    from ...perception.external.obs3d import OBS3D_MEMO_SLOT
    memo = slot_peek(harness, OBS3D_MEMO_SLOT, None, legacy_attr='_obs3d_memo')
    if not (isinstance(memo, tuple) and len(memo) == 2 and isinstance(memo[1], dict)):
        return None
    memo_obs_id, payload = memo
    if observation_id and memo_obs_id and str(memo_obs_id) != str(observation_id):
        return None
    s3_entry = payload.get('scene3d')
    if isinstance(s3_entry, tuple) and s3_entry and isinstance(s3_entry[0], dict):
        tz = s3_entry[0].get('table_z')
        if isinstance(tz, (int, float)) and math.isfinite(tz):
            return float(tz)
    ot_entry = payload.get('object_table')
    if isinstance(ot_entry, tuple) and ot_entry and isinstance(ot_entry[0], dict):
        ot = ot_entry[0]
        cols = ot.get('columns')
        rows = ot.get('rows')
        if isinstance(cols, list) and isinstance(rows, list) and 'bottom_z' in cols and 'support' in cols:
            bz_idx = cols.index('bottom_z')
            sup_idx = cols.index('support')
            table_bzs = [
                float(r[bz_idx])
                for r in rows
                if isinstance(r, list)
                and len(r) > max(bz_idx, sup_idx)
                and r[sup_idx] == 'table'
                and isinstance(r[bz_idx], (int, float))
                and math.isfinite(r[bz_idx])
            ]
            if table_bzs:
                table_bzs.sort()
                return table_bzs[len(table_bzs) // 2]
    return None


def _diagnose_motion_safety_failure(summary):
    """提取零步 `motion_safety_rejected` 的精确子因（步数预算不足 vs 关节行程超限），消除黑箱报错。"""
    checks = summary.get('motion_safety_checks')
    if not isinstance(checks, list):
        return {}, None, None
    sub_reasons = []
    rejected_stages = []
    ep_rem = None
    req_rem = None
    first_travel_sid = None
    for check in checks:
        if not isinstance(check, dict) or check.get('status') != 'reject':
            continue
        raw_sid = str(check.get('stage_id') or '')
        clean_sid = raw_sid.removesuffix('/motion') if raw_sid else None
        for arm_name, arm_data in (check.get('arms') or {}).items():
            if not isinstance(arm_data, dict) or arm_data.get('status') != 'reject':
                continue
            reasons = [str(r) for r in (arm_data.get('reasons') or [])]
            for r in reasons:
                if r not in sub_reasons:
                    sub_reasons.append(r)
            if type(arm_data.get('episode_remaining_native_steps')) is int:
                ep_rem = arm_data['episode_remaining_native_steps']
            if type(arm_data.get('request_remaining_native_steps')) is int:
                req_rem = arm_data['request_remaining_native_steps']
            entry = dict(stage_id=clean_sid, arm=arm_name, reasons=reasons)
            if 'insufficient_remaining_native_budget' in reasons:
                entry['cumulative_native_steps'] = arm_data.get('nominal_native_steps')
                entry['exceeded_budgets'] = deepcopy(arm_data.get('exceeded_budgets') or {})
            if 'abnormal_joint_travel' in reasons:
                if first_travel_sid is None and clean_sid:
                    first_travel_sid = clean_sid
                entry['offending_joints'] = [
                    dict(
                        joint_name=w.get('joint_name'),
                        reason=w.get('reason'),
                        total_travel_rad=round(float(w.get('total_travel_rad', 0.0)), 4),
                        signed_net_rad=round(float(w.get('signed_net_rad', 0.0)), 4),
                        shortest_periodic_delta_rad=round(float(w.get('shortest_periodic_delta_rad', 0.0)), 4),
                    )
                    for w in (arm_data.get('witnesses') or [])
                    if isinstance(w, dict)
                ]
            rejected_stages.append(entry)
    if not sub_reasons:
        return {}, None, None

    planned_steps = summary.get('planned_native_steps')
    budget_caps = [x for x in (ep_rem, req_rem) if type(x) is int]
    eff_cap = min(budget_caps) if budget_caps else None
    msg_parts = []
    remediations = []
    if 'insufficient_remaining_native_budget' in sub_reasons:
        fits_fast = bool(type(planned_steps) is int and eff_cap is not None and eff_cap > 0 and planned_steps <= 2 * eff_cap)
        msg_parts.append(
            f"Batch requires {planned_steps} native steps, exceeding remaining budget "
            f"(effective_limit={eff_cap}, episode_remaining={ep_rem}, per_request_limit={req_rem})."
        )
        remediations.append(
            f"Increase speed_scale (up to 2.0) or drop/shorten non-essential stages to fit within {eff_cap} native steps "
            f"(fits_at_speed_scale_2={fits_fast}; joint_travel_preset does NOT change step count)."
        )
    if 'abnormal_joint_travel' in sub_reasons:
        msg_parts.append("One or more stages exceeded joint-travel or periodic wrist-winding thresholds.")
        remediations.append(
            "Switch to jaw_symmetric_twin_angles_deg (180-deg symmetric jaw twin) to unwind wrist joint6, "
            "or set joint_travel_preset='extended' / 'unconstrained' when a wide rotation is intentional."
        )

    remediation_text = " ".join(remediations)
    risk_patch = dict(
        sub_reasons=sub_reasons,
        planned_native_steps=planned_steps,
        episode_remaining_native_steps=ep_rem,
        request_remaining_native_steps=req_rem,
        message=" ".join([*msg_parts, remediation_text]).strip(),
    )
    note = dict(
        code='motion_safety_diagnosis',
        sub_reasons=sub_reasons,
        planned_native_steps=planned_steps,
        episode_remaining_native_steps=ep_rem,
        request_remaining_native_steps=req_rem,
        rejected_stages=rejected_stages,
        remediation=remediation_text,
    )
    return risk_patch, note, first_travel_sid


def _collect_plan_risks_and_notes(summary, args=None, harness=None):
    """汇总运动安全、3D 抓取与碰撞审查、AABB 几何代理及闭爪下探检查，生成顶层透明的 blocking_risks 与 advisory_notes。"""
    blocking_risks = []
    advisory_notes = []
    if not isinstance(summary, dict):
        return blocking_risks, advisory_notes

    if summary.get('status') != 'planned':
        risk_entry = dict(
            code=str(summary.get('reason') or 'planning_failed'),
            failed_stage_id=summary.get('failed_stage_id'),
            failed_arm=summary.get('failed_arm'),
            message=f"Batch planning failed with reason '{summary.get('reason') or 'unknown'}'.",
        )
        if summary.get('reason') == 'motion_safety_rejected':
            risk_patch, safety_note, _ = _diagnose_motion_safety_failure(summary)
            risk_entry.update(risk_patch)
            blocking_risks.append(risk_entry)
            if safety_note is not None:
                advisory_notes.append(safety_note)
            return blocking_risks, advisory_notes

        if summary.get('reason') == 'path_infeasible':
            fb = summary.get('failure_feedback')
            if isinstance(fb, dict):
                if 'infeasibility_kind' in fb:
                    risk_entry['infeasibility_kind'] = fb['infeasibility_kind']
                if 'endpoint_ik_reachable' in fb:
                    risk_entry['endpoint_ik_reachable'] = fb['endpoint_ik_reachable']
                if fb.get('colliding_link_pairs'):
                    risk_entry['colliding_link_pairs'] = deepcopy(fb['colliding_link_pairs'])

        if (
            summary.get('reason') == 'path_infeasible'
            and isinstance(summary.get('feasible_approach_tilt_angles_deg'), list)
            and summary['feasible_approach_tilt_angles_deg']
        ):
            tilts = deepcopy(summary['feasible_approach_tilt_angles_deg'])
            clean_sid = str(summary.get('failed_stage_id') or '').removesuffix('/motion') or None
            hint = str(
                summary.get('failure_hint')
                or (
                    f"allow_approach_tilt=false left -15/+15/-30/+30 deg closing-axis tilts unsearched; "
                    f"setting allow_approach_tilt=true on the failed stage (or passing explicit "
                    f"angles_deg={tilts[0]} deg, keeping grasp_position_m fixed) resolves path_infeasible."
                )
            )
            risk_entry['feasible_approach_tilt_angles_deg'] = tilts
            risk_entry['message'] = f"{risk_entry['message']} {hint}"
            advisory_notes.append(
                dict(
                    code='approach_tilt_available',
                    stage_id=clean_sid,
                    arm=summary.get('failed_arm'),
                    allow_approach_tilt=False,
                    feasible_approach_tilt_angles_deg=deepcopy(tilts),
                    remediation=hint,
                )
            )

        blocking_risks.append(risk_entry)
        return blocking_risks, advisory_notes

    safety = summary.get('motion_safety')
    if isinstance(safety, dict) and safety.get('status') not in (None, 'pass'):
        rejected_ids = [c.get('stage_id') for c in (safety.get('checks') or []) if isinstance(c, dict) and c.get('status') == 'reject']
        blocking_risks.append(
            dict(
                code='motion_safety_reject',
                stage_ids=rejected_ids,
                message='Joint-travel or motion-safety admission rejected one or more stages.',
            )
        )

    grasp_review = summary.get('grasp_3d_review')
    if isinstance(grasp_review, dict):
        if 'blocking_risks' in grasp_review:
            blocking_risks.extend(deepcopy(grasp_review.get('blocking_risks') or []))
            advisory_notes.extend(deepcopy(grasp_review.get('advisory_notes') or []))
        elif (
            grasp_review.get('status') not in (None, 'aligned')
            or grasp_review.get('warnings')
            or grasp_review.get('risk_flags')
        ):
            advisory_notes.append(
                dict(
                    code='grasp_3d_review_warnings',
                    risk_flags=list(grasp_review.get('risk_flags') or []),
                    warnings=list(grasp_review.get('warnings') or []),
                )
            )

    geom_review = summary.get('geometry_review')
    if isinstance(geom_review, dict) and geom_review.get('risks'):
        for item in geom_review['risks']:
            if _is_blocking_geometry_risk(item):
                blocking_risks.append(dict(code='geometry_review_risk', detail=deepcopy(item)))
            elif isinstance(item, dict) and item.get('contact_declaration'):
                advisory_notes.append(dict(code='declared_contact_proxy_advisory', detail=deepcopy(item)))
            else:
                advisory_notes.append(dict(code='inter_arm_proxy_advisory', detail=deepcopy(item)))

    already_closed_arms = {
        r.get('arm')
        for r in (*blocking_risks, *advisory_notes)
        if isinstance(r, dict) and r.get('code') in ('warn_closed_jaw_descent', 'closed_jaw_before_grasp')
    }
    for arm in _closed_jaw_before_grasp_arms(args, harness):
        if arm not in already_closed_arms:
            advisory_notes.append(
                dict(
                    code='closed_jaw_before_grasp',
                    arm=arm,
                    message=f"Arm '{arm}' commands a closing jaw goal while measured aperture is <3mm without a preceding open-jaw stage.",
                )
            )

    stage_costs = summary.get('stage_costs')
    eff_tols = summary.get('effective_tolerances')
    if isinstance(stage_costs, dict) and isinstance(eff_tols, dict):
        for raw_sid, sc in stage_costs.items():
            if not isinstance(sc, dict):
                continue
            ik_res = sc.get('planned_ik_residual_m')
            user_sid = str(raw_sid).removesuffix('/motion')
            tol_info = eff_tols.get(user_sid)
            pos_tol = tol_info.get('position_tolerance_m') if isinstance(tol_info, dict) else None
            if (
                isinstance(ik_res, (int, float))
                and isinstance(pos_tol, (int, float))
                and pos_tol > 0
                and float(ik_res) > 0.65 * float(pos_tol)
            ):
                advisory_notes.append(
                    dict(
                        code='warn_planned_ik_residual_near_tolerance',
                        stage_id=user_sid,
                        planned_ik_residual_m=round(float(ik_res), 5),
                        position_tolerance_m=round(float(pos_tol), 5),
                    )
                )
    return blocking_risks, advisory_notes


def _has_closing_jaw_stage(action):
    """检查编译后的 BatchAction 阶段列表中是否包含会武装防滑脱监控的闭爪阶段。"""
    for st in (action or {}).get('stages') or []:
        if not isinstance(st, dict) or st.get('kind') == 'observe' or st.get('carry_slip_guard') is False:
            continue
        goal = jaw_goal(st.get('action'))
        if goal is not None and goal < CLOSING_JAW_GOAL_BELOW:
            return True
    return False


def _preview(harness, args, correlation, *, render_overlay=True, repair_report=None, defer_fk_persist=False):
    from .inspection import _trajectory_image
    from .plan_continuation import resolve_continuation_args
    from .stage_defaults import apply_stage_defaults
    resolved_args, continuation_of = resolve_continuation_args(harness, args)
    resolved_args = normalize_robot_action_args(resolved_args, harness)
    profile = embodiment_of(harness)
    resolved_contract = getattr(harness, 'resolved_contract', None)
    contract_ns = robot_action_contract(profile, contract=resolved_contract)
    resolved_args = apply_stage_defaults(resolved_args, contract_ns.stage_schemas)
    probe_args = resolved_args.pop('reachability_probe', None)
    post_measure_specs = resolved_args.pop('post_measure', None)
    if probe_args is not None:
        resolve_reachability_probe_config(probe_args)
    if post_measure_specs is not None:
        validate_post_measure(post_measure_specs, profile=profile)
    validate_pose_alternatives_in_args(resolved_args)
    validate_stage_continue_if_args(resolved_args)
    has_pose_alts = any(
        isinstance(st, dict) and isinstance(st.get('pose_alternatives'), list) and st['pose_alternatives']
        for st in (resolved_args.get('stages') or ())
    )
    row_boxes = {}
    precompiled_action = None if has_pose_alts else compile_request(harness, resolved_args, obstacle_report=row_boxes)
    settle = None
    if 'settle' in resolved_args:
        from .stability import validate_options
        settle = validate_options(resolved_args['settle'], profile=profile)
    with harness.lock:
        if not harness.accepting or harness.active_action:
            raise ValueError('robot_action_preview_requires_idle_active_run')
        observation = harness.current_observation()
        budget_before = harness.action_budget()
        from .grasp_preview_3d import audit_batch_grasp_3d
        cached_grasp_3d = None
        if not has_pose_alts:
            action = precompiled_action
            validate_action(action, harness.identity, observation['observation_id'], harness.capabilities,
                            profile=profile)
            validate_backend_action(harness.robot, action, harness.capabilities)
            with harness.robot_lock:
                raw = harness.robot.preview_batch(action)
            pose_report = None
        else:
            def _plan_once(trial_args):
                trial_row_boxes = {}
                trial_action = compile_request(harness, trial_args, obstacle_report=trial_row_boxes)
                validate_action(trial_action, harness.identity, observation['observation_id'], harness.capabilities,
                                profile=profile)
                validate_backend_action(harness.robot, trial_action, harness.capabilities)
                with harness.robot_lock:
                    trial_raw = harness.robot.preview_batch(trial_action)
                return trial_raw, trial_action, trial_row_boxes

            def _audit_trial_grasp_3d(trial_raw, trial_action, trial_args):
                nonlocal cached_grasp_3d
                review, targets = audit_batch_grasp_3d(
                    harness, trial_action, trial_args['observation_id'],
                    stage_plans=trial_raw.get('stage_plans'),
                )
                cached_grasp_3d = (id(trial_raw), review, targets)
                return review, targets

            raw, action, row_boxes, resolved_args, pose_report = plan_batch_with_pose_alternatives(
                resolved_args, _plan_once, post_preview_auditor=_audit_trial_grasp_3d
            )
        attach_pose_alternatives_report(raw, pose_report)
        effective_tolerances = _summarize_effective_tolerances(harness, action, raw=raw)
        from ...robot.motion.motion_failure import archive_collision_witnesses
        archive_collision_witnesses(harness.store, raw, harness.observation_profile)
        if raw.get('status') != 'planned':
            if raw.get('reason') == 'path_infeasible':
                if isinstance(raw.get('failure_feedback'), dict):
                    enrich_path_infeasible_feedback(raw['failure_feedback'])
                grid = build_path_infeasible_reachability_grid(
                    harness, observation, resolved_args, raw, profile=profile, probe_args=probe_args
                )
                if grid is not None:
                    fb = raw.get('failure_feedback')
                    raw['failure_feedback'] = dict(fb, reachability_grid=grid) if isinstance(fb, dict) else {'reachability_grid': grid}
            binding = dict(observation_id=observation['observation_id'], sim_step=observation.get('sim_step'),
                step_domain=observation.get('step_domain'), robot_state_ref=observation.get('robot_state_ref'))
            zero_step = (raw.get('physics_advanced') is False
                and type(raw.get('executed_native_steps')) is int and raw['executed_native_steps'] == 0)
            failure = {key: deepcopy(raw[key]) for key in (
                'status', 'reason', 'failed_stage_id', 'failed_arm', 'failure_feedback',
                'feasible_approach_tilt_angles_deg', 'failure_hint',
                'effective_pose_index', 'pose_alternatives_report',
                'motion_safety_checks', 'planned_native_steps', 'stage_costs', 'physics_advanced',
                'executed_native_steps') if key in raw}
            if isinstance(failure.get('stage_costs'), dict):
                for _sc in failure['stage_costs'].values():
                    if isinstance(_sc, dict):
                        _sc.pop('effective_tolerances', None)
            if isinstance(raw.get('stage_costs'), dict):
                for _sc in raw['stage_costs'].values():
                    if isinstance(_sc, dict):
                        _sc.pop('effective_tolerances', None)
            if type(raw.get('planned_native_steps')) is not int:
                costs = [arm.get('nominal_native_steps')
                    for check in raw.get('motion_safety_checks', []) if isinstance(check, dict)
                    for arm in (check.get('arms') or {}).values() if isinstance(arm, dict)
                    and type(arm.get('nominal_native_steps')) is int and arm['nominal_native_steps'] >= 0]
                if costs:
                    inferred_steps = max(costs)
                    raw['planned_native_steps'] = inferred_steps
                    failure['planned_native_steps'] = inferred_steps
            failure.update(observation_id=observation['observation_id'], state_binding=binding,
                action_budget=budget_before, zero_step_check_passed=zero_step)
            raw['action_budget'] = deepcopy(budget_before)
            raw['effective_tolerances'] = effective_tolerances
            blocking_risks, advisory_notes = _collect_plan_risks_and_notes(raw, args=resolved_args, harness=harness)
            raw['blocking_risks'] = blocking_risks
            raw['advisory_notes'] = advisory_notes
            failure['blocking_risks'] = deepcopy(blocking_risks)
            failure['advisory_notes'] = deepcopy(advisory_notes)
            harness.store.event('action.batch_preview', failure, correlation, world_kind='internal',
                sim_step=observation.get('sim_step'), step_domain=observation.get('step_domain'))
            return raw, []
        short = _next(harness, 'plan')
        trajectory = raw.pop('trajectory_data')
        trajectory.update(identity=deepcopy(harness.identity), observation_id=resolved_args['observation_id'], label=short)
        if cached_grasp_3d is not None and cached_grasp_3d[0] == id(raw):
            grasp_3d_review, grasp_3d_targets = cached_grasp_3d[1], cached_grasp_3d[2]
        else:
            grasp_3d_review, grasp_3d_targets = audit_batch_grasp_3d(harness, action, resolved_args['observation_id'],
                                                                     stage_plans=raw.get('stage_plans'))
        if grasp_3d_targets:
            trajectory['grasp_3d_targets'] = grasp_3d_targets
        fk_task = None
        if defer_fk_persist and not render_overlay:
            from ...robot.motion.batch_motion import submit_fk_evidence_persist
            # execute_if_clean 快路径将全帧 FK 轨迹 JSON 序列化与落盘交由后台线程，与物理执行重叠并在回执封存前显式 join
            fk_task = submit_fk_evidence_persist(
                trajectory,
                writer=lambda payload: harness.store.put_artifact(payload, 'candidate_trajectory', 'application/json'),
            )
            reference = None
        else:
            reference = harness.store.put_artifact(canonical(trajectory).encode(), 'candidate_trajectory', 'application/json')
        fk_handed_off = False
        try:
            profile = embodiment_of(harness)
            trajectory_summary = _summarize_candidate_trajectory(trajectory, action, raw, profile=profile)
            if render_overlay:
                obs_cameras = {c.get('camera_id') for c in (observation.get('cameras') or []) if isinstance(c, dict)}
                # The embodiment's overview camera (X5 cam_head, SO-101 fixed) when this observation has it, else the
                # observation's first camera (a backend without the profile hook reports the default robot's camera).
                overview = profile.overview_camera
                default_cam = overview if overview in obs_cameras else next(iter(sorted(obs_cameras - {None})), overview)
                metadata, images = _trajectory_image(harness, trajectory, resolved_args.get('camera_id') or default_cam)
            else:
                skip_reason = (
                    'image_delivery_suppressed'
                    if resolved_args.get('image_delivery') == 'none'
                    else f"{resolved_args.get('mode', 'preflight')}_zero_image_mode"
                )
                metadata, images = dict(status='skipped', reason=skip_reason, candidate_label=short), []
            summary = {key: deepcopy(value) for key,value in raw.items() if key != 'plan_id'}
            if isinstance(summary.get('stage_costs'), dict):
                for _sc in summary['stage_costs'].values():
                    if isinstance(_sc, dict):
                        _sc.pop('effective_tolerances', None)
            if grasp_3d_review is not None:
                summary['grasp_3d_review'] = grasp_3d_review
            # A collision-world robot (SO-101 with its IK service) states what obstacle_object_ids did beyond copying a
            # row: ids it skipped (with the reason) and the size rules that changed a box (scene_obstacles.ROW_*).
            if (row_boxes and isinstance(summary.get('path_check'), dict)
                    and 'collision_world' in embodiment_of(harness).supports):
                summary['path_check']['object_row_boxes'] = deepcopy(row_boxes)
            if 'motion_safety_checks' in summary:
                checks = summary.pop('motion_safety_checks')
                safety_ref = harness.store.put_artifact(canonical(checks).encode(), 'batch_motion_safety', 'application/json')
                summary['motion_safety'] = dict(details_ref=safety_ref, checked_stages=len(checks),
                    enabled=any(check['enabled'] for check in checks),
                    status='reject' if any(check['status']=='reject' for check in checks) else 'pass',
                    checks=[dict(stage_id=check['stage_id'], status=check['status'], start_state_source=check['start_state_source']) for check in checks])
            summary['effective_tolerances'] = effective_tolerances
            if 'visual_guard' in action and 'effective_visual_guard' not in summary:
                from .visual_guard import validate_visual_guard
                summary['effective_visual_guard'] = validate_visual_guard(action['visual_guard'])
            blocking_risks, advisory_notes = _collect_plan_risks_and_notes(summary, args=resolved_args, harness=harness)
            unarmed_carry_slip = (
                (continuation_of is not None or repair_report is not None)
                and action.get('carry_slip_guard') is True
                and not _has_closing_jaw_stage(action)
            )
            if unarmed_carry_slip:
                advisory_notes.append(
                    dict(
                        code='carry_slip_guard_not_armed_without_closing_jaw',
                        message=(
                            'Batch carry_slip_guard=true was inherited across continuation/repair, and remaining stages '
                            'have no closing jaw stage (goal_normalized < 0.5), so per-step carry-slip monitoring is not pre-armed.'
                        ),
                    )
                )
            summary.update(
                plan_id=short,
                observation_id=resolved_args['observation_id'],
                trajectory_ref=reference,
                trajectory_overlay=metadata,
                blocking_risks=blocking_risks,
                advisory_notes=advisory_notes,
                trajectory_summary=trajectory_summary,
                action_budget=harness.action_budget(),
                executed_batch_native_steps=0,
                plan_revision=0,
                next_action=dict(mode='execute', plan_id=short, expected_cursor=0, expected_revision=0),
            )
            if unarmed_carry_slip:
                summary['carry_slip_guard_armed'] = False
            if continuation_of is not None:
                cont_copy = deepcopy(continuation_of)
                if unarmed_carry_slip:
                    cont_copy['carry_slip_guard_armed'] = False
                summary['continuation_of'] = cont_copy
            if isinstance(repair_report, dict) and repair_report.get('re_executed_stage_ids'):
                summary['re_executed_stage_ids'] = deepcopy(repair_report['re_executed_stage_ids'])
            if settle is not None:
                summary['settle'] = deepcopy(settle)
                summary['additional_settle_budget'] = dict(max_native_steps=settle['max_native_steps'],
                    timing='Only after the complete batch finishes, never at an observation checkpoint.',
                    semantics='Additional bounded measured-RGB settling requests; separate from cached motion rows and their cost.')
            from .action_state_ledger import attach_preview_ledger
            summary = attach_preview_ledger(harness, action, summary)
            attach_pose_alternatives_report(summary, pose_report)
            record = dict(identity=deepcopy(harness.identity), action=action, native_plan_id=raw['plan_id'],
                source_args=deepcopy(resolved_args),
                source_stages=deepcopy(resolved_args['stages']), raw_stages=deepcopy(resolved_args['stages']),
                completed_stage_ids=[],
                remaining_stage_ids=[s['id'] for s in resolved_args['stages']], failed_stage_id=None,
                executable=True, continuation_of=continuation_of,
                pose_alternatives_report=deepcopy(pose_report),
                post_measure=deepcopy(post_measure_specs),
                summary=summary, trajectory_ref=reference, settle=settle)
            _records(harness)[short] = record
            if fk_task is not None:
                _fk_tasks(harness)[short] = {'fk_evidence_task': fk_task, 'correlation': correlation}
            from ...core.config import motion_thresholds
            cache_limit = int(motion_thresholds(harness)['batch_plan_cache_size'])
            while len(_records(harness)) > cache_limit:
                evicted_id = next(iter(_records(harness)))
                _finalize_deferred_fk_evidence(harness, evicted_id)
                _records(harness).pop(evicted_id, None)
            if fk_task is None:
                harness.store.save('unified_action_plan', short, record)
                harness.store.event('action.batch_preview', summary, correlation, world_kind='internal')
            fk_handed_off = True
            return summary, images
        except BaseException:
            # 异常退出前显式汇合尚未交接的后台 FK 线程，杜绝孤儿线程与 StoreClosed 竞态
            if fk_task is not None and not fk_handed_off:
                _fk_tasks(harness).pop(short, None)
                fk_task.join(timeout_s=10.0, raise_on_error=False)
            raise


def _reach_stage_fields(profile):
    """Stage fields one reach query admits on ``profile``: ``REACH_STAGE_FIELDS`` plus the grasp-centre pose fields
    (``embodiments.JAW_GRASP_CENTRE_FIELDS``) when the profile has ``jaw_grasp_centre``, and ``grasp_angles`` fields
    when the profile has ``grasp_angles``."""
    from ...core.embodiment import JAW_GRASP_CENTRE_FIELDS
    extra = frozenset(JAW_GRASP_CENTRE_FIELDS) if 'jaw_grasp_centre' in profile.pose_inputs else frozenset()
    if 'grasp_angles' in profile.pose_inputs:
        extra = extra | frozenset({'grasp_position_m', 'angles_deg', 'contact_region', 'contact_depth_m'})
    return REACH_STAGE_FIELDS | extra


def _reach(harness, args, correlation=None):
    """robot_action ``mode=reach``: inverse kinematics of every move stage pose; read-only.

    ``args``: ``REACH_REQUEST_FIELDS`` with 1..N move stages of ``_reach_stage_fields(profile)``. The stages are compiled exactly
    as a preview compiles them (``compile_request``: the same pose, tolerance and backend validation), the batch is
    validated against the current observation under the preview's idle rule, and the backend answers
    (``robot.reach_batch``: each stage solved independently from the joints measured at the call, every stage
    answered). Nothing is planned, cached, executed or invalidated and no plan record is written (compiling consumes an
    action-id sequence number, as a preview's compilation does).

    Returns the backend's verdicts (``status`` "solved", ``stage_count``, ``reachable_stage_count``,
    ``stage_results``, ``physics_advanced``, ``executed_native_steps``) plus ``observation_id``, the current
    observation the query was grounded on. A failure of the whole query (``status`` "failed": e.g.
    ``ik_service_unreachable``, an unreadable joint state) raises its reason, so it reaches the model as a tool error
    with that code."""
    reach_batch = getattr(getattr(harness, 'robot', None), 'reach_batch', None)
    if not callable(reach_batch):
        raise ValueError('robot_action_reach_unavailable')
    if set(args) - REACH_REQUEST_FIELDS:
        raise ValueError('robot_action_reach_has_unsupported_fields')
    if 'observation_id' not in args:
        raise ValueError('robot_action_requires_observation_id')
    stages = args.get('stages')
    if not isinstance(stages, list) or not stages:
        raise ValueError('robot_action_requires_stages')
    profile = embodiment_of(harness)
    stage_fields = _reach_stage_fields(profile)
    if any(not isinstance(stage, dict) or stage.get('kind') != 'move' or set(stage) - stage_fields
           for stage in stages):
        raise ValueError('robot_action_reach_accepts_move_poses_only')
    action = compile_request(harness, args)
    with harness.lock:
        if not harness.accepting or harness.active_action:
            raise ValueError('robot_action_reach_requires_idle_active_run')
        observation = harness.current_observation()
        validate_action(action, harness.identity, observation['observation_id'], harness.capabilities, profile=profile)
        validate_backend_action(harness.robot, action, harness.capabilities)
        with harness.robot_lock:
            raw = reach_batch(action)
    if not isinstance(raw, dict) or raw.get('status') != 'solved':
        reason = raw.get('reason') if isinstance(raw, dict) else None
        raise ValueError(reason if isinstance(reason, str) and reason else 'robot_action_reach_failed')
    out = dict(deepcopy(raw), observation_id=observation['observation_id'])
    store_event = getattr(getattr(harness, 'store', None), 'event', None)
    if callable(store_event):
        budget_fn = getattr(harness, 'action_budget', None)
        budget = budget_fn() if callable(budget_fn) else {}
        store_event(
            'action.batch_preview',
            dict(
                mode='reach',
                status='solved',
                observation_id=observation['observation_id'],
                physics_advanced=False,
                executed_native_steps=0,
                stage_count=out.get('stage_count'),
                reachable_stage_count=out.get('reachable_stage_count'),
                action_budget=budget if isinstance(budget, dict) else {},
            ),
            correlation or {},
            world_kind='internal',
        )
    return out


def _lookup(harness, identifier):
    record = _records(harness).get(identifier)
    if record is None:
        raise ValueError('robot_action_plan_unknown_or_expired')
    if any(record['identity'].get(key) != harness.identity[key] for key in IDENTITY):
        raise ValueError('stale_environment_identity')
    return record


def _execute(harness, args, correlation):
    identifier = args['plan_id']
    record = _lookup(harness, identifier)
    call_ids = slot_get(harness, UNIFIED_ACTION_CALL_IDS_SLOT, legacy_attr='_unified_action_call_ids')
    key = correlation.get('tool_call_id')
    if key and key not in call_ids:
        read_state = getattr(getattr(harness, 'store', None), 'read_state', None)
        persisted_id = read_state('unified_action_call', key) if callable(read_state) else None
        if isinstance(persisted_id, str) and persisted_id:
            call_ids[key] = persisted_id
        else:
            call_ids[key] = _next(harness, 'action')
            set_state = getattr(getattr(harness, 'store', None), 'set_state', None)
            if callable(set_state):
                try:
                    set_state('unified_action_call', key, call_ids[key])
                except Exception:
                    pass
    action_id = args.get('action_id') or (call_ids[key] if key else _next(harness, 'action'))
    replay = False
    try:
        previous = harness.store.read('action_request', action_id)
    except KeyError:
        previous = None
    if previous is not None:
        if previous.get('batch_plan_id') != record['native_plan_id']:
            raise ValueError('action_id_content_conflict')
        if 'expected_cursor' in args and previous.get('batch_expected_cursor') != args['expected_cursor']:
            raise ValueError('action_id_content_conflict')
        if 'expected_revision' in args and previous.get('batch_expected_revision') != args['expected_revision']:
            raise ValueError('action_id_content_conflict')
        action, replay = previous, True
    else:
        action = dict(record['action'], action_id=action_id, batch_plan_id=record['native_plan_id'],
            batch_expected_cursor=args.get('expected_cursor',record['summary'].get('executed_batch_native_steps',0)),
            batch_expected_revision=args.get('expected_revision',record['summary'].get('plan_revision',0)),
            based_on_observation_id=harness.current_observation()['observation_id'])
        if 'image_delivery' in args:
            if args['image_delivery'] not in IMAGE_DELIVERY_MODES:
                raise ValueError('invalid_image_delivery')
            action['image_delivery'] = args['image_delivery']
        programs = getattr(harness, 'programs', None)
        if programs is not None and isinstance(correlation, dict) and correlation.get('program_id'):
            entry = getattr(programs, 'entries', {}).get(correlation['program_id'])
            if (isinstance(entry, dict) and entry.get('allow_direct_actions')
                    and action.get('timeout_s') != entry.get('_explicit_timeout')):
                from ..programs.runner import ACTION_RESERVE_S, program_remaining
                available = program_remaining(entry) - ACTION_RESERVE_S - 0.5
                if available >= 0.1 and float(action.get('timeout_s', 0)) > available:
                    action['timeout_s'] = round(available, 2)
        if not uses_arx_actions(harness.capabilities):
            # Cached continuation binds every leaf to the same current observation.
            action['stages'] = [dict(stage, action=dict(stage['action'],
                based_on_observation_id=action['based_on_observation_id'])) if 'action' in stage else dict(stage)
                for stage in action['stages']]
    from ..terminal_fanout import enable_terminal_fanout
    try:
        with enable_terminal_fanout(harness):
            result = harness.execute(action, correlation)
            # 终态回执封存与展示前显式汇合异步全帧 FK 轨迹证据落盘屏障
            _finalize_deferred_fk_evidence(harness, identifier)
            receipt = result['receipt']
            result = dict(result, plan_id=identifier, action_id=action_id)
            if not replay:
                record['executable'] = receipt.get('batch_status') == 'awaiting_observation'
                record['summary']['status'] = receipt.get('batch_status', receipt.get('status', 'unknown'))
                record['summary']['last_action_id'] = action_id
                if 'batch_cursor' in receipt:
                    record['summary']['executed_batch_native_steps'] = receipt['batch_cursor']
                if 'batch_revision' in receipt:
                    record['summary']['plan_revision'] = receipt['batch_revision']
            try:
                from ...perception.external.obs3d import attached_table
                from .action_state_ledger import attach_execution_ledger, record_execution_outcome
                from .batch_repair import build_repair_hint
                from .plan_continuation import build_next_action, summarize_stage_progress
                if not replay:
                    record_execution_outcome(
                        harness,
                        identifier,
                        action,
                        receipt,
                        object_table=attached_table(harness, action.get('based_on_observation_id')),
                    )
                    progress = summarize_stage_progress(record, receipt)
                    record['completed_stage_ids'] = progress['completed_stage_ids']
                    record['remaining_stage_ids'] = progress['remaining_stage_ids']
                    record['failed_stage_id'] = progress['failed_stage_id']
                    record['summary']['completed_stage_ids'] = progress['completed_stage_ids']
                    record['summary']['remaining_stage_ids'] = progress['remaining_stage_ids']
                    record['summary']['failed_stage_id'] = progress['failed_stage_id']
                    if receipt.get('batch_status') == 'awaiting_observation':
                        record['summary'].pop('repair_action', None)
                        record['summary']['checkpoint_observation_id'] = receipt.get('result_observation_id')
                    else:
                        hint = build_repair_hint(identifier, receipt)
                        if hint is not None:
                            record['summary']['repair_action'] = hint
                        else:
                            record['summary'].pop('repair_action', None)
                    record['summary']['next_action'] = build_next_action(identifier, record, receipt, result)
                result = attach_execution_ledger(
                    harness,
                    dict(result, plan_id=identifier, action_id=action_id, next_action=deepcopy(record['summary']['next_action'])),
                    record['summary'],
                )
                if 'repair_action' in record['summary']:
                    result['repair_action'] = deepcopy(record['summary']['repair_action'])
                if record.get('continuation_of') is not None:
                    result['continuation_of'] = deepcopy(record['continuation_of'])
                hook = getattr(harness, 'unified_action_postprocess', None)
                if hook is not None and not replay:
                    try:
                        updated = hook(result, correlation, settle=record.get('settle'))
                        if updated is not None:
                            result = updated
                    except Exception as error:
                        result = dict(result, postprocess=dict(status='unavailable', reason=type(error).__name__,
                            action_execution='preserved_in_receipt_do_not_replay'))
                    record['summary']['next_action'] = build_next_action(identifier, record, receipt, result)
                    result['next_action'] = deepcopy(record['summary']['next_action'])
                effective_post_measure = args.get('post_measure') if 'post_measure' in args else record.get('post_measure')
                return _action_response(
                    harness, result, action, record, correlation, post_measure_specs=effective_post_measure
                )
            except Exception as error:
                # Optional post-execution bookkeeping or rendering cannot discard acknowledged physical execution.
                if not replay:
                    record['executable'] = receipt.get('batch_status') == 'awaiting_observation'
                fallback = dict(
                    result,
                    plan_id=identifier,
                    action_id=action_id,
                    post_execution_bookkeeping_error=dict(
                        error_type=type(error).__name__,
                        action_replay_permitted=False,
                    ),
                )
                if (correlation or {}).get('program_id'):
                    stage_res = receipt.get('stage_results') if isinstance(receipt, dict) else None
                    fallback = dict(
                        fallback,
                        status=receipt.get('status') if isinstance(receipt, dict) else 'unknown',
                        reason=receipt.get('reason') if isinstance(receipt, dict) else None,
                        failed_stage_id=receipt.get('failed_stage_id') if isinstance(receipt, dict) else None,
                        failed_arm=receipt.get('failed_arm') if isinstance(receipt, dict) else None,
                        observation_id=(
                            fallback.get('current_observation_id')
                            or (receipt.get('result_observation_id') if isinstance(receipt, dict) else None)
                        ),
                        result_observation_id=receipt.get('result_observation_id') if isinstance(receipt, dict) else None,
                        stages=deepcopy(stage_res if isinstance(stage_res, dict) else {}),
                    )
                return output_contract_error(
                    ToolOutput(fallback, kind="action", projection="action_result").response(),
                    "robot_action",
                    "action_feedback_unavailable",
                    "/content",
                )
    finally:
        _finalize_deferred_fk_evidence(harness, identifier)


def _action_response(harness, result, action, record, correlation, *, post_measure_specs=None):
    identifier, action_id = result['plan_id'], result['action_id']
    receipt = result['receipt']
    if record['summary'].get('advisory_notes') and 'advisory_notes' not in result:
        result = dict(result, advisory_notes=deepcopy(record['summary']['advisory_notes']))
    details = harness.store.put_artifact(canonical(result).encode(), 'unified_action_result', 'application/json')
    program_data = result
    if correlation.get('program_id'):
        program_data = dict(
            result,
            status=receipt.get('status'),
            reason=receipt.get('reason'),
            failed_stage_id=receipt.get('failed_stage_id'),
            failed_arm=receipt.get('failed_arm'),
            observation_id=result.get('current_observation_id') or receipt.get('result_observation_id'),
            result_observation_id=receipt.get('result_observation_id'),
            stages=deepcopy(receipt.get('stage_results', {})),
        )
        presented = program_data
    else:
        projected_receipt = lean_action_result(result)['receipt']
        presented = dict(plan_id=identifier, action_id=action_id,
            receipt=projected_receipt,
            planned_native_steps=record['summary'].get('planned_native_steps'),
            nominal_sim_time_s=record['summary'].get('nominal_sim_time_s'),
            action_budget=harness.action_budget(), details_ref=details)
        presented['next_action'] = deepcopy(record['summary']['next_action'])
        if 'repair_action' in record['summary']:
            presented['repair_action'] = deepcopy(record['summary']['repair_action'])
        if record['summary'].get('advisory_notes'):
            presented['advisory_notes'] = deepcopy(record['summary']['advisory_notes'])
        presented['stages'] = projected_receipt.pop('stage_results', {})
        for key in ('settling', 'postprocess', 'current_observation_id', 'result_observation_is_current', 'continuation_of', 'repeat_failure_warning'):
            if key in result:
                presented[key] = result[key]
        if projected_receipt.get('batch_status', projected_receipt.get('status')) in ('stopped', 'failed') and 'episode_ledger' in result:
            presented['episode_ledger'] = result['episode_ledger']
    pose_report = record.get('pose_alternatives_report')
    if pose_report:
        attach_pose_alternatives_report(program_data, pose_report)
        if presented is not program_data:
            attach_pose_alternatives_report(presented, pose_report)
    from .strategy_checkpoint import adaptive_action_checkpoint, checkpoint_triggered
    checkpoint = adaptive_action_checkpoint(harness.store, harness.identity)
    if checkpoint_triggered(checkpoint):
        presented = {**presented, "strategy_checkpoint": checkpoint}
    from ..terminal_fanout import run_action_feedback_concurrently
    observation = result.get('current_observation_id') or receipt.get('result_observation_id')
    bundle = harness.store.read('observation', observation) if observation else None
    trajectory, trajectory_images, prebuilt_obs_parts, fanout_timings = run_action_feedback_concurrently(
        harness, action, receipt, bundle, correlation
    )
    traj_c3d = trajectory.get('compact_3d_trajectory') if isinstance(trajectory, dict) else None
    traj_has_pt = isinstance(traj_c3d, dict) and isinstance(traj_c3d.get('process_trajectory'), dict)
    refined_process_traj = (
        traj_c3d['process_trajectory']
        if traj_has_pt
        else (receipt.get('process_trajectory') if isinstance(receipt, dict) else None)
    )
    visual_ledger = None
    if isinstance(refined_process_traj, dict) and isinstance(refined_process_traj.get('visual_ledger'), dict):
        from ...perception.rollout_tracker import has_visual_ledger_content
        if has_visual_ledger_content(refined_process_traj['visual_ledger']):
            visual_ledger = deepcopy(refined_process_traj['visual_ledger'])
    elif isinstance(receipt, dict) and isinstance(receipt.get('visual_ledger'), dict):
        from ...perception.rollout_tracker import has_visual_ledger_content
        if has_visual_ledger_content(receipt['visual_ledger']):
            visual_ledger = deepcopy(receipt['visual_ledger'])
    if isinstance(refined_process_traj, dict) and isinstance(program_data.get('receipt'), dict):
        program_data['receipt']['process_trajectory'] = deepcopy(refined_process_traj)
    if visual_ledger is not None:
        if correlation.get('program_id'):
            program_data['visual_ledger'] = deepcopy(visual_ledger)
        else:
            presented['visual_ledger'] = deepcopy(visual_ledger)
    presented_trajectory = trajectory
    if not correlation.get('program_id'):
        if traj_has_pt:
            # 消除 process_trajectory 2× 重复挂载：compact_3d_trajectory 已携带，receipt 展示侧不再重复
            if isinstance(presented.get('receipt'), dict):
                presented['receipt'].pop('process_trajectory', None)
                presented['receipt'].pop('visual_ledger', None)
            if visual_ledger is not None and 'visual_ledger' in traj_c3d['process_trajectory']:
                # 与 reply_budget 顶层受保护槽位协同去重，仅在展示副本剥离嵌套 visual_ledger（不改动落盘产物）
                dedup_pt = {k: v for k, v in traj_c3d['process_trajectory'].items() if k != 'visual_ledger'}
                presented_trajectory = {
                    **trajectory,
                    'compact_3d_trajectory': {**traj_c3d, 'process_trajectory': dedup_pt},
                }
        elif isinstance(refined_process_traj, dict) and isinstance(presented.get('receipt'), dict):
            pt_display = (
                {k: v for k, v in refined_process_traj.items() if k != 'visual_ledger'}
                if visual_ledger is not None
                else deepcopy(refined_process_traj)
            )
            presented['receipt']['process_trajectory'] = deepcopy(pt_display)
            presented['receipt'].pop('visual_ledger', None)
    if presented_trajectory is not None:
        presented = dict(presented, trajectory_feedback=presented_trajectory)
        if trajectory.get('trajectory_feedback_ref'):
            harness.store.set_state('unified_action_feedback',action_id,
                dict(trajectory_ref=trajectory['trajectory_feedback_ref'],identity=deepcopy(harness.identity)))
    content = ToolOutput(presented, extra_content=tuple(trajectory_images),
        projection="action_result" if correlation.get("program_id") else "action_display").content_parts()
    if bundle is not None:
        effective_receipt = (
            {**receipt, 'process_trajectory': deepcopy(refined_process_traj)}
            if isinstance(refined_process_traj, dict) and 'process_trajectory' not in receipt
            else receipt
        )
        if prebuilt_obs_parts is not None:
            content += prebuilt_obs_parts
        else:
            content += harness.observation_content(bundle, correlation,
                feedback_action=action, feedback_receipt=effective_receipt, structured=True)
        pipeline = getattr(harness, 'observation_pipeline', None)
        if pipeline is not None:
            content += list(pipeline.enrich(
                bundle, correlation, reply='action',
                before_observation_id=action.get('based_on_observation_id'),
            ).parts)
        else:
            from ...perception.external.obs3d import action_attachments
            content += action_attachments(harness, bundle, correlation, before_observation_id=action.get('based_on_observation_id'))
    if fanout_timings and hasattr(harness, 'store') and callable(getattr(harness.store, 'event', None)):
        try:
            harness.store.event(
                'action.terminal_fanout_timing',
                {'action_id': action_id, 'observation_id': observation, **fanout_timings},
                correlation,
                world_kind='internal',
            )
        except Exception:
            pass
    if post_measure_specs:
        # 严格在真实终态观测与 3D 感知丰富完成后执行后验测量；任一项失败返回类型化 unavailable，绝不改动作回执
        pm_results, pm_images = run_post_measure(harness, post_measure_specs, observation, correlation)
        program_data = dict(program_data, post_measure_results=deepcopy(pm_results))
        presented['post_measure_results'] = deepcopy(pm_results)
        if pm_images:
            content.extend(pm_images)
    return ToolResponse(content, data=program_data, kind="action", data_projection="action_result")


_PLANNING_ALLOWED_FIELDS = frozenset({
    'mode', 'image_delivery', 'observation_id', 'action_id', 'plan_id', 'skip_failed_stage',
    'stages', 'stage_defaults', 'post_measure', 'reachability_probe',
    'source_plan_id', 'start_from_stage_id', 'stage_overrides',
    'checkpoint_after_gripper', 'allow_jaw_symmetry', 'allow_approach_tilt', 'timeout_s', 'camera_id', 'detail', 'settle',
    'obstacles', 'held_object', 'held_objects', 'contact_entity_id', 'initial_contact', 'placement_contact',
    'plan_update', 'auto_execute_if_clean', 'compliance', 'compliance_preset', 'visual_guard',
    *TOLERANCE_FIELDS, *STALL_GUARD_FIELDS, *GRIP_GUARD_FIELDS, *CARRY_SLIP_GUARD_FIELDS, *JOINT_TRAVEL_FIELDS,
    *OBSTACLE_CLEARANCE_FIELDS, *ARRIVAL_CORRECTION_FIELDS,
})
_EXECUTE_ALLOWED_FIELDS = frozenset({
    'mode', 'plan_id', 'action_id', 'image_delivery', 'post_measure', 'expected_cursor', 'expected_revision',
    'observation_id', 'timeout_s', 'camera_id', 'detail', 'plan_update', 'auto_execute_if_clean',
})
_INSPECT_ALLOWED_FIELDS = frozenset({
    'mode', 'plan_id', 'action_id', 'trajectory_ref', 'path_kind', 'camera_id', 'detail',
    'native_steps', 'start_native_step', 'max_samples',
})
_BATCH_PRESET_FIELDS = (
    'tolerance_preset',
    'stall_guard_preset',
    'grip_guard_preset',
    'joint_travel_preset',
    'clearance_preset',
    'target_exemption_preset',
    'compliance_preset',
)
_MOVE_STAGE_PRESET_FIELDS = (
    'tolerance_preset',
    'stall_guard_preset',
    'grip_guard_preset',
    'joint_travel_preset',
    'clearance_preset',
    'compliance_preset',
)


def _resolve_profile(embodiment=None):
    """将传入的 EmbodimentProfile、Harness 或空值统一解析为 EmbodimentProfile。"""
    if isinstance(embodiment, EmbodimentProfile):
        return embodiment
    if embodiment is not None and (hasattr(embodiment, 'embodiment') or hasattr(embodiment, 'capabilities')):
        return embodiment_of(embodiment)
    return embodiment_or_default(embodiment)


def _check_preset_value(mapping, field, path_parts, *, profile, allow_legacy_aliases):
    """校验单个预设字段在当前本体上的可用性与合法取值，非法时抛出带精确 JSON Pointer 的 ToolInputError。"""
    if not isinstance(mapping, dict) or field not in mapping:
        return
    val = mapping[field]
    field_path = _pointer(path_parts)
    if field == 'tolerance_preset':
        published = [name for name in SCHEMA_TOLERANCE_PRESETS if name in profile.tolerance_presets]
        accepted = set(profile.tolerance_presets) if allow_legacy_aliases else set(published)
        code = 'invalid_tolerance_preset'
    elif field == 'stall_guard_preset':
        if 'stall_guard' not in profile.supports:
            raise ToolInputError(
                'unsupported_capability: stall_guard_preset',
                field_path=field_path,
                actual=val,
                suggestion='stall_guard_preset is not supported on this robot; omit stall_guard_preset.',
            )
        is_default_robot = profile.robot_model_id == embodiment_or_default(None).robot_model_id
        published = [name for name in SCHEMA_STALL_GUARD_PRESETS if name in profile.stall_guard_presets_m]
        accepted = (
            set(profile.stall_guard_presets_m)
            if (allow_legacy_aliases and is_default_robot)
            else set(published)
        )
        if (
            isinstance(val, str)
            and val not in accepted
            and not is_default_robot
            and val in profile.stall_guard_presets_m
        ):
            from .contract_builders import build_resolved_run_contract

            robot_label = build_resolved_run_contract(profile=profile).scene.display_name
            err = ToolInputError(
                f"unsupported_capability: stall_guard_preset {val} (presets on this {robot_label}: {', '.join(published)})",
                field_path=field_path,
                actual=val,
                suggestion=f"Choose one of the supported stall_guard_preset values on this robot: {', '.join(published)}.",
                minimal_example={'stall_guard_preset': published[0]} if published else None,
            )
            err.code = 'unsupported_capability'
            raise err
        code = 'invalid_stall_guard_preset'
    elif field == 'grip_guard_preset':
        if profile.gripper.empty_close_aperture_m is None:
            raise ToolInputError(
                'invalid_grip_guard_preset',
                field_path=field_path,
                actual=val,
                suggestion='Named grip_guard_preset values require a measured empty-close reading on this robot; use min_aperture_m / max_aperture_m.',
            )
        is_default_robot = profile.robot_model_id == embodiment_or_default(None).robot_model_id
        published = ['none', *(name for name in SCHEMA_GRIP_GUARD_PRESETS if name in profile.gripper.preset_margins_m)]
        accepted = (
            set(profile.gripper.preset_margins_m)
            if (allow_legacy_aliases and is_default_robot)
            else set(published)
        )
        code = 'invalid_grip_guard_preset'
    elif field == 'joint_travel_preset':
        if 'joint_travel' not in profile.supports:
            raise ToolInputError(
                'unsupported_capability: joint_travel_preset',
                field_path=field_path,
                actual=val,
                suggestion='joint_travel_preset is not supported on this robot; omit joint_travel_preset.',
            )
        published = list(joint_travel_presets())
        accepted = set(published)
        code = 'invalid_joint_travel_preset'
    elif field == 'clearance_preset':
        if 'clearance' not in profile.supports:
            raise ToolInputError(
                'unsupported_capability: clearance_preset',
                field_path=field_path,
                actual=val,
                suggestion='clearance_preset is not supported on this robot; omit clearance_preset.',
            )
        published = list(CLEARANCE_PRESETS)
        accepted = set(published)
        code = 'invalid_clearance_preset'
    elif field == 'target_exemption_preset':
        if 'review_proxies' not in profile.supports:
            raise ToolInputError(
                'unsupported_capability: target_exemption_preset',
                field_path=field_path,
                actual=val,
                suggestion='target_exemption_preset is not supported on this robot; omit target_exemption_preset.',
            )
        published = list(TARGET_EXEMPTION_PRESETS)
        accepted = set(published)
        code = 'invalid_target_exemption_preset'
    elif field == 'compliance_preset':
        published = list(SCHEMA_COMPLIANCE_PRESETS)
        accepted = set(published)
        code = 'invalid_compliance_preset'
    else:
        return
    if not isinstance(val, str) or val not in accepted:
        raise ToolInputError(
            code,
            field_path=field_path,
            actual=val,
            suggestion=f"Choose one of the supported {field} values on this robot: {', '.join(published)}.",
            minimal_example={field: published[0]} if published else None,
        )


def validate_raw_action_presets(args, embodiment=None) -> None:
    """在 plan_update 与受审 Program 投影前，对原始 robot_action 请求校验模式字段边界与 6 类预设合法性。"""
    if not isinstance(args, dict):
        return
    profile = _resolve_profile(embodiment)
    args = normalize_robot_action_args(args, embodiment)
    mode = args.get('mode', _default_action_mode(embodiment))
    is_inline_execute = (
        mode == 'execute'
        and 'plan_id' not in args
        and any(k in args for k in ('stages', 'source_plan_id'))
    )
    is_cached_clean_confirm = (
        mode == 'execute_if_clean'
        and 'plan_id' in args
        and not any(k in args for k in ('stages', 'source_plan_id', 'skip_failed_stage'))
    )
    if mode == 'inspect':
        if args.get('plan_update') is not None or bool(args.get('auto_execute_if_clean', False)):
            raise ValueError('robot_action_inspect_has_command_fields')
        if set(args) - (_INSPECT_ALLOWED_FIELDS | {'plan_update', 'auto_execute_if_clean'}):
            raise ValueError('robot_action_inspect_has_command_fields')
        return
    if (mode == 'execute' and not is_inline_execute) or is_cached_clean_confirm:
        if 'plan_id' not in args:
            raise ValueError('robot_action_requires_plan_id')
        if set(args) - _EXECUTE_ALLOWED_FIELDS:
            raise ValueError('cached_batch_commands_cannot_be_changed')
        if 'post_measure' in args and args['post_measure'] is not None:
            validate_post_measure(args['post_measure'], profile=profile)
        return
    if mode == 'reach':
        if 'reach' not in profile.supports:
            return
        if set(args) - REACH_REQUEST_FIELDS:
            raise ValueError('robot_action_reach_has_unsupported_fields')
        _check_preset_value(args, 'tolerance_preset', ('tolerance_preset',), profile=profile, allow_legacy_aliases=True)
        for idx, stage in enumerate(args.get('stages') or []):
            if isinstance(stage, dict) and stage.get('kind') == 'move':
                _check_preset_value(
                    stage, 'tolerance_preset', ('stages', idx, 'tolerance_preset'),
                    profile=profile, allow_legacy_aliases=False,
                )
        return
    if mode in ('preview', 'preflight', 'direct', 'execute_if_clean') or is_inline_execute:
        if set(args) - _PLANNING_ALLOWED_FIELDS:
            raise ValueError('robot_action_preview_has_execute_or_inspect_fields')
        if 'stage_defaults' in args and args['stage_defaults'] is not None:
            if not isinstance(args.get('stages'), list):
                raise ValueError('stage_defaults_requires_inline_stages')
            if isinstance(args['stage_defaults'], dict):
                for field in ('tolerance_preset', 'stall_guard_preset', 'grip_guard_preset', 'joint_travel_preset', 'compliance_preset'):
                    _check_preset_value(
                        args['stage_defaults'], field, ('stage_defaults', field),
                        profile=profile, allow_legacy_aliases=False,
                    )
        validate_pose_alternatives_in_args(args)
        if 'post_measure' in args and args['post_measure'] is not None:
            validate_post_measure(args['post_measure'], profile=profile)
        if 'visual_guard' in args and args['visual_guard'] is not None:
            from .visual_guard import validate_visual_guard
            validate_visual_guard(args['visual_guard'])
        for field in _BATCH_PRESET_FIELDS:
            _check_preset_value(args, field, (field,), profile=profile, allow_legacy_aliases=True)
        stages = args.get('stages')
        if isinstance(stages, list):
            for idx, stage in enumerate(stages):
                if not isinstance(stage, dict):
                    continue
                kind = stage.get('kind')
                stage_fields = (
                    _MOVE_STAGE_PRESET_FIELDS if kind in ('move', 'grasp_at', 'place_at', 'look_at')
                    else ('grip_guard_preset',) if kind == 'gripper'
                    else ()
                )
                for field in stage_fields:
                    _check_preset_value(
                        stage, field, ('stages', idx, field),
                        profile=profile, allow_legacy_aliases=False,
                    )
        overrides = args.get('stage_overrides')
        if isinstance(overrides, dict):
            for sid, patch in overrides.items():
                if isinstance(patch, dict):
                    for field in _MOVE_STAGE_PRESET_FIELDS:
                        _check_preset_value(
                            patch, field, ('stage_overrides', sid, field),
                            profile=profile, allow_legacy_aliases=True,
                        )
        elif isinstance(overrides, list):
            for idx, item in enumerate(overrides):
                if not isinstance(item, dict):
                    continue
                for field in _MOVE_STAGE_PRESET_FIELDS:
                    _check_preset_value(
                        item, field, ('stage_overrides', idx, field),
                        profile=profile, allow_legacy_aliases=True,
                    )
                nested = item.get('overrides')
                if isinstance(nested, dict):
                    for field in _MOVE_STAGE_PRESET_FIELDS:
                        _check_preset_value(
                            nested, field, ('stage_overrides', idx, 'overrides', field),
                            profile=profile, allow_legacy_aliases=True,
                        )


def _preview_downgrade_reasons(summary, args=None, harness=None):
    """检查 preview/preflight 产物是否存在硬阻断风险（严格仅限本体运动学/安全拒绝或显式障碍冲突），环境几何提示绝不阻断。"""
    if not isinstance(summary, dict) or summary.get('status') != 'planned':
        return ['preview_not_planned']
    reasons = []
    safety = summary.get('motion_safety')
    if isinstance(safety, dict) and safety.get('status') not in (None, 'pass'):
        reasons.append('motion_safety_reject')
    grasp_review = summary.get('grasp_3d_review')
    if isinstance(grasp_review, dict):
        if grasp_review.get('blocking_risks'):
            reasons.append('grasp_3d_blocking_risks')
        elif (
            harness is not None
            and 'jaw_grasp_centre' in embodiment_of(harness).pose_inputs
            and (
                grasp_review.get('status') not in (None, 'aligned')
                or grasp_review.get('warnings')
                or grasp_review.get('risk_flags')
            )
        ):
            reasons.append('grasp_3d_review_warnings')
    geom_review = summary.get('geometry_review')
    if isinstance(geom_review, dict) and any(_is_blocking_geometry_risk(r) for r in (geom_review.get('risks') or [])):
        reasons.append('geometry_review_risks')
    path_check = summary.get('path_check')
    if isinstance(path_check, dict) and path_check.get('status') != 'clear':
        reasons.append('path_check_collisions' if path_check.get('status') == 'collisions' else 'path_check_unavailable')
    if harness is not None and embodiment_of(harness).clock != 'simulated_steps':
        for arm in _closed_jaw_before_grasp_arms(args, harness):
            reasons.append(f'closed_jaw_before_grasp:{arm}')
            break
    return reasons


def preview_downgrade_reasons_for_args(runtime, args, summary=None) -> list[str]:
    """统一将新建、source_plan_id 续跑、修补计划与零游标初始缓存计划解析为展开后的阶段参数再复核清洁度。"""
    if not isinstance(args, dict):
        return _preview_downgrade_reasons(summary, args=None, harness=runtime) if summary is not None else []
    if (
        'plan_id' in args
        and not any(k in args for k in ('stages', 'source_plan_id', 'skip_failed_stage'))
    ):
        record = _lookup(runtime, args['plan_id'])
        plan_summary = summary if isinstance(summary, dict) else record.get('summary')
        if not isinstance(plan_summary, dict) or plan_summary.get('status') != 'planned':
            return []
        if type(plan_summary.get('executed_batch_native_steps')) is not int or plan_summary['executed_batch_native_steps'] != 0:
            return []
        if plan_summary.get('plan_revision', 0) != 0 or plan_summary.get('last_action_id'):
            return []
        expanded_args = record.get('source_args')
        if not isinstance(expanded_args, dict):
            expanded_args = {'stages': record.get('raw_stages') or record.get('source_stages') or []}
        return _preview_downgrade_reasons(plan_summary, args=expanded_args, harness=runtime)
    if 'source_plan_id' in args:
        from .plan_continuation import resolve_continuation_args
        expanded_args, _ = resolve_continuation_args(runtime, args)
        return _preview_downgrade_reasons(summary, args=expanded_args, harness=runtime)
    if 'plan_id' in args:
        from .batch_repair import build_repaired_args
        expanded_args = build_repaired_args(runtime, args, _lookup)
        return _preview_downgrade_reasons(summary, args=expanded_args, harness=runtime)
    return _preview_downgrade_reasons(summary, args=args, harness=runtime)


def _is_preview_clean(summary, args=None, harness=None):
    """判断 preview 产物是否满足直通执行条件（无规划失败、无本体运动安全拒绝、无显式障碍冲突）。"""
    return len(_preview_downgrade_reasons(summary, args=args, harness=harness)) == 0


def _apply_plan_update(harness, plan_update, args, correlation):
    """在 robot_action 内部顺带原子执行 task_plan 的 submit 或 update，消灭独立 task_plan 回合。"""
    if not isinstance(plan_update, dict) or not plan_update:
        return None
    tp = getattr(harness, 'task_planning', None)
    if tp is None:
        return None
    with harness.lock:
        previous = tp.current(harness.identity)
        op = 'update' if previous is not None else 'submit'
        tp_args = {'operation': op, **deepcopy(plan_update)}
        if 'ledger' in tp_args and isinstance(tp_args['ledger'], list):
            normalized_ledger = []
            seen_ids = set()
            for idx, item in enumerate(tp_args['ledger'][:3]):
                if not isinstance(item, dict):
                    continue
                expected = str(item.get('expected') or item.get('event') or item.get('step') or '').strip()
                if not expected:
                    continue
                lid = str(item.get('id') or f'L{idx + 1}').strip()
                while lid in seen_ids:
                    lid = f'{lid}_{idx + 1}'
                seen_ids.add(lid)
                raw_st = str(item.get('status') or 'pending').strip()
                if raw_st == 'completed':
                    st = 'supported'
                elif raw_st in ('pending', 'supported', 'contradicted', 'unknown'):
                    st = raw_st
                else:
                    st = 'pending'
                basis = str(item.get('basis') or 'unknown').strip() or 'unknown'
                next_check = str(item.get('next_check') or 'After current action observation').strip()
                normalized_ledger.append({
                    'id': lid[:80],
                    'expected': expected[:800],
                    'status': st,
                    'basis': basis[:800],
                    'next_check': next_check[:800],
                })
            tp_args['ledger'] = normalized_ledger
        elif op == 'submit' and 'ledger' not in tp_args:
            tp_args['ledger'] = []
        obs = getattr(harness, 'latest', None)
        if obs is None and hasattr(harness, 'current_observation'):
            try:
                obs = harness.current_observation()
            except Exception:
                obs = None
        if args.get('observation_id'):
            tp_args['observation_id'] = args['observation_id']
        elif isinstance(obs, dict) and obs.get('observation_id'):
            tp_args['observation_id'] = obs['observation_id']
        return tp.call(tp_args, harness.identity, obs, correlation)


def _render_downgraded_overlay(harness, summary, camera_id=None):
    """在降级返回计划摘要且显式请求 image_delivery='all' 时，按需渲染候选轨迹叠加图。"""
    import json
    from .inspection import _trajectory_image
    _, raw_traj = harness.store.resolve_artifact(summary['trajectory_ref'], allowed_scopes=('actor',))
    prof = embodiment_of(harness)
    fallback_cam = prof.overview_camera or (prof.cameras[0] if prof.cameras else 'cam_head')
    overlay_meta, images = _trajectory_image(
        harness, json.loads(raw_traj), camera_id or fallback_cam
    )
    summary['trajectory_overlay'] = overlay_meta
    return images


def _dispatch(harness, args, correlation=None):
    from jsonschema import validate
    profile = embodiment_of(harness)
    resolved_contract = getattr(harness, 'resolved_contract', None)
    contract_ns = robot_action_contract(profile, contract=resolved_contract)
    from .stage_defaults import prepare_stage_defaults_for_validation
    args = coerce_schema_string_booleans(args, contract_ns.tool['inputSchema'])
    args = normalize_robot_action_args(args, harness)
    # The run's contract: the same build(profile, contract=...) the registry publishes (fields this embodiment cannot
    # honour are absent, so they fail here instead of being accepted and rejected or ignored later).
    validate(prepare_stage_defaults_for_validation(args), contract_ns.tool['inputSchema'])
    correlation = correlation or {}
    args = dict(args)
    default_mode = _default_action_mode(harness, correlation=correlation)
    if args.get('mode') == 'reach':
        # Read-only IK query: refused with plan_update / auto_execute_if_clean before either could act.
        if callable(getattr(getattr(harness, 'robot', None), 'reach_batch', None)):
            validate_raw_action_presets(args, harness)
        return ToolOutput(_reach(harness, args, correlation), kind="data").response()
    validate_raw_action_presets(args, harness)
    if 'image_delivery' in args and args.get('mode', default_mode) != 'inspect' and args['image_delivery'] not in IMAGE_DELIVERY_MODES:
        raise ValueError('invalid_image_delivery')
    plan_update = args.pop('plan_update', None)
    auto_execute_if_clean = bool(args.pop('auto_execute_if_clean', False))
    mode = args.get('mode', default_mode)
    is_inline_execute = (
        mode == 'execute'
        and 'plan_id' not in args
        and any(k in args for k in ('stages', 'source_plan_id'))
    )
    is_cached_clean_confirm = (
        mode == 'execute_if_clean'
        and 'plan_id' in args
        and not any(k in args for k in ('stages', 'source_plan_id', 'skip_failed_stage'))
    )
    plan_update_receipt = _apply_plan_update(harness, plan_update, args, correlation) if plan_update is not None else None
    if is_cached_clean_confirm:
        requested_camera_id = args.get('camera_id')
        for benign_key in ('observation_id', 'timeout_s', 'camera_id', 'detail'):
            args.pop(benign_key, None)
        if set(args) - {'mode', 'plan_id', 'action_id', 'image_delivery', 'post_measure', 'expected_cursor', 'expected_revision'}:
            raise ValueError('cached_batch_commands_cannot_be_changed')
        exec_args = dict(args, mode='execute')
        has_prior_action = False
        if exec_args.get('action_id'):
            try:
                harness.store.read('action_request', exec_args['action_id'])
                has_prior_action = True
            except KeyError:
                has_prior_action = False
        if not has_prior_action:
            record = _lookup(harness, exec_args['plan_id'])
            cached_summary = record.get('summary') or {}
            if (
                exec_args.get('expected_cursor', 0) == 0
                and exec_args.get('expected_revision', 0) == 0
            ):
                downgrade_reasons = preview_downgrade_reasons_for_args(harness, exec_args, summary=cached_summary)
                if downgrade_reasons:
                    out_summary = deepcopy(cached_summary)
                    out_summary['downgraded_from_execute_if_clean'] = True
                    out_summary['downgrade_reasons'] = downgrade_reasons
                    out_summary.setdefault('physics_advanced', False)
                    out_summary.setdefault('executed_native_steps', 0)
                    if plan_update_receipt is not None:
                        out_summary['plan_update_receipt'] = plan_update_receipt
                    images = (
                        _render_downgraded_overlay(harness, out_summary, camera_id=requested_camera_id)
                        if exec_args.get('image_delivery') == 'all' and out_summary.get('trajectory_ref')
                        else []
                    )
                    return ToolOutput(out_summary, extra_content=tuple(images), kind="plan", projection="action_plan").response()
        return _execute(harness, exec_args, correlation)
    if mode in ('preview', 'preflight', 'direct', 'execute_if_clean') or is_inline_execute:
        if set(args) - (_PLANNING_ALLOWED_FIELDS - {'plan_update', 'auto_execute_if_clean'}):
            raise ValueError('robot_action_preview_has_execute_or_inspect_fields')
        if 'observation_id' not in args:
            raise ValueError('robot_action_requires_observation_id')
        repair_report = None
        if 'plan_id' in args:
            from .batch_repair import build_repaired_args
            repair_report = {}
            args = build_repaired_args(harness, args, _lookup, repair_report=repair_report)
        render_overlay = (
            mode == 'preview'
            and not auto_execute_if_clean
            and args.get('image_delivery') != 'none'
        )
        defer_fk_persist = (mode == 'execute_if_clean' or auto_execute_if_clean) and not render_overlay
        summary, images = _preview(
            harness,
            args,
            correlation,
            render_overlay=render_overlay,
            repair_report=repair_report,
            defer_fk_persist=defer_fk_persist,
        )
        plan_id = summary.get('plan_id') if isinstance(summary, dict) else None
        try:
            if plan_update_receipt is not None and isinstance(summary, dict):
                summary['plan_update_receipt'] = plan_update_receipt
            exec_passthrough = {k: args[k] for k in ('action_id', 'image_delivery', 'post_measure') if k in args}
            if mode == 'direct' or is_inline_execute:
                if summary.get('status') == 'planned':
                    return _execute(harness, dict(plan_id=summary['plan_id'], **exec_passthrough), correlation)
                summary = dict(summary, receipt=dict(status=summary.get('status', 'rejected'),
                    reason=summary.get('reason'), failed_stage_id=summary.get('failed_stage_id'),
                    failed_arm=summary.get('failed_arm'), physics_advanced=False, executed_native_steps=0,
                    **({k: deepcopy(summary[k]) for k in (
                        'feasible_approach_tilt_angles_deg', 'failure_hint',
                        'failure_feedback', 'effective_pose_index', 'pose_alternatives_report',
                    ) if k in summary})))
            elif mode == 'execute_if_clean' or auto_execute_if_clean:
                downgrade_reasons = preview_downgrade_reasons_for_args(harness, args, summary=summary)
                if not downgrade_reasons:
                    return _execute(harness, dict(plan_id=summary['plan_id'], **exec_passthrough), correlation)
                if defer_fk_persist and isinstance(plan_id, str):
                    _finalize_deferred_fk_evidence(harness, plan_id, raise_on_error=True)
                if isinstance(summary, dict) and summary.get('status') == 'planned':
                    summary['downgraded_from_execute_if_clean'] = True
                    summary['downgrade_reasons'] = downgrade_reasons
                    summary.setdefault('physics_advanced', False)
                    summary.setdefault('executed_native_steps', 0)
                    if args.get('image_delivery') == 'all' and summary.get('trajectory_ref'):
                        images = _render_downgraded_overlay(harness, summary, camera_id=args.get('camera_id'))
            return ToolOutput(summary, extra_content=tuple(images), kind="plan", projection="action_plan").response()
        finally:
            if defer_fk_persist and isinstance(plan_id, str):
                _finalize_deferred_fk_evidence(harness, plan_id)
    if mode == 'execute':
        if 'plan_id' not in args:
            raise ValueError('robot_action_requires_plan_id')
        # 容忍调用方在确认执行缓存计划时顺带传入不修改动作阶段的上下文元字段（如 observation_id、timeout_s）
        for benign_key in ('observation_id', 'timeout_s', 'camera_id', 'detail'):
            args.pop(benign_key, None)
        if set(args)-{'mode', 'plan_id', 'action_id', 'image_delivery', 'post_measure', 'expected_cursor', 'expected_revision'}:
            raise ValueError('cached_batch_commands_cannot_be_changed')
        return _execute(harness, args, correlation)
    if set(args)-_INSPECT_ALLOWED_FIELDS:
        raise ValueError('robot_action_inspect_has_command_fields')
    if sum(key in args for key in ('plan_id','action_id','trajectory_ref')) != 1:
        raise ValueError('inspect_requires_one_plan_action_or_trajectory_reference')
    from .inspection import inspect_trajectory
    inspection = {key: value for key,value in args.items() if key not in ('mode', 'plan_id','action_id')}
    prefix=[]
    if 'plan_id' in args:
        _finalize_deferred_fk_evidence(harness, args['plan_id'])
        record = _lookup(harness, args['plan_id'])
        inspection['trajectory_ref']=record['trajectory_ref']
        prefix=ToolOutput(deepcopy(record['summary']), projection='owner_record').content_parts()
    elif 'action_id' in args:
        action=harness.store.read('action_request',args['action_id'])
        if any(action.get(key)!=harness.identity[key] for key in IDENTITY):
            raise ValueError('stale_environment_identity')
        stored=harness.store.read_state('unified_action_feedback',args['action_id'])
        if stored is None:
            from .trajectory_feedback import build_action_trajectory_feedback
            feedback,_=build_action_trajectory_feedback(harness,action,harness.store.read('action_receipt',args['action_id']),correlation,diagnostic=True)
            if not feedback.get('trajectory_feedback_ref'):
                return ToolOutput(dict(action_id=args['action_id'],available=False,trajectory_feedback=feedback)).response()
            stored=dict(trajectory_ref=feedback['trajectory_feedback_ref'],identity=deepcopy(harness.identity))
            harness.store.set_state('unified_action_feedback',args['action_id'],stored)
        inspection['trajectory_ref']=stored['trajectory_ref']
        inspection.setdefault('path_kind','measured')
    content = inspect_trajectory(harness, inspection, correlation, cached_action=True, structured=True)
    inspected_data = deepcopy(content[0].value)
    if 'plan_id' in args:
        plan_data = dict(deepcopy(record['summary']), inspection=inspected_data)
        return ToolResponse(prefix+content, data=plan_data, kind="plan", data_projection="action_plan")
    return ToolResponse(prefix+content, data=dict(inspected_data, available=True), kind="data", data_projection="owner_record")


def dispatch(harness, args, correlation=None):
    """Replay the same tool call without planning, execution or postprocessing."""
    from ...core.contracts import digest
    correlation = correlation or {}
    eff_mode = args.get('mode') or _default_action_mode(harness, correlation=correlation)
    key = (correlation.get('program_id'), correlation.get('tool_call_id'), eff_mode)
    cache = None
    if key[1]:
        cache = slot_get(harness, UNIFIED_TOOL_RESULTS_SLOT, legacy_attr='_unified_tool_results')
        prior = cache.get(key)
        if prior is not None:
            if prior[0] != digest(args):
                raise ValueError('robot_action_tool_call_content_conflict')
            return deepcopy(prior[1])
    result = _dispatch(harness, args, correlation)
    if key[1] and isinstance(cache, dict):
        cache[key] = (digest(args), deepcopy(result))
        while len(cache) > 128:
            cache.pop(next(iter(cache)))
    return result
