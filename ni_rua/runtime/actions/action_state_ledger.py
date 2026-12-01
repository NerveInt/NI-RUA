"""会话级动作状态账本 (Action-State Ledger) 与重复失败热点告警。"""
from copy import deepcopy
import math

import numpy as np

from ...core.config import motion_thresholds
from ...core.contracts import IDENTITY
from ...core.episode_state import StateSlot, slot_get
from ...perception.external.object_table import (
    _is_held_table_row,
    _principal_yaw_delta_deg,
    _table_has_persistent_ids,
    compute_object_table_delta,
)

ACTION_STATE_LEDGER_SLOT: StateSlot[dict] = StateSlot(
    "action_state_ledger",
    lambda: dict(actions_executed=0, recent_outcomes=[], failed_hotspots=[]),
    scope="episode",
)

_DEFAULT_THRESHOLDS = motion_thresholds()
HOTSPOT_RADIUS_M = _DEFAULT_THRESHOLDS["hotspot_xy_radius_m"]
HOTSPOT_XY_RADIUS_M = _DEFAULT_THRESHOLDS["hotspot_xy_radius_m"]
HOTSPOT_Z_RADIUS_M = _DEFAULT_THRESHOLDS["hotspot_z_radius_m"]
MAX_RECENT_OUTCOMES = _DEFAULT_THRESHOLDS["ledger_max_recent_outcomes"]
MAX_HOTSPOTS = _DEFAULT_THRESHOLDS["ledger_max_hotspots"]


def _ledger(harness):
    """获取当前 episode 绑定的动作状态账本；环境或局切换时由 EpisodeStateLedger 自动重置。"""
    ledger = slot_get(harness, ACTION_STATE_LEDGER_SLOT, legacy_attr="_action_state_ledger")
    if not isinstance(ledger, dict):
        ledger = dict(actions_executed=0, recent_outcomes=[], failed_hotspots=[])
    return ledger


def _stage_target_pos(stage):
    own = stage.get("action") or {}
    gp = own.get("input_grasp_pose")
    if isinstance(gp, dict) and isinstance(gp.get("position_m"), list) and len(gp["position_m"]) == 3:
        return [round(float(v), 4) for v in gp["position_m"]]
    waypoints = (own.get("path") or {}).get("waypoints") or []
    arm = stage.get("arm")
    if waypoints and arm and isinstance(waypoints[-1].get(arm), dict):
        pos = waypoints[-1][arm].get("position_m")
        if isinstance(pos, list) and len(pos) == 3:
            return [round(float(v), 4) for v in pos]
    return None


def _extract_stage_failure_telemetry(receipt, failed_stage_id, arm):
    sr = ((receipt.get("stage_results") or {}).get(failed_stage_id or "")) or {}
    ee = sr.get("endpoint_error") or {}
    pos_err = ee.get("position_error_m")
    cf = (((sr.get("grasp_contact_feedback") or {}).get("arms") or {}).get(arm or "")) or {}
    actual_contact = cf.get("actual_contact_position_m") if cf.get("available") else None
    shortfall = cf.get("approach_shortfall_m") if cf.get("available") else None
    out = {}
    if isinstance(pos_err, (int, float)) and math.isfinite(pos_err):
        out["position_error_m"] = round(float(pos_err), 4)
    if isinstance(actual_contact, list) and len(actual_contact) == 3:
        out["actual_contact_m"] = [round(float(x), 4) for x in actual_contact]
    if isinstance(shortfall, (int, float)) and math.isfinite(shortfall):
        out["shortfall_m"] = round(float(shortfall), 4)
    return out


def attribute_contact_block_3d(harness, action, receipt, fallback_pos=None, *, object_table=None):
    """结合显式传入或已缓存的 3D object_table 对受阻/失败接触位置做三维物体表面归因（返回 contact_object_3d 并挂载到 contact_block_summary）。"""
    obs_id = (action or {}).get("based_on_observation_id")
    table = object_table
    if table is None and obs_id:
        from ...perception.external.obs3d import attached_table
        table = attached_table(harness, obs_id)
    if not isinstance(table, dict) or not table.get("rows"):
        return None
    summary = (receipt or {}).get("contact_block_summary")
    pos = None
    if isinstance(summary, dict):
        pos = summary.get("actual_contact_position_m") or summary.get("measured_position_m") or summary.get("target_position_m")
    if not (isinstance(pos, list) and len(pos) == 3):
        pos = fallback_pos
    if not (isinstance(pos, list) and len(pos) == 3):
        return None
    try:
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    except (TypeError, ValueError, IndexError):
        return None
    columns = list(table.get("columns") or [])
    best_row, best_dist = None, math.inf
    for raw in table.get("rows") or []:
        if not isinstance(raw, (list, tuple)) or len(raw) < 2:
            continue
        row = dict(zip(columns, raw))
        if not row.get("id"):
            continue
        if str(row.get("support") or "").startswith("held_") or row.get("quality") == "held_fk_depth":
            continue
        c = row.get("centre_m")
        if not isinstance(c, (list, tuple)) or len(c) != 3:
            continue
        try:
            cx_cand, cy_cand, _ = float(c[0]), float(c[1]), float(c[2])
            dist = math.hypot(px - cx_cand, py - cy_cand)
            reach = max(0.5 * float(row.get("length") or 0.0) + 0.04, 0.5 * float(row.get("width") or 0.0) + 0.04, 0.075)
        except (TypeError, ValueError):
            continue
        if dist <= reach and dist < best_dist:
            best_row, best_dist = row, dist
    if best_row is None:
        return None
    cx, cy, cz = (float(v) for v in best_row["centre_m"])
    top_z = float(best_row["top_z"]) if isinstance(best_row.get("top_z"), (int, float)) else cz
    bottom_z = float(best_row["bottom_z"]) if isinstance(best_row.get("bottom_z"), (int, float)) else None
    dx, dy = round(px - cx, 4), round(py - cy, 4)
    dz_top = round(pz - top_z, 4)
    attr = dict(
        id=best_row["id"],
        centre_m=[round(cx, 4), round(cy, 4), round(cz, 4)],
        top_z=round(top_z, 4),
        bottom_z=round(bottom_z, 4) if bottom_z is not None else None,
        xy_offset_from_centre_m=[dx, dy],
        xy_distance_m=round(best_dist, 4),
        height_above_top_m=dz_top,
        diagnosis=(
            f"Contact/stop near 3D object {best_row['id']} (centre={[round(cx,3),round(cy,3),round(cz,3)]}, top_z={top_z:.3f}m, "
            f"xy_offset=[{dx:+.3f},{dy:+.3f}]m, dz_from_top={dz_top:+.3f}m)."
        ),
    )
    if isinstance(summary, dict):
        summary["contact_object_3d"] = deepcopy(attr)
    return attr


def record_object_table_delta(harness, before_obs_id, after_obs_id, delta):
    """将最近一次动作前后的 3D 物体位移差分写入会话动作账本。"""
    if not isinstance(delta, dict):
        return
    ledger = _ledger(harness)
    ledger["last_object_delta"] = dict(
        before_observation_id=before_obs_id,
        after_observation_id=after_obs_id,
        **deepcopy(delta),
    )


def _within_hotspot(p, hp):
    xy_dist = float(np.linalg.norm(p[:2] - hp[:2]))
    z_dist = abs(float(p[2] - hp[2]))
    return xy_dist <= HOTSPOT_XY_RADIUS_M and z_dist <= HOTSPOT_Z_RADIUS_M


def _clear_resolved_hotspots(hotspots, arm, pos):
    p = np.asarray(pos, dtype=float)
    hotspots[:] = [
        item
        for item in hotspots
        if item.get("arm") != arm
        or float(np.linalg.norm(p[:2] - np.asarray(item["position_m"], dtype=float)[:2])) > HOTSPOT_XY_RADIUS_M
    ]


def _upsert_hotspot(hotspots, arm, pos, reason, plan_id, telemetry=None):
    p = np.asarray(pos, dtype=float)
    telemetry = telemetry or {}
    for item in hotspots:
        if item.get("arm") == arm:
            hp = np.asarray(item["position_m"], dtype=float)
            if _within_hotspot(p, hp):
                item["failure_count"] += 1
                item["last_reason"] = reason
                item["last_plan_id"] = plan_id
                item["position_m"] = [round(float(v), 4) for v in (0.5 * (hp + p))]
                item.update(telemetry)
                return
    entry = dict(
        arm=arm,
        position_m=[round(float(v), 4) for v in pos],
        failure_count=1,
        last_reason=reason,
        last_plan_id=plan_id,
    )
    entry.update(telemetry)
    hotspots.append(entry)
    while len(hotspots) > MAX_HOTSPOTS:
        hotspots.pop(0)


def _is_exploratory_contact_exempt_stage(harness, action, stage) -> bool:
    """Return True when ``stage`` is a compliant/contact_stop probe exempt from 2.5 cm hotspot lockouts."""
    if not isinstance(stage, dict) or stage.get("kind") != "move":
        return False
    own = stage.get("action") if isinstance(stage.get("action"), dict) else {}
    path = own.get("path") if isinstance(own.get("path"), dict) else {}
    stall_preset = (
        path.get("stall_guard_preset")
        or stage.get("stall_guard_preset")
        or (action.get("stall_guard_preset") if isinstance(action, dict) else None)
    )
    comp = (
        path.get("compliance")
        or stage.get("compliance")
        or (action.get("compliance") if isinstance(action, dict) else None)
    )
    comp_mode = comp.get("mode") if isinstance(comp, dict) else None
    is_compliant_probe = (stall_preset == "contact_stop") or (
        comp_mode in ("directional_contact", "compliant_push", "articulated_arc", "hinged_arc")
    )
    if not is_compliant_probe:
        return False

    contract = getattr(harness, "resolved_contract", None)
    sup = getattr(contract, "supervision", None)
    explicit_exempt = getattr(harness, "exploratory_contact_exempt", None)
    if explicit_exempt is False or (sup is not None and not sup.exploratory_contact_exempt):
        return False
    regime = (
        getattr(harness, "interaction_regime", None)
        or getattr(sup, "interaction_regime", "tabletop_prehensile")
    )
    return bool(
        explicit_exempt is True
        or regime in ("articulated_manipulation", "non_prehensile_pushing")
        or comp_mode in ("directional_contact", "compliant_push", "articulated_arc", "hinged_arc")
    )


def compute_wiener_shrunk_nudge_standalone(
    target_pos_world_m,
    closed_mid_world_m,
    *,
    R_world_camera=None,
    noise_std_camera_m=(0.008, 0.008, 0.018),
    depth_scale_source=None,
    consecutive_misses_on_object: int = 0,
    prev_camera_delta_m=None,
) -> dict:
    """NaN-safe Wiener/Stein ray-shrunk directional nudge with 2-strike / sign-flip suppression (§1.2.6)."""
    try:
        from ...robot.motion.contact_diagnostics import compute_wiener_shrunk_directional_nudge
        return compute_wiener_shrunk_directional_nudge(
            target_pos_world_m,
            closed_mid_world_m,
            R_world_camera=R_world_camera,
            noise_std_camera_m=noise_std_camera_m,
            depth_scale_source=depth_scale_source,
            consecutive_misses_on_object=consecutive_misses_on_object,
            prev_camera_delta_m=prev_camera_delta_m,
        )
    except ImportError:
        pass

    t_arr = np.asarray(target_pos_world_m, dtype=np.float64).reshape(3)
    m_arr = np.asarray(closed_mid_world_m, dtype=np.float64).reshape(3)
    R_mat = np.eye(3, dtype=np.float64) if R_world_camera is None else np.asarray(R_world_camera, dtype=np.float64).reshape(3, 3)
    s_arr = np.asarray(noise_std_camera_m, dtype=np.float64).reshape(3)
    d_w = t_arr - m_arr
    if not (np.isfinite(d_w).all() and np.isfinite(R_mat).all()):
        return {
            "raw_offset_in_planning_frame_m": [0.0, 0.0, 0.0],
            "offset_in_planning_frame_m": [0.0, 0.0, 0.0],
            "camera_frame_delta_m": [0.0, 0.0, 0.0],
            "shrinkage_gains_camera": [0.0, 0.0, 0.0],
            "recommend_wrist_zoom": True,
        }
    d_c = R_mat.T @ d_w
    gains = np.zeros(3, dtype=np.float64)
    sign_flip = False
    non_finite_noise = False
    prev_arr = (
        np.asarray(prev_camera_delta_m, dtype=np.float64).reshape(3)
        if isinstance(prev_camera_delta_m, (list, tuple)) and len(prev_camera_delta_m) == 3
        else None
    )
    for j in range(3):
        dc_j = float(d_c[j])
        sj = float(s_arr[j])
        if not math.isfinite(sj) or sj < 0.0:
            gains[j] = 0.0
            non_finite_noise = True
            continue
        if not math.isfinite(dc_j) or abs(dc_j) <= sj or (j == 2 and depth_scale_source == "unscaled_relative"):
            gains[j] = 0.0
        else:
            gains[j] = max(0.0, 1.0 - (sj / dc_j) ** 2)
        if prev_arr is not None and math.isfinite(prev_arr[j]) and abs(dc_j) > sj and abs(float(prev_arr[j])) > sj:
            if dc_j * float(prev_arr[j]) < 0.0:
                sign_flip = True
    recommend_zoom = bool(int(consecutive_misses_on_object) >= 2 or sign_flip or non_finite_noise)
    if recommend_zoom:
        gains[:] = 0.0
    nudge_w = R_mat @ (gains * d_c)
    return {
        "raw_offset_in_planning_frame_m": [round(float(v), 5) + 0.0 for v in d_w],
        "offset_in_planning_frame_m": [0.0, 0.0, 0.0] if recommend_zoom else [round(float(v), 5) + 0.0 for v in nudge_w],
        "camera_frame_delta_m": [round(float(v), 5) + 0.0 for v in d_c],
        "shrinkage_gains_camera": [round(float(v), 4) + 0.0 for v in gains],
        "recommend_wrist_zoom": recommend_zoom,
    }


def compute_empty_grasp_wiener_diagnosis(harness, action, receipt, *, object_table=None, fallback_pos=None):
    """Compute NaN-safe Wiener/Stein ray-shrunk empty_grasp_diagnosis in planning_frame_id (Roadmap §1.2.6)."""
    if not isinstance(receipt, dict):
        return None
    stop_code = str(receipt.get("checkpoint_reason_code") or receipt.get("stop_reason") or receipt.get("reason") or "")
    failed_sid = receipt.get("failed_stage_id")
    failed_arm = receipt.get("failed_arm")
    sr_map = receipt.get("stage_results") if isinstance(receipt.get("stage_results"), dict) else {}
    sr = sr_map.get(str(failed_sid or "")) if isinstance(sr_map, dict) else {}
    if not isinstance(sr, dict):
        sr = {}
    gx = sr.get("gripper_execution") if isinstance(sr.get("gripper_execution"), dict) else (
        receipt.get("gripper_execution") if isinstance(receipt.get("gripper_execution"), dict) else {}
    )
    is_empty_grasp = (
        stop_code in ("aperture_below_min_m", "grasp_missed", "empty_grasp")
        or str(sr.get("reason") or "") in ("aperture_below_min_m", "grasp_missed")
        or gx.get("guard_status") == "aperture_below_min_m"
    )
    if not is_empty_grasp:
        return None

    obs_id = (action or {}).get("based_on_observation_id")
    table = object_table
    if table is None and obs_id:
        from ...perception.external.obs3d import attached_table
        table = attached_table(harness, obs_id)

    closed_mid = None
    cf = (((sr.get("grasp_contact_feedback") or {}).get("arms") or {}).get(failed_arm or "")) or {}
    if isinstance(cf, dict) and isinstance(cf.get("actual_contact_position_m"), (list, tuple)) and len(cf["actual_contact_position_m"]) == 3:
        closed_mid = [float(v) for v in cf["actual_contact_position_m"]]
    if closed_mid is None and isinstance(fallback_pos, (list, tuple)) and len(fallback_pos) == 3:
        closed_mid = [float(v) for v in fallback_pos]
    if closed_mid is None:
        return None

    target_pos = None
    matched_oid = None
    if isinstance(table, dict) and table.get("rows"):
        cols = list(table.get("columns") or [])
        best_d = math.inf
        for raw in table.get("rows") or []:
            if not isinstance(raw, (list, tuple)) or len(raw) < 2:
                continue
            row = dict(zip(cols, raw))
            c = row.get("centre_m")
            if not isinstance(c, (list, tuple)) or len(c) != 3 or not row.get("id"):
                continue
            try:
                cand = [float(c[0]), float(c[1]), float(c[2])]
                if not all(math.isfinite(x) for x in cand):
                    matched_oid = str(row["id"])
                    target_pos = cand
                    break
                d = math.hypot(cand[0] - closed_mid[0], cand[1] - closed_mid[1])
            except (TypeError, ValueError):
                continue
            if d < best_d and d <= 0.12:
                best_d = d
                target_pos = cand
                matched_oid = str(row["id"])

    if target_pos is None:
        return None

    ledger = _ledger(harness)
    streaks = ledger.setdefault("empty_grasp_streaks", {})
    prev_cam_map = ledger.setdefault("empty_grasp_prev_cam_delta", {})
    obj_key = matched_oid or "unknown"
    consec = int(streaks.get(obj_key, 0)) + 1
    streaks[obj_key] = consec
    prev_cam_delta = prev_cam_map.get(obj_key)

    R_wc = None
    obs = getattr(harness, "latest", None)
    if isinstance(obs, dict):
        pose_sample = obs.get("camera_pose_sample")
        if not isinstance(pose_sample, dict) and isinstance(obs.get("cameras"), list):
            store = getattr(harness, "store", None)
            if store is not None and callable(getattr(store, "resolve_artifact", None)):
                for cam_rec in obs["cameras"]:
                    if isinstance(cam_rec, dict) and isinstance(cam_rec.get("pose_sample_ref"), str):
                        try:
                            import json as _json
                            _, raw_ps = store.resolve_artifact(cam_rec["pose_sample_ref"], allowed_scopes=("actor",))
                            parsed_ps = _json.loads(raw_ps)
                            if isinstance(parsed_ps, dict):
                                pose_sample = parsed_ps
                                break
                        except Exception:
                            continue
        cams_map = pose_sample.get("cameras") if isinstance(pose_sample, dict) else None
        if isinstance(cams_map, dict):
            from .inspection import embodiment_of
            prof = embodiment_of(harness)
            ov_cam = prof.overview_camera
            cam_entry = cams_map.get(ov_cam) or next(iter(cams_map.values()), None)
            if isinstance(cam_entry, dict) and isinstance(cam_entry.get("T_world_camera"), list):
                try:
                    T_wc = np.asarray(cam_entry["T_world_camera"], dtype=np.float64).reshape(4, 4)
                    R_wc = T_wc[:3, :3]
                except Exception:
                    R_wc = None

    tier = table.get("depth_scale_source") if isinstance(table, dict) else None
    diag = compute_wiener_shrunk_nudge_standalone(
        target_pos,
        closed_mid,
        R_world_camera=R_wc,
        depth_scale_source=tier,
        consecutive_misses_on_object=consec,
        prev_camera_delta_m=prev_cam_delta,
    )
    if isinstance(diag.get("camera_frame_delta_m"), list):
        prev_cam_map[obj_key] = list(diag["camera_frame_delta_m"])

    frame_id = str((action or {}).get("frame_id") or getattr(getattr(harness, "embodiment", None), "frame_id", "world"))
    out = dict(
        object_id=matched_oid,
        planning_frame_id=frame_id,
        consecutive_misses=consec,
        **diag,
    )
    receipt["empty_grasp_diagnosis"] = deepcopy(out)
    return out


def record_execution_outcome(harness, plan_id, action, receipt, *, object_table=None):
    """在批次执行完成后更新会话动作账本与失败空间热点。"""
    if not isinstance(receipt, dict):
        return
    ledger = _ledger(harness)
    ledger["actions_executed"] += 1
    if receipt.get("status") in ("unknown", "status_unknown"):
        status = "unknown"
    else:
        status = receipt.get("batch_status") or receipt.get("status") or "unknown"
    stop_reason = receipt.get("stop_reason") or receipt.get("reason")
    failed_stage_id = receipt.get("failed_stage_id")
    completed_ids = list(receipt.get("completed_stage_ids") or [])
    completed_set = set(completed_ids)

    stages = action.get("stages") or []
    stage_by_id = {s.get("id"): s for s in stages if isinstance(s, dict)}
    last_move_pos = {}
    fail_telemetry = {}
    exploratory_exempt = False
    for s in stages:
        arm = s.get("arm")
        pos = _stage_target_pos(s)
        if arm and pos is not None:
            last_move_pos[arm] = pos
        sid = s.get("id")
        if sid in completed_set and s.get("kind") == "move" and arm and pos is not None:
            _clear_resolved_hotspots(ledger["failed_hotspots"], arm, pos)
        if sid == failed_stage_id and status in ("stopped", "failed"):
            fpos = pos or last_move_pos.get(arm)
            fail_telemetry = _extract_stage_failure_telemetry(receipt, failed_stage_id, arm)
            attr_3d = attribute_contact_block_3d(harness, action, receipt, fallback_pos=fpos, object_table=object_table)
            if attr_3d is not None:
                fail_telemetry["contact_object_3d"] = attr_3d
            wiener_diag = compute_empty_grasp_wiener_diagnosis(
                harness, action, receipt, object_table=object_table, fallback_pos=fpos
            )
            if wiener_diag is not None:
                fail_telemetry["empty_grasp_diagnosis"] = wiener_diag
            exploratory_exempt = _is_exploratory_contact_exempt_stage(harness, action, s)
            if arm and fpos is not None and not exploratory_exempt:
                _upsert_hotspot(
                    ledger["failed_hotspots"],
                    arm,
                    fpos,
                    stop_reason or status,
                    plan_id,
                    fail_telemetry,
                )

    entry = dict(
        plan_id=plan_id,
        status=status,
        completed_stages=completed_ids[-4:],
        executed_native_steps=receipt.get("executed_native_steps"),
    )
    if exploratory_exempt:
        entry["exploratory_contact"] = True
        entry["outcome_kind"] = "exploratory_contact"
    if stop_reason:
        entry["stop_reason"] = stop_reason
    from .rollout_tracker import has_process_slip
    if has_process_slip(receipt):
        entry["slip_detected"] = True
    if failed_stage_id:
        entry["failed_stage_id"] = failed_stage_id
        if failed_stage_id in stage_by_id:
            fpos = _stage_target_pos(stage_by_id[failed_stage_id])
            if fpos is not None:
                entry["failed_target_m"] = fpos
        entry.update(fail_telemetry)
    ledger["recent_outcomes"].append(entry)
    while len(ledger["recent_outcomes"]) > MAX_RECENT_OUTCOMES:
        ledger["recent_outcomes"].pop(0)


def attach_preview_ledger(harness, action, summary):
    """在再次瞄准失败热点柱面邻域时于 preview 摘要发出告警并附带紧凑会话账本。"""
    ledger = _ledger(harness)
    if ledger["actions_executed"] == 0 and not ledger["failed_hotspots"]:
        return summary
    from .inspection import embodiment_of
    # Suggested pose fields list only fields this embodiment's robot_action schema offers (design 13 section 3.8, G3).
    profile = embodiment_of(harness)
    if "grasp_angles" in profile.pose_inputs:
        suggested_adjustments = ["position_m", "grasp_position_m", "angles_deg"]
        if profile.gripper.contact_sections is not None:
            suggested_adjustments.append("contact_region")
    else:
        suggested_adjustments = ["position_m", "quaternion_xyzw"]
        if "jaw_grasp_centre" in profile.pose_inputs:
            suggested_adjustments.extend(["grasp_centre_m", "fixed_jaw_yaw_deg"])
    warnings = []
    for stage in action.get("stages") or []:
        if stage.get("kind") != "move":
            continue
        arm = stage.get("arm")
        pos = _stage_target_pos(stage)
        if not arm or pos is None:
            continue
        p = np.asarray(pos, dtype=float)
        for hp in ledger["failed_hotspots"]:
            if hp.get("arm") != arm:
                continue
            hp_vec = np.asarray(hp["position_m"], dtype=float)
            if _within_hotspot(p, hp_vec):
                dist = float(np.linalg.norm(p - hp_vec))
                xy_dist = float(np.linalg.norm(p[:2] - hp_vec[:2]))
                w = dict(
                    stage_id=stage.get("id"),
                    arm=arm,
                    target_position_m=pos,
                    hotspot_position_m=deepcopy(hp["position_m"]),
                    distance_m=round(dist, 4),
                    xy_distance_m=round(xy_dist, 4),
                    prior_failures=hp["failure_count"],
                    last_plan_id=hp.get("last_plan_id"),
                    last_reason=hp["last_reason"],
                    severity="repeated_hotspot" if hp["failure_count"] >= 2 else "prior_failure_nearby",
                    suggested_adjustments=list(suggested_adjustments),
                )
                for k in ("position_error_m", "actual_contact_m", "shortfall_m", "contact_object_3d"):
                    if k in hp:
                        w[k] = deepcopy(hp[k])
                warnings.append(w)
    if warnings:
        summary["episode_ledger"] = deepcopy(ledger)
        summary["repeat_failure_warning"] = warnings
    return summary


def attach_execution_ledger(harness, result, summary=None):
    """在 execute 返回结果上附加最新会话动作账本与热点重复告警。"""
    ledger = _ledger(harness)
    out = dict(result)
    out["episode_ledger"] = deepcopy(ledger)
    if isinstance(summary, dict) and "repeat_failure_warning" in summary:
        out["repeat_failure_warning"] = deepcopy(summary["repeat_failure_warning"])
    return out
