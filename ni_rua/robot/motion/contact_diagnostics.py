"""移动到达容差解析（预设档位与连续数值双模控制）、下探停滞早停、接触受阻高度直出诊断与 path_infeasible 因果分流。"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from typing import Any

import numpy as np

from ...core.config import motion_thresholds


def compute_wiener_shrunk_directional_nudge(
    target_pos_world_m,
    closed_mid_world_m,
    *,
    R_world_camera=None,
    noise_std_camera_m=(0.008, 0.008, 0.018),
    depth_scale_source: str | None = None,
    consecutive_misses_on_object: int = 0,
    prev_camera_delta_m=None,
) -> dict:
    """NaN-safe Wiener/Stein ray-shrunk directional correction in ``planning_frame_id`` (Roadmap §1.2.6).

    Implements ``g_j = 0`` if ``|d_{c,j}| <= s_j`` or ``(j == 2 and tier == 'unscaled_relative')`` or non-finite,
    else ``1 - (s_j / d_{c,j})^2``, and sets ``recommend_wrist_zoom = True`` after 2 consecutive misses on the
    same object or any camera-frame axis sign flip.
    """
    t_arr = np.asarray(target_pos_world_m, dtype=np.float64).reshape(3)
    m_arr = np.asarray(closed_mid_world_m, dtype=np.float64).reshape(3)
    d_w = t_arr - m_arr
    if R_world_camera is None:
        R_wc = np.eye(3, dtype=np.float64)
    else:
        R_wc = np.asarray(R_world_camera, dtype=np.float64).reshape(3, 3)
    if not (np.isfinite(d_w).all() and np.isfinite(R_wc).all()):
        return {
            "raw_offset_in_planning_frame_m": [0.0, 0.0, 0.0],
            "offset_in_planning_frame_m": [0.0, 0.0, 0.0],
            "camera_frame_delta_m": [0.0, 0.0, 0.0],
            "shrinkage_gains_camera": [0.0, 0.0, 0.0],
            "recommend_wrist_zoom": True,
        }
    d_c = R_wc.T @ d_w
    s_arr = np.asarray(noise_std_camera_m, dtype=np.float64).reshape(3)
    gains = np.zeros(3, dtype=np.float64)
    non_finite_noise = False
    for j in range(3):
        dc_j = float(d_c[j])
        raw_s = float(s_arr[j])
        if not math.isfinite(raw_s):
            non_finite_noise = True
            gains[j] = 0.0
            continue
        s_j = max(0.0, raw_s)
        if not math.isfinite(dc_j) or abs(dc_j) <= s_j:
            gains[j] = 0.0
        elif j == 2 and str(depth_scale_source or "") == "unscaled_relative":
            gains[j] = 0.0
        else:
            gains[j] = 1.0 - (s_j / dc_j) ** 2

    sign_flip = False
    if prev_camera_delta_m is not None:
        prev_c = np.asarray(prev_camera_delta_m, dtype=np.float64).reshape(3)
        if np.isfinite(prev_c).all():
            for j in range(3):
                raw_s = float(s_arr[j])
                if not math.isfinite(raw_s):
                    continue
                s_j = max(0.0, raw_s)
                if abs(float(prev_c[j])) > s_j and abs(float(d_c[j])) > s_j:
                    if float(prev_c[j]) * float(d_c[j]) < 0.0:
                        sign_flip = True
                        break

    recommend_zoom = bool(non_finite_noise or int(consecutive_misses_on_object) >= 2 or sign_flip)
    if recommend_zoom:
        d_rec = np.zeros(3, dtype=np.float64)
    else:
        d_rec = R_wc @ (gains * d_c)
    return {
        "raw_offset_in_planning_frame_m": [round(float(v), 5) for v in d_w],
        "offset_in_planning_frame_m": [round(float(v), 5) for v in d_rec],
        "camera_frame_delta_m": [round(float(v), 5) for v in d_c],
        "shrinkage_gains_camera": [round(float(v), 5) for v in gains],
        "recommend_wrist_zoom": recommend_zoom,
    }


def build_contact_block_summary(record, state, tracker, contact_feedback=None, maybe_contact_feedback=None, *,
                                completed_steps=None, planned_steps=None, config=None):
    """当移动阶段因 tracking_error 失败时，构建顶层直观的接触受阻高度与偏离摘要。"""
    div_thresh = motion_thresholds(config)['contact_divergence_threshold_m']
    if isinstance(record, str):
        stage_id, arm = record, state
        target_pose, measured_pose = tracker, contact_feedback
        contact_feedback = maybe_contact_feedback
        tracker = None
        mx, my, mz = [float(x) for x in measured_pose['position_m']]
        tx, ty, tz = [float(x) for x in target_pose['position_m']]
    else:
        stage_id = record.get('id')
        arm = record['arm']
        mx, my, mz = [float(x) for x in state['arms'][arm]['ee_pose']['position_m']]
        tx, ty, tz = [float(x) for x in record['target']['position_m']]
    dx, dy, dz = mx - tx, my - ty, mz - tz
    summary = dict(
        arm=arm,
        blocked_at_link6_z_m=round(mz, 4),
        target_link6_z_m=round(tz, 4),
        dx_m=round(dx, 5),
        dy_m=round(dy, 5),
        dz_m=round(dz, 5),
        signed_offset_m=[round(dx, 5), round(dy, 5), round(dz, 5)],
        target_minus_measured_m=[round(-dx, 5), round(-dy, 5), round(-dz, 5)],
        vertical_shortfall_m=round(dz, 4),
        horizontal_offset_m=round(math.hypot(dx, dy), 4),
        blocked_above_target=bool(dz > div_thresh),
    )
    if stage_id is not None:
        summary['stage_id'] = stage_id
    if completed_steps is not None:
        summary['completed_steps'] = int(completed_steps)
    if planned_steps is not None:
        summary['planned_steps'] = int(planned_steps)
    if tracker and 'first_divergence' in tracker:
        summary['first_divergence'] = deepcopy(tracker['first_divergence'])
    arm_contact = ((contact_feedback or {}).get('arms') or {}).get(arm) or {}
    if arm_contact.get('available'):
        for key in (
            'actual_contact_position_m',
            'requested_contact_position_m',
            'position_error_vector_m',
            'signed_contact_offset_m',
            'approach_shortfall_m',
        ):
            if key in arm_contact:
                val = arm_contact[key]
                summary[key] = [round(float(x), 4) for x in val] if isinstance(val, list) else round(float(val), 4)
    return summary


def classify_path_infeasible_feedback(feedback: Any) -> dict[str, Any] | None:
    """从 ``failure_feedback`` 原生求解器摘要与碰撞/限位证人中提炼客观因果分流，绝不猜测或伪造证据。

    分流类别 ``infeasibility_kind``：
    - ``endpoint_self_collision``：IK 阶段失败且证人检出连杆自碰（透出 ``colliding_link_pairs``）。
    - ``endpoint_ik_unreachable``：IK 阶段失败且无自碰证人（工作空间/限位不可达）。
    - ``path_planning_blocked``：终点 IK 已收敛可达（``endpoint_ik_reachable=True``），仅起止路径规划受阻。
    - ``path_planning_self_collision``：路径规划阶段候选轨迹检出自碰。
    """
    if not isinstance(feedback, Mapping):
        return None
    failure_stage = feedback.get("failure_stage")
    if failure_stage not in ("inverse_kinematics", "path_planning"):
        return None

    # 1. 提取自碰撞连杆对（按最大穿透深度降序去重）与限位越界关节
    pair_max_pen: dict[tuple[str, str], float] = {}
    limit_viol_joints: list[str] = []
    seen_limit_joints: set[str] = set()
    best_ik_pos_err: float | None = None
    best_ik_ori_err: float | None = None

    candidates = feedback.get("candidates")
    ik_cand_reachable = False
    if isinstance(candidates, list):
        for cand in candidates:
            if not isinstance(cand, Mapping):
                continue
            if cand.get("stage") == "ik":
                pe = cand.get("position_error_m")
                oe = cand.get("orientation_error_rad")
                if isinstance(pe, (int, float)) and math.isfinite(float(pe)):
                    best_ik_pos_err = float(pe) if best_ik_pos_err is None else min(best_ik_pos_err, float(pe))
                if isinstance(oe, (int, float)) and math.isfinite(float(oe)):
                    best_ik_ori_err = float(oe) if best_ik_ori_err is None else min(best_ik_ori_err, float(oe))
                # 仅依据求解器真实成功/可行标志，或候选自身携带的显式容差（严禁写死全局魔法数）
                cand_succ = cand.get("solver_success")
                cand_feas = cand.get("solver_feasible")
                if cand_succ is True or cand_feas is True or bool(cand.get("feasible_q_rads")):
                    ik_cand_reachable = True
                elif cand_succ is not False and cand_feas is not False:
                    cand_ptol = cand.get("position_tolerance_m")
                    cand_otol = cand.get("orientation_tolerance_rad")
                    if (
                        isinstance(cand_ptol, (int, float))
                        and isinstance(cand_otol, (int, float))
                        and isinstance(pe, (int, float))
                        and isinstance(oe, (int, float))
                        and float(pe) <= float(cand_ptol)
                        and float(oe) <= float(cand_otol)
                    ):
                        ik_cand_reachable = True
            witness = cand.get("constraint_witness")
            if not isinstance(witness, Mapping):
                continue
            for item in witness.get("collision_model_witnesses") or ():
                if not isinstance(item, Mapping) or item.get("kind") != "self_collision":
                    continue
                links = item.get("link_names")
                if isinstance(links, (list, tuple)) and len(links) == 2 and all(isinstance(x, str) and x for x in links):
                    pair = tuple(sorted((links[0], links[1])))
                    pen = float(item.get("penetration_m") or 0.0)
                    if pair not in pair_max_pen or pen > pair_max_pen[pair]:
                        pair_max_pen[pair] = pen
            for item in witness.get("joint_limit_violations") or ():
                if not isinstance(item, Mapping):
                    continue
                jname = item.get("joint_name")
                if isinstance(jname, str) and jname and jname not in seen_limit_joints:
                    seen_limit_joints.add(jname)
                    limit_viol_joints.append(jname)

    colliding_link_pairs = [
        [a, b] for (a, b), _ in sorted(pair_max_pen.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # 2. 提取 solver_summary 中 IK 成功/可行计数与最小误差
    ik_succ = 0
    ik_feas = 0
    solver_summary = feedback.get("solver_summary")
    if isinstance(solver_summary, list):
        for item in solver_summary:
            if not isinstance(item, Mapping) or item.get("stage") != "ik":
                continue
            ik_succ += int(item.get("successful_seed_count") or 0)
            ik_feas += int(item.get("feasible_seed_count") or 0)
            pe = item.get("min_position_error_m")
            oe = item.get("min_orientation_error_rad")
            if isinstance(pe, (int, float)) and math.isfinite(float(pe)):
                best_ik_pos_err = float(pe) if best_ik_pos_err is None else min(best_ik_pos_err, float(pe))
            if isinstance(oe, (int, float)) and math.isfinite(float(oe)):
                best_ik_ori_err = float(oe) if best_ik_ori_err is None else min(best_ik_ori_err, float(oe))

    if failure_stage == "inverse_kinematics":
        endpoint_ik_reachable = False
        if colliding_link_pairs:
            kind = "endpoint_self_collision"
            cause_status = "self_collision_witnessed"
            pairs_str = ", ".join(f"{a}-{b}" for a, b in colliding_link_pairs[:3])
            hint = (
                f"Endpoint IK failed with witnessed self-collision ({pairs_str}); "
                "adjusting approach_tilt_deg, contact_region, yaw, or arm avoids wrist fold."
            )
        elif limit_viol_joints:
            kind = "endpoint_ik_unreachable"
            cause_status = "joint_limit_violation_witnessed"
            hint = (
                f"Endpoint IK failed near/beyond joint limits ({', '.join(limit_viol_joints[:4])}); "
                "adjust orientation, position, or arm."
            )
        else:
            kind = "endpoint_ik_unreachable"
            cause_status = "ik_unconverged"
            hint = "Endpoint IK did not converge within tolerances; adjust target pose, contact_region, or arm."
    else:
        # path_planning 阶段失败：仅凭求解器真实 IK 成功/可行证人判定 endpoint_ik_reachable，零魔法数
        endpoint_ik_reachable = bool(
            (ik_succ > 0 or ik_feas > 0 or ik_cand_reachable)
            and not colliding_link_pairs
            and not limit_viol_joints
        )
        if colliding_link_pairs:
            kind = "path_planning_self_collision"
            cause_status = "self_collision_witnessed"
            pairs_str = ", ".join(f"{a}-{b}" for a, b in colliding_link_pairs[:3])
            hint = (
                f"Path planning candidate encountered self-collision ({pairs_str}); "
                "add an intermediate waypoint or adjust orientation."
            )
        elif endpoint_ik_reachable:
            kind = "path_planning_blocked"
            cause_status = "endpoint_ik_feasible_path_blocked"
            hint = (
                "Endpoint IK is reachable (endpoint_ik_reachable=true), but direct trajectory planning "
                "between start and target failed; keep target pose and add an intermediate waypoint or relax joint_travel_preset."
            )
        else:
            kind = "path_planning_blocked"
            cause_status = "path_planning_failed"
            hint = "Direct path planning failed; consider an intermediate waypoint or revised posture."

    result: dict[str, Any] = {
        "infeasibility_kind": kind,
        "cause_status": cause_status,
        "endpoint_ik_reachable": endpoint_ik_reachable,
        "diagnostic_hint": hint,
    }
    if colliding_link_pairs:
        result["colliding_link_pairs"] = colliding_link_pairs
    if limit_viol_joints:
        result["joint_limit_violation_joints"] = limit_viol_joints
    if best_ik_pos_err is not None or best_ik_ori_err is not None:
        result["best_ik_error"] = {
            **({"position_error_m": round(best_ik_pos_err, 6) + 0.0} if best_ik_pos_err is not None else {}),
            **({"orientation_error_rad": round(best_ik_ori_err, 6) + 0.0} if best_ik_ori_err is not None else {}),
        }
    return result


def enrich_path_infeasible_feedback(feedback: Any) -> dict[str, Any] | None:
    """将 ``classify_path_infeasible_feedback`` 诊断结果就地写入 ``failure_feedback`` 并返回诊断摘要。"""
    if not isinstance(feedback, dict):
        return None
    diag = classify_path_infeasible_feedback(feedback)
    if diag is None:
        return None
    feedback["infeasibility_kind"] = diag["infeasibility_kind"]
    feedback["endpoint_ik_reachable"] = diag["endpoint_ik_reachable"]
    if feedback.get("cause_status") in (None, "undetermined"):
        feedback["cause_status"] = diag["cause_status"]
    if "colliding_link_pairs" in diag:
        feedback["colliding_link_pairs"] = deepcopy(diag["colliding_link_pairs"])
    if "joint_limit_violation_joints" in diag:
        feedback["joint_limit_violation_joints"] = deepcopy(diag["joint_limit_violation_joints"])
    if "best_ik_error" in diag:
        feedback["best_ik_error"] = deepcopy(diag["best_ik_error"])
    hint = diag["diagnostic_hint"]
    adjustments = feedback.get("suggested_adjustments")
    if isinstance(adjustments, list):
        if hint not in adjustments:
            feedback["suggested_adjustments"] = [hint, *adjustments]
    else:
        feedback["suggested_adjustments"] = [hint]
    return diag
