"""移动到达容差解析（预设档位与连续数值双模控制）、下探停滞早停与接触受阻高度直出诊断。"""
from copy import deepcopy
import math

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
