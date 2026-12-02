"""Synchronized dual-arm trajectory planning, qpos remapping, and SAPIEN camera geometry.

Pure Python 3.10+ + NumPy module (Gate 0B compliant: zero SAPIEN, mplib, or cuRobo imports).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

# Official RoboTwin 14-DoF policy vector ordering:
#   policy vector: [L_j1..L_j6, R_j1..R_j6, L_grip, R_grip]
#   RoboTwin qpos: [L_j1..L_j6, L_grip, R_j1..R_j6, R_grip]
ACTION_REMAP: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13)
INVERSE_ACTION_REMAP: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13)

# ALOHA-AgileX gripper calibration from RoboTwin config.yml:
#   gripper_scale = [-0.01, 0.045] -> q_finger = -0.01 + 0.055 * g_norm
GRIPPER_MIN_CMD_M: float = -0.010
GRIPPER_MAX_CMD_M: float = 0.045
GRIPPER_MAX_FINGER_M: float = 0.04765
GRIPPER_MAX_APERTURE_M: float = 0.0953

# OpenGL camera (+X right, +Y up, -Z forward) -> OpenCV RDF (+X right, +Y down, +Z forward)
GL_TO_CV_CAM = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

ZERO_DELTA_EPS: float = 1e-8


def remap_policy_qpos_to_robotwin(action_14: Sequence[float] | np.ndarray) -> np.ndarray:
    """Reorder 14-D ``[L6, R6, Lg, Rg]`` into RoboTwin's native ``[L6, Lg, R6, Rg]`` order."""
    arr = np.asarray(action_14, dtype=np.float64).reshape(-1)
    if arr.shape != (14,) or not np.isfinite(arr).all():
        raise ValueError(f"robotwin_action_must_be_finite_14: shape={arr.shape}")
    return arr[list(ACTION_REMAP)].copy()


def remap_robotwin_to_policy_qpos(state_14: Sequence[float] | np.ndarray) -> np.ndarray:
    """Reorder RoboTwin's native ``[L6, Lg, R6, Rg]`` into policy ``[L6, R6, Lg, Rg]`` order."""
    arr = np.asarray(state_14, dtype=np.float64).reshape(-1)
    if arr.shape != (14,) or not np.isfinite(arr).all():
        raise ValueError(f"robotwin_state_must_be_finite_14: shape={arr.shape}")
    return arr[list(INVERSE_ACTION_REMAP)].copy()


def normalized_gripper_to_joint_m(goal_norm: float) -> float:
    """Map normalized gripper opening ``[0, 1]`` to RoboTwin prismatic drive target (m)."""
    g = max(0.0, min(1.0, float(goal_norm)))
    return GRIPPER_MIN_CMD_M + (GRIPPER_MAX_CMD_M - GRIPPER_MIN_CMD_M) * g


def joint_m_to_normalized_gripper(joint_m: float) -> float:
    """Map measured finger joint position (m) to normalized opening ``[0, 1]``."""
    span = GRIPPER_MAX_CMD_M - GRIPPER_MIN_CMD_M
    if span <= 0:
        return 0.0
    return max(0.0, min(1.0, (float(joint_m) - GRIPPER_MIN_CMD_M) / span))


def aperture_m_from_finger_joints(finger_q_m: Sequence[float] | np.ndarray) -> float:
    """Compute measured parallel-jaw opening (m) from symmetric prismatic finger positions."""
    arr = np.asarray(finger_q_m, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return 0.0
    if arr.size == 1:
        return max(0.0, min(GRIPPER_MAX_APERTURE_M, 2.0 * max(0.0, float(arr[0]))))
    return max(0.0, min(GRIPPER_MAX_APERTURE_M, max(0.0, float(arr[0])) + max(0.0, float(arr[1]))))


def convert_gl_cam2world_to_cv(T_world_cam_gl: np.ndarray) -> np.ndarray:
    """Convert SAPIEN OpenGL ``cam2world_gl`` (4x4) to OpenCV RDF ``T_world_camera`` (4x4)."""
    mat = np.asarray(T_world_cam_gl, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError(f"invalid_gl_cam2world_shape:{mat.shape}")
    return mat @ GL_TO_CV_CAM


def sapien_depth_m_from_position(
    position_rgba: np.ndarray,
    *,
    min_m: float = 0.01,
    max_m: float = 10.0,
) -> np.ndarray:
    """Extract raw metric depth (metres, float32) from SAPIEN ``camera.get_picture('Position')``.

    SAPIEN's OpenGL camera-space Position buffer stores Z <= 0 in front of the camera,
    so true metric depth in metres is ``-position[..., 2]``. Invalid/background pixels
    are zeroed cleanly.
    """
    pos = np.asarray(position_rgba, dtype=np.float32)
    if pos.ndim != 3 or pos.shape[2] < 3:
        raise ValueError(f"invalid_sapien_position_buffer_shape:{pos.shape}")
    depth = -pos[..., 2]
    invalid = (~np.isfinite(depth)) | (depth < float(min_m)) | (depth > float(max_m))
    if pos.shape[2] >= 4:
        # SAPIEN Position alpha channel is 1.0 for background pixels in some shaders or 0.0;
        # finite Z within [min_m, max_m] is the authoritative metric validity predicate.
        pass
    out = np.where(invalid, np.float32(0.0), depth).astype(np.float32, copy=False)
    return out


def extract_measured_arm_state(robot: Any, arm: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read strictly MEASURED joint positions, joint velocities, and finger positions from RoboTwin.

    Uses ``get_{arm}_arm_real_jointState()`` (NOT ``get_{arm}_arm_jointState()`` which returns
    PD drive targets!) and ``entity.get_qvel()``.
    """
    if arm not in ("left", "right"):
        raise ValueError(f"invalid_arm:{arm!r}")
    real_getter = getattr(robot, f"get_{arm}_arm_real_jointState", None)
    if not callable(real_getter):
        raise RuntimeError(f"robot_missing_measured_state_getter:get_{arm}_arm_real_jointState")
    raw = np.asarray(real_getter(), dtype=np.float64).reshape(-1)
    if raw.size < 7:
        raise ValueError(f"unexpected_measured_joint_state_len:{arm}:{raw.size}")
    q_arm = raw[:6].copy()
    grip_norm = float(raw[6])

    # Measured finger prismatic positions (m) from active entity joints when available.
    entity = getattr(robot, f"{arm}_entity", None)
    joint_idx = getattr(robot, f"{arm}_arm_joints_id", None)
    gripper_idx = getattr(robot, f"{arm}_gripper_id", None)

    dq_arm = np.zeros(6, dtype=np.float64)
    if entity is not None and callable(getattr(entity, "get_qvel", None)):
        qvel_all = np.asarray(entity.get_qvel(), dtype=np.float64).reshape(-1)
        if joint_idx is not None and len(joint_idx) >= 6:
            dq_arm = np.asarray([qvel_all[int(i)] for i in joint_idx[:6]], dtype=np.float64)
        elif qvel_all.size >= 6:
            dq_arm = qvel_all[:6].copy()

    if entity is not None and callable(getattr(entity, "get_qpos", None)) and gripper_idx is not None:
        qpos_all = np.asarray(entity.get_qpos(), dtype=np.float64).reshape(-1)
        if isinstance(gripper_idx, (list, tuple, np.ndarray)):
            g_indices = [int(i) for i in gripper_idx]
        else:
            g_indices = [int(gripper_idx)]
        finger_pos = np.asarray([max(0.0, float(qpos_all[i])) for i in g_indices], dtype=np.float64)
        if finger_pos.size == 1:
            finger_pos = np.asarray([finger_pos[0], finger_pos[0]], dtype=np.float64)
    else:
        single_m = max(0.0, min(GRIPPER_MAX_FINGER_M, grip_norm * GRIPPER_MAX_FINGER_M))
        finger_pos = np.asarray([single_m, single_m], dtype=np.float64)

    return q_arm, dq_arm, finger_pos


def _resample_trajectory(pos: np.ndarray, vel: np.ndarray, target_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Resample ``(N, D)`` position/velocity trajectories onto ``target_steps`` synchronized ticks."""
    n = int(pos.shape[0])
    target_steps = max(1, int(target_steps))
    if n == target_steps:
        return pos.copy(), vel.copy()
    if n == 1:
        return np.repeat(pos, target_steps, axis=0), np.zeros((target_steps, pos.shape[1]), dtype=np.float64)
    src_t = np.linspace(0.0, 1.0, n)
    dst_t = np.linspace(0.0, 1.0, target_steps)
    out_pos = np.empty((target_steps, pos.shape[1]), dtype=np.float64)
    out_vel = np.empty((target_steps, pos.shape[1]), dtype=np.float64)
    scale = float(n) / float(target_steps)
    for d in range(pos.shape[1]):
        out_pos[:, d] = np.interp(dst_t, src_t, pos[:, d])
        out_vel[:, d] = np.interp(dst_t, src_t, vel[:, d]) * scale
    return out_pos, out_vel


def _plan_single_arm_segment(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    dt_s: float,
    max_joint_vel_rad_s: float,
    topp_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Plan one arm segment; never drops zero-delta moves (returns 1-step hold with moved=False)."""
    q0 = np.asarray(q_start, dtype=np.float64).reshape(6)
    q1 = np.asarray(q_goal, dtype=np.float64).reshape(6)
    max_dq = float(np.max(np.abs(q1 - q0)))
    if max_dq <= ZERO_DELTA_EPS:
        return q1[None, :].copy(), np.zeros((1, 6), dtype=np.float64), False

    if topp_fn is not None:
        try:
            res = topp_fn(np.vstack([q0, q1]))
            if isinstance(res, dict) and res.get("position") is not None and len(res["position"]) > 0:
                pos = np.asarray(res["position"], dtype=np.float64)
                vel = np.asarray(res.get("velocity", np.zeros_like(pos)), dtype=np.float64)
                if pos.ndim == 2 and pos.shape[1] == 6 and np.isfinite(pos).all():
                    return pos, vel, True
        except Exception:
            pass

    # Deterministic smooth minimum-jerk / linear velocity fallback when TOPP is absent.
    n_steps = max(2, int(np.ceil(max_dq / max(1e-6, max_joint_vel_rad_s * dt_s))))
    s = np.linspace(0.0, 1.0, n_steps + 1)[1:]
    # Cubic smoothstep: zero endpoint velocity, monotonic in [0, 1]
    u = 3.0 * s * s - 2.0 * s * s * s
    du_ds = 6.0 * s * (1.0 - s)
    total_t = max(dt_s, n_steps * dt_s)
    dq = q1 - q0
    pos = q0[None, :] + u[:, None] * dq[None, :]
    vel = (du_ds / total_t)[:, None] * dq[None, :]
    return pos, vel, True


def build_synchronized_dual_arm_trajectory(
    *,
    left_q_start: Sequence[float] | np.ndarray,
    left_q_goal: Sequence[float] | np.ndarray,
    left_grip_start: float,
    left_grip_goal: float,
    right_q_start: Sequence[float] | np.ndarray,
    right_q_goal: Sequence[float] | np.ndarray,
    right_grip_start: float,
    right_grip_goal: float,
    dt_s: float = 1.0 / 250.0,
    speed_scale: float = 1.0,
    min_steps: int = 1,
    gripper_steps_full_stroke: int = 50,
    left_topp_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
    right_topp_fn: Callable[[np.ndarray], dict[str, Any]] | None = None,
) -> dict[str, np.ndarray]:
    """Build synchronized dual-arm joint & gripper trajectories without dropping stationary arms.

    Fixes RoboTwin's upstream ``take_action`` bug where ``max|dq| <= 1e-8`` on one arm skipped
    TOPP and caused either arm or gripper updates to be dropped or desynchronized. Both arms
    and both grippers share an identical ``N``-step horizon.
    """
    scale = max(0.1, min(2.5, float(speed_scale)))
    max_vel = 1.8 * scale

    l_pos, l_vel, l_moved = _plan_single_arm_segment(
        np.asarray(left_q_start, dtype=np.float64),
        np.asarray(left_q_goal, dtype=np.float64),
        dt_s=dt_s,
        max_joint_vel_rad_s=max_vel,
        topp_fn=left_topp_fn,
    )
    r_pos, r_vel, r_moved = _plan_single_arm_segment(
        np.asarray(right_q_start, dtype=np.float64),
        np.asarray(right_q_goal, dtype=np.float64),
        dt_s=dt_s,
        max_joint_vel_rad_s=max_vel,
        topp_fn=right_topp_fn,
    )

    l_grip_delta = abs(float(left_grip_goal) - float(left_grip_start))
    r_grip_delta = abs(float(right_grip_goal) - float(right_grip_start))
    grip_steps = 0
    if max(l_grip_delta, r_grip_delta) > ZERO_DELTA_EPS:
        grip_steps = max(4, int(np.ceil(max(l_grip_delta, r_grip_delta) * float(gripper_steps_full_stroke) / scale)))

    n_steps = max(
        int(min_steps),
        int(l_pos.shape[0]) if l_moved else 0,
        int(r_pos.shape[0]) if r_moved else 0,
        int(grip_steps),
        1,
    )

    l_pos_sync, l_vel_sync = _resample_trajectory(l_pos, l_vel, n_steps)
    r_pos_sync, r_vel_sync = _resample_trajectory(r_pos, r_vel, n_steps)
    l_grip_sync = np.linspace(float(left_grip_start), float(left_grip_goal), n_steps + 1, dtype=np.float64)[1:]
    r_grip_sync = np.linspace(float(right_grip_start), float(right_grip_goal), n_steps + 1, dtype=np.float64)[1:]

    return {
        "n_steps": np.int64(n_steps),
        "left_position": l_pos_sync,
        "left_velocity": l_vel_sync,
        "left_gripper": l_grip_sync,
        "right_position": r_pos_sync,
        "right_velocity": r_vel_sync,
        "right_gripper": r_grip_sync,
    }


__all__ = [
    "ACTION_REMAP",
    "GL_TO_CV_CAM",
    "GRIPPER_MAX_APERTURE_M",
    "GRIPPER_MAX_CMD_M",
    "GRIPPER_MAX_FINGER_M",
    "GRIPPER_MIN_CMD_M",
    "INVERSE_ACTION_REMAP",
    "ZERO_DELTA_EPS",
    "aperture_m_from_finger_joints",
    "build_synchronized_dual_arm_trajectory",
    "convert_gl_cam2world_to_cv",
    "extract_measured_arm_state",
    "joint_m_to_normalized_gripper",
    "normalized_gripper_to_joint_m",
    "remap_policy_qpos_to_robotwin",
    "remap_robotwin_to_policy_qpos",
    "sapien_depth_m_from_position",
]
