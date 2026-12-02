"""3D ComplianceTracker: gain-free kinematic contact-stop latch, co-moving hinged-arc projection, and preload hold.

100% Python 3.10+ pure NumPy + SciPy ``Rotation`` (zero ``pinocchio``, ``coal``, ``pink``, ``ruckig``,
or ``RigidTransform`` imports) so simulator workers (e.g. ``env-sim-libero`` Python 3.10) and host
planners execute identical step-by-step control and termination laws.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ...core.specs.controller_spec import ControllerCapabilities, TaskComplianceSpec
from ...core.specs.embodiment_spec import (
    ToolFrameBasis,
    quat_multiply_wxyz,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    so3_exp_quat_wxyz,
    so3_geodesic_angle_rad,
)
from ...core.pose_math import so3_log

DEFAULT_CONTACT_LAG_THRESHOLD_M = 0.006       # delta_c = 6 mm
DEFAULT_AXIAL_STOP_VEL_M_S = 0.015            # v_eps = 15 mm/s (0.75 mm/step @ 20 Hz < 0.5 * omega_n * delta_c)
DEFAULT_CONTACT_CONSECUTIVE_STEPS = 3         # N_c = 3 consecutive ticks
HARD_MAX_PRELOAD_HOLD_M = 0.015               # <= 15 mm (<= 2.25 N @ kp=150 N/m)
MAX_COMPLIANT_NORMAL_LAG_M = 0.035            # e_n <= 35 mm normal safety cap (Roadmap §1.2.3)


def decompose_compliant_residual(
    e_world: np.ndarray,
    compliance: TaskComplianceSpec,
    *,
    d_hat_world: np.ndarray | None = None,
    R_c_world: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Decompose tracking residual ``e = x_ref - x_meas`` into compliant ``P_c e`` and orthogonal ``(I - P_c) e``.

    Returns ``(e_compliant, e_orthogonal, normal_lag_m)`` where only ``||e_orthogonal||_2`` triggers
    ``tracking_error`` while ``normal_lag_m`` is monitored against ``MAX_COMPLIANT_NORMAL_LAG_M`` (35 mm).
    """
    e_vec = np.asarray(e_world, dtype=np.float64).reshape(3)
    if compliance.mode == "free_space":
        return np.zeros(3, dtype=np.float64), e_vec.copy(), 0.0

    basis_cols: list[np.ndarray] = []
    d_unit: np.ndarray | None = None
    if d_hat_world is not None:
        d_arr = np.asarray(d_hat_world, dtype=np.float64).reshape(3)
        d_n = float(np.linalg.norm(d_arr))
        if d_n > 1e-12:
            d_unit = d_arr / d_n
            basis_cols.append(d_unit)
    elif compliance.contact_direction_world is not None:
        d_arr = np.asarray(compliance.contact_direction_world, dtype=np.float64).reshape(3)
        d_n = float(np.linalg.norm(d_arr))
        if d_n > 1e-12:
            d_unit = d_arr / d_n
            basis_cols.append(d_unit)

    if R_c_world is not None:
        R_c = np.asarray(R_c_world, dtype=np.float64).reshape(3, 3)
        sp = np.asarray(compliance.task_stiffness_scale[:3], dtype=np.float64)
        for ax_i in range(3):
            if float(sp[ax_i]) < 0.5:
                v = R_c[:, ax_i].copy()
                for u in basis_cols:
                    v = v - float(np.dot(v, u)) * u
                vn = float(np.linalg.norm(v))
                if vn > 1e-6:
                    basis_cols.append(v / vn)

    if not basis_cols:
        return np.zeros(3, dtype=np.float64), e_vec.copy(), 0.0

    U = np.column_stack(basis_cols)  # (3, k) orthonormal columns
    e_comp = U @ (U.T @ e_vec)
    e_orth = e_vec - e_comp
    normal_lag = max(0.0, float(np.dot(e_vec, d_unit))) if d_unit is not None else 0.0
    return e_comp, e_orth, normal_lag


def clip_vector_euclidean(vec: np.ndarray, delta_max: float | None) -> np.ndarray:
    """Clip ``vec`` in Euclidean norm without per-axis distortion or ``0.0 * inf = NaN``."""
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    if delta_max is None:
        return arr.copy()
    d_max = float(delta_max)
    if d_max <= 0.0:
        return np.zeros(3, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    return arr * (d_max / norm) if norm > max(d_max, 1e-12) else arr.copy()


def project_comoving_servo_target(
    *,
    T_meas_world: np.ndarray,
    x_ref_world: np.ndarray,
    R_ref_world: np.ndarray,
    R_c_world: np.ndarray,
    task_stiffness_scale: tuple[float, float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    max_step_pos_delta_m: float | None = None,
    max_step_ori_delta_rad: float | None = None,
) -> np.ndarray:
    """Project 6D pose error through co-moving ``R_c(t_k) S R_c(t_k)^T`` with Euclidean norm clipping."""
    x_meas = np.asarray(T_meas_world[:3, 3], dtype=np.float64)
    R_meas = np.asarray(T_meas_world[:3, :3], dtype=np.float64)
    R_c = np.asarray(R_c_world, dtype=np.float64).reshape(3, 3)

    sp = np.asarray(task_stiffness_scale[:3], dtype=np.float64)
    sr = np.asarray(task_stiffness_scale[3:], dtype=np.float64)

    raw_ep = np.asarray(x_ref_world, dtype=np.float64) - x_meas
    proj_ep = R_c @ (sp * (R_c.T @ raw_ep))
    clipped_ep = clip_vector_euclidean(proj_ep, max_step_pos_delta_m)

    raw_er = so3_log(np.asarray(R_ref_world, dtype=np.float64) @ R_meas.T)
    proj_er = R_c @ (sr * (R_c.T @ raw_er))
    clipped_er = clip_vector_euclidean(proj_er, max_step_ori_delta_rad)

    q_meas = rotmat_to_quat_wxyz(R_meas)
    q_delta = so3_exp_quat_wxyz(clipped_er)
    q_cmd = quat_multiply_wxyz(q_delta, q_meas)

    T_cmd = np.eye(4, dtype=np.float64)
    T_cmd[:3, :3] = quat_wxyz_to_rotmat(q_cmd)
    T_cmd[:3, 3] = x_meas + clipped_ep
    return T_cmd


def compute_hold_preload_target(
    T_meas_world: np.ndarray,
    x_ref_at_stop_world: np.ndarray,
    compliance: TaskComplianceSpec,
) -> tuple[np.ndarray, float]:
    """Compute bounded ``(T_hold_world, preload_depth_m)`` capped at ``<= 15 mm`` along ``+d_hat``."""
    T_meas = np.asarray(T_meas_world, dtype=np.float64).reshape(4, 4)
    T_hold = T_meas.copy()
    if not compliance.retain_contact_preload_on_hold or compliance.contact_direction_world is None:
        return T_hold, 0.0
    d_hat = np.asarray(compliance.contact_direction_world, dtype=np.float64)
    d_hat = d_hat / max(float(np.linalg.norm(d_hat)), 1e-12)
    cap_m = min(float(compliance.max_preload_hold_m), HARD_MAX_PRELOAD_HOLD_M)
    raw_lag = float(np.dot(np.asarray(x_ref_at_stop_world, dtype=np.float64) - T_meas[:3, 3], d_hat))
    d_h = float(np.clip(raw_lag, 0.0, cap_m))
    T_hold[:3, 3] = T_meas[:3, 3] + d_h * d_hat
    return T_hold, d_h


def evaluate_directional_arrival(
    *,
    T_meas_world: np.ndarray,
    T_nom_world: np.ndarray,
    pos_tol_m: float,
    ori_tol_rad: float,
    compliance: TaskComplianceSpec,
) -> dict[str, Any]:
    """Evaluate 3D spherical arrival and directional stop-window predicate ``directional_arrival_ok``."""
    x_meas = np.asarray(T_meas_world[:3, 3], dtype=np.float64)
    R_meas = np.asarray(T_meas_world[:3, :3], dtype=np.float64)
    x_nom = np.asarray(T_nom_world[:3, 3], dtype=np.float64)
    R_nom = np.asarray(T_nom_world[:3, :3], dtype=np.float64)

    e_nom = x_meas - x_nom
    pos_err_m = float(np.linalg.norm(e_nom))
    ori_free = float(ori_tol_rad) >= math.pi - 1e-4
    ori_err_rad = 0.0 if ori_free else so3_geodesic_angle_rad(R_meas, R_nom)
    ori_ok = ori_free or (ori_err_rad <= float(ori_tol_rad))
    spherical_ok = (pos_err_m <= float(pos_tol_m)) and ori_ok

    if compliance.mode == "free_space" or compliance.contact_direction_world is None:
        return {
            "arrived": spherical_ok,
            "spherical_arrival_ok": spherical_ok,
            "directional_arrival_ok": spherical_ok,
            "compliant_arrival": False,
            "position_error_m": pos_err_m,
            "orientation_error_rad": ori_err_rad,
            "axial_shortfall_m": 0.0,
            "lateral_error_m": pos_err_m,
        }

    d_hat = np.asarray(compliance.contact_direction_world, dtype=np.float64)
    d_hat = d_hat / max(float(np.linalg.norm(d_hat)), 1e-12)
    # Positive s_ax when stopped BEFORE x_nom along approach +d_hat
    s_ax = float(-np.dot(e_nom, d_hat))
    e_lat = float(np.linalg.norm(e_nom + s_ax * d_hat))
    min_s_ax = -float(compliance.max_overshoot_past_nominal_m) - float(pos_tol_m)
    max_s_ax = float(compliance.max_early_shortfall_m) + float(pos_tol_m)
    directional_ok = bool(
        ori_ok
        and (e_lat <= float(compliance.lateral_tolerance_m))
        and (min_s_ax <= s_ax <= max_s_ax)
    )
    arrived = spherical_ok or directional_ok
    return {
        "arrived": arrived,
        "spherical_arrival_ok": spherical_ok,
        "directional_arrival_ok": directional_ok,
        "compliant_arrival": bool(directional_ok and not spherical_ok),
        "position_error_m": pos_err_m,
        "orientation_error_rad": ori_err_rad,
        "axial_shortfall_m": s_ax,
        "lateral_error_m": e_lat,
    }


@dataclass
class StepTrackerUpdate:
    """Output of ``ComplianceTracker.step(...)`` at control tick ``k``."""

    T_cmd_world: np.ndarray
    x_ref_used_world: np.ndarray
    R_ref_used_world: np.ndarray
    R_c_world: np.ndarray
    tracking_divergence_m: float
    axial_lag_m: float
    axial_vel_m_s: float
    contact_streak: int
    contact_stopped: bool
    should_terminate_loop: bool
    termination_reason: str | None
    arrival: dict[str, Any]
    T_hold_preload_world: np.ndarray | None = None
    preload_depth_m: float = 0.0
    traversed_arc_m: float = 0.0
    orthogonal_tracking_error_m: float = 0.0


class ComplianceTracker:
    """Stateful per-stage closed-loop tracker for ``free_space``, ``directional_contact``, ``compliant_push``, and ``articulated_arc``."""

    def __init__(
        self,
        *,
        T_start_world: np.ndarray,
        T_nom_world: np.ndarray,
        compliance: TaskComplianceSpec,
        controller: ControllerCapabilities,
        pos_tol_m: float,
        ori_tol_rad: float,
        tool_basis: ToolFrameBasis | None = None,
        max_tracking_divergence_m: float | None = None,
        contact_lag_threshold_m: float = DEFAULT_CONTACT_LAG_THRESHOLD_M,
        axial_stop_vel_m_s: float = DEFAULT_AXIAL_STOP_VEL_M_S,
        contact_consecutive_steps: int = DEFAULT_CONTACT_CONSECUTIVE_STEPS,
        arc_preload_m: float = 0.0,
    ) -> None:
        self.T_start_world = np.asarray(T_start_world, dtype=np.float64).reshape(4, 4).copy()
        self.T_nom_world = np.asarray(T_nom_world, dtype=np.float64).reshape(4, 4).copy()
        self.compliance = compliance
        self.controller = controller
        self.pos_tol_m = float(pos_tol_m)
        self.ori_tol_rad = float(ori_tol_rad)
        self.tool_basis = tool_basis
        self.max_tracking_divergence_m = (
            None if max_tracking_divergence_m is None else float(max_tracking_divergence_m)
        )
        self.contact_lag_threshold_m = float(contact_lag_threshold_m)
        self.axial_stop_vel_m_s = float(axial_stop_vel_m_s)
        self.contact_consecutive_steps = max(1, int(contact_consecutive_steps))
        self.dt_s = 1.0 / float(controller.native_action_hz)
        self.arc_preload_m = float(arc_preload_m)

        self._R_meas_0 = self.T_start_world[:3, :3].copy()
        if tool_basis is not None:
            R_base_0 = self._R_meas_0 @ tool_basis.local_basis_matrix()
        else:
            R_base_0 = self._R_meas_0.copy()

        chord = self.T_nom_world[:3, 3] - self.T_start_world[:3, 3]
        chord_len = float(np.linalg.norm(chord))
        if compliance.contact_direction_world is not None:
            t0 = np.asarray(compliance.contact_direction_world, dtype=np.float64)
            t0 = t0 / max(float(np.linalg.norm(t0)), 1e-12)
        elif chord_len > 1e-9:
            t0 = chord / chord_len
        else:
            t0 = R_base_0[:, 0].copy()
        self._tangent_0 = t0
        self._normal_0 = R_base_0[:, 0].copy()

        if compliance.mode != "free_space" or compliance.contact_direction_world is not None:
            e0 = t0 / max(float(np.linalg.norm(t0)), 1e-12)
            # Align col 0 with contact_direction_world so task_stiffness_scale[0] tracks contact/travel
            # direction, col 1 tracks lateral (cross), and col 2 aligns near world +Z / approach normal.
            candidates = (
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                R_base_0[:, 2],
                R_base_0[:, 1],
                R_base_0[:, 0],
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                np.array([1.0, 0.0, 0.0], dtype=np.float64),
            )
            seed = candidates[0]
            for cand in candidates:
                c_norm = float(np.linalg.norm(cand))
                if c_norm < 1e-9:
                    continue
                cand_u = cand / c_norm
                if abs(float(np.dot(cand_u, e0))) < 0.9:
                    seed = cand_u
                    break
            e1 = np.cross(seed, e0)
            e1_norm = float(np.linalg.norm(e1))
            if e1_norm < 1e-9:
                best = max(candidates, key=lambda c: float(np.linalg.norm(np.cross(c, e0))))
                e1 = np.cross(best, e0)
                e1_norm = max(float(np.linalg.norm(e1)), 1e-12)
            e1 = e1 / e1_norm
            e2 = np.cross(e0, e1)
            e2 = e2 / max(float(np.linalg.norm(e2)), 1e-12)
            self._R_c_0 = np.column_stack((e0, e1, e2))
        else:
            self._R_c_0 = R_base_0.copy()

        # Total desired arc length for articulated_arc: r*theta when orientation rotates, else chord length
        dtheta_total = so3_geodesic_angle_rad(self.T_nom_world[:3, :3], self.T_start_world[:3, :3])
        if compliance.mode == "articulated_arc" and dtheta_total > 1e-3 and chord_len > 1e-6:
            # Exact circular arc length L = chord * (theta / (2 * sin(theta / 2))) from start/goal pose pair alone (zero p_h!)
            half_th = 0.5 * dtheta_total
            sinc = math.sin(half_th) / half_th if abs(half_th) > 1e-6 else 1.0
            self.total_arc_length_m = chord_len / max(sinc, 1e-4)
        else:
            self.total_arc_length_m = chord_len

        self._prev_x_meas = self.T_start_world[:3, 3].copy()
        self._prev_s_frac = 0.0
        self._ema_tangent_world: np.ndarray | None = None
        self.contact_streak = 0
        self.divergence_streak = 0
        self.contact_stopped = False
        self.traversed_arc_m = 0.0
        self.active_preload_T_hold: np.ndarray | None = None

    def co_moving_basis(self, R_meas_world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(R_c_k, tangent_k, normal_k)`` co-moving with ``R_meas_world`` (plus EMA tangent on ``articulated_arc``)."""
        R_rel = np.asarray(R_meas_world, dtype=np.float64) @ self._R_meas_0.T
        t_rot = R_rel @ self._tangent_0
        R_c_k = R_rel @ self._R_c_0
        if self.compliance.mode == "articulated_arc" and self._ema_tangent_world is not None:
            t_k = self._ema_tangent_world.copy()
            a = R_c_k[:, 0]
            v = np.cross(a, t_k)
            v_norm = float(np.linalg.norm(v))
            c = float(np.dot(a, t_k))
            if v_norm > 1e-9 and (1.0 + c) > 1e-6:
                K = np.array(
                    [
                        [0.0, -v[2], v[1]],
                        [v[2], 0.0, -v[0]],
                        [-v[1], v[0], 0.0],
                    ],
                    dtype=np.float64,
                )
                R_c_k = (np.eye(3, dtype=np.float64) + K + (K @ K) / (1.0 + c)) @ R_c_k
        else:
            t_k = t_rot
        return R_c_k, t_k, R_rel @ self._normal_0

    def prepare_step_command(
        self,
        T_meas_world: np.ndarray,
        x_ref_plan_world: np.ndarray,
        R_ref_plan_world: np.ndarray,
        *,
        s_fraction: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute ``(T_cmd_world, x_ref_used_world, R_ref_used_world, R_c_k)`` BEFORE stepping physics."""
        T_meas = np.asarray(T_meas_world, dtype=np.float64).reshape(4, 4)
        R_c_k, t_k, n_k = self.co_moving_basis(T_meas[:3, :3])

        if self.compliance.mode == "articulated_arc":
            if s_fraction is not None:
                ds = max(0.0, float(s_fraction) - self._prev_s_frac) * self.total_arc_length_m
                self._prev_s_frac = float(s_fraction)
            else:
                rem = max(0.0, self.total_arc_length_m - self.traversed_arc_m)
                step_cap = float(self.controller.max_step_pos_delta_m or 0.025)
                ds = min(rem, 0.5 * step_cap)
            # Re-anchor tangentially from live measured position: zero world-chord radial pull!
            lead = max(ds, min(0.015, max(0.0, self.total_arc_length_m - self.traversed_arc_m)))
            x_ref_use = T_meas[:3, 3] + lead * t_k + self.arc_preload_m * n_k
            R_ref_use = np.asarray(R_ref_plan_world, dtype=np.float64)
        else:
            x_ref_use = np.asarray(x_ref_plan_world, dtype=np.float64).copy()
            if self.compliance.contact_direction_world is not None:
                d_dir = np.asarray(self.compliance.contact_direction_world, dtype=np.float64)
                d_dir = d_dir / max(float(np.linalg.norm(d_dir)), 1e-12)
                n_lag = float(np.dot(x_ref_use - T_meas[:3, 3], d_dir))
                if n_lag > MAX_COMPLIANT_NORMAL_LAG_M:
                    x_ref_use = x_ref_use - (n_lag - MAX_COMPLIANT_NORMAL_LAG_M) * d_dir
            R_ref_use = np.asarray(R_ref_plan_world, dtype=np.float64).copy()

        T_cmd = project_comoving_servo_target(
            T_meas_world=T_meas,
            x_ref_world=x_ref_use,
            R_ref_world=R_ref_use,
            R_c_world=R_c_k,
            task_stiffness_scale=self.compliance.task_stiffness_scale,
            max_step_pos_delta_m=self.controller.max_step_pos_delta_m,
            max_step_ori_delta_rad=self.controller.max_step_ori_delta_rad,
        )
        return T_cmd, x_ref_use, R_ref_use, R_c_k

    def observe_after_step(
        self,
        T_meas_after_world: np.ndarray,
        x_ref_used_world: np.ndarray,
        R_ref_used_world: np.ndarray,
        *,
        is_final_planned_step: bool = False,
    ) -> StepTrackerUpdate:
        """Evaluate gain-free contact-stop latch, instantaneous ``x_ref[k]`` divergence, and arrival AFTER physics step."""
        T_after = np.asarray(T_meas_after_world, dtype=np.float64).reshape(4, 4)
        x_after = T_after[:3, 3]
        dx_step = x_after - self._prev_x_meas
        if self.compliance.mode == "articulated_arc":
            disp_from_start = float(np.linalg.norm(x_after - self.T_start_world[:3, 3]))
            step_norm = float(np.linalg.norm(dx_step))
            if disp_from_start >= 0.005 and step_norm >= 5e-4:
                dx_unit = dx_step / step_norm
                seed_t = self._ema_tangent_world if self._ema_tangent_world is not None else self._tangent_0
                if float(np.dot(dx_unit, seed_t)) > 0.25:
                    blended = 0.7 * seed_t + 0.3 * dx_unit
                    bn = float(np.linalg.norm(blended))
                    if bn > 1e-9:
                        self._ema_tangent_world = blended / bn
        R_c_k, t_k, _ = self.co_moving_basis(T_after[:3, :3])
        self.traversed_arc_m += max(0.0, float(np.dot(dx_step, t_k)))

        # Instantaneous tracking error strictly against x_ref[k] (NEVER x_nom -> zero slow-push false stalls!)
        e_vec = np.asarray(x_ref_used_world, dtype=np.float64) - x_after
        tracking_div = float(np.linalg.norm(e_vec))

        d_hat: np.ndarray | None = None
        if self.compliance.contact_direction_world is not None:
            d_raw = np.asarray(self.compliance.contact_direction_world, dtype=np.float64)
            d_hat = d_raw / max(float(np.linalg.norm(d_raw)), 1e-12)
        elif self.compliance.mode == "articulated_arc":
            d_hat = t_k

        if d_hat is not None:
            v_ax = float(np.dot(dx_step, d_hat)) / self.dt_s
            e_lag_ax = float(np.dot(np.asarray(x_ref_used_world, dtype=np.float64) - x_after, d_hat))
        else:
            v_ax = float(np.linalg.norm(dx_step)) / self.dt_s
            e_lag_ax = tracking_div

        self._prev_x_meas = x_after.copy()

        arrival = evaluate_directional_arrival(
            T_meas_world=T_after,
            T_nom_world=self.T_nom_world,
            pos_tol_m=self.pos_tol_m,
            ori_tol_rad=self.ori_tol_rad,
            compliance=self.compliance,
        )
        arc_goal_reached = False
        if self.compliance.mode == "articulated_arc":
            arc_done = self.traversed_arc_m >= max(0.0, self.total_arc_length_m - self.pos_tol_m)
            ori_ok = (self.ori_tol_rad >= math.pi - 1e-4) or (arrival["orientation_error_rad"] <= self.ori_tol_rad)
            arc_goal_reached = bool((arc_done and ori_ok) or arrival["spherical_arrival_ok"])
            if arc_done and ori_ok:
                arrival = dict(arrival, arrived=True, directional_arrival_ok=True, compliant_arrival=not arrival["spherical_arrival_ok"])

        if self.compliance.mode in ("directional_contact", "compliant_push", "articulated_arc") and d_hat is not None:
            if (e_lag_ax > self.contact_lag_threshold_m) and (abs(v_ax) < self.axial_stop_vel_m_s):
                self.contact_streak += 1
            else:
                self.contact_streak = 0
        else:
            self.contact_streak = 0

        should_stop = False
        reason: str | None = None
        T_hold: np.ndarray | None = None
        preload_m = 0.0

        # 1. Immediate contact-stop latch (eliminates 20 Hz chatter and 240-step table grinding!)
        if self.contact_streak >= self.contact_consecutive_steps:
            if self.compliance.mode == "directional_contact":
                if arrival["directional_arrival_ok"]:
                    self.contact_stopped = True
                    should_stop = True
                    reason = "contact_stop"
                    T_hold, preload_m = compute_hold_preload_target(T_after, x_ref_used_world, self.compliance)
                    self.active_preload_T_hold = T_hold
                elif self.max_tracking_divergence_m is not None:
                    self.contact_stopped = True
                    should_stop = True
                    reason = "blocked_before_arrival"
            elif self.compliance.mode in ("compliant_push", "articulated_arc"):
                # Rigid stop reached during push/arc
                self.contact_stopped = True
                should_stop = True
                reason = "contact_stop" if arrival["directional_arrival_ok"] else "rigid_stop"
                T_hold, preload_m = compute_hold_preload_target(T_after, x_ref_used_world, self.compliance)
                self.active_preload_T_hold = T_hold

        # 2. Articulated arc goal completion (gated strictly on arc_goal_reached so non-zero shortfall windows never premature-stop in free space)
        if not should_stop and self.compliance.mode == "articulated_arc" and arc_goal_reached:
            should_stop = True
            reason = "arc_arrived"

        _, e_orth, _ = decompose_compliant_residual(
            e_vec,
            self.compliance,
            d_hat_world=d_hat,
            R_c_world=R_c_k,
        )
        orth_err_m = float(np.linalg.norm(e_orth))

        # 3. Free-space / lateral tracking divergence guard (strictly ||(I - P_c) e||_2, never firing during valid compliant push)
        if not should_stop and self.max_tracking_divergence_m is not None:
            div_metric = tracking_div if self.compliance.mode == "free_space" else orth_err_m
            if div_metric > self.max_tracking_divergence_m:
                self.divergence_streak += 1
                if self.divergence_streak >= 2:
                    should_stop = True
                    reason = "tracking_divergence"
            else:
                self.divergence_streak = 0

        # 4. End of trajectory preload capture if retain_contact_preload_on_hold
        if is_final_planned_step and not should_stop:
            should_stop = True
            reason = "trajectory_complete"
            if self.compliance.retain_contact_preload_on_hold:
                T_hold, preload_m = compute_hold_preload_target(T_after, x_ref_used_world, self.compliance)
                self.active_preload_T_hold = T_hold

        T_next_cmd = T_hold if T_hold is not None else T_after.copy()
        return StepTrackerUpdate(
            T_cmd_world=T_next_cmd,
            x_ref_used_world=np.asarray(x_ref_used_world, dtype=np.float64).copy(),
            R_ref_used_world=np.asarray(R_ref_used_world, dtype=np.float64).copy(),
            R_c_world=R_c_k,
            tracking_divergence_m=tracking_div,
            axial_lag_m=e_lag_ax,
            axial_vel_m_s=v_ax,
            contact_streak=self.contact_streak,
            contact_stopped=self.contact_stopped,
            should_terminate_loop=should_stop,
            termination_reason=reason,
            arrival=arrival,
            T_hold_preload_world=T_hold,
            preload_depth_m=preload_m,
            traversed_arc_m=self.traversed_arc_m,
            orthogonal_tracking_error_m=orth_err_m,
        )


__all__ = [
    "ComplianceTracker",
    "DEFAULT_AXIAL_STOP_VEL_M_S",
    "DEFAULT_CONTACT_CONSECUTIVE_STEPS",
    "DEFAULT_CONTACT_LAG_THRESHOLD_M",
    "HARD_MAX_PRELOAD_HOLD_M",
    "MAX_COMPLIANT_NORMAL_LAG_M",
    "StepTrackerUpdate",
    "clip_vector_euclidean",
    "compute_hold_preload_target",
    "decompose_compliant_residual",
    "evaluate_directional_arrival",
    "project_comoving_servo_target",
]
