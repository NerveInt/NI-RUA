"""Unified MotionAndContactPlanner: quintic minimum-jerk SE(3) trajectories, 2-phase overdrive, and preview == execution.

100% Python 3.10+ pure NumPy + SciPy ``Rotation``/``Slerp`` (zero ``pinocchio``, ``coal``, ``pink``,
``ruckig``, or ``RigidTransform`` top-level imports) so simulator workers (e.g. ``env-sim-libero``)
generate the exact same time-indexed SE(3) reference trajectory as host-side ``preview`` / ``preflight``.
When an optional ``EmbodimentSpatialProxy`` is supplied on the host side, ``plan_stage`` additionally
solves per-sample joint IK, validates finite-roll branch limits, and runs Coal swept-path collision checks.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ...core.pose_math import quat_slerp_wxyz, se3_inverse
from ...core.specs.controller_spec import ControllerCapabilities, TaskComplianceSpec
from ...core.specs.embodiment_spec import (
    EmbodimentSpec,
    ToolFrameBasis,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    so3_geodesic_angle_rad,
)
from .compliance_tracker import DEFAULT_CONTACT_LAG_THRESHOLD_M

DEFAULT_NOMINAL_OMEGA_N_RAD_S = 12.25        # sqrt(150 N/m / 1.0 kg) for robosuite OSC_POSE
DEFAULT_MAX_ANGULAR_SPEED_RAD_S = 1.8
DEFAULT_OVERDRIVE_SPEED_M_S = 0.06


def quintic_scaling(tau: float | np.ndarray) -> float | np.ndarray:
    """Minimum-jerk quintic polynomial ``s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5`` on ``[0, 1]``."""
    t = np.clip(tau, 0.0, 1.0)
    t3 = t * t * t
    return t3 * (10.0 + t * (-15.0 + 6.0 * t))


def quintic_scaling_derivative(tau: float | np.ndarray) -> float | np.ndarray:
    """First derivative ``ds/dtau = 30*tau^2 - 60*tau^3 + 30*tau^4`` (peak ``15/8 = 1.875`` at ``tau = 0.5``)."""
    t = np.clip(tau, 0.0, 1.0)
    t2 = t * t
    return 30.0 * t2 * (1.0 - 2.0 * t + t2)


def nominal_bandwidth_rad_s(controller: ControllerCapabilities, eff_mass_kg: float = 1.0) -> float:
    """Estimate translational natural frequency ``omega_n = sqrt(kp / m_eff)`` in ``rad/s``."""
    kp = controller.nominal_translational_kp_n_per_m
    if kp is not None and kp > 0.0:
        return math.sqrt(float(kp) / max(float(eff_mass_kg), 0.1))
    return DEFAULT_NOMINAL_OMEGA_N_RAD_S


def max_safe_cartesian_speed_m_s(
    controller: ControllerCapabilities,
    *,
    speed_scale: float = 1.0,
    delta_c_m: float = DEFAULT_CONTACT_LAG_THRESHOLD_M,
    enforce_contact_lag_cap: bool = True,
) -> float:
    """Compute nominal speed cap ``v_max <= 3.5 * delta_c * omega_n`` so free-space lag stays below ``delta_c``."""
    omega_n = nominal_bandwidth_rad_s(controller)
    lag_cap = 3.5 * float(delta_c_m) * omega_n
    if controller.max_step_pos_delta_m is not None:
        # Respect controller per-tick saturation with headroom
        step_cap = 0.65 * float(controller.max_step_pos_delta_m) * float(controller.native_action_hz)
    else:
        step_cap = 0.35
    base = min(step_cap, lag_cap) if enforce_contact_lag_cap else step_cap
    scaled = base * max(0.05, float(speed_scale))
    return min(scaled, lag_cap) if enforce_contact_lag_cap else scaled


@dataclass(frozen=True)
class TrajectorySampleSE3:
    """One discrete reference sample ``(t_k, T_ref_world, s_fraction, phase)`` at ``native_action_hz``."""

    step_index: int
    time_s: float
    s_fraction: float
    phase: str                       # "nominal" | "overdrive" | "hold"
    T_ref_world: np.ndarray          # (4, 4) in planning_frame_id
    q_ref_rad: tuple[float, ...] | None = None

    @property
    def x_ref_world(self) -> np.ndarray:
        return self.T_ref_world[:3, 3]

    @property
    def R_ref_world(self) -> np.ndarray:
        return self.T_ref_world[:3, :3]


@dataclass(frozen=True)
class PlannedStageTrajectory:
    """Unified preview & execution SE(3) (+ optional joint) stage plan."""

    chain_id: str
    T_start_world: np.ndarray
    T_nom_world: np.ndarray
    T_terminal_ref_world: np.ndarray
    compliance: TaskComplianceSpec
    samples: tuple[TrajectorySampleSE3, ...]
    nominal_steps: int
    overdrive_steps: int
    peak_nominal_speed_m_s: float
    selected_symmetry_index: int = 0
    selected_tilt_deg: float = 0.0
    ik_feasible: bool = True
    collision_check: dict[str, Any] | None = None

    @property
    def total_steps(self) -> int:
        return len(self.samples)

    def target_in_base_frame(self, step_index: int, T_world_base: np.ndarray) -> np.ndarray:
        """Transform ``T_goal_world(t_k)`` into ``B(t_k)^(-1) T_goal_world(t_k)`` for mobile/multi-arm bases."""
        T_wb = np.asarray(T_world_base, dtype=np.float64).reshape(4, 4)
        return se3_inverse(T_wb) @ self.samples[step_index].T_ref_world


def synthesize_se3_trajectory(
    T_start_world: np.ndarray,
    T_nom_world: np.ndarray,
    *,
    controller: ControllerCapabilities,
    compliance: TaskComplianceSpec | None = None,
    speed_scale: float = 1.0,
    min_nominal_steps: int = 1,
    max_nominal_steps: int = 400,
) -> tuple[tuple[TrajectorySampleSE3, ...], int, int, float]:
    """Synthesize quintic minimum-jerk SE(3) samples plus optional 2-phase ``OSC_POSE`` overdrive ramp.

    Invariants:
    1. Peak nominal linear speed ``v_peak = (15/8) * L / T <= 3.5 * delta_c * omega_n``.
    2. Phase-2 overdrive ramp is appended **iff** ``compliance.mode in ("directional_contact", "compliant_push")``
       AND ``controller.control_mode in ("cartesian_impedance", "hybrid_mobile_osc")``
       AND ``compliance.impedance_overdrive_m > 0`` (**strictly 0 overdrive in ``free_space``!**).
    """
    comp = compliance if compliance is not None else TaskComplianceSpec()
    T0 = np.asarray(T_start_world, dtype=np.float64).reshape(4, 4)
    T1 = np.asarray(T_nom_world, dtype=np.float64).reshape(4, 4)

    hz = float(controller.native_action_hz)
    dt = 1.0 / hz
    p0, p1 = T0[:3, 3], T1[:3, 3]
    q0 = rotmat_to_quat_wxyz(T0[:3, :3])
    q1 = rotmat_to_quat_wxyz(T1[:3, :3])

    dist_m = float(np.linalg.norm(p1 - p0))
    angle_rad = so3_geodesic_angle_rad(q0, q1)

    v_max = max_safe_cartesian_speed_m_s(
        controller,
        speed_scale=speed_scale,
        enforce_contact_lag_cap=True,
    )
    w_max = DEFAULT_MAX_ANGULAR_SPEED_RAD_S * max(0.05, float(speed_scale))

    dur_pos = (15.0 * dist_m) / (8.0 * max(v_max, 1e-6)) if dist_m > 1e-9 else 0.0
    dur_ori = (15.0 * angle_rad) / (8.0 * max(w_max, 1e-6)) if angle_rad > 1e-9 else 0.0
    dur_s = max(dur_pos, dur_ori, dt * max(1, int(min_nominal_steps)))
    k_nom = int(np.clip(math.ceil(dur_s * hz), max(1, int(min_nominal_steps)), int(max_nominal_steps)))
    actual_dur_s = k_nom * dt
    v_peak = (15.0 * dist_m) / (8.0 * actual_dur_s) if actual_dur_s > 0.0 else 0.0

    samples: list[TrajectorySampleSE3] = []
    for k in range(1, k_nom + 1):
        tau = k / float(k_nom)
        s = float(quintic_scaling(tau))
        pk = p0 + s * (p1 - p0)
        qk = quat_slerp_wxyz(q0, q1, s)
        Tk = np.eye(4, dtype=np.float64)
        Tk[:3, :3] = quat_wxyz_to_rotmat(qk)
        Tk[:3, 3] = pk
        samples.append(
            TrajectorySampleSE3(
                step_index=k - 1,
                time_s=k * dt,
                s_fraction=s,
                phase="nominal",
                T_ref_world=Tk,
            )
        )

    k_od = 0
    use_overdrive = (
        comp.mode in ("directional_contact", "compliant_push")
        and controller.control_mode in ("cartesian_impedance", "hybrid_mobile_osc")
        and comp.impedance_overdrive_m > 0.0
        and comp.contact_direction_world is not None
    )
    if use_overdrive:
        assert comp.contact_direction_world is not None
        d_hat = np.asarray(comp.contact_direction_world, dtype=np.float64)
        d_hat = d_hat / max(float(np.linalg.norm(d_hat)), 1e-12)
        d_od = float(comp.impedance_overdrive_m)
        v_od = min(v_max, DEFAULT_OVERDRIVE_SPEED_M_S)
        k_od = max(2, int(math.ceil((d_od / max(v_od, 1e-4)) * hz)))
        R_nom = T1[:3, :3].copy()
        for m in range(1, k_od + 1):
            frac_od = m / float(k_od)
            # Smooth cosine ease-in/out ramp along +d_hat up to x_nom + d_od * d_hat
            s_od = 0.5 * (1.0 - math.cos(math.pi * frac_od))
            Tk = np.eye(4, dtype=np.float64)
            Tk[:3, :3] = R_nom
            Tk[:3, 3] = p1 + (s_od * d_od) * d_hat
            samples.append(
                TrajectorySampleSE3(
                    step_index=k_nom + m - 1,
                    time_s=(k_nom + m) * dt,
                    s_fraction=1.0,
                    phase="overdrive",
                    T_ref_world=Tk,
                )
            )

    return tuple(samples), k_nom, k_od, v_peak


class MotionAndContactPlanner:
    """Unified stage planner guaranteeing preview == execution trajectory identity across embodiments."""

    def __init__(
        self,
        embodiment: EmbodimentSpec,
        controller: ControllerCapabilities,
        *,
        spatial_proxy: Any | None = None,
    ) -> None:
        self.embodiment = embodiment
        self.controller = controller
        self.spatial_proxy = spatial_proxy

    def tool_basis(self, chain_id: str) -> ToolFrameBasis | None:
        ee = self.embodiment.chain(chain_id).end_effector
        return ee.tool_basis if ee is not None else None

    def plan_stage(
        self,
        chain_id: str,
        *,
        T_start_world: np.ndarray,
        T_nom_world: np.ndarray,
        q_start_rad: Sequence[float] | np.ndarray | None = None,
        T_world_base: np.ndarray | None = None,
        compliance: TaskComplianceSpec | None = None,
        speed_scale: float = 1.0,
        pos_tol_m: float = 0.010,
        ori_tol_rad: float = 0.15,
        allow_jaw_symmetry: bool = False,
        allow_approach_tilt: bool = False,
        tilt_candidates_deg: Sequence[float] = (0.0, -15.0, 15.0, -30.0, 30.0),
        contact_depth_m: float = 0.0,
        support_surfaces: Sequence[Any] | None = None,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
        held_object: Mapping[str, Any] | None = None,
    ) -> PlannedStageTrajectory:
        """Synthesize SE(3) stage trajectory and (when ``spatial_proxy`` is present) validate IK & Coal collision."""
        comp = compliance if compliance is not None else TaskComplianceSpec()
        T_goal = np.asarray(T_nom_world, dtype=np.float64).reshape(4, 4).copy()
        sel_sym = 0
        sel_tilt = 0.0
        ik_ok = True
        col_res: dict[str, Any] | None = None

        tilts = tuple(tilt_candidates_deg) if allow_approach_tilt else (0.0,)
        if self.spatial_proxy is not None and q_start_rad is not None:
            endpoint_ik = self.spatial_proxy.solve_ik(
                chain_id,
                T_goal,
                q_start_rad,
                T_world_base=T_world_base,
                position_tolerance_m=min(float(pos_tol_m), 2e-3),
                orientation_tolerance_rad=min(float(ori_tol_rad), 1e-2) if ori_tol_rad < math.pi - 1e-4 else math.pi,
                allow_symmetry=allow_jaw_symmetry,
                tilt_candidates_deg=tilts,
                contact_depth_m=contact_depth_m,
            )
            ik_ok = bool(endpoint_ik["converged"])
            sel_sym = int(endpoint_ik["selected_symmetry_index"])
            sel_tilt = float(endpoint_ik["selected_tilt_deg"])
            T_goal = np.asarray(endpoint_ik["T_target_world"], dtype=np.float64)

        samples, k_nom, k_od, v_peak = synthesize_se3_trajectory(
            T_start_world,
            T_goal,
            controller=self.controller,
            compliance=comp,
            speed_scale=speed_scale,
        )

        if self.spatial_proxy is not None and q_start_rad is not None and ik_ok:
            nom_targets = [s.T_ref_world for s in samples[:k_nom]]
            ik_rows = self.spatial_proxy.solve_ik_batch(
                chain_id,
                nom_targets,
                q_start_rad,
                T_world_base=T_world_base,
                position_tolerance_m=max(float(pos_tol_m), 5e-3),
                orientation_tolerance_rad=max(float(ori_tol_rad), 3e-2) if ori_tol_rad < math.pi - 1e-4 else math.pi,
                restarts=2,
                chain_seeds=True,
            )
            if all(r["converged"] for r in ik_rows):
                q_traj = [np.asarray(q_start_rad, dtype=np.float64).tolist(), *(r["q_rad"] for r in ik_rows)]
                col_res = self.spatial_proxy.check_swept_path_collision(
                    chain_id,
                    q_traj,
                    T_world_base=T_world_base,
                    support_surfaces=support_surfaces,
                    obstacles=obstacles,
                    held_object=held_object,
                )
                enriched: list[TrajectorySampleSE3] = []
                last_q = tuple(float(v) for v in ik_rows[-1]["q_rad"])
                for idx_s, s in enumerate(samples):
                    q_tup = tuple(float(v) for v in ik_rows[idx_s]["q_rad"]) if idx_s < k_nom else last_q
                    enriched.append(
                        TrajectorySampleSE3(
                            step_index=s.step_index,
                            time_s=s.time_s,
                            s_fraction=s.s_fraction,
                            phase=s.phase,
                            T_ref_world=s.T_ref_world,
                            q_ref_rad=q_tup,
                        )
                    )
                samples = tuple(enriched)
            else:
                ik_ok = False

        return PlannedStageTrajectory(
            chain_id=chain_id,
            T_start_world=np.asarray(T_start_world, dtype=np.float64).reshape(4, 4).copy(),
            T_nom_world=T_goal,
            T_terminal_ref_world=samples[-1].T_ref_world.copy(),
            compliance=comp,
            samples=samples,
            nominal_steps=k_nom,
            overdrive_steps=k_od,
            peak_nominal_speed_m_s=v_peak,
            selected_symmetry_index=sel_sym,
            selected_tilt_deg=sel_tilt,
            ik_feasible=ik_ok,
            collision_check=col_res,
        )


__all__ = [
    "MotionAndContactPlanner",
    "PlannedStageTrajectory",
    "TrajectorySampleSE3",
    "max_safe_cartesian_speed_m_s",
    "nominal_bandwidth_rad_s",
    "quintic_scaling",
    "quintic_scaling_derivative",
    "synthesize_se3_trajectory",
]
