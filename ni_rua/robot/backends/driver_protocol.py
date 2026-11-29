"""Thin ``EnvironmentBackendDriver`` protocol, dynamic-base snapshot, and low-level command contracts.

Pure Python 3.10+ module (Gate 0B compliant: zero Pinocchio, Coal, Pink, Ruckig, or RigidTransform imports).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ...core.pose_math import se3_inverse
from ...core.specs.controller_spec import ControllerCapabilities
from ...core.specs.embodiment_spec import EmbodimentSpec, KinematicChainSpec
from ...core.specs.scene_spec import SceneArenaManifest

LowLevelCommandKind = Literal[
    "joint_position",
    "cartesian_impedance",
    "hybrid_mobile_osc",
    "keyframe_pose",
]


@dataclass(frozen=True)
class CameraFrame:
    """Captured RGB / optional metric depth frame in ``planning_frame_id``."""

    camera_id: str
    rgb: np.ndarray
    depth_m: np.ndarray | None = None
    intrinsics_K: np.ndarray | None = None
    T_world_camera: np.ndarray | None = None
    frame_id: str = ""
    sim_step: int = 0


@dataclass(frozen=True)
class RawRobotSnapshot:
    """Backend-neutral instantaneous robot state with per-chain dynamic ``T_world_bases``."""

    native_step: int
    timestamp_s: float
    T_world_bases: dict[str, np.ndarray]
    chain_q_rad: dict[str, np.ndarray]
    chain_dq_rad_s: dict[str, np.ndarray] | None
    ee_raw_joint_pos: dict[str, np.ndarray]
    ee_contact_or_vacuum: dict[str, dict[str, Any]] | None = None
    dynamic_task_instruction: str | None = None

    def base_transform(self, chain_id: str) -> np.ndarray:
        """Return ``(4, 4)`` ``T_world_base`` for ``chain_id`` in ``planning_frame_id`` (identity if omitted)."""
        mat = self.T_world_bases.get(chain_id)
        if mat is None:
            return np.eye(4, dtype=np.float64)
        arr = np.asarray(mat, dtype=np.float64)
        if arr.shape != (4, 4):
            raise ValueError(f"invalid_T_world_base_shape:{chain_id}:{arr.shape}")
        return arr


@dataclass(frozen=True)
class LowLevelCommand:
    """Single-tick low-level control command dispatched to an ``EnvironmentBackendDriver``."""

    kind: LowLevelCommandKind
    chain_q_targets_rad: dict[str, np.ndarray] | None = None
    chain_T_targets_world: dict[str, np.ndarray] | None = None
    task_stiffness_scale: tuple[float, float, float, float, float, float] | None = None
    ee_normalized_goals: dict[str, float] = field(default_factory=dict)
    speed_scale: float = 1.0
    count_actor_step: bool = True


def transform_world_target_to_base(
    T_goal_world: np.ndarray,
    T_world_base: np.ndarray,
) -> np.ndarray:
    """Compute per-tick ``B(t_k)^(-1) @ T_goal_world`` in ``SE(3)`` for fixed or mobile bases."""
    goal = np.asarray(T_goal_world, dtype=np.float64)
    base = np.asarray(T_world_base, dtype=np.float64)
    if goal.shape != (4, 4) or base.shape != (4, 4):
        raise ValueError("transform_world_target_to_base_requires_4x4_matrices")
    return se3_inverse(base) @ goal


@runtime_checkable
class EnvironmentBackendDriver(Protocol):
    """Thin environment backend driver interface (~250 LOC per simulator or physical bus)."""

    embodiment_spec: EmbodimentSpec
    controller_capabilities: ControllerCapabilities

    def open_or_reset_episode(
        self, episode_payload: dict[str, Any]
    ) -> tuple[SceneArenaManifest, RawRobotSnapshot]: ...

    def scene_manifest(self) -> SceneArenaManifest: ...

    def read_snapshot(self) -> RawRobotSnapshot: ...

    def capture_cameras(
        self, camera_ids: tuple[str, ...], include_depth: bool = False
    ) -> dict[str, CameraFrame]: ...

    def step_control(self, cmd: LowLevelCommand) -> RawRobotSnapshot: ...

    def step_raw_policy_chunk(
        self, chunk: np.ndarray, representation: str
    ) -> list[RawRobotSnapshot]: ...

    def evaluate_episode(self) -> dict[str, Any]: ...

    def close_episode(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


def overlay_profile_onto_spec(base_spec: EmbodimentSpec, profile: Any) -> EmbodimentSpec:
    """Overlay live ``EmbodimentProfile`` deployment/config overrides onto an intrinsic ``EmbodimentSpec``."""
    gripper = profile.gripper
    squeeze = getattr(gripper, "hold_squeeze", None)
    hold_squeeze_rad = (
        (float(squeeze.default_rad), float(squeeze.max_rad))
        if squeeze is not None
        else None
    )
    preset_margins_tuple = tuple(
        (
            str(name),
            (
                float(bounds[0]) if bounds[0] is not None else None,
                float(bounds[1]) if bounds[1] is not None else None,
            ),
        )
        for name, bounds in (gripper.preset_margins_m or {}).items()
    )
    jaw_grasp_cad: dict[str, Any] | None = None
    if getattr(gripper, "jaw_grasp", None) is not None:
        jg = gripper.jaw_grasp
        if dataclasses.is_dataclass(jg):
            jaw_grasp_cad = {f.name: getattr(jg, f.name) for f in dataclasses.fields(jg)}
        elif isinstance(jg, dict):
            jaw_grasp_cad = dict(jg)

    template_chain = base_spec.chains[0]
    by_id = {c.chain_id: c for c in base_spec.chains}
    new_chains: list[KinematicChainSpec] = []
    for arm_id in profile.arms:
        src_chain = by_id.get(str(arm_id), template_chain)
        ee = src_chain.end_effector
        if ee is not None:
            ee = dataclasses.replace(
                ee,
                empty_close_aperture_m=(
                    float(gripper.empty_close_aperture_m)
                    if gripper.empty_close_aperture_m is not None
                    else None
                ),
                full_open_aperture_m=(
                    float(gripper.full_open_aperture_m)
                    if gripper.full_open_aperture_m is not None
                    else None
                ),
                hold_squeeze_rad=hold_squeeze_rad,
                grip_guard_margins_m=preset_margins_tuple,
                jaw_grasp_cad=jaw_grasp_cad if jaw_grasp_cad is not None else ee.jaw_grasp_cad,
            )
        new_chains.append(
            dataclasses.replace(
                src_chain,
                chain_id=str(arm_id),
                arm_joint_names=tuple(str(j) for j in profile.arm_joint_names[arm_id]),
                end_effector=ee,
            )
        )

    pose_forms = frozenset(
        "cartesian_quat" if form == "tcp_quaternion" else str(form)
        for form in profile.pose_inputs
    )
    tol_presets = tuple(
        (
            str(name),
            (
                float(tol.position_m),
                float(tol.orientation_rad),
                float(tol.upward_dz_m)
                if getattr(tol, "upward_dz_m", None) is not None
                else (
                    float(tol.max_upward_dz_m)
                    if getattr(tol, "max_upward_dz_m", None) is not None
                    else None
                ),
            ),
        )
        for name, tol in profile.tolerance_presets.items()
    )
    stall_presets = tuple(
        (str(name), float(val) if val is not None else None)
        for name, val in profile.stall_guard_presets_m.items()
    )
    return dataclasses.replace(
        base_spec,
        chains=tuple(new_chains),
        max_simultaneous_chains=int(profile.max_simultaneous_arms),
        pose_input_forms=pose_forms,
        speed_scale_bounds=(
            float(profile.speed_scale.min),
            float(profile.speed_scale.max),
            float(profile.speed_scale.default),
        ),
        gripper_speed_scale_bounds=(
            float(profile.gripper_speed_scale.min),
            float(profile.gripper_speed_scale.max),
            float(profile.gripper_speed_scale.default),
        ),
        tolerance_presets=tol_presets,
        default_tolerance_preset=str(profile.default_tolerance_preset),
        max_position_tolerance_m=float(profile.max_position_tolerance_m),
        max_orientation_tolerance_rad=float(profile.max_orientation_tolerance_rad),
        stall_guard_presets_m=stall_presets,
        tracking_divergence_range_m=(
            float(profile.tracking_divergence_range_m[0]),
            float(profile.tracking_divergence_range_m[1]),
        ),
    )


__all__ = [
    "CameraFrame",
    "EnvironmentBackendDriver",
    "LowLevelCommand",
    "LowLevelCommandKind",
    "RawRobotSnapshot",
    "overlay_profile_onto_spec",
    "transform_world_target_to_base",
]
