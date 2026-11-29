"""Thin ``EnvironmentBackendDriver`` protocol, dynamic-base snapshot, and low-level command contracts.

Pure Python 3.10+ module (Gate 0B compliant: zero Pinocchio, Coal, Pink, Ruckig, or RigidTransform imports).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from ...core.pose_math import se3_inverse
from ...core.specs.controller_spec import ControllerCapabilities
from ...core.specs.embodiment_spec import EmbodimentSpec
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


__all__ = [
    "CameraFrame",
    "EnvironmentBackendDriver",
    "LowLevelCommand",
    "LowLevelCommandKind",
    "RawRobotSnapshot",
    "transform_world_target_to_base",
]
