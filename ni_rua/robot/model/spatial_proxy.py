"""EmbodimentSpatialProxy: unified host-side FK/IK, grip state, contact frames, primitives, and silhouettes.

Exposes a single embodiment-agnostic spatial interface over any ``EmbodimentSpec`` (``arx-x5``,
``libero-franka-panda``, ``so101``, or custom URDFs) for perception, grasp preview, obstacle
checking, and motion planning.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from ...core.embodiment import get_embodiment_spec
from ...core.specs.embodiment_spec import EmbodimentSpec, rotmat_to_quat_wxyz
from .ee_models import (
    ContactFrame3D,
    EndEffectorModel,
    GripMeasurement,
    OrientedBox3D,
    build_end_effector_model,
)
from .universal_pinocchio import UniversalPinocchioModel, get_universal_pinocchio_model


def compute_saturated_joints(
    joint_names: Sequence[str],
    q_rad: Sequence[float] | np.ndarray,
    joint_lower_rad: Sequence[float] | np.ndarray,
    joint_upper_rad: Sequence[float] | np.ndarray,
    *,
    margin_rad: float = 0.035,
) -> list[dict[str, Any]]:
    """Identify joints pinned near their lower/upper limits on an attempted IK solution."""
    q_arr = np.asarray(q_rad, dtype=np.float64).reshape(-1)
    lo_arr = np.asarray(joint_lower_rad, dtype=np.float64).reshape(-1)
    hi_arr = np.asarray(joint_upper_rad, dtype=np.float64).reshape(-1)
    saturated: list[dict[str, Any]] = []
    m_tol = max(1e-4, float(margin_rad))
    for jname, val, lo, hi in zip(joint_names, q_arr, lo_arr, hi_arr):
        d_lo = abs(float(val) - float(lo))
        d_hi = abs(float(hi) - float(val))
        if float(val) <= float(lo) + m_tol or float(val) >= float(hi) - m_tol:
            saturated.append(
                {
                    "joint": str(jname),
                    "value_rad": round(float(val), 5),
                    "limit_rad": [round(float(lo), 5), round(float(hi), 5)],
                    "bound": "lower" if d_lo <= d_hi else "upper",
                }
            )
    return saturated


class SilhouetteRender(NamedTuple):
    """Dual tuple/dict/attribute return ``(mask, depth_z_m)`` from ``render_robot_silhouette``."""

    mask: np.ndarray
    depth_z_m: np.ndarray

    def __getitem__(self, key: int | slice | str) -> Any:
        if isinstance(key, str):
            if key == "mask":
                return self.mask
            if key in ("depth_z_m", "depth_m", "depth"):
                return self.depth_z_m
            raise KeyError(key)
        return tuple.__getitem__(self, key)


def _extract_raw_ee_joint_pos(
    chain_ee_names: tuple[str, ...],
    arm_state: Mapping[str, Any] | Sequence[float] | np.ndarray,
) -> np.ndarray:
    if isinstance(arm_state, Mapping):
        if "ee_raw_joint_pos" in arm_state and arm_state["ee_raw_joint_pos"] is not None:
            return np.asarray(arm_state["ee_raw_joint_pos"], dtype=np.float64).reshape(-1)
        gripper = arm_state.get("gripper")
        if isinstance(gripper, Mapping):
            for key in ("position_m", "q_rad", "raw_joint_pos"):
                if key in gripper and gripper[key] is not None:
                    return np.asarray(gripper[key], dtype=np.float64).reshape(-1)
        names = arm_state.get("joint_names")
        q_rad = arm_state.get("q_rad")
        if isinstance(names, Sequence) and isinstance(q_rad, Sequence) and chain_ee_names:
            name_list = list(names)
            if all(jn in name_list for jn in chain_ee_names):
                return np.asarray([float(q_rad[name_list.index(jn)]) for jn in chain_ee_names], dtype=np.float64)
        raise ValueError("cannot_extract_ee_joint_positions_from_arm_state")
    return np.asarray(arm_state, dtype=np.float64).reshape(-1)


class EmbodimentSpatialProxy:
    """Unified spatial, kinematic, end-effector, collision, and silhouette proxy for an ``EmbodimentSpec``."""

    def __init__(
        self,
        embodiment: EmbodimentSpec | str,
        *,
        pinocchio_model: UniversalPinocchioModel | None = None,
    ) -> None:
        self.spec: EmbodimentSpec = (
            get_embodiment_spec(embodiment) if isinstance(embodiment, str) else embodiment
        )
        self._pin_model: UniversalPinocchioModel = (
            pinocchio_model if pinocchio_model is not None else get_universal_pinocchio_model(self.spec)
        )
        self._ee_models: dict[str, EndEffectorModel] = {
            chain.chain_id: build_end_effector_model(chain.end_effector)
            for chain in self.spec.chains
            if chain.end_effector is not None
        }

    @property
    def embodiment_spec(self) -> EmbodimentSpec:
        return self.spec

    @property
    def robot_model_id(self) -> str:
        return self.spec.robot_model_id

    @property
    def arm_ids(self) -> tuple[str, ...]:
        return self.spec.arm_ids

    def ee_model(self, arm: str) -> EndEffectorModel:
        if arm not in self._ee_models:
            raise KeyError(f"unknown_or_end_effector_less_arm:{arm}")
        return self._ee_models[arm]

    def measure_grip_state(
        self,
        arm: str,
        arm_state: Mapping[str, Any] | Sequence[float] | np.ndarray,
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        """Measure ``GripMeasurement`` (aperture, normalized_opening, asymmetry, holding, vacuum) for ``arm``."""
        model = self.ee_model(arm)
        raw_q = _extract_raw_ee_joint_pos(model.spec.actuator_joint_names, arm_state)
        return model.measure_grip_state(raw_q, raw_contact_or_vacuum=raw_contact_or_vacuum)

    def measure_aperture_m(
        self,
        arm: str,
        arm_state: Mapping[str, Any] | Sequence[float] | np.ndarray,
    ) -> float | None:
        """Return measured opening width in ``m`` (or ``None`` for suction/dexterous end-effectors)."""
        return self.measure_grip_state(arm, arm_state).aperture_m

    def resolve_contact_frame(
        self,
        arm: str,
        *,
        tcp_T_world: np.ndarray | None = None,
        grasp_pose_spec: Mapping[str, Any] | None = None,
        measured_raw_joint_pos: Sequence[float] | np.ndarray | None = None,
    ) -> ContactFrame3D:
        """Resolve SE(3) ``ContactFrame3D`` for ``arm``."""
        return self.ee_model(arm).resolve_contact_frame(
            tcp_T_world=tcp_T_world,
            grasp_pose_spec=grasp_pose_spec,
            measured_raw_joint_pos=measured_raw_joint_pos,
        )

    def fk_links(
        self,
        arm: str,
        q_arm_rad: Sequence[float] | np.ndarray,
        *,
        ee_joint_pos: Sequence[float] | np.ndarray | None = None,
        T_world_base: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute ``{link_name: 4x4 T_world_link}`` for ``arm``."""
        return self._pin_model.fk_links(arm, q_arm_rad, ee_joint_pos=ee_joint_pos, T_world_base=T_world_base)

    def fk_tcp(
        self,
        arm: str,
        q_arm_rad: Sequence[float] | np.ndarray,
        *,
        T_world_base: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute ``4x4 T_world_tcp`` for ``arm``."""
        return self._pin_model.fk_tcp(arm, q_arm_rad, T_world_base=T_world_base)

    def solve_ik(
        self,
        arm: str,
        target_T_world_tcp: np.ndarray,
        q_seed_rad: Sequence[float] | np.ndarray,
        *,
        T_world_base: np.ndarray | None = None,
        position_tolerance_m: float = 1e-4,
        orientation_tolerance_rad: float = 1e-3,
        joint_limit_margin_rad: float = 0.02,
        restarts: int = 8,
        allow_symmetry: bool = False,
        tilt_candidates_deg: Sequence[float] = (0.0,),
        contact_depth_m: float = 0.0,
    ) -> dict[str, Any]:
        """Solve single-target IK with optional jaw-symmetry & approach-tilt search."""
        sol = self._pin_model.solve_ik(
            arm,
            target_T_world_tcp,
            q_seed_rad,
            T_world_base=T_world_base,
            position_tolerance_m=position_tolerance_m,
            orientation_tolerance_rad=orientation_tolerance_rad,
            joint_limit_margin_rad=joint_limit_margin_rad,
            restarts=restarts,
            allow_symmetry=allow_symmetry,
            tilt_candidates_deg=tilt_candidates_deg,
            contact_depth_m=contact_depth_m,
        )
        if not sol.get("converged"):
            chain_spec = self.spec.chain(arm)
            sat = compute_saturated_joints(
                chain_spec.arm_joint_names,
                sol["q_rad"],
                chain_spec.joint_lower_rad,
                chain_spec.joint_upper_rad,
                margin_rad=max(0.025, float(joint_limit_margin_rad) + 0.005),
            )
            tb = chain_spec.end_effector.tool_basis if chain_spec.end_effector is not None else None
            has_even_sym = tb is not None and (
                tb.rotational_symmetry_order == 0
                or (tb.rotational_symmetry_order >= 2 and tb.rotational_symmetry_order % 2 == 0)
            )
            sym_ok = False
            resolved_quat: list[float] | None = None
            if has_even_sym and not allow_symmetry:
                sym_sol = self._pin_model.solve_ik(
                    arm,
                    target_T_world_tcp,
                    q_seed_rad,
                    T_world_base=T_world_base,
                    position_tolerance_m=position_tolerance_m,
                    orientation_tolerance_rad=orientation_tolerance_rad,
                    joint_limit_margin_rad=joint_limit_margin_rad,
                    restarts=0,
                    allow_symmetry=True,
                    tilt_candidates_deg=(0.0,),
                    contact_depth_m=contact_depth_m,
                )
                if sym_sol.get("converged"):
                    sym_ok = True
                    q_wxyz = rotmat_to_quat_wxyz(sym_sol["T_target_world"][:3, :3])
                    resolved_quat = [round(float(q_wxyz[1]), 5), round(float(q_wxyz[2]), 5), round(float(q_wxyz[3]), 5), round(float(q_wxyz[0]), 5)]
            tilt_ok = False
            if 15.0 not in tuple(abs(float(t)) for t in (tilt_candidates_deg or ())):
                tilt_sol = self._pin_model.solve_ik(
                    arm,
                    target_T_world_tcp,
                    q_seed_rad,
                    T_world_base=T_world_base,
                    position_tolerance_m=position_tolerance_m,
                    orientation_tolerance_rad=orientation_tolerance_rad,
                    joint_limit_margin_rad=joint_limit_margin_rad,
                    restarts=0,
                    allow_symmetry=allow_symmetry or has_even_sym,
                    tilt_candidates_deg=(-15.0, 15.0),
                    contact_depth_m=contact_depth_m,
                )
                if tilt_sol.get("converged"):
                    tilt_ok = True
                    if resolved_quat is None:
                        q_wxyz = rotmat_to_quat_wxyz(tilt_sol["T_target_world"][:3, :3])
                        resolved_quat = [round(float(q_wxyz[1]), 5), round(float(q_wxyz[2]), 5), round(float(q_wxyz[3]), 5), round(float(q_wxyz[0]), 5)]
            pos_only = self._pin_model.solve_ik(
                arm,
                target_T_world_tcp,
                q_seed_rad,
                T_world_base=T_world_base,
                position_tolerance_m=position_tolerance_m,
                orientation_tolerance_rad=3.14159265,
                joint_limit_margin_rad=joint_limit_margin_rad,
                restarts=0,
                allow_symmetry=False,
                tilt_candidates_deg=(0.0,),
                contact_depth_m=contact_depth_m,
            )
            nearest_pos = [round(float(v), 5) for v in pos_only["T_achieved_world"][:3, 3]]
            alts = {
                "jaw_symmetry_180_ok": sym_ok,
                "resolved_quaternion_xyzw": resolved_quat,
                "approach_tilt_15_ok": tilt_ok,
                "nearest_reachable_position_m": nearest_pos,
            }
            sol = {
                **sol,
                "saturated_joints": sat,
                "feasible_alternatives": alts,
                **alts,
            }
        return sol

    def solve_ik_batch(
        self,
        arm: str,
        targets_T_world_tcp: Sequence[np.ndarray] | np.ndarray,
        q_seed_rad: Sequence[float] | np.ndarray,
        *,
        T_world_base: np.ndarray | None = None,
        position_tolerance_m: float = 1e-4,
        orientation_tolerance_rad: float = 1e-3,
        joint_limit_margin_rad: float = 0.02,
        restarts: int = 4,
        allow_symmetry: bool = False,
        tilt_candidates_deg: Sequence[float] = (0.0,),
        contact_depth_m: float = 0.0,
        chain_seeds: bool = False,
    ) -> list[dict[str, Any]]:
        """Solve batched IK over a sequence of ``(4, 4)`` world TCP targets."""
        cur_seed = np.asarray(q_seed_rad, dtype=np.float64).reshape(-1)
        results: list[dict[str, Any]] = []
        for tgt in targets_T_world_tcp:
            sol = self.solve_ik(
                arm,
                np.asarray(tgt, dtype=np.float64),
                cur_seed,
                T_world_base=T_world_base,
                position_tolerance_m=position_tolerance_m,
                orientation_tolerance_rad=orientation_tolerance_rad,
                joint_limit_margin_rad=joint_limit_margin_rad,
                restarts=restarts,
                allow_symmetry=allow_symmetry,
                tilt_candidates_deg=tilt_candidates_deg,
                contact_depth_m=contact_depth_m,
            )
            results.append(sol)
            if chain_seeds and sol.get("converged"):
                cur_seed = np.asarray(sol["q_rad"], dtype=np.float64)
        return results

    def end_effector_primitives(
        self,
        arm: str,
        tcp_T_world: np.ndarray,
        raw_joint_pos: Sequence[float] | np.ndarray | None = None,
    ) -> list[OrientedBox3D]:
        """Return world-frame ``OrientedBox3D`` primitives of ``arm``'s end-effector."""
        return self.ee_model(arm).end_effector_primitives(tcp_T_world, raw_joint_pos=raw_joint_pos)

    def full_arm_primitives(
        self,
        arm: str,
        q_arm_rad: Sequence[float] | np.ndarray,
        *,
        ee_joint_pos: Sequence[float] | np.ndarray | None = None,
        T_world_base: np.ndarray | None = None,
    ) -> list[OrientedBox3D]:
        """Return world-frame ``OrientedBox3D`` bounding boxes of every collision link on ``arm``."""
        poses = self.fk_links(arm, q_arm_rad, ee_joint_pos=ee_joint_pos, T_world_base=T_world_base)
        chain = self.spec.chain(arm)
        ee_excl = set(chain.end_effector.gripper_exclusion_links) if chain.end_effector is not None else set()
        boxes: list[OrientedBox3D] = []
        for idx, part in enumerate(self._pin_model.mesh_parts):
            if part.link_name not in chain.collision_links or part.link_name not in poses:
                continue
            if part.link_name in ee_excl and chain.end_effector is not None and chain.end_effector.collision_boxes_local:
                continue
            T_wl = poses[part.link_name]
            c_link = 0.5 * (part.aabb_min_link_m + part.aabb_max_link_m)
            dims = np.maximum(part.aabb_max_link_m - part.aabb_min_link_m, 1e-4)
            boxes.append(
                OrientedBox3D(
                    name=f"{part.link_name}_{idx}",
                    role="arm_link",
                    center_world_m=T_wl[:3, 3] + T_wl[:3, :3] @ c_link,
                    rotation_world=T_wl[:3, :3].copy(),
                    extents_xyz_m=(float(dims[0]), float(dims[1]), float(dims[2])),
                )
            )
        if chain.end_effector is not None:
            tcp_link = chain.end_effector.tool_basis.tcp_link
            if tcp_link in poses:
                boxes.extend(self.end_effector_primitives(arm, poses[tcp_link], raw_joint_pos=ee_joint_pos))
        return boxes

    def check_swept_path_collision(
        self,
        arm: str,
        q_trajectory_rad: Sequence[Sequence[float]] | np.ndarray,
        *,
        ee_joint_pos: Sequence[float] | np.ndarray | None = None,
        T_world_base: np.ndarray | None = None,
        support_surfaces: Sequence[Any] | None = None,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
        held_object: Mapping[str, Any] | None = None,
        max_step_rad: float = 0.08,
    ) -> dict[str, Any]:
        """Run Coal swept-volume self/support/obstacle/held-object collision check along ``q_trajectory_rad``."""
        return self._pin_model.check_swept_path_collision(
            arm,
            q_trajectory_rad,
            ee_joint_pos=ee_joint_pos,
            T_world_base=T_world_base,
            support_surfaces=support_surfaces,
            obstacles=obstacles,
            held_object=held_object,
            max_step_rad=max_step_rad,
        )

    def render_robot_silhouette(
        self,
        camera_K: np.ndarray,
        T_world_camera: np.ndarray,
        image_hw: tuple[int, int],
        chain_q_rad: Mapping[str, Sequence[float] | np.ndarray],
        *,
        ee_raw_joint_pos: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        T_world_bases: Mapping[str, np.ndarray] | None = None,
    ) -> SilhouetteRender:
        """Render ``SilhouetteRender(mask, depth_z_m)`` in OpenCV camera optical coordinates."""
        mask, depth_z_m = self._pin_model.render_silhouette_and_depth(
            camera_K,
            T_world_camera,
            image_hw,
            chain_q_rad,
            ee_raw_joint_pos=ee_raw_joint_pos,
            T_world_bases=T_world_bases,
        )
        return SilhouetteRender(mask=mask, depth_z_m=depth_z_m)


    fk = fk_tcp


def get_spatial_proxy(embodiment: EmbodimentSpec | str) -> EmbodimentSpatialProxy:
    """Return an ``EmbodimentSpatialProxy`` backed by the LRU-cached ``UniversalPinocchioModel``."""
    return EmbodimentSpatialProxy(embodiment)


__all__ = [
    "EmbodimentSpatialProxy",
    "SilhouetteRender",
    "get_spatial_proxy",
]
