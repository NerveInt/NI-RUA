"""Universal end-effector aperture, contact-frame bijection, and collision-box models.

Pure Python 3.10+ + NumPy + SciPy ``Rotation`` (zero ``pinocchio``, ``coal``, ``pink``, ``ruckig``,
or ``RigidTransform`` imports so simulator workers and host planners share identical math).

Implements all five ``EndEffectorKind`` families:
- ``parallel_jaw_symmetric`` (e.g. ARX-X5: ``q1 >= 0, q2 >= 0, aperture = q1 + q2``)
- ``parallel_jaw_opposite_sign`` (e.g. LIBERO Franka Panda: ``q1 >= 0, q2 <= 0, aperture = q1 - q2``)
- ``rotary_linkage_jaw`` (e.g. SO-101: nonlinear CAD opening curve, strict ``ValueError`` out-of-range
  ``jaw_rad_for_opening``, asymmetric fixed-jaw bijection, and URDF joint FK jaw collision boxes)
- ``suction_cup`` (vacuum seal state, ``aperture_m=None``, continuous roll symmetry ``order=0``)
- ``dexterous_hand`` (multi-finger normalized closure & optional contact summary)
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ...core.pose_math import quat_wxyz_to_matrix, quat_xyzw_to_wxyz
from ...core.specs.embodiment_spec import EndEffectorSpec, PrimitiveBoxLocal, quat_wxyz_to_rotmat


def _finite_1d(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(arr).all():
        raise ValueError(f"non_finite_{name}")
    return arr


def _validate_se3(mat: Any, name: str = "tcp_T_world") -> np.ndarray:
    T = np.asarray(mat, dtype=np.float64)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError(f"invalid_{name}_shape")
    R = T[:3, :3]
    if not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5) or not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or float(np.linalg.det(R)) <= 0.0:
        raise ValueError(f"invalid_{name}_se3")
    return T


def _default_hold_margin(spec: EndEffectorSpec) -> float:
    margins = dict(spec.grip_guard_margins_m)
    entry = margins.get("non_empty")
    if entry is not None and entry[0] is not None:
        return max(1e-4, float(entry[0]))
    return 0.0015


def _resolve_contact_depth(spec: EndEffectorSpec, grasp_pose_spec: Mapping[str, Any] | None) -> tuple[str, float]:
    cs = spec.contact_sections
    if cs is None:
        return "tcp_origin", 0.0
    if not grasp_pose_spec:
        presets = cs.presets_dict()
        return cs.default_region, float(presets[cs.default_region])
    has_region = "contact_region" in grasp_pose_spec and grasp_pose_spec["contact_region"] is not None
    has_depth = "contact_depth_m" in grasp_pose_spec and grasp_pose_spec["contact_depth_m"] is not None
    if has_region and has_depth:
        region = str(grasp_pose_spec["contact_region"])
        depth = float(grasp_pose_spec["contact_depth_m"])
        presets = cs.presets_dict()
        if region != "custom":
            if region not in presets or abs(depth - presets[region]) > 1e-9:
                raise ValueError("contact_region_and_contact_depth_m_are_mutually_exclusive")
        if not (cs.min_depth_m - 1e-12 <= depth <= cs.max_depth_m + 1e-12):
            raise ValueError("invalid_contact_depth_m")
        return region, depth
    if has_region:
        region = str(grasp_pose_spec["contact_region"])
        presets = cs.presets_dict()
        if region not in presets:
            raise ValueError(f"invalid_contact_region:{region}")
        return region, float(presets[region])
    if has_depth:
        depth = float(grasp_pose_spec["contact_depth_m"])
        if not math.isfinite(depth) or not (cs.min_depth_m - 1e-12 <= depth <= cs.max_depth_m + 1e-12):
            raise ValueError("invalid_contact_depth_m")
        return "custom", depth
    presets = cs.presets_dict()
    return cs.default_region, float(presets[cs.default_region])


def _rot_from_pose_spec(spec: EndEffectorSpec, grasp_pose_spec: Mapping[str, Any]) -> np.ndarray:
    tb = spec.tool_basis
    if "quaternion_wxyz" in grasp_pose_spec and grasp_pose_spec["quaternion_wxyz"] is not None:
        return quat_wxyz_to_rotmat(grasp_pose_spec["quaternion_wxyz"])
    if "quaternion_xyzw" in grasp_pose_spec and grasp_pose_spec["quaternion_xyzw"] is not None:
        return quat_wxyz_to_rotmat(quat_xyzw_to_wxyz(grasp_pose_spec["quaternion_xyzw"]))
    if "angles_deg" in grasp_pose_spec and grasp_pose_spec["angles_deg"] is not None:
        ang = _finite_1d(grasp_pose_spec["angles_deg"], "angles_deg")
        if ang.size != 3:
            raise ValueError("invalid_angles_deg")
        return quat_wxyz_to_matrix(tb.angles_deg_to_quat_wxyz(float(ang[0]), float(ang[1]), float(ang[2])))
    if all(k in grasp_pose_spec for k in ("pitch_deg", "roll_deg", "yaw_deg")):
        return quat_wxyz_to_matrix(
            tb.angles_deg_to_quat_wxyz(
                float(grasp_pose_spec["pitch_deg"]),
                float(grasp_pose_spec["roll_deg"]),
                float(grasp_pose_spec["yaw_deg"]),
            )
        )
    if "fixed_jaw_yaw_deg" in grasp_pose_spec and grasp_pose_spec["fixed_jaw_yaw_deg"] is not None:
        # On SO-101 top_down_rot_world_tcp maps TCP +X -> world +X (yaw 0 deg).
        yaw_deg = float(grasp_pose_spec["fixed_jaw_yaw_deg"])
        return quat_wxyz_to_matrix(tb.angles_deg_to_quat_wxyz(0.0, 0.0, yaw_deg))
    return tb.top_down_rot_world_tcp()


@dataclass(frozen=True)
class GripMeasurement:
    """Unified grip state across prismatic, rotary-linkage, suction, and dexterous end-effectors."""

    aperture_m: float | None
    normalized_opening: float
    asymmetry_m: float | None = None
    is_holding_candidate: bool = False
    vacuum_sealed: bool | None = None


@dataclass(frozen=True)
class ContactFrame3D:
    """3D contact frame and SE(3) bijection between ``p_tcp`` and ``p_contact`` in ``planning_frame_id``."""

    origin_world_m: np.ndarray
    tcp_origin_world_m: np.ndarray
    R_world_tcp: np.ndarray
    approach_axis_world: np.ndarray
    closing_axis_world: np.ndarray
    lateral_axis_world: np.ndarray
    contact_region: str
    contact_depth_m: float
    planned_reference_m: np.ndarray | None = None
    measured_midpoint_m: np.ndarray | None = None


@dataclass(frozen=True)
class OrientedBox3D:
    """World-frame oriented collision box ``(center, R_world_box, full_extents_xyz_m)``."""

    name: str
    role: str
    center_world_m: np.ndarray
    rotation_world: np.ndarray
    extents_xyz_m: tuple[float, float, float]


@runtime_checkable
class EndEffectorModel(Protocol):
    """Protocol implemented by all end-effector families."""

    spec: EndEffectorSpec

    def goal_to_actuator_targets(self, goal_normalized: float) -> np.ndarray:
        ...

    def measure_grip_state(
        self,
        raw_joint_pos: np.ndarray | Sequence[float],
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        ...

    def resolve_contact_frame(
        self,
        *,
        tcp_T_world: np.ndarray | None = None,
        grasp_pose_spec: Mapping[str, Any] | None = None,
        measured_raw_joint_pos: np.ndarray | None = None,
    ) -> ContactFrame3D:
        ...

    def end_effector_primitives(
        self,
        tcp_T_world: np.ndarray,
        raw_joint_pos: np.ndarray | Sequence[float] | None = None,
    ) -> list[OrientedBox3D]:
        ...


def _linear_boxes_world(
    boxes_local: tuple[PrimitiveBoxLocal, ...],
    tcp_T_world: np.ndarray,
    aperture_m: float,
) -> list[OrientedBox3D]:
    T = _validate_se3(tcp_T_world)
    R_wt = T[:3, :3]
    p_wt = T[:3, 3]
    out: list[OrientedBox3D] = []
    for box in boxes_local:
        c0 = np.asarray(box.center_at_zero_aperture_m, dtype=np.float64)
        shift = np.asarray(box.aperture_shift_coeff, dtype=np.float64) * float(aperture_m)
        center_w = p_wt + R_wt @ (c0 + shift)
        ext = (float(box.extents_xyz_m[0]), float(box.extents_xyz_m[1]), float(box.extents_xyz_m[2]))
        out.append(OrientedBox3D(name=box.name, role=box.role, center_world_m=center_w, rotation_world=R_wt.copy(), extents_xyz_m=ext))
    return out


class _TcpOffsetContactMixin:
    spec: EndEffectorSpec

    def resolve_contact_frame(
        self,
        *,
        tcp_T_world: np.ndarray | None = None,
        grasp_pose_spec: Mapping[str, Any] | None = None,
        measured_raw_joint_pos: np.ndarray | None = None,
    ) -> ContactFrame3D:
        tb = self.spec.tool_basis
        region, depth = _resolve_contact_depth(self.spec, grasp_pose_spec)
        a_loc = np.asarray(tb.approach_axis_local, dtype=np.float64)
        c_loc = np.asarray(tb.closing_axis_local, dtype=np.float64)
        n_loc = np.asarray(tb.lateral_axis_local, dtype=np.float64)
        rel_local = (float(tb.grasp_point_offset_m) - float(depth)) * a_loc

        if tcp_T_world is not None:
            T = _validate_se3(tcp_T_world)
            R_wt = T[:3, :3]
            p_tcp = T[:3, 3].copy()
            p_contact = p_tcp + R_wt @ rel_local
        elif grasp_pose_spec is not None:
            R_wt = _rot_from_pose_spec(self.spec, grasp_pose_spec)
            if "grasp_position_m" in grasp_pose_spec and grasp_pose_spec["grasp_position_m"] is not None:
                p_contact = _finite_1d(grasp_pose_spec["grasp_position_m"], "grasp_position_m")
                if p_contact.size != 3:
                    raise ValueError("invalid_grasp_position_m")
                p_tcp = p_contact - R_wt @ rel_local
            elif "position_m" in grasp_pose_spec and grasp_pose_spec["position_m"] is not None:
                p_tcp = _finite_1d(grasp_pose_spec["position_m"], "position_m")
                if p_tcp.size != 3:
                    raise ValueError("invalid_position_m")
                p_contact = p_tcp + R_wt @ rel_local
            elif all(k in grasp_pose_spec for k in ("x", "y", "z")):
                p_contact = np.array(
                    [float(grasp_pose_spec["x"]), float(grasp_pose_spec["y"]), float(grasp_pose_spec["z"])],
                    dtype=np.float64,
                )
                p_tcp = p_contact - R_wt @ rel_local
            else:
                raise ValueError("missing_pose_position_for_contact_frame")
        else:
            raise ValueError("resolve_contact_frame_requires_tcp_T_world_or_grasp_pose_spec")

        return ContactFrame3D(
            origin_world_m=p_contact,
            tcp_origin_world_m=p_tcp,
            R_world_tcp=R_wt,
            approach_axis_world=R_wt @ a_loc,
            closing_axis_world=R_wt @ c_loc,
            lateral_axis_world=R_wt @ n_loc,
            contact_region=region,
            contact_depth_m=depth,
            planned_reference_m=p_contact.copy(),
            measured_midpoint_m=p_contact.copy() if tcp_T_world is not None else None,
        )


class SymmetricPrismaticJawModel(_TcpOffsetContactMixin):
    """Symmetric 2-finger prismatic jaw (``q1 >= 0, q2 >= 0, aperture = q1 + q2``, e.g. ARX-X5)."""

    def __init__(self, spec: EndEffectorSpec) -> None:
        self.spec = spec

    def goal_to_actuator_targets(self, goal_normalized: float) -> np.ndarray:
        g = float(goal_normalized)
        if not math.isfinite(g) or not (0.0 <= g <= 1.0):
            raise ValueError("goal_normalized_must_be_in_0_1")
        closed = np.asarray(self.spec.actuator_closed_rad_or_m, dtype=np.float64)
        opened = np.asarray(self.spec.actuator_open_rad_or_m, dtype=np.float64)
        if closed.size == 0 or opened.size != closed.size:
            half = 0.5 * float(self.spec.full_open_aperture_m or 0.088)
            return np.array([g * half, g * half], dtype=np.float64)
        return closed + g * (opened - closed)

    def measure_grip_state(
        self,
        raw_joint_pos: np.ndarray | Sequence[float],
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        q = _finite_1d(raw_joint_pos, "raw_joint_pos")
        if q.size == 1:
            aperture = max(0.0, float(q[0]))
            asym = None
        elif q.size >= 2:
            q1, q2 = max(0.0, float(q[0])), max(0.0, float(q[1]))
            aperture = q1 + q2
            asym = abs(q1 - q2)
        else:
            raise ValueError("empty_raw_joint_pos")
        full_open = float(self.spec.full_open_aperture_m or 0.088)
        empty_close = float(self.spec.empty_close_aperture_m or 0.0)
        span = max(full_open - empty_close, 1e-9)
        norm_open = float(np.clip((aperture - empty_close) / span, 0.0, 1.0))
        margin = _default_hold_margin(self.spec)
        holding = bool((empty_close + margin) <= aperture <= (full_open - margin))
        return GripMeasurement(
            aperture_m=aperture,
            normalized_opening=norm_open,
            asymmetry_m=asym,
            is_holding_candidate=holding,
            vacuum_sealed=None,
        )

    def end_effector_primitives(
        self,
        tcp_T_world: np.ndarray,
        raw_joint_pos: np.ndarray | Sequence[float] | None = None,
    ) -> list[OrientedBox3D]:
        if raw_joint_pos is None:
            aperture = float(self.spec.full_open_aperture_m or 0.088)
        else:
            aperture = float(self.measure_grip_state(raw_joint_pos).aperture_m or 0.0)
        return _linear_boxes_world(self.spec.collision_boxes_local, tcp_T_world, aperture)


class OppositeSignPrismaticJawModel(_TcpOffsetContactMixin):
    """Opposite-sign 2-finger prismatic jaw (``q1 >= 0, q2 <= 0, aperture = q1 - q2``, e.g. LIBERO Franka Panda)."""

    def __init__(self, spec: EndEffectorSpec) -> None:
        self.spec = spec

    def goal_to_actuator_targets(self, goal_normalized: float) -> np.ndarray:
        g = float(goal_normalized)
        if not math.isfinite(g) or not (0.0 <= g <= 1.0):
            raise ValueError("goal_normalized_must_be_in_0_1")
        closed = np.asarray(self.spec.actuator_closed_rad_or_m, dtype=np.float64)
        opened = np.asarray(self.spec.actuator_open_rad_or_m, dtype=np.float64)
        if closed.size == 0 or opened.size != closed.size:
            half = 0.5 * float(self.spec.full_open_aperture_m or 0.080)
            return np.array([g * half, -g * half], dtype=np.float64)
        return closed + g * (opened - closed)

    def measure_grip_state(
        self,
        raw_joint_pos: np.ndarray | Sequence[float],
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        q = _finite_1d(raw_joint_pos, "raw_joint_pos")
        if q.size < 2:
            raise ValueError("opposite_sign_prismatic_jaw_requires_two_finger_joints")
        q1, q2 = float(q[0]), float(q[1])
        aperture = max(0.0, q1 - q2)
        asym = abs(abs(q1) - abs(q2))
        full_open = float(self.spec.full_open_aperture_m or 0.080)
        empty_close = float(self.spec.empty_close_aperture_m or 0.0)
        span = max(full_open - empty_close, 1e-9)
        norm_open = float(np.clip((aperture - empty_close) / span, 0.0, 1.0))
        margin = _default_hold_margin(self.spec)
        holding = bool((empty_close + margin) <= aperture <= (full_open - margin))
        return GripMeasurement(
            aperture_m=aperture,
            normalized_opening=norm_open,
            asymmetry_m=asym,
            is_holding_candidate=holding,
            vacuum_sealed=None,
        )

    def end_effector_primitives(
        self,
        tcp_T_world: np.ndarray,
        raw_joint_pos: np.ndarray | Sequence[float] | None = None,
    ) -> list[OrientedBox3D]:
        if raw_joint_pos is None:
            aperture = float(self.spec.full_open_aperture_m or 0.080)
        else:
            aperture = float(self.measure_grip_state(raw_joint_pos).aperture_m or 0.0)
        return _linear_boxes_world(self.spec.collision_boxes_local, tcp_T_world, aperture)


class RotaryLinkageJawModel:
    """1-DoF rotary-linkage / asymmetric fixed-jaw model (e.g. SO-101).

    Enforces strict ``ValueError`` on out-of-range ``jaw_rad_for_opening(w)`` and computes
    moving-jaw collision boxes via exact URDF joint FK ``T_tcp_jaw(q_jaw)`` (zero linear shift error).
    """

    def __init__(self, spec: EndEffectorSpec) -> None:
        self.spec = spec

    def _closed_open_rad(self) -> tuple[float, float]:
        if self.spec.actuator_closed_rad_or_m and self.spec.actuator_open_rad_or_m:
            return float(self.spec.actuator_closed_rad_or_m[0]), float(self.spec.actuator_open_rad_or_m[0])
        return -0.174533, 1.74533

    def goal_to_actuator_targets(self, goal_normalized: float) -> np.ndarray:
        g = float(goal_normalized)
        if not math.isfinite(g) or not (0.0 <= g <= 1.0):
            raise ValueError("goal_normalized_must_be_in_0_1")
        lo, hi = self._closed_open_rad()
        return np.array([lo + g * (hi - lo)], dtype=np.float64)

    def jaw_rad_for_opening(self, width_m: float) -> float:
        """Strict inverse CAD curve: raises ``ValueError`` when ``width_m`` is outside declared jaw limits."""
        from ..embodiments.so101 import gripper_cad as cad

        return cad.jaw_rad_for_opening_strict(width_m)

    def jaw_rad_for_gap(self, gap_m: float) -> float:
        """Strict inverse jaw-line gap curve: raises ``ValueError`` when ``gap_m`` is outside declared jaw limits."""
        from ..embodiments.so101 import gripper_cad as cad

        ans = cad.jaw_rad_for_gap(gap_m)
        if ans is None:
            raise ValueError(f"rotary_jaw_gap_out_of_range:{gap_m!r}")
        return float(ans)

    def measure_grip_state(
        self,
        raw_joint_pos: np.ndarray | Sequence[float],
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        from ..embodiments.so101 import gripper_cad as cad

        q = _finite_1d(raw_joint_pos, "raw_joint_pos")
        if q.size < 1:
            raise ValueError("rotary_linkage_jaw_requires_joint_angle_rad")
        jaw_rad = float(q[0])
        lo, hi = self._closed_open_rad()
        span = max(hi - lo, 1e-9)
        norm_open = float(np.clip((jaw_rad - lo) / span, 0.0, 1.0))
        aperture = float(cad.opening_width_m(jaw_rad))
        full_open = float(self.spec.full_open_aperture_m or cad.opening_width_m(hi))
        empty_close = self.spec.empty_close_aperture_m
        margin = _default_hold_margin(self.spec)
        if empty_close is not None:
            holding = bool((float(empty_close) + margin) <= aperture <= (full_open - margin))
        else:
            min_cad = float(cad.opening_width_m(lo))
            holding = bool((min_cad + margin) <= aperture <= (full_open - margin))
        return GripMeasurement(
            aperture_m=aperture,
            normalized_opening=norm_open,
            asymmetry_m=None,
            is_holding_candidate=holding,
            vacuum_sealed=None,
        )

    def resolve_contact_frame(
        self,
        *,
        tcp_T_world: np.ndarray | None = None,
        grasp_pose_spec: Mapping[str, Any] | None = None,
        measured_raw_joint_pos: np.ndarray | None = None,
    ) -> ContactFrame3D:
        from ..embodiments.so101 import gripper_cad as cad

        tb = self.spec.tool_basis
        a_loc = np.asarray(tb.approach_axis_local, dtype=np.float64)
        c_loc = np.asarray(tb.closing_axis_local, dtype=np.float64)
        n_loc = np.asarray(tb.lateral_axis_local, dtype=np.float64)

        theta_star: float | None = None
        offset_tcp_from_obj: np.ndarray | None = None
        grasp_depth = 0.0

        if grasp_pose_spec is not None and "object_width_m" in grasp_pose_spec and grasp_pose_spec["object_width_m"] is not None:
            width = float(grasp_pose_spec["object_width_m"])
            clearance = float(grasp_pose_spec.get("fixed_jaw_clearance_m", 0.0))
            grasp_depth = float(grasp_pose_spec.get("grasp_depth_m", 0.0))
            if not (math.isfinite(width) and math.isfinite(clearance) and math.isfinite(grasp_depth)) or width < 0.0 or clearance < 0.0:
                raise ValueError("invalid_jaw_grasp_centre_dimensions")
            # Strictly validate required opening against CAD bounds (zero silent fallback!).
            theta_star = self.jaw_rad_for_opening(max(width + clearance, float(cad._geometry().openings[0]))) if (width + clearance) >= float(cad._geometry().openings[0]) else self.jaw_rad_for_opening(width + clearance)
            offset_tcp_from_obj = np.asarray(
                cad.grasp_centre_tcp_offset_m(width, fixed_jaw_clearance_m=clearance, grasp_depth_m=grasp_depth),
                dtype=np.float64,
            )

        if tcp_T_world is not None:
            T = _validate_se3(tcp_T_world)
            R_wt = T[:3, :3]
            p_tcp = T[:3, 3].copy()
            if offset_tcp_from_obj is not None:
                planned_world = p_tcp - R_wt @ offset_tcp_from_obj
            elif theta_star is not None:
                mid_star = np.asarray(cad.fingertip_reference(theta_star)["midpoint_m"], dtype=np.float64)
                planned_world = p_tcp + R_wt @ mid_star
            else:
                planned_world = p_tcp.copy()

            measured_world: np.ndarray | None = None
            if measured_raw_joint_pos is not None:
                q_meas = _finite_1d(measured_raw_joint_pos, "measured_raw_joint_pos")
                if q_meas.size < 1:
                    raise ValueError("empty_measured_raw_joint_pos")
                mid_meas = np.asarray(cad.fingertip_reference(float(q_meas[0]))["midpoint_m"], dtype=np.float64)
                measured_world = p_tcp + R_wt @ mid_meas

            origin_world = measured_world if measured_world is not None else planned_world
            return ContactFrame3D(
                origin_world_m=origin_world,
                tcp_origin_world_m=p_tcp,
                R_world_tcp=R_wt,
                approach_axis_world=R_wt @ a_loc,
                closing_axis_world=R_wt @ c_loc,
                lateral_axis_world=R_wt @ n_loc,
                contact_region="jaw_grasp_centre" if offset_tcp_from_obj is not None else "tcp_origin",
                contact_depth_m=grasp_depth,
                planned_reference_m=planned_world,
                measured_midpoint_m=measured_world,
            )

        if grasp_pose_spec is not None:
            R_wt = _rot_from_pose_spec(self.spec, grasp_pose_spec)
            if "grasp_centre_m" in grasp_pose_spec and grasp_pose_spec["grasp_centre_m"] is not None:
                if offset_tcp_from_obj is None:
                    raise ValueError("jaw_grasp_centre_requires_object_width_m")
                p_obj = _finite_1d(grasp_pose_spec["grasp_centre_m"], "grasp_centre_m")
                if p_obj.size != 3:
                    raise ValueError("invalid_grasp_centre_m")
                p_tcp = p_obj + R_wt @ offset_tcp_from_obj
                planned_world = p_obj.copy()
            elif "position_m" in grasp_pose_spec and grasp_pose_spec["position_m"] is not None:
                p_tcp = _finite_1d(grasp_pose_spec["position_m"], "position_m")
                if p_tcp.size != 3:
                    raise ValueError("invalid_position_m")
                planned_world = p_tcp - R_wt @ offset_tcp_from_obj if offset_tcp_from_obj is not None else p_tcp.copy()
            else:
                raise ValueError("missing_pose_position_for_contact_frame")

            measured_world = None
            if measured_raw_joint_pos is not None:
                q_meas = _finite_1d(measured_raw_joint_pos, "measured_raw_joint_pos")
                mid_meas = np.asarray(cad.fingertip_reference(float(q_meas[0]))["midpoint_m"], dtype=np.float64)
                measured_world = p_tcp + R_wt @ mid_meas

            return ContactFrame3D(
                origin_world_m=planned_world,
                tcp_origin_world_m=p_tcp,
                R_world_tcp=R_wt,
                approach_axis_world=R_wt @ a_loc,
                closing_axis_world=R_wt @ c_loc,
                lateral_axis_world=R_wt @ n_loc,
                contact_region="jaw_grasp_centre" if offset_tcp_from_obj is not None else "tcp_origin",
                contact_depth_m=grasp_depth,
                planned_reference_m=planned_world,
                measured_midpoint_m=measured_world,
            )

        raise ValueError("resolve_contact_frame_requires_tcp_T_world_or_grasp_pose_spec")

    def end_effector_primitives(
        self,
        tcp_T_world: np.ndarray,
        raw_joint_pos: np.ndarray | Sequence[float] | None = None,
    ) -> list[OrientedBox3D]:
        """Compute exact rotary jaw collision boxes via URDF joint FK ``T_tcp_moving(jaw_rad)``."""
        from ..embodiments.so101 import gripper_cad as cad

        T_wt = _validate_se3(tcp_T_world)
        if raw_joint_pos is None:
            _, jaw_rad = self._closed_open_rad()
        else:
            q = _finite_1d(raw_joint_pos, "raw_joint_pos")
            jaw_rad = float(q[0]) if q.size >= 1 else 0.0

        g = cad._geometry()
        body_tcp = g.body.reshape(-1, 3)
        mov0_link = g.moving_local.reshape(-1, 3)
        palm_split_z = float(g.palm_z) + 0.004

        out: list[OrientedBox3D] = []
        # Rigid palm + fixed jaw in TCP frame
        palm_pts = body_tcp[body_tcp[:, 2] <= palm_split_z]
        fixed_pts = body_tcp[body_tcp[:, 2] >= palm_split_z]
        for b_name, role, sub in (
            ("so101_palm", "palm", palm_pts),
            ("so101_fixed_jaw", "finger_fixed", fixed_pts),
        ):
            if len(sub) == 0:
                continue
            lo, hi = sub.min(axis=0), sub.max(axis=0)
            c_tcp = 0.5 * (lo + hi)
            dims = np.maximum(hi - lo, 1e-4)
            out.append(
                OrientedBox3D(
                    name=b_name,
                    role=role,
                    center_world_m=T_wt[:3, 3] + T_wt[:3, :3] @ c_tcp,
                    rotation_world=T_wt[:3, :3].copy(),
                    extents_xyz_m=(float(dims[0]), float(dims[1]), float(dims[2])),
                )
            )

        # Rotary moving jaw transformed by exact URDF revolute FK T_tcp_moving(jaw_rad)
        if len(mov0_link) > 0:
            lo_m, hi_m = mov0_link.min(axis=0), mov0_link.max(axis=0)
            c_link = 0.5 * (lo_m + hi_m)
            dims_m = np.maximum(hi_m - lo_m, 1e-4)
            T_tcp_mov = g.T_tcp_moving(jaw_rad)
            T_world_mov = T_wt @ T_tcp_mov
            out.append(
                OrientedBox3D(
                    name="so101_moving_jaw",
                    role="finger_moving",
                    center_world_m=T_world_mov[:3, 3] + T_world_mov[:3, :3] @ c_link,
                    rotation_world=T_world_mov[:3, :3].copy(),
                    extents_xyz_m=(float(dims_m[0]), float(dims_m[1]), float(dims_m[2])),
                )
            )

        # Rigid wrist camera housing in TCP frame
        if g.attachments:
            att_pts = np.concatenate([v.reshape(-1, 3) for v in g.attachments.values()], axis=0)
            lo_c, hi_c = att_pts.min(axis=0), att_pts.max(axis=0)
            c_cam = 0.5 * (lo_c + hi_c)
            dims_c = np.maximum(hi_c - lo_c, 1e-4)
            out.append(
                OrientedBox3D(
                    name="so101_wrist_camera",
                    role="camera_mount",
                    center_world_m=T_wt[:3, 3] + T_wt[:3, :3] @ c_cam,
                    rotation_world=T_wt[:3, :3].copy(),
                    extents_xyz_m=(float(dims_c[0]), float(dims_c[1]), float(dims_c[2])),
                )
            )
        return out


class SuctionCupModel(_TcpOffsetContactMixin):
    """Vacuum suction end-effector (``aperture_m=None``, ``rotational_symmetry_order=0``)."""

    def __init__(self, spec: EndEffectorSpec) -> None:
        self.spec = spec

    def goal_to_actuator_targets(self, goal_normalized: float) -> np.ndarray:
        g = float(goal_normalized)
        if not math.isfinite(g) or not (0.0 <= g <= 1.0):
            raise ValueError("goal_normalized_must_be_in_0_1")
        if self.spec.actuator_closed_rad_or_m and self.spec.actuator_open_rad_or_m:
            c0 = np.asarray(self.spec.actuator_closed_rad_or_m, dtype=np.float64)
            c1 = np.asarray(self.spec.actuator_open_rad_or_m, dtype=np.float64)
            return c0 + g * (c1 - c0)
        # 0.0 normalized opening = suction engaged (1.0 vacuum command); 1.0 = released (0.0 vacuum command)
        return np.array([1.0 - g], dtype=np.float64)

    def measure_grip_state(
        self,
        raw_joint_pos: np.ndarray | Sequence[float],
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        q = _finite_1d(raw_joint_pos, "raw_joint_pos")
        norm_open = float(np.clip(1.0 - float(q[0]), 0.0, 1.0)) if q.size >= 1 else 1.0
        sealed: bool | None = None
        if raw_contact_or_vacuum is not None and "vacuum_sealed" in raw_contact_or_vacuum:
            sealed = bool(raw_contact_or_vacuum["vacuum_sealed"])
        return GripMeasurement(
            aperture_m=None,
            normalized_opening=norm_open,
            asymmetry_m=None,
            is_holding_candidate=bool(sealed),
            vacuum_sealed=sealed,
        )

    def end_effector_primitives(
        self,
        tcp_T_world: np.ndarray,
        raw_joint_pos: np.ndarray | Sequence[float] | None = None,
    ) -> list[OrientedBox3D]:
        return _linear_boxes_world(self.spec.collision_boxes_local, tcp_T_world, 0.0)


class DexterousHandModel(_TcpOffsetContactMixin):
    """Multi-DoF dexterous hand model (e.g. Fourier GR1)."""

    def __init__(self, spec: EndEffectorSpec) -> None:
        self.spec = spec

    def goal_to_actuator_targets(self, goal_normalized: float) -> np.ndarray:
        g = float(goal_normalized)
        if not math.isfinite(g) or not (0.0 <= g <= 1.0):
            raise ValueError("goal_normalized_must_be_in_0_1")
        closed = np.asarray(self.spec.actuator_closed_rad_or_m, dtype=np.float64)
        opened = np.asarray(self.spec.actuator_open_rad_or_m, dtype=np.float64)
        if closed.size == 0 or opened.size != closed.size:
            n = max(1, len(self.spec.actuator_joint_names))
            return np.full(n, g, dtype=np.float64)
        return closed + g * (opened - closed)

    def measure_grip_state(
        self,
        raw_joint_pos: np.ndarray | Sequence[float],
        raw_contact_or_vacuum: Mapping[str, Any] | None = None,
    ) -> GripMeasurement:
        q = _finite_1d(raw_joint_pos, "raw_joint_pos")
        closed = np.asarray(self.spec.actuator_closed_rad_or_m, dtype=np.float64)
        opened = np.asarray(self.spec.actuator_open_rad_or_m, dtype=np.float64)
        if closed.size > 0 and closed.size == q.size and opened.size == q.size:
            denom = np.where(np.abs(opened - closed) > 1e-9, opened - closed, 1.0)
            ratios = np.clip((q - closed) / denom, 0.0, 1.0)
            norm_open = float(np.mean(ratios))
        else:
            norm_open = float(np.clip(np.mean(q), 0.0, 1.0)) if q.size > 0 else 1.0
        contact_active = bool((raw_contact_or_vacuum or {}).get("finger_contact", False))
        holding = contact_active or (0.05 <= norm_open <= 0.85)
        return GripMeasurement(
            aperture_m=None,
            normalized_opening=norm_open,
            asymmetry_m=None,
            is_holding_candidate=holding,
            vacuum_sealed=None,
        )

    def end_effector_primitives(
        self,
        tcp_T_world: np.ndarray,
        raw_joint_pos: np.ndarray | Sequence[float] | None = None,
    ) -> list[OrientedBox3D]:
        return _linear_boxes_world(self.spec.collision_boxes_local, tcp_T_world, 0.0)


def build_end_effector_model(spec: EndEffectorSpec) -> EndEffectorModel:
    """Instantiate the concrete ``EndEffectorModel`` matching ``spec.kind``."""
    if spec.kind == "parallel_jaw_symmetric":
        return SymmetricPrismaticJawModel(spec)
    if spec.kind == "parallel_jaw_opposite_sign":
        return OppositeSignPrismaticJawModel(spec)
    if spec.kind == "rotary_linkage_jaw":
        return RotaryLinkageJawModel(spec)
    if spec.kind == "suction_cup":
        return SuctionCupModel(spec)
    if spec.kind == "dexterous_hand":
        return DexterousHandModel(spec)
    raise ValueError(f"unsupported_end_effector_kind:{spec.kind}")


create_end_effector_model = build_end_effector_model


__all__ = [
    "ContactFrame3D",
    "DexterousHandModel",
    "EndEffectorModel",
    "GripMeasurement",
    "OppositeSignPrismaticJawModel",
    "OrientedBox3D",
    "RotaryLinkageJawModel",
    "SuctionCupModel",
    "SymmetricPrismaticJawModel",
    "build_end_effector_model",
    "create_end_effector_model",
]
