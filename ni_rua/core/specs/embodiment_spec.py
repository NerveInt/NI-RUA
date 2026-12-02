"""Intrinsic robot embodiment, orthonormal TCP tool-frame basis, and kinematic chain contracts.

Pure Python 3.10+ leaf contract module in ``ni_rua.core.specs`` with zero imports from
``ni_rua.robot``, ``ni_rua.perception``, ``ni_rua.cortex``, ``ni_rua.runtime``, or ``ni_rua.apps``,
and zero imports of heavy host-only C++ libraries (``pinocchio``, ``coal``, ``pink``, ``ruckig``,
or ``scipy.spatial.transform.RigidTransform``).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Literal

import numpy as np
from scipy.spatial.transform import Rotation

Axis3D = tuple[float, float, float]
QuatWXYZ = tuple[float, float, float, float]
BaseMobilityKind = Literal["fixed", "wheeled_se2", "wheeled_se2_torso", "floating_humanoid"]
EndEffectorKind = Literal[
    "parallel_jaw_symmetric",
    "parallel_jaw_opposite_sign",
    "rotary_linkage_jaw",
    "suction_cup",
    "dexterous_hand",
]
GraspReferenceMode = Literal["tcp_offset", "asymmetric_fixed_jaw"]

_UNIT_NORM_ATOL = 1e-6
_ORTHOGONAL_ATOL = 1e-6
_GIMBAL_EPS = 1e-7
_CANONICAL_ZERO_ATOL = 1e-12


def _finite_vec3(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected 3 finite numbers")
    return arr


def _unit_vec3_strict(values: Any, name: str, *, atol: float = _UNIT_NORM_ATOL) -> np.ndarray:
    arr = _finite_vec3(values, name)
    norm = float(np.linalg.norm(arr))
    if abs(norm - 1.0) > atol:
        raise ValueError(f"non_unit_{name}: ||{name}||_2={norm:.9g} must equal 1.0 within {atol}")
    return arr / norm


def _canonicalize_quat_wxyz(quat_wxyz: Any) -> np.ndarray:
    arr = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    if arr.size != 4 or not np.isfinite(arr).all():
        raise ValueError("invalid_quat_wxyz: expected 4 finite numbers")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("zero_norm_quat_wxyz")
    q = arr / norm
    for comp in q:
        if abs(float(comp)) > _CANONICAL_ZERO_ATOL:
            if float(comp) < 0.0:
                q = -q
            break
    q = np.where(np.abs(q) <= _CANONICAL_ZERO_ATOL, 0.0, q)
    q = q / float(np.linalg.norm(q))
    q = np.where(np.abs(q) <= _CANONICAL_ZERO_ATOL, 0.0, q)
    return q + 0.0


def quat_multiply_wxyz(left_wxyz: Any, right_wxyz: Any) -> np.ndarray:
    """Hamilton product ``left * right`` for ``(w, x, y, z)`` quaternions."""
    lw, lx, ly, lz = (float(v) for v in _canonicalize_quat_wxyz(left_wxyz))
    rw, rx, ry, rz = (float(v) for v in _canonicalize_quat_wxyz(right_wxyz))
    out = np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=np.float64,
    )
    return out / float(np.linalg.norm(out))


def quat_wxyz_to_rotmat(quat_wxyz: Any) -> np.ndarray:
    """Convert a ``(w, x, y, z)`` quaternion to a right-handed ``(3, 3)`` rotation matrix."""
    q = _canonicalize_quat_wxyz(quat_wxyz)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def rotmat_to_quat_wxyz(rot: Any) -> np.ndarray:
    """Convert a right-handed ``(3, 3)`` rotation matrix to canonical ``(w, x, y, z)`` (``w >= 0``)."""
    m = np.asarray(rot, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError("invalid_rotation_matrix_shape")
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-4) or float(np.linalg.det(m)) <= 0.0:
        raise ValueError("invalid_rotation_matrix")
    xyzw = np.asarray(Rotation.from_matrix(m).as_quat(), dtype=np.float64)
    return _canonicalize_quat_wxyz(xyzw[[3, 0, 1, 2]])


def so3_exp_quat_wxyz(omega_rad: Any) -> np.ndarray:
    """Full-angle rotation-vector exponential ``[cos(||w||/2), sin(||w||/2) * w / ||w||]`` in ``(w, x, y, z)``."""
    w = _finite_vec3(omega_rad, "omega_rad")
    theta = float(np.linalg.norm(w))
    half = 0.5 * theta
    if theta < 1e-12:
        # Exact Taylor expansion avoiding 0/0 division when ||w|| -> 0.
        scale = 0.5 - (theta * theta) / 48.0
        quat = np.array([1.0 - 0.5 * half * half, scale * w[0], scale * w[1], scale * w[2]], dtype=np.float64)
    else:
        scale = math.sin(half) / theta
        quat = np.array([math.cos(half), scale * w[0], scale * w[1], scale * w[2]], dtype=np.float64)
    quat = quat / float(np.linalg.norm(quat))
    return np.where(np.abs(quat) <= _CANONICAL_ZERO_ATOL, 0.0, quat) + 0.0


def so3_geodesic_angle_rad(first: Any, second: Any) -> float:
    """Exact geodesic SO(3) angle ``||log(R_1 R_2^T)||_2`` in ``[0, pi]`` (accepts ``(4,)`` wxyz or ``(3, 3)``)."""
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    q1 = rotmat_to_quat_wxyz(a) if a.shape == (3, 3) else _canonicalize_quat_wxyz(a)
    q2 = rotmat_to_quat_wxyz(b) if b.shape == (3, 3) else _canonicalize_quat_wxyz(b)
    q2_conj = np.array([q2[0], -q2[1], -q2[2], -q2[3]], dtype=np.float64)
    q_rel = quat_multiply_wxyz(q1, q2_conj)
    sin_half = float(np.linalg.norm(q_rel[1:]))
    cos_half = abs(float(q_rel[0]))
    return float(2.0 * math.atan2(sin_half, cos_half))


def validate_continuous_roll_indices(
    continuous_roll_joint_indices: tuple[int, ...],
    joint_lower_rad: tuple[float, ...],
    joint_upper_rad: tuple[float, ...],
    *,
    joint_limit_margin_rad: float = 0.02,
) -> None:
    """Enforce ``upper_rad - lower_rad >= 2*pi + 2*joint_limit_margin_rad`` on every continuous-roll joint."""
    if not isinstance(continuous_roll_joint_indices, tuple):
        raise ValueError("continuous_roll_joint_indices_must_be_tuple")
    if type(joint_limit_margin_rad) not in (int, float) or not math.isfinite(joint_limit_margin_rad) or joint_limit_margin_rad < 0.0:
        raise ValueError("invalid_joint_limit_margin_rad")
    dof = len(joint_lower_rad)
    if len(joint_upper_rad) != dof:
        raise ValueError("joint_limits_length_mismatch")
    if len(set(continuous_roll_joint_indices)) != len(continuous_roll_joint_indices):
        raise ValueError("duplicate_continuous_roll_joint_indices")
    min_required_span = 2.0 * math.pi + 2.0 * float(joint_limit_margin_rad)
    for idx in continuous_roll_joint_indices:
        if type(idx) is not int or not (0 <= idx < dof):
            raise ValueError(f"invalid_continuous_roll_joint_index:{idx}")
        lo = float(joint_lower_rad[idx])
        hi = float(joint_upper_rad[idx])
        span = hi - lo
        if not (math.isfinite(lo) and math.isfinite(hi)) or span + 1e-12 < min_required_span:
            raise ValueError(
                f"joint_{idx}_span_below_continuous_roll_threshold:"
                f" span={span:.6f} < 2*pi + 2*margin={min_required_span:.6f}"
            )


@dataclass(frozen=True)
class ToolFrameBasis:
    """Orthonormal right-handed TCP semantic basis in TCP link-local coordinates."""

    tcp_link: str
    tcp_config_id: str
    approach_axis_local: Axis3D
    closing_axis_local: Axis3D
    rotational_symmetry_order: int
    grasp_point_offset_m: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.tcp_link, str) or not self.tcp_link:
            raise ValueError("invalid_tcp_link")
        if not isinstance(self.tcp_config_id, str) or not self.tcp_config_id:
            raise ValueError("invalid_tcp_config_id")
        a = _unit_vec3_strict(self.approach_axis_local, "approach_axis_local")
        c = _unit_vec3_strict(self.closing_axis_local, "closing_axis_local")
        dot_ac = abs(float(np.dot(a, c)))
        if dot_ac >= _ORTHOGONAL_ATOL:
            raise ValueError(f"non_orthogonal_tool_basis: |a . c|={dot_ac:.9g} >= {_ORTHOGONAL_ATOL}")
        if type(self.rotational_symmetry_order) is not int or self.rotational_symmetry_order < 0:
            raise ValueError("invalid_rotational_symmetry_order")
        if type(self.grasp_point_offset_m) not in (int, float) or not math.isfinite(self.grasp_point_offset_m):
            raise ValueError("invalid_grasp_point_offset_m")
        object.__setattr__(self, "approach_axis_local", (float(a[0]) + 0.0, float(a[1]) + 0.0, float(a[2]) + 0.0))
        object.__setattr__(self, "closing_axis_local", (float(c[0]) + 0.0, float(c[1]) + 0.0, float(c[2]) + 0.0))
        object.__setattr__(self, "grasp_point_offset_m", float(self.grasp_point_offset_m))

    @property
    def lateral_axis_local(self) -> Axis3D:
        """Right-handed completion ``n_local = a_local x c_local`` (finger-width axis)."""
        a = np.asarray(self.approach_axis_local, dtype=np.float64)
        c = np.asarray(self.closing_axis_local, dtype=np.float64)
        n = np.cross(a, c)
        n = np.where(np.abs(n) <= _CANONICAL_ZERO_ATOL, 0.0, n)
        return (float(n[0]) + 0.0, float(n[1]) + 0.0, float(n[2]) + 0.0)

    def local_basis_matrix(self) -> np.ndarray:
        """Return ``3x3`` right-handed matrix ``[a_local, c_local, a_local x c_local]``."""
        a = np.asarray(self.approach_axis_local, dtype=np.float64)
        c = np.asarray(self.closing_axis_local, dtype=np.float64)
        n = np.cross(a, c)
        return np.column_stack([a, c, n])

    def top_down_rot_world_tcp(
        self,
        *,
        world_down: Axis3D = (0.0, 0.0, -1.0),
        world_closing_ref: Axis3D = (-1.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Exact ``3x3`` rotation ``R_world_tcp`` mapping ``a_local -> world_down`` and ``c_local -> world_closing_ref``."""
        d_w = _unit_vec3_strict(world_down, "world_down")
        r_w = _unit_vec3_strict(world_closing_ref, "world_closing_ref")
        if abs(float(np.dot(d_w, r_w))) >= _ORTHOGONAL_ATOL:
            raise ValueError("non_orthogonal_world_reference_axes")
        world_basis = np.column_stack([d_w, r_w, np.cross(d_w, r_w)])
        rot = world_basis @ self.local_basis_matrix().T
        return np.where(np.abs(rot) <= _CANONICAL_ZERO_ATOL, 0.0, rot) + 0.0

    def top_down_quat_wxyz(self) -> QuatWXYZ:
        """Canonical ``(w, x, y, z)`` quaternion of ``top_down_rot_world_tcp()``."""
        q = rotmat_to_quat_wxyz(self.top_down_rot_world_tcp())
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

    def angles_deg_to_quat_wxyz(self, pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
        """Convert extrinsic world ``[pitch_deg, roll_deg, yaw_deg]`` relative to ``top_down_rot_world_tcp`` into ``(w, x, y, z)``."""
        ref_rot = Rotation.from_matrix(self.top_down_rot_world_tcp())
        euler_rot = Rotation.from_euler(
            "xyz",
            [float(pitch_deg), float(roll_deg), float(yaw_deg)],
            degrees=True,
        )
        xyzw = np.asarray((euler_rot * ref_rot).as_quat(), dtype=np.float64)
        return _canonicalize_quat_wxyz(xyzw[[3, 0, 1, 2]])

    def quat_wxyz_to_angles_deg(self, quat_wxyz: np.ndarray | Sequence[float]) -> tuple[float, float, float]:
        """Recover extrinsic ``(pitch_deg, roll_deg, yaw_deg)`` relative to ``top_down_rot_world_tcp``."""
        q = _canonicalize_quat_wxyz(quat_wxyz)
        ref_inv = Rotation.from_matrix(self.top_down_rot_world_tcp().T)
        mat = (Rotation.from_quat(q[[1, 2, 3, 0]]) * ref_inv).as_matrix()
        cos_roll = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
        roll = math.atan2(float(-mat[2, 0]), cos_roll)
        if cos_roll > _GIMBAL_EPS:
            pitch = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
            yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
        else:
            yaw = 0.0
            sign = 1.0 if mat[2, 0] < 0.0 else -1.0
            pitch = math.atan2(sign * float(mat[0, 1]), float(mat[1, 1]))
        return (math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0)

    def symmetry_quats_local_wxyz(self, num_continuous_samples: int = 8) -> tuple[QuatWXYZ, ...]:
        """Local symmetry rotations ``exp(phi_k * approach_axis_local)``."""
        a = np.asarray(self.approach_axis_local, dtype=np.float64)
        order = self.rotational_symmetry_order
        if order == 0:
            if type(num_continuous_samples) is not int or num_continuous_samples < 1:
                raise ValueError("num_continuous_samples_must_be_positive_int")
            count = num_continuous_samples
        elif order == 1:
            count = 1
        else:
            count = order
        quats: list[QuatWXYZ] = []
        for k in range(count):
            phi = (2.0 * math.pi * k) / float(count)
            q = _canonicalize_quat_wxyz(so3_exp_quat_wxyz(phi * a))
            quats.append((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        return tuple(quats)

    def tilt_quat_local_wxyz(self, tilt_deg: float) -> QuatWXYZ:
        """Local tilt rotation ``exp(radians(tilt_deg) * closing_axis_local)`` keeping both fingertips level."""
        if type(tilt_deg) not in (int, float) or not math.isfinite(tilt_deg):
            raise ValueError("invalid_tilt_deg")
        c = np.asarray(self.closing_axis_local, dtype=np.float64)
        q = so3_exp_quat_wxyz(math.radians(float(tilt_deg)) * c)
        return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))

    def _local_contact_vector(
        self,
        *,
        contact_depth_m: float = 0.0,
        pad_offset_local_m: Any | None = None,
    ) -> np.ndarray:
        if type(contact_depth_m) not in (int, float) or not math.isfinite(contact_depth_m):
            raise ValueError("invalid_contact_depth_m")
        a = np.asarray(self.approach_axis_local, dtype=np.float64)
        if pad_offset_local_m is None:
            p_pad = float(self.grasp_point_offset_m) * a
        else:
            p_pad = _finite_vec3(pad_offset_local_m, "pad_offset_local_m")
        return p_pad - float(contact_depth_m) * a

    def tcp_position_from_contact_point(
        self,
        p_contact_world: Any,
        quat_wxyz: Any,
        *,
        contact_depth_m: float = 0.0,
        pad_offset_local_m: Any | None = None,
    ) -> np.ndarray:
        """Compute ``p_tcp = p_contact - R_cand (p_pad,local - d_contact * a_local)``."""
        p_contact = _finite_vec3(p_contact_world, "p_contact_world")
        rot = quat_wxyz_to_rotmat(quat_wxyz)
        rel_local = self._local_contact_vector(
            contact_depth_m=contact_depth_m,
            pad_offset_local_m=pad_offset_local_m,
        )
        return p_contact - rot @ rel_local

    def contact_point_from_tcp_pose(
        self,
        p_tcp_world: Any,
        quat_wxyz: Any,
        *,
        contact_depth_m: float = 0.0,
        pad_offset_local_m: Any | None = None,
    ) -> np.ndarray:
        """Recover ``p_contact = p_tcp + R_meas (p_pad,local - d_contact * a_local)``."""
        p_tcp = _finite_vec3(p_tcp_world, "p_tcp_world")
        rot = quat_wxyz_to_rotmat(quat_wxyz)
        rel_local = self._local_contact_vector(
            contact_depth_m=contact_depth_m,
            pad_offset_local_m=pad_offset_local_m,
        )
        return p_tcp + rot @ rel_local

    def compose_candidate_pose(
        self,
        p_contact_world: Any,
        base_quat_wxyz: Any,
        *,
        tilt_deg: float = 0.0,
        symmetry_quat_local_wxyz: Any | None = None,
        symmetry_angle_rad: float = 0.0,
        contact_depth_m: float = 0.0,
        pad_offset_local_m: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compose ``q_cand = q_0 * q_tilt * q_sym`` (`q_tilt` BEFORE `q_sym`) pivoting around ``p_contact_world``.

        Returns ``(p_tcp_world, q_cand_wxyz)``.
        """
        q0 = _canonicalize_quat_wxyz(base_quat_wxyz)
        q_tilt = np.asarray(self.tilt_quat_local_wxyz(tilt_deg), dtype=np.float64)
        if symmetry_quat_local_wxyz is not None:
            q_sym = _canonicalize_quat_wxyz(symmetry_quat_local_wxyz)
        else:
            if type(symmetry_angle_rad) not in (int, float) or not math.isfinite(symmetry_angle_rad):
                raise ValueError("invalid_symmetry_angle_rad")
            a = np.asarray(self.approach_axis_local, dtype=np.float64)
            q_sym = so3_exp_quat_wxyz(float(symmetry_angle_rad) * a)
        # Non-commuting order lock: q_0 * q_tilt * q_sym so symmetric twins tilt in the same world direction.
        q_cand = _canonicalize_quat_wxyz(quat_multiply_wxyz(quat_multiply_wxyz(q0, q_tilt), q_sym))
        p_tcp = self.tcp_position_from_contact_point(
            p_contact_world,
            q_cand,
            contact_depth_m=contact_depth_m,
            pad_offset_local_m=pad_offset_local_m,
        )
        return p_tcp, q_cand


@dataclass(frozen=True)
class ContactSectionSpec:
    """Axial contact reference sections along finger inner face relative to ``pad_center``."""

    default_region: str
    presets_m: tuple[tuple[str, float], ...]
    min_depth_m: float
    max_depth_m: float
    fingertip_protrusion_beyond_pad_m: float

    def __post_init__(self) -> None:
        if not isinstance(self.default_region, str) or not self.default_region:
            raise ValueError("invalid_default_region")
        if (
            type(self.min_depth_m) not in (int, float)
            or type(self.max_depth_m) not in (int, float)
            or not (math.isfinite(self.min_depth_m) and math.isfinite(self.max_depth_m))
            or float(self.min_depth_m) > float(self.max_depth_m)
        ):
            raise ValueError("invalid_contact_depth_bounds")
        if (
            type(self.fingertip_protrusion_beyond_pad_m) not in (int, float)
            or not math.isfinite(self.fingertip_protrusion_beyond_pad_m)
            or float(self.fingertip_protrusion_beyond_pad_m) < 0.0
        ):
            raise ValueError("invalid_fingertip_protrusion_beyond_pad_m")
        preset_dict: dict[str, float] = {}
        for item in self.presets_m:
            if not isinstance(item, tuple) or len(item) != 2 or not isinstance(item[0], str) or not item[0]:
                raise ValueError("invalid_contact_preset_entry")
            name, depth = item
            if name in preset_dict:
                raise ValueError(f"duplicate_contact_preset:{name}")
            if type(depth) not in (int, float) or not math.isfinite(depth):
                raise ValueError(f"invalid_contact_preset_depth:{name}")
            d_val = float(depth)
            if not (float(self.min_depth_m) - 1e-12 <= d_val <= float(self.max_depth_m) + 1e-12):
                raise ValueError(f"contact_preset_outside_bounds:{name}={d_val}")
            preset_dict[name] = d_val
        if self.default_region not in preset_dict:
            raise ValueError(f"default_region_not_in_presets:{self.default_region}")

    def presets_dict(self) -> dict[str, float]:
        return {name: float(val) for name, val in self.presets_m}


@dataclass(frozen=True)
class PrimitiveBoxLocal:
    """Collision box primitive in TCP link-local frame."""

    name: str
    role: Literal["palm", "finger_left", "finger_right", "finger_fixed", "finger_moving", "camera_mount"]
    center_at_zero_aperture_m: Axis3D
    extents_xyz_m: Axis3D
    aperture_shift_coeff: Axis3D = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("invalid_primitive_box_name")
        _finite_vec3(self.center_at_zero_aperture_m, "center_at_zero_aperture_m")
        ext = _finite_vec3(self.extents_xyz_m, "extents_xyz_m")
        if np.any(ext <= 0.0):
            raise ValueError("primitive_box_extents_must_be_positive")
        _finite_vec3(self.aperture_shift_coeff, "aperture_shift_coeff")


@dataclass(frozen=True)
class EndEffectorSpec:
    """End-effector geometry, actuation, and contact-reference contract."""

    ee_id: str
    kind: EndEffectorKind
    tool_basis: ToolFrameBasis
    actuator_joint_names: tuple[str, ...]
    grasp_reference_mode: GraspReferenceMode
    empty_close_aperture_m: float | None
    full_open_aperture_m: float | None
    actuator_closed_rad_or_m: tuple[float, ...] = ()
    actuator_open_rad_or_m: tuple[float, ...] = ()
    contact_sections: ContactSectionSpec | None = None
    jaw_grasp_cad: dict[str, Any] | None = None
    hold_squeeze_rad: tuple[float, float] | None = None
    grip_guard_margins_m: tuple[tuple[str, tuple[float | None, float | None]], ...] = ()
    collision_boxes_local: tuple[PrimitiveBoxLocal, ...] = ()
    gripper_exclusion_links: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.ee_id, str) or not self.ee_id:
            raise ValueError("invalid_ee_id")
        if not isinstance(self.tool_basis, ToolFrameBasis):
            raise ValueError("invalid_tool_basis")
        if self.kind == "rotary_linkage_jaw":
            for box in self.collision_boxes_local:
                if any(abs(float(c)) > 0.0 for c in box.aperture_shift_coeff):
                    raise ValueError("rotary_linkage_jaw_forbids_linear_aperture_shift_coeff")
        if self.full_open_aperture_m is not None:
            if type(self.full_open_aperture_m) not in (int, float) or not math.isfinite(self.full_open_aperture_m) or self.full_open_aperture_m <= 0.0:
                raise ValueError("invalid_full_open_aperture_m")
            if self.empty_close_aperture_m is not None:
                if (
                    type(self.empty_close_aperture_m) not in (int, float)
                    or not math.isfinite(self.empty_close_aperture_m)
                    or self.empty_close_aperture_m < 0.0
                    or self.empty_close_aperture_m >= self.full_open_aperture_m
                ):
                    raise ValueError("invalid_empty_close_aperture_m")


@dataclass(frozen=True)
class ChainLayout:
    """Index-free slice & DoF descriptor replacing hardcoded multi-arm slices."""

    chain_id: str
    dof: int
    arm_joint_names: tuple[str, ...]
    ee_joint_names: tuple[str, ...]
    packed_arm_slice: slice
    packed_ee_slice: slice | None
    continuous_roll_joint_indices: tuple[int, ...] = ()
    joint_lower_rad: tuple[float, ...] | None = None
    joint_upper_rad: tuple[float, ...] | None = None
    joint_limit_margin_rad: float = 0.02

    def __post_init__(self) -> None:
        if not isinstance(self.chain_id, str) or not self.chain_id:
            raise ValueError("invalid_chain_id")
        if type(self.dof) is not int or self.dof < 1:
            raise ValueError("invalid_chain_dof")
        if len(self.arm_joint_names) != self.dof:
            raise ValueError("arm_joint_names_length_mismatch")
        if not isinstance(self.continuous_roll_joint_indices, tuple):
            raise ValueError("continuous_roll_joint_indices_must_be_tuple")
        if len(set(self.continuous_roll_joint_indices)) != len(self.continuous_roll_joint_indices):
            raise ValueError("duplicate_continuous_roll_joint_indices")
        for idx in self.continuous_roll_joint_indices:
            if type(idx) is not int or not (0 <= idx < self.dof):
                raise ValueError(f"invalid_continuous_roll_joint_index:{idx}")
        if (self.joint_lower_rad is None) != (self.joint_upper_rad is None):
            raise ValueError("joint_lower_and_upper_rad_must_both_be_set_or_none")
        if self.joint_lower_rad is not None and self.joint_upper_rad is not None:
            if len(self.joint_lower_rad) != self.dof or len(self.joint_upper_rad) != self.dof:
                raise ValueError("chain_layout_joint_limits_length_mismatch")
            validate_continuous_roll_indices(
                self.continuous_roll_joint_indices,
                self.joint_lower_rad,
                self.joint_upper_rad,
                joint_limit_margin_rad=self.joint_limit_margin_rad,
            )


@dataclass(frozen=True)
class KinematicChainSpec:
    """Per-chain joint names, limits, continuous-roll eligibility, and attached end-effector."""

    chain_id: str
    arm_joint_names: tuple[str, ...]
    continuous_roll_joint_indices: tuple[int, ...]
    home_q_rad: tuple[float, ...]
    joint_lower_rad: tuple[float, ...]
    joint_upper_rad: tuple[float, ...]
    velocity_limit_rad_s: tuple[float, ...]
    end_effector: EndEffectorSpec | None
    collision_links: tuple[str, ...]
    joint_limit_margin_rad: float = 0.02

    def __post_init__(self) -> None:
        if not isinstance(self.chain_id, str) or not self.chain_id:
            raise ValueError("invalid_chain_id")
        dof = len(self.arm_joint_names)
        if dof < 1 or len(set(self.arm_joint_names)) != dof:
            raise ValueError("invalid_arm_joint_names")
        if (
            len(self.home_q_rad) != dof
            or len(self.joint_lower_rad) != dof
            or len(self.joint_upper_rad) != dof
            or len(self.velocity_limit_rad_s) != dof
        ):
            raise ValueError("kinematic_chain_vector_length_mismatch")
        for idx in range(dof):
            lo = float(self.joint_lower_rad[idx])
            hi = float(self.joint_upper_rad[idx])
            vel = float(self.velocity_limit_rad_s[idx])
            hq = float(self.home_q_rad[idx])
            if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(vel) and math.isfinite(hq)):
                raise ValueError(f"non_finite_chain_limit_at_joint_{idx}")
            if lo >= hi:
                raise ValueError(f"inverted_joint_limits_at_joint_{idx}")
            if vel <= 0.0:
                raise ValueError(f"non_positive_velocity_limit_at_joint_{idx}")
        validate_continuous_roll_indices(
            self.continuous_roll_joint_indices,
            self.joint_lower_rad,
            self.joint_upper_rad,
            joint_limit_margin_rad=self.joint_limit_margin_rad,
        )

    @property
    def dof(self) -> int:
        return len(self.arm_joint_names)


@dataclass(frozen=True)
class EmbodimentSpec:
    """Intrinsic robot hardware/URDF specification (free of arena heights, cameras, or step budgets)."""

    robot_model_id: str
    display_name: str
    urdf_package_dir: str
    urdf_archive_member: str
    base_mobility: BaseMobilityKind
    chains: tuple[KinematicChainSpec, ...]
    max_simultaneous_chains: int
    pose_input_forms: frozenset[str]
    speed_scale_bounds: tuple[float, float, float]
    gripper_speed_scale_bounds: tuple[float, float, float]
    tolerance_presets: tuple[tuple[str, tuple[float, float, float | None]], ...]
    default_tolerance_preset: str
    max_position_tolerance_m: float
    max_orientation_tolerance_rad: float
    stall_guard_presets_m: tuple[tuple[str, float | None], ...]
    tracking_divergence_range_m: tuple[float, float]
    default_motion_thresholds: tuple[tuple[str, float], ...]
    self_occlusion_masks_px: tuple[tuple[str, tuple[int, int, int, int]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.robot_model_id, str) or not self.robot_model_id:
            raise ValueError("invalid_robot_model_id")
        if not isinstance(self.display_name, str) or not self.display_name:
            raise ValueError("invalid_display_name")
        if not self.chains:
            raise ValueError("embodiment_requires_at_least_one_chain")
        ids = [c.chain_id for c in self.chains]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate_chain_ids_in_embodiment")
        if type(self.max_simultaneous_chains) is not int or not (1 <= self.max_simultaneous_chains <= len(self.chains)):
            raise ValueError("invalid_max_simultaneous_chains")
        for bounds_name in ("speed_scale_bounds", "gripper_speed_scale_bounds"):
            lo, hi, default = getattr(self, bounds_name)
            if not (0.0 < float(lo) <= float(default) <= float(hi)):
                raise ValueError(f"invalid_{bounds_name}")
        preset_names = {name for name, _ in self.tolerance_presets}
        if self.default_tolerance_preset not in preset_names:
            raise ValueError(f"default_tolerance_preset_missing:{self.default_tolerance_preset}")

    @property
    def arm_ids(self) -> tuple[str, ...]:
        """Ordered chain IDs carrying manipulable arms (or all chains when all are kinematic chains)."""
        manip = tuple(c.chain_id for c in self.chains if c.end_effector is not None)
        return manip if manip else tuple(c.chain_id for c in self.chains)

    @property
    def chain_ids(self) -> tuple[str, ...]:
        """All ordered kinematic chain IDs in ``chains``."""
        return tuple(c.chain_id for c in self.chains)

    def chain(self, chain_id: str) -> KinematicChainSpec:
        """Look up ``KinematicChainSpec`` by ``chain_id``."""
        for spec in self.chains:
            if spec.chain_id == chain_id:
                return spec
        raise KeyError(f"unknown_chain_id:{chain_id}")

    def layout(self, chain_id: str) -> ChainLayout:
        """Compute deterministic packed vector ``ChainLayout`` for ``chain_id``."""
        offset = 0
        for spec in self.chains:
            arm_dof = len(spec.arm_joint_names)
            arm_slice = slice(offset, offset + arm_dof)
            offset += arm_dof
            ee_names = spec.end_effector.actuator_joint_names if spec.end_effector is not None else ()
            ee_dof = len(ee_names)
            ee_slice = slice(offset, offset + ee_dof) if ee_dof > 0 else None
            offset += ee_dof
            if spec.chain_id == chain_id:
                return ChainLayout(
                    chain_id=spec.chain_id,
                    dof=arm_dof,
                    arm_joint_names=spec.arm_joint_names,
                    ee_joint_names=ee_names,
                    packed_arm_slice=arm_slice,
                    packed_ee_slice=ee_slice,
                    continuous_roll_joint_indices=spec.continuous_roll_joint_indices,
                    joint_lower_rad=spec.joint_lower_rad,
                    joint_upper_rad=spec.joint_upper_rad,
                    joint_limit_margin_rad=spec.joint_limit_margin_rad,
                )
        raise KeyError(f"unknown_chain_id:{chain_id}")
