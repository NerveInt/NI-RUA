"""Stateless SE(3), SO(3), quaternion (w, x, y, z), and tool-frame angle helpers.

Contains zero ``ni_rua.robot`` / ``ni_rua.perception`` / ``ni_rua.runtime`` imports, zero file I/O,
and zero ``scipy.spatial.transform.RigidTransform`` / ``pinocchio`` / ``coal`` / ``ruckig`` imports
so it runs identically in Python 3.10+ simulator workers, host planners, and sandboxed workspaces.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

# Default ARX-X5 top-down reference quaternion (w, x, y, z) kept strictly for legacy callers
# omitting `tool_basis` and `top_down_quat_wxyz`. New callers pass `tool_basis` explicitly.
TOP_DOWN_QUAT_WXYZ: tuple[float, float, float, float] = (0.5, -0.5, 0.5, 0.5)
_REFERENCE_QUAT = np.asarray(TOP_DOWN_QUAT_WXYZ, dtype=np.float64)
_REFERENCE_ROT = Rotation.from_quat(_REFERENCE_QUAT, scalar_first=True)
_DEFAULT_APPROACH_AXIS = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_DEFAULT_CLOSING_AXIS = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_GIMBAL_EPS = 1e-7
_CANONICAL_ZERO_ATOL = 1e-12


def _canonicalize_wxyz(quat_wxyz: Any) -> np.ndarray:
    arr = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    if not np.isfinite(arr).all():
        raise ValueError("invalid_quat_wxyz")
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
    return np.where(np.abs(q) <= _CANONICAL_ZERO_ATOL, 0.0, q) + 0.0


def _resolve_reference_rot(
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> Rotation:
    if tool_basis is not None and top_down_quat_wxyz is not None:
        raise ValueError("provide_at_most_one_of_tool_basis_or_top_down_quat_wxyz")
    if tool_basis is not None:
        if hasattr(tool_basis, "top_down_rot_world_tcp"):
            return Rotation.from_matrix(np.asarray(tool_basis.top_down_rot_world_tcp(), dtype=np.float64))
        if hasattr(tool_basis, "top_down_quat_wxyz"):
            q_ref = tool_basis.top_down_quat_wxyz() if callable(tool_basis.top_down_quat_wxyz) else tool_basis.top_down_quat_wxyz
            return Rotation.from_quat(_canonicalize_wxyz(q_ref), scalar_first=True)
        raise TypeError("unsupported_tool_basis")
    if top_down_quat_wxyz is not None:
        return Rotation.from_quat(_canonicalize_wxyz(top_down_quat_wxyz), scalar_first=True)
    return _REFERENCE_ROT


def _vec3(values: Any, name: str) -> np.ndarray:
    """Validate and return a finite length-3 float64 vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected 3 finite numbers")
    return arr


def _vec6(values: Any, name: str) -> np.ndarray:
    """Validate and return a finite length-6 float64 twist vector ``[vx, vy, vz, wx, wy, wz]``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (6,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected 6 finite numbers")
    return arr


def _unit_vec3(values: Any, name: str) -> np.ndarray:
    """Validate and normalize a non-zero length-3 direction vector."""
    vec = _vec3(values, name)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-9:
        raise ValueError(f"zero_norm_{name}: axis vector must be non-zero")
    return vec / norm


def _so3_matrix(rot: Any) -> np.ndarray:
    """Validate a finite right-handed 3x3 orthogonal rotation matrix."""
    m = np.asarray(rot, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all():
        raise ValueError("invalid_rotation_matrix_shape")
    if not np.allclose(m.T @ m, np.eye(3), atol=1e-4) or float(np.linalg.det(m)) <= 0.0:
        raise ValueError("invalid_rotation_matrix")
    return m


def _se3_matrix(T_4x4: Any) -> np.ndarray:
    """Validate a finite 4x4 homogeneous SE(3) rigid transformation matrix."""
    mat = np.asarray(T_4x4, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("invalid_se3_matrix")
    if not np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ValueError("invalid_se3_matrix")
    rot = mat[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or float(np.linalg.det(rot)) <= 0.0:
        raise ValueError("invalid_se3_matrix")
    clean = mat.copy()
    clean[3] = [0.0, 0.0, 0.0, 1.0]
    return clean


def wrap180(angle_deg: float) -> float:
    """Wrap an angle in degrees into ``[-180, 180)``."""
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def wrap90(angle_deg: float) -> float:
    """Wrap an undirected axis angle in degrees into ``[-90, 90)``."""
    return (float(angle_deg) + 90.0) % 180.0 - 90.0


def axis_difference_deg(a_deg: float, b_deg: float) -> float:
    """Compute the undirected angular difference in degrees between two horizontal axes in ``[0, 90]``."""
    return abs(wrap90(float(a_deg) - float(b_deg)))


axis_difference = axis_difference_deg


def closure_yaws_deg(object_yaw_deg: float) -> list[float]:
    """Return the two equivalent gripper jaw yaws (deg) orthogonal to ``object_yaw_deg``."""
    return [round(wrap180(float(object_yaw_deg) + 90.0), 1), round(wrap180(float(object_yaw_deg) - 90.0), 1)]


closure_yaws = closure_yaws_deg


def nearest_yaw_deg(candidates: list[float] | tuple[float, ...], reference: float | None = None) -> float:
    """Return the candidate yaw (deg) closest to ``reference`` (or smallest ``|yaw|`` when ``reference`` is ``None``)."""
    if reference is None:
        return min(candidates, key=lambda value: (abs(value), value))
    ref = float(reference)
    return min(candidates, key=lambda value: (abs(wrap180(float(value) - ref)), abs(value)))


nearest = nearest_yaw_deg


def _axis_quat(axis: int, radians: float) -> np.ndarray:
    """Unit ``(w, x, y, z)`` quaternion for an elementary rotation of ``radians`` (rad) about coordinate axis ``axis``."""
    return Rotation.from_euler("xyz"[int(axis)], float(radians)).as_quat(scalar_first=True)


def quat_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply two ``(w, x, y, z)`` quaternions."""
    r_left = Rotation.from_quat(np.asarray(left, dtype=np.float64).reshape(4), scalar_first=True)
    r_right = Rotation.from_quat(np.asarray(right, dtype=np.float64).reshape(4), scalar_first=True)
    return (r_left * r_right).as_quat(scalar_first=True)


def quat_multiply_batch(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Multiply batches of ``(w, x, y, z)`` quaternions ``(N, 4) * (N, 4) -> (N, 4)``."""
    l_arr = np.asarray(left, dtype=np.float64).reshape(-1, 4)
    if l_arr.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float64)
    r_arr = np.asarray(right, dtype=np.float64).reshape(l_arr.shape[0], 4)
    return (Rotation.from_quat(l_arr, scalar_first=True) * Rotation.from_quat(r_arr, scalar_first=True)).as_quat(
        scalar_first=True
    )


def quat_conjugate(quat_wxyz: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit norm) of a ``(w, x, y, z)`` quaternion."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.asarray([w, -x, -y, -z], dtype=np.float64)


def quat_normalize(quat_wxyz: np.ndarray) -> np.ndarray:
    """Normalize a ``(w, x, y, z)`` quaternion to unit length."""
    arr = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    return arr / max(norm, 1e-12)


def quat_wxyz_to_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a ``(w, x, y, z)`` quaternion to a 3x3 rotation matrix."""
    return Rotation.from_quat(quat_normalize(quat_wxyz), scalar_first=True).as_matrix()


def quat_xyzw_to_matrix(quat_xyzw: Any) -> np.ndarray:
    """Convert an ``(x, y, z, w)`` quaternion to a 3x3 rotation matrix."""
    arr = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    return Rotation.from_quat(arr / max(float(np.linalg.norm(arr)), 1e-12), scalar_first=False).as_matrix()


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    """Convert a ``(3, 3)`` orthogonal rotation matrix to canonical ``[w, x, y, z]`` (``w >= 0``)."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    return _canonicalize_wxyz(Rotation.from_matrix(m).as_quat(scalar_first=True))


def matrix_to_quat_xyzw(rotation: np.ndarray) -> list[float]:
    """Convert a 3x3 rotation matrix into a canonical ``[x, y, z, w]`` unit quaternion (``w >= 0``)."""
    q_wxyz = matrix_to_quat_wxyz(rotation)
    return [float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])]


def quat_wxyz_to_xyzw(quat_wxyz: Any) -> list[float]:
    """Convert ``[w, x, y, z]`` to ``[x, y, z, w]``."""
    w, x, y, z = (float(v) for v in np.asarray(quat_wxyz, dtype=np.float64).reshape(4))
    return [x, y, z, w]


def quat_xyzw_to_wxyz(quat_xyzw: Any) -> np.ndarray:
    """Convert ``[x, y, z, w]`` to ``[w, x, y, z]``."""
    x, y, z, w = (float(v) for v in np.asarray(quat_xyzw, dtype=np.float64).reshape(4))
    return np.asarray([w, x, y, z], dtype=np.float64)


def quat_slerp_wxyz(q0_wxyz: Any, q1_wxyz: Any, t: float) -> np.ndarray:
    """Shortest-arc SLERP on ``S^3 / {+-1}`` returning canonical ``[w, x, y, z]``."""
    tau = float(t)
    if not math.isfinite(tau) or not (0.0 - 1e-9 <= tau <= 1.0 + 1e-9):
        raise ValueError("slerp_parameter_t_must_be_in_0_1")
    tau = float(np.clip(tau, 0.0, 1.0))
    qa = quat_normalize(np.asarray(q0_wxyz, dtype=np.float64).reshape(4))
    qb = quat_normalize(np.asarray(q1_wxyz, dtype=np.float64).reshape(4))
    key_rots = Rotation.from_quat(np.stack([qa, qb], axis=0), scalar_first=True)
    return _canonicalize_wxyz(Slerp([0.0, 1.0], key_rots)(tau).as_quat(scalar_first=True))


def so3_exp_quat_wxyz(omega_rad: Any) -> np.ndarray:
    """Full-angle rotation-vector exponential ``[cos(||w||/2), sin(||w||/2) * w / ||w||]`` in ``(w, x, y, z)``."""
    w = _vec3(omega_rad, "omega_rad")
    theta = float(np.linalg.norm(w))
    half = 0.5 * theta
    if theta < 1e-12:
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
    q1 = matrix_to_quat_wxyz(a) if a.shape == (3, 3) else _canonicalize_wxyz(a)
    q2 = matrix_to_quat_wxyz(b) if b.shape == (3, 3) else _canonicalize_wxyz(b)
    dot = min(1.0, abs(float(np.dot(q1, q2))))
    sin_half = float(np.linalg.norm(np.array([
        q1[0] * (-q2[1]) + q1[1] * q2[0] + q1[2] * (-q2[3]) - q1[3] * (-q2[2]),
        q1[0] * (-q2[2]) - q1[1] * (-q2[3]) + q1[2] * q2[0] + q1[3] * (-q2[1]),
        q1[0] * (-q2[3]) + q1[1] * (-q2[2]) - q1[2] * (-q2[1]) + q1[3] * q2[0],
    ], dtype=np.float64)))
    return float(2.0 * math.atan2(sin_half, dot))


def angles_deg_to_quat_wxyz(
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
    *,
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> np.ndarray:
    """Convert extrinsic ``[pitch_deg, roll_deg, yaw_deg]`` (deg) relative to ``tool_basis`` / ``top_down_quat_wxyz`` into ``(w, x, y, z)``."""
    ref_rot = _resolve_reference_rot(tool_basis=tool_basis, top_down_quat_wxyz=top_down_quat_wxyz)
    rot = Rotation.from_euler("xyz", [float(pitch_deg), float(roll_deg), float(yaw_deg)], degrees=True) * ref_rot
    if tool_basis is not None or top_down_quat_wxyz is not None:
        return _canonicalize_wxyz(rot.as_quat(scalar_first=True))
    return rot.as_quat(scalar_first=True)


def angles_deg_to_quat_xyzw(
    pitch_deg: float,
    roll_deg: float,
    yaw_deg: float,
    *,
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> list[float]:
    """Convert extrinsic ``[pitch_deg, roll_deg, yaw_deg]`` (deg) into canonical ``[x, y, z, w]``."""
    ref_rot = _resolve_reference_rot(tool_basis=tool_basis, top_down_quat_wxyz=top_down_quat_wxyz)
    rot = Rotation.from_euler("xyz", [float(pitch_deg), float(roll_deg), float(yaw_deg)], degrees=True) * ref_rot
    q_wxyz = _canonicalize_wxyz(rot.as_quat(scalar_first=True))
    return [float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])]


def quat_wxyz_to_angles_deg(
    quat_wxyz: np.ndarray,
    *,
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> tuple[float, float, float]:
    """Recover ``(pitch_deg, roll_deg, yaw_deg)`` (deg) relative to ``tool_basis`` / ``top_down_quat_wxyz`` from ``(w, x, y, z)``."""
    ref_rot = _resolve_reference_rot(tool_basis=tool_basis, top_down_quat_wxyz=top_down_quat_wxyz)
    mat = (Rotation.from_quat(quat_normalize(quat_wxyz), scalar_first=True) * ref_rot.inv()).as_matrix()
    cos_roll = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
    roll = math.atan2(float(-mat[2, 0]), cos_roll)
    if cos_roll > _GIMBAL_EPS:
        pitch = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
        yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    else:
        yaw = 0.0
        sign = 1.0 if mat[2, 0] < 0 else -1.0
        pitch = math.atan2(sign * float(mat[0, 1]), float(mat[1, 1]))
    return (math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0)


def quat_xyzw_to_angles_deg(
    quat_xyzw: Any,
    *,
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> tuple[float, float, float]:
    """Recover ``(pitch_deg, roll_deg, yaw_deg)`` (deg) from ``[x, y, z, w]``."""
    return quat_wxyz_to_angles_deg(
        quat_xyzw_to_wxyz(quat_xyzw),
        tool_basis=tool_basis,
        top_down_quat_wxyz=top_down_quat_wxyz,
    )


def angles_deg_to_matrices_batch(
    angles_deg: np.ndarray,
    *,
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> np.ndarray:
    """Convert shape ``(N, 3)`` ``[pitch_deg, roll_deg, yaw_deg]`` (deg) into ``(N, 3, 3)`` rotation matrices."""
    ang = np.asarray(angles_deg, dtype=np.float64).reshape(-1, 3)
    if ang.shape[0] == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    ref_rot = _resolve_reference_rot(tool_basis=tool_basis, top_down_quat_wxyz=top_down_quat_wxyz)
    return (Rotation.from_euler("xyz", ang, degrees=True) * ref_rot).as_matrix()


def posture_transition_angles_deg(
    release_yaw_deg: float,
    source_posture: str | None = None,
    target_posture: str | None = None,
    *,
    tool_basis: Any = None,
    top_down_quat_wxyz: Any = None,
) -> dict[str, Any]:
    """Compute ``angles_deg=[pitch_deg, roll_deg, yaw_deg]`` (deg) for ``lying <-> upright`` 90-deg jaw-axis transitions."""
    src = source_posture or ("lying" if target_posture == "upright" else "upright")
    dst = target_posture or src
    if src == dst:
        alt_yaw = round(wrap180(float(release_yaw_deg) + 180.0), 1)
        return dict(
            posture_transition="%s->%s" % (src, dst),
            release_angles_deg=[0.0, 0.0, round(float(release_yaw_deg), 1)],
            alternative_angles_deg=[0.0, 0.0, alt_yaw],
        )
    q_base = angles_deg_to_quat_wxyz(
        0.0,
        0.0,
        float(release_yaw_deg),
        tool_basis=tool_basis,
        top_down_quat_wxyz=top_down_quat_wxyz,
    )
    if tool_basis is not None and hasattr(tool_basis, "approach_axis_local") and hasattr(tool_basis, "closing_axis_local"):
        a_local = np.asarray(tool_basis.approach_axis_local, dtype=np.float64)
        c_local = np.asarray(tool_basis.closing_axis_local, dtype=np.float64)
    else:
        a_local = _DEFAULT_APPROACH_AXIS
        c_local = _DEFAULT_CLOSING_AXIS
    candidates = []
    for sign in (1.0, -1.0):
        q_delta = so3_exp_quat_wxyz((sign * (math.pi / 2.0)) * c_local)
        q_rot = quat_multiply(q_base, q_delta)
        pitch, roll, yaw = quat_wxyz_to_angles_deg(
            q_rot,
            tool_basis=tool_basis,
            top_down_quat_wxyz=top_down_quat_wxyz,
        )
        t_axis = quat_wxyz_to_matrix(q_rot) @ a_local
        candidates.append((
            float(t_axis[1]),
            [round(wrap180(pitch), 1) + 0.0, round(float(roll), 1) + 0.0, round(wrap180(yaw), 1) + 0.0],
            [round(float(v), 3) + 0.0 for v in t_axis],
        ))
    candidates.sort(key=lambda item: item[0], reverse=True)
    best_angles, best_axis = candidates[0][1], candidates[0][2]
    alt_angles = candidates[1][1]
    return dict(
        posture_transition="%s->%s" % (src, dst),
        release_angles_deg=best_angles,
        alternative_angles_deg=alt_angles,
        tool_approach_axis_world=best_axis,
    )


def so3_skew(vec: Any) -> np.ndarray:
    """Construct the ``3x3`` skew-symmetric cross-product matrix ``[v]_x``."""
    vx, vy, vz = (float(x) for x in _vec3(vec, "vec"))
    return np.array([[0.0, -vz, vy], [vz, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)


def so3_exp(omega_rad: Any) -> np.ndarray:
    """Compute the SO(3) Lie algebra exponential map ``exp([omega]_x)``."""
    return Rotation.from_rotvec(_vec3(omega_rad, "omega_rad")).as_matrix()


def so3_log(rot: Any) -> np.ndarray:
    """Compute the SO(3) principal-branch logarithmic map ``log(R) in R^3``."""
    return Rotation.from_matrix(_so3_matrix(rot)).as_rotvec()


def so3_left_jacobian(omega_rad: Any) -> np.ndarray:
    """Compute the ``3x3`` SO(3) left Jacobian ``J_l(omega)`` (pure NumPy, SciPy < 1.16 safe)."""
    w = _vec3(omega_rad, "omega_rad")
    th2 = float(np.dot(w, w))
    th = math.sqrt(th2)
    W = so3_skew(w)
    W2 = W @ W
    if th < 1e-4:
        c1 = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0
        c2 = (1.0 / 6.0) - th2 / 120.0 + (th2 * th2) / 5040.0
    else:
        c1 = (1.0 - math.cos(th)) / th2
        c2 = (th - math.sin(th)) / (th2 * th)
    return np.ascontiguousarray(np.eye(3, dtype=np.float64) + c1 * W + c2 * W2)


def so3_left_jacobian_inv(omega_rad: Any) -> np.ndarray:
    """Compute the inverse SO(3) left Jacobian ``J_l^{-1}(omega)`` (``||omega|| < 2*pi``)."""
    w = _vec3(omega_rad, "omega_rad")
    th2 = float(np.dot(w, w))
    th = math.sqrt(th2)
    if th >= 2.0 * math.pi - 1e-7:
        raise ValueError("singular_so3_left_jacobian_inv")
    W = so3_skew(w)
    W2 = W @ W
    if th < 1e-4:
        c2 = (1.0 / 12.0) + th2 / 720.0 + (th2 * th2) / 30240.0
    else:
        c2 = (1.0 / th2) - (1.0 + math.cos(th)) / (2.0 * th * math.sin(th))
    return np.ascontiguousarray(np.eye(3, dtype=np.float64) - 0.5 * W + c2 * W2)


def se3_exp(xi_6d: Any) -> np.ndarray:
    """Compute the SE(3) exponential map ``exp([v; omega]^wedge)`` (pure NumPy/Rotation, zero RigidTransform)."""
    xi = _vec6(xi_6d, "xi_6d")
    v = xi[:3]
    w = xi[3:]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = so3_exp(w)
    out[:3, 3] = so3_left_jacobian(w) @ v
    return out


def se3_log(T_4x4: Any) -> np.ndarray:
    """Compute the SE(3) logarithmic map ``log(T) = [v; omega] in R^6`` (pure NumPy/Rotation, zero RigidTransform)."""
    mat = _se3_matrix(T_4x4)
    w = so3_log(mat[:3, :3])
    v = so3_left_jacobian_inv(w) @ mat[:3, 3]
    return np.r_[v, w]


def se3_inverse(T_4x4: Any) -> np.ndarray:
    """Exact analytical inverse ``T^{-1}`` of a ``4x4`` homogeneous SE(3) transform."""
    mat = _se3_matrix(T_4x4)
    rot_t = mat[:3, :3].T
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot_t
    out[:3, 3] = -(rot_t @ mat[:3, 3])
    return out


def se3_adjoint(T_4x4: Any) -> np.ndarray:
    """Compute the ``6x6`` SE(3) adjoint matrix ``Ad_T`` in ``[v; omega]`` twist order."""
    mat = _se3_matrix(T_4x4)
    rot, trans = mat[:3, :3], mat[:3, 3]
    out = np.zeros((6, 6), dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3:] = so3_skew(trans) @ rot
    out[3:, 3:] = rot
    return out


def orthonormal_triad_from_axes(primary_axis: Any, secondary_axis: Any | None = None) -> np.ndarray:
    """Construct a right-handed ``3x3`` orthonormal frame ``[e_x, e_y, e_z]`` via Gram-Schmidt."""
    ex = _unit_vec3(primary_axis, "primary_axis")
    if secondary_axis is not None:
        s = _unit_vec3(secondary_axis, "secondary_axis")
        vy = s - float(np.dot(s, ex)) * ex
        ny = float(np.linalg.norm(vy))
        if ny <= 1e-6:
            raise ValueError("secondary_axis_collinear_with_primary_axis")
        ey = vy / ny
    else:
        ref = np.zeros(3, dtype=np.float64)
        ref[int(np.argmin(np.abs(ex)))] = 1.0
        vy = ref - float(np.dot(ref, ex)) * ex
        ey = vy / float(np.linalg.norm(vy))
    ez = np.cross(ex, ey)
    return np.column_stack([ex, ey, ez])
