"""Contract-driven stateless SE(3)/SO(3), quaternion, and tool-frame geometry helpers (`pose_math.py`).

Eagerly loads and SHA-256-verifies ``_embodiment_contract.json`` from ``Path(__file__).resolve().parent``
at module import time when staged inside a ``program_run`` sandbox workspace (remaining 100% immune to
subsequent ``os.chdir(...)`` or ``seccomp`` restrictions), and synthesizes from the registered embodiment
profile when imported inside the host package.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from ...core.pose_math import (
        TOP_DOWN_QUAT_WXYZ as _CORE_TOP_DOWN_QUAT_WXYZ,
        _REFERENCE_QUAT as _CORE_REFERENCE_QUAT,
        _axis_quat,
        angles_deg_to_matrices_batch as _core_angles_deg_to_matrices_batch,
        angles_deg_to_quat_wxyz as _core_angles_deg_to_quat_wxyz,
        angles_deg_to_quat_xyzw as _core_angles_deg_to_quat_xyzw,
        axis_difference,
        axis_difference_deg,
        closure_yaws,
        closure_yaws_deg,
        matrix_to_quat_wxyz,
        matrix_to_quat_xyzw,
        nearest,
        nearest_yaw_deg,
        orthonormal_triad_from_axes,
        posture_transition_angles_deg,
        quat_conjugate,
        quat_multiply,
        quat_multiply_batch,
        quat_normalize,
        quat_slerp_wxyz,
        quat_wxyz_to_angles_deg as _core_quat_wxyz_to_angles_deg,
        quat_wxyz_to_matrix,
        quat_wxyz_to_xyzw,
        quat_xyzw_to_angles_deg as _core_quat_xyzw_to_angles_deg,
        quat_xyzw_to_matrix,
        quat_xyzw_to_wxyz,
        se3_adjoint,
        se3_exp,
        se3_inverse,
        se3_log,
        so3_exp,
        so3_left_jacobian,
        so3_left_jacobian_inv,
        so3_log,
        so3_skew,
        wrap90,
        wrap180,
    )
else:
    _CORE_TOP_DOWN_QUAT_WXYZ = None  # type: ignore[assignment]
    _CORE_REFERENCE_QUAT = None  # type: ignore[assignment]
    _core_angles_deg_to_matrices_batch = None  # type: ignore[assignment]
    _core_angles_deg_to_quat_wxyz = None  # type: ignore[assignment]
    _core_angles_deg_to_quat_xyzw = None  # type: ignore[assignment]
    _core_quat_wxyz_to_angles_deg = None  # type: ignore[assignment]
    _core_quat_xyzw_to_angles_deg = None  # type: ignore[assignment]
    try:
        from _pose_math_core import (  # type: ignore[no-redef, import-not-found]
            _axis_quat,
            axis_difference,
            axis_difference_deg,
            closure_yaws,
            closure_yaws_deg,
            matrix_to_quat_wxyz,
            matrix_to_quat_xyzw,
            nearest,
            nearest_yaw_deg,
            orthonormal_triad_from_axes,
            posture_transition_angles_deg,
            quat_conjugate,
            quat_multiply,
            quat_multiply_batch,
            quat_normalize,
            quat_slerp_wxyz,
            quat_wxyz_to_matrix,
            quat_wxyz_to_xyzw,
            quat_xyzw_to_matrix,
            quat_xyzw_to_wxyz,
            se3_adjoint,
            se3_exp,
            se3_inverse,
            se3_log,
            so3_exp,
            so3_left_jacobian,
            so3_left_jacobian_inv,
            so3_log,
            so3_skew,
            wrap90,
            wrap180,
        )
    except ImportError:
        from ni_rua.core.pose_math import (  # type: ignore[no-redef]
            _axis_quat,
            axis_difference,
            axis_difference_deg,
            closure_yaws,
            closure_yaws_deg,
            matrix_to_quat_wxyz,
            matrix_to_quat_xyzw,
            nearest,
            nearest_yaw_deg,
            orthonormal_triad_from_axes,
            posture_transition_angles_deg,
            quat_conjugate,
            quat_multiply,
            quat_multiply_batch,
            quat_normalize,
            quat_slerp_wxyz,
            quat_wxyz_to_matrix,
            quat_wxyz_to_xyzw,
            quat_xyzw_to_matrix,
            quat_xyzw_to_wxyz,
            se3_adjoint,
            se3_exp,
            se3_inverse,
            se3_log,
            so3_exp,
            so3_left_jacobian,
            so3_left_jacobian_inv,
            so3_log,
            so3_skew,
            wrap90,
            wrap180,
        )

SANDBOX_CONTRACT_FILENAME = "_embodiment_contract.json"
_MODULE_DIR = Path(__file__).resolve().parent
_SANDBOX_CONTRACT_PATH = _MODULE_DIR / SANDBOX_CONTRACT_FILENAME
_GIMBAL_EPS = 1e-7
_CANONICAL_ZERO_ATOL = 1e-12


def _canonicalize_json_obj(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non_finite_float_in_sandbox_contract")
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        return {str(k): _canonicalize_json_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_obj(v) for v in value]
    raise TypeError(f"unsupported_contract_value_type:{type(value).__name__}")


def _verify_and_parse_sandbox_contract(path: Path) -> dict[str, Any]:
    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"non_finite_constant_in_sandbox_contract:{token}")

    doc = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    if not isinstance(doc, dict):
        raise ValueError("sandbox_contract_must_be_json_object")
    claimed = doc.get("contract_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        raise ValueError("missing_or_invalid_sandbox_contract_sha256")
    stripped = {str(k): _canonicalize_json_obj(v) for k, v in doc.items() if k != "contract_sha256"}
    canonical = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    computed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if computed != claimed:
        raise ValueError(f"sandbox_contract_sha256_mismatch: claimed={claimed} computed={computed}")
    if doc.get("schema_version") != 1:
        raise ValueError(f"unsupported_sandbox_contract_schema_version:{doc.get('schema_version')}")
    return doc


def _load_initial_contract() -> tuple[dict[str, Any], bool]:
    if _SANDBOX_CONTRACT_PATH.is_file():
        return _verify_and_parse_sandbox_contract(_SANDBOX_CONTRACT_PATH), True
    if __package__:
        from ._embodiment_adapter import build_sandbox_contract_dict

        return build_sandbox_contract_dict(None), False
    try:
        from ni_rua.perception.external._embodiment_adapter import build_sandbox_contract_dict

        return build_sandbox_contract_dict(None), False
    except Exception as exc:
        raise FileNotFoundError(
            f"missing_staged_sandbox_contract:{_SANDBOX_CONTRACT_PATH}"
        ) from exc


def _canonicalize_quat_wxyz(quat_wxyz: Any) -> np.ndarray:
    arr = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(arr).all() or norm <= 1e-12:
        raise ValueError("invalid_quat_wxyz")
    q = arr / norm
    for comp in q:
        if abs(float(comp)) > _CANONICAL_ZERO_ATOL:
            if float(comp) < 0.0:
                q = -q
            break
    q = np.where(np.abs(q) <= _CANONICAL_ZERO_ATOL, 0.0, q)
    q = q / float(np.linalg.norm(q))
    return np.where(np.abs(q) <= _CANONICAL_ZERO_ATOL, 0.0, q) + 0.0


def _top_down_rot_from_axes(approach_local: tuple[float, float, float], closing_local: tuple[float, float, float]) -> np.ndarray:
    a = np.asarray(approach_local, dtype=np.float64)
    c = np.asarray(closing_local, dtype=np.float64)
    l_ax = np.cross(a, c)
    local_basis = np.column_stack([a, c, l_ax])
    d_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r_w = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    world_basis = np.column_stack([d_w, r_w, np.cross(d_w, r_w)])
    rot = world_basis @ local_basis.T
    return np.where(np.abs(rot) <= _CANONICAL_ZERO_ATOL, 0.0, rot) + 0.0


SANDBOX_CONTRACT, LOADED_FROM_STAGED_CONTRACT = _load_initial_contract()
CONTRACT_SHA256: str = str(SANDBOX_CONTRACT["contract_sha256"])
ROBOT_MODEL_ID: str = str(SANDBOX_CONTRACT["robot_model_id"])
PLANNING_FRAME_ID: str = str(SANDBOX_CONTRACT["planning_frame_id"])
ARM_IDS: tuple[str, ...] = tuple(str(a) for a in SANDBOX_CONTRACT["arm_ids"])
CHAIN_CONTRACTS: dict[str, dict[str, Any]] = {
    str(k): dict(v) for k, v in (SANDBOX_CONTRACT.get("chains") or {}).items()
}

_PRIMARY_CHAIN = CHAIN_CONTRACTS[ARM_IDS[0]] if ARM_IDS and ARM_IDS[0] in CHAIN_CONTRACTS else next(iter(CHAIN_CONTRACTS.values()))
APPROACH_AXIS_LOCAL: tuple[float, float, float] = tuple(float(v) for v in _PRIMARY_CHAIN["approach_axis_local"])  # type: ignore[assignment]
CLOSING_AXIS_LOCAL: tuple[float, float, float] = tuple(float(v) for v in _PRIMARY_CHAIN["closing_axis_local"])  # type: ignore[assignment]
LATERAL_AXIS_LOCAL: tuple[float, float, float] = tuple(float(v) for v in _PRIMARY_CHAIN["lateral_axis_local"])  # type: ignore[assignment]
ROTATIONAL_SYMMETRY_ORDER: int = int(_PRIMARY_CHAIN.get("rotational_symmetry_order", 2))

_PRIMARY_REF_ROT_MAT = _top_down_rot_from_axes(APPROACH_AXIS_LOCAL, CLOSING_AXIS_LOCAL)
_PRIMARY_REF_ROT = Rotation.from_matrix(_PRIMARY_REF_ROT_MAT)
_PRIMARY_REF_INV = Rotation.from_matrix(_PRIMARY_REF_ROT_MAT.T)
_CONTRACT_REFERENCE_QUAT = _canonicalize_quat_wxyz(_PRIMARY_REF_ROT.as_quat(scalar_first=True))
_CONTRACT_TOP_DOWN_QUAT_WXYZ: tuple[float, float, float, float] = (
    float(_CONTRACT_REFERENCE_QUAT[0]),
    float(_CONTRACT_REFERENCE_QUAT[1]),
    float(_CONTRACT_REFERENCE_QUAT[2]),
    float(_CONTRACT_REFERENCE_QUAT[3]),
)
_REFERENCE_QUAT = (
    _CONTRACT_REFERENCE_QUAT
    if (LOADED_FROM_STAGED_CONTRACT or _CORE_REFERENCE_QUAT is None)
    else _CORE_REFERENCE_QUAT
)
TOP_DOWN_QUAT_WXYZ = (
    _CONTRACT_TOP_DOWN_QUAT_WXYZ
    if (LOADED_FROM_STAGED_CONTRACT or _CORE_TOP_DOWN_QUAT_WXYZ is None)
    else _CORE_TOP_DOWN_QUAT_WXYZ
)

# Physical gripper constants frozen from the active embodiment contract (units: m, deg)
GRASP_POINT_OFFSET_M: float = float(_PRIMARY_CHAIN.get("grasp_point_offset_m") or 0.0)
_CS = _PRIMARY_CHAIN.get("contact_sections")
if isinstance(_CS, dict) and isinstance(_CS.get("presets_m"), dict) and _CS["presets_m"]:
    CONTACT_DEPTH_PRESETS_M: dict[str, float] = {str(k): float(v) for k, v in _CS["presets_m"].items()}
    FINGERTIP_BELOW_PAD_M: float = float(_CS.get("fingertip_protrusion_beyond_pad_m", -CONTACT_DEPTH_PRESETS_M.get("fingertip", 0.0)))
    MIN_CONTACT_DEPTH_M: float = float(_CS.get("min_depth_m", min(CONTACT_DEPTH_PRESETS_M.values())))
    MAX_CONTACT_DEPTH_M: float = float(_CS.get("max_depth_m", max(0.0625, max(CONTACT_DEPTH_PRESETS_M.values()))))
else:
    CONTACT_DEPTH_PRESETS_M = {"pad_center": 0.0}
    FINGERTIP_BELOW_PAD_M = 0.0
    MIN_CONTACT_DEPTH_M = -0.010
    MAX_CONTACT_DEPTH_M = 0.070

PAD_DEPTH_M: float = max(0.015, 2.0 * FINGERTIP_BELOW_PAD_M) if FINGERTIP_BELOW_PAD_M > 0.0 else 0.015
FINGER_WIDTH_M: float = 0.018
FINGER_THICKNESS_M: float = 0.008
FINGER_LENGTH_M: float = 0.070
PALM_LENGTH_M: float = 0.065
PALM_WIDTH_M: float = 0.096
PALM_THICKNESS_M: float = 0.056
MAX_OPENING_M: float = float(_PRIMARY_CHAIN.get("full_open_aperture_m") or 0.088)


def chain_contract(arm: str | None = None) -> dict[str, Any]:
    """Return frozen chain contract dict for ``arm`` (default: primary arm)."""
    if arm is None:
        return _PRIMARY_CHAIN
    if arm not in CHAIN_CONTRACTS:
        raise ValueError(f"invalid_arm:{arm!r}; expected one of {ARM_IDS}")
    return CHAIN_CONTRACTS[arm]


def _contract_angles_deg_to_quat_wxyz(pitch_deg: float, roll_deg: float, yaw_deg: float, *, arm: str | None = None) -> np.ndarray:
    """Convert extrinsic world ``[pitch_deg, roll_deg, yaw_deg]`` relative to ``top_down_rot_world_tcp`` into ``(w, x, y, z)``."""
    ref_rot = _PRIMARY_REF_ROT
    if arm is not None and arm in CHAIN_CONTRACTS:
        ch = CHAIN_CONTRACTS[arm]
        ref_rot = Rotation.from_matrix(
            _top_down_rot_from_axes(tuple(ch["approach_axis_local"]), tuple(ch["closing_axis_local"]))  # type: ignore[arg-type]
        )
    euler_rot = Rotation.from_euler("xyz", [float(pitch_deg), float(roll_deg), float(yaw_deg)], degrees=True)
    return _canonicalize_quat_wxyz((euler_rot * ref_rot).as_quat(scalar_first=True))


def _contract_angles_deg_to_quat_xyzw(pitch_deg: float, roll_deg: float, yaw_deg: float, *, arm: str | None = None) -> list[float]:
    """Convert extrinsic ``[pitch_deg, roll_deg, yaw_deg]`` into canonical ``[x, y, z, w]``."""
    q_wxyz = _contract_angles_deg_to_quat_wxyz(pitch_deg, roll_deg, yaw_deg, arm=arm)
    return [float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])]


def _contract_quat_wxyz_to_angles_deg(quat_wxyz: Any, *, arm: str | None = None) -> tuple[float, float, float]:
    """Recover extrinsic ``(pitch_deg, roll_deg, yaw_deg)`` relative to ``top_down_rot_world_tcp``."""
    q = _canonicalize_quat_wxyz(quat_wxyz)
    ref_inv = _PRIMARY_REF_INV
    if arm is not None and arm in CHAIN_CONTRACTS:
        ch = CHAIN_CONTRACTS[arm]
        ref_inv = Rotation.from_matrix(
            _top_down_rot_from_axes(tuple(ch["approach_axis_local"]), tuple(ch["closing_axis_local"])).T  # type: ignore[arg-type]
        )
    mat = (Rotation.from_quat(q, scalar_first=True) * ref_inv).as_matrix()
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


def _contract_quat_xyzw_to_angles_deg(quat_xyzw: Any, *, arm: str | None = None) -> tuple[float, float, float]:
    """Convert ``[x, y, z, w]`` unit quaternion into ``(pitch_deg, roll_deg, yaw_deg)``."""
    return _contract_quat_wxyz_to_angles_deg(quat_xyzw_to_wxyz(quat_xyzw), arm=arm)


def _contract_angles_deg_to_matrices_batch(angles_deg: np.ndarray, *, arm: str | None = None) -> np.ndarray:
    """Convert shape ``(N, 3)`` ``[pitch_deg, roll_deg, yaw_deg]`` into ``(N, 3, 3)`` ``R_world_tcp`` matrices."""
    ang = np.asarray(angles_deg, dtype=np.float64).reshape(-1, 3)
    if ang.shape[0] == 0:
        return np.empty((0, 3, 3), dtype=np.float64)
    ref_rot = _PRIMARY_REF_ROT
    if arm is not None and arm in CHAIN_CONTRACTS:
        ch = CHAIN_CONTRACTS[arm]
        ref_rot = Rotation.from_matrix(
            _top_down_rot_from_axes(tuple(ch["approach_axis_local"]), tuple(ch["closing_axis_local"]))  # type: ignore[arg-type]
        )
    return (Rotation.from_euler("xyz", ang, degrees=True) * ref_rot).as_matrix()


if LOADED_FROM_STAGED_CONTRACT or _core_angles_deg_to_quat_wxyz is None:
    angles_deg_to_quat_wxyz = _contract_angles_deg_to_quat_wxyz
    angles_deg_to_quat_xyzw = _contract_angles_deg_to_quat_xyzw
    quat_wxyz_to_angles_deg = _contract_quat_wxyz_to_angles_deg
    quat_xyzw_to_angles_deg = _contract_quat_xyzw_to_angles_deg
    angles_deg_to_matrices_batch = _contract_angles_deg_to_matrices_batch
else:
    angles_deg_to_quat_wxyz = _core_angles_deg_to_quat_wxyz  # type: ignore[assignment]
    angles_deg_to_quat_xyzw = _core_angles_deg_to_quat_xyzw  # type: ignore[assignment]
    quat_wxyz_to_angles_deg = _core_quat_wxyz_to_angles_deg  # type: ignore[assignment]
    quat_xyzw_to_angles_deg = _core_quat_xyzw_to_angles_deg  # type: ignore[assignment]
    angles_deg_to_matrices_batch = _core_angles_deg_to_matrices_batch  # type: ignore[assignment]


def tcp_position_from_contact_point(
    p_contact_world: Any,
    quat_wxyz: Any,
    *,
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    arm: str | None = None,
) -> np.ndarray:
    """Compute ``p_tcp = p_contact - R_world_tcp @ ((grasp_point_offset_m - d_contact) * a_local)``."""
    ch = chain_contract(arm)
    a_loc = np.asarray(ch["approach_axis_local"], dtype=np.float64)
    g_off = float(ch.get("grasp_point_offset_m") or 0.0)
    cs = ch.get("contact_sections")
    presets = cs.get("presets_m", {}) if isinstance(cs, dict) else CONTACT_DEPTH_PRESETS_M
    d_val = float(contact_depth_m) if contact_depth_m is not None else float(presets.get(contact_region, 0.0))
    rot = quat_wxyz_to_matrix(_canonicalize_quat_wxyz(quat_wxyz))
    p_c = np.asarray(p_contact_world, dtype=np.float64).reshape(3)
    return p_c - rot @ ((g_off - d_val) * a_loc)


def contact_point_from_tcp_pose(
    p_tcp_world: Any,
    quat_wxyz: Any,
    *,
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    arm: str | None = None,
) -> np.ndarray:
    """Recover ``p_contact = p_tcp + R_world_tcp @ ((grasp_point_offset_m - d_contact) * a_local)``."""
    ch = chain_contract(arm)
    a_loc = np.asarray(ch["approach_axis_local"], dtype=np.float64)
    g_off = float(ch.get("grasp_point_offset_m") or 0.0)
    cs = ch.get("contact_sections")
    presets = cs.get("presets_m", {}) if isinstance(cs, dict) else CONTACT_DEPTH_PRESETS_M
    d_val = float(contact_depth_m) if contact_depth_m is not None else float(presets.get(contact_region, 0.0))
    rot = quat_wxyz_to_matrix(_canonicalize_quat_wxyz(quat_wxyz))
    p_t = np.asarray(p_tcp_world, dtype=np.float64).reshape(3)
    return p_t + rot @ ((g_off - d_val) * a_loc)


def so3_geodesic_error_deg(first_quat_or_rot: Any, second_quat_or_rot: Any) -> float:
    """Exact geodesic SO(3) angular distance in degrees ``[0, 180]``."""
    a = np.asarray(first_quat_or_rot, dtype=np.float64)
    b = np.asarray(second_quat_or_rot, dtype=np.float64)
    q1 = matrix_to_quat_wxyz(a) if a.shape == (3, 3) else _canonicalize_quat_wxyz(a)
    q2 = matrix_to_quat_wxyz(b) if b.shape == (3, 3) else _canonicalize_quat_wxyz(b)
    q2_conj = np.array([q2[0], -q2[1], -q2[2], -q2[3]], dtype=np.float64)
    q_rel = quat_multiply(q1, q2_conj)
    sin_half = float(np.linalg.norm(q_rel[1:]))
    cos_half = abs(float(q_rel[0]))
    return math.degrees(2.0 * math.atan2(sin_half, cos_half))


def flange_pose_to_grasp_pose(
    position_m: Any,
    quaternion_xyzw: Any,
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    grasp_point_offset_m: float | None = None,
    fingertip_below_pad_m: float | None = None,
    *,
    profile: Any = None,
    arm: str | None = None,
) -> dict[str, list[float]]:
    """Convert TCP/flange ``(position_m, quaternion_xyzw)`` into ``(grasp_position_m, angles_deg)``."""
    flange_pos = np.asarray(position_m, dtype=np.float64).reshape(3)
    qx, qy, qz, qw = (float(v) for v in np.asarray(quaternion_xyzw, dtype=np.float64).reshape(4))
    quat_wxyz = _canonicalize_quat_wxyz([qw, qx, qy, qz])

    if profile is not None and __package__:
        from ._embodiment_adapter import tool_basis_from_profile_or_spec

        tb = tool_basis_from_profile_or_spec(profile, arm=arm)
        p_deg, r_deg, y_deg = tb.quat_wxyz_to_angles_deg(quat_wxyz)
        a_loc = np.asarray(tb.approach_axis_local, dtype=np.float64)
        eff_off = float(tb.grasp_point_offset_m) if grasp_point_offset_m is None else float(grasp_point_offset_m)
        grip = getattr(profile, "gripper", None)
        presets = dict(getattr(grip, "contact_sections", None) or CONTACT_DEPTH_PRESETS_M)
        eff_ft = float(getattr(grip, "fingertip_beyond_reference_m", FINGERTIP_BELOW_PAD_M)) if fingertip_below_pad_m is None else float(fingertip_below_pad_m)
    else:
        ch = chain_contract(arm)
        p_deg, r_deg, y_deg = _contract_quat_wxyz_to_angles_deg(quat_wxyz, arm=arm)
        a_loc = np.asarray(ch["approach_axis_local"], dtype=np.float64)
        eff_off = float(ch.get("grasp_point_offset_m") or 0.0) if grasp_point_offset_m is None else float(grasp_point_offset_m)
        cs = ch.get("contact_sections")
        presets = cs.get("presets_m", {}) if isinstance(cs, dict) else CONTACT_DEPTH_PRESETS_M
        eff_ft = FINGERTIP_BELOW_PAD_M if fingertip_below_pad_m is None else float(fingertip_below_pad_m)

    u_app = quat_wxyz_to_matrix(quat_wxyz) @ a_loc
    if contact_depth_m is not None:
        depth = float(contact_depth_m)
    elif contact_region == "fingertip":
        depth = -eff_ft
    else:
        depth = float(presets.get(contact_region, 0.0))
    grasp_pos = flange_pos + (eff_off - depth) * u_app
    return dict(
        grasp_position_m=[float(grasp_pos[0]), float(grasp_pos[1]), float(grasp_pos[2])],
        angles_deg=[float(p_deg), float(r_deg), float(y_deg)],
    )


def gripper_frame(
    position_m: Any,
    angles_deg: Any,
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    grasp_point_offset_m: float | None = None,
    fingertip_below_pad_m: float | None = None,
    *,
    arm: str | None = None,
) -> dict[str, Any]:
    """Compute world-frame orthogonal gripper triad and key contact/TCP reference coordinates."""
    ch = chain_contract(arm)
    pos = np.asarray(position_m, dtype=np.float64).reshape(3)
    ang = np.asarray(angles_deg, dtype=np.float64).reshape(3)
    quat = _contract_angles_deg_to_quat_wxyz(float(ang[0]), float(ang[1]), float(ang[2]), arm=arm)
    R = quat_wxyz_to_matrix(quat)
    a_loc = np.asarray(ch["approach_axis_local"], dtype=np.float64)
    c_loc = np.asarray(ch["closing_axis_local"], dtype=np.float64)
    l_loc = np.asarray(ch["lateral_axis_local"], dtype=np.float64)
    approach_dir = R @ a_loc
    closing_dir = -(R @ c_loc)
    tangent_dir = R @ l_loc

    eff_off = float(ch.get("grasp_point_offset_m") or 0.0) if grasp_point_offset_m is None else float(grasp_point_offset_m)
    cs = ch.get("contact_sections")
    presets = cs.get("presets_m", {}) if isinstance(cs, dict) else CONTACT_DEPTH_PRESETS_M
    eff_ft = FINGERTIP_BELOW_PAD_M if fingertip_below_pad_m is None else float(fingertip_below_pad_m)

    if contact_depth_m is not None:
        depth = float(contact_depth_m)
    elif contact_region == "fingertip":
        depth = -eff_ft
    else:
        depth = float(presets.get(contact_region, 0.0))
    pad_center = pos + depth * approach_dir
    fingertip_center = pad_center + eff_ft * approach_dir
    flange_pos = pad_center - eff_off * approach_dir
    axes = np.column_stack([approach_dir, closing_dir, tangent_dir])
    return dict(
        pad_center_m=pad_center,
        fingertip_center_m=fingertip_center,
        flange_position_m=flange_pos,
        approach_dir=approach_dir,
        closing_dir=closing_dir,
        tangent_dir=tangent_dir,
        axes=axes,
        quat_wxyz=quat,
        contact_region=contact_region,
        contact_depth_m=depth,
    )
