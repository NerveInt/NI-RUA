"""Pure cross-embodiment ergonomic kinematic, rigid-offset, optical-zoom, and compliance solvers.

100% Python 3.10+ AST-compatible with ZERO unconditional top-level imports of ``pinocchio``,
``coal``, ``pink``, ``ruckig``, or ``RigidTransform`` (Gate 0B compliant). Lazily uses host
``UniversalPinocchioModel`` when available and falls back seamlessly to pure-NumPy URDF + DLS
kinematics in ``ni_rua.robot.model.kinematics`` across 4/5/6/7-DoF arms and mobile bases.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import functools
import math
from pathlib import Path
import tempfile
from typing import Any
import zipfile

import numpy as np
from scipy.optimize import minimize

from ...core.embodiment import get_embodiment_spec
from .motion_tolerance import LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG, LOOK_AT_MAX_STANDOFF_ERROR_M
from ...core.pose_math import se3_inverse, so3_geodesic_angle_rad
from ...core.specs.controller_spec import ControllerCapabilities, TaskComplianceSpec
from ...core.specs.embodiment_spec import (
    EmbodimentSpec,
    EndEffectorSpec,
    KinematicChainSpec,
    ToolFrameBasis,
    quat_multiply_wxyz,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
)
from .contact_diagnostics import compute_wiener_shrunk_directional_nudge


def _resolve_spec(embodiment_spec: EmbodimentSpec | str) -> EmbodimentSpec:
    if isinstance(embodiment_spec, EmbodimentSpec):
        return embodiment_spec
    if isinstance(embodiment_spec, str):
        # Ensure built-in embodiments are registered before lookup
        from ..embodiments import arx_x5, libero_franka_panda, so101  # noqa: F401

        return get_embodiment_spec(embodiment_spec)
    # Duck-typed EmbodimentProfile fallback
    robot_id = getattr(embodiment_spec, "robot_model_id", None)
    if isinstance(robot_id, str) and robot_id:
        from ..embodiments import arx_x5, libero_franka_panda, so101  # noqa: F401

        return get_embodiment_spec(robot_id)
    raise TypeError(f"unsupported_embodiment_spec_type:{type(embodiment_spec)!r}")


def _vec3(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != 3 or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected 3 finite numbers")
    return arr


def _normalize(vec: np.ndarray, name: str, *, min_norm: float = 1e-6) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < min_norm:
        raise ValueError(f"zero_norm_{name}")
    return vec / norm


def _rodrigues_rotmat(axis_unit: np.ndarray, angle_rad: float) -> np.ndarray:
    """Right-handed SO(3) rotation matrix about unit axis ``axis_unit`` by ``angle_rad``."""
    ang = float(angle_rad)
    if abs(ang) <= 1e-12:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    c, s = math.cos(ang), math.sin(ang)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _quat_wxyz_to_xyzw_list(q_wxyz: np.ndarray, digits: int = 6) -> list[float]:
    return [
        round(float(q_wxyz[1]), digits) + 0.0,
        round(float(q_wxyz[2]), digits) + 0.0,
        round(float(q_wxyz[3]), digits) + 0.0,
        round(float(q_wxyz[0]), digits) + 0.0,
    ]


def _resolve_contact_depth(
    ee_spec: EndEffectorSpec,
    contact_region: str | None = "pad_center",
    contact_depth_m: float | None = None,
) -> tuple[str, float]:
    cs = ee_spec.contact_sections
    if cs is None:
        return (str(contact_region or "tcp_origin"), float(contact_depth_m or 0.0))
    presets = cs.presets_dict()
    if contact_depth_m is not None:
        depth = float(contact_depth_m)
        if not math.isfinite(depth) or not (cs.min_depth_m - 1e-12 <= depth <= cs.max_depth_m + 1e-12):
            raise ValueError("invalid_contact_depth_m")
        return ("custom", depth)
    reg = str(contact_region or cs.default_region)
    if reg not in presets:
        if reg == "pad_center" and cs.default_region in presets:
            reg = cs.default_region
        else:
            raise ValueError(f"invalid_contact_region:{reg}")
    return (reg, float(presets[reg]))


@functools.lru_cache(maxsize=16)
def _cached_urdf_manifest(urdf_package_dir: str, urdf_archive_member: str) -> dict[str, Any]:
    from ..model.robot_model import urdf_manifest

    pkg_dir = Path(urdf_package_dir)
    if not pkg_dir.is_absolute():
        pkg_dir = Path(__file__).resolve().parents[1] / "model" / "robot_information_data" / pkg_dir
    zip_path = pkg_dir / "geometry_model.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"missing_urdf_geometry_archive:{zip_path}")
    with zipfile.ZipFile(zip_path) as archive:
        data = archive.read(urdf_archive_member)
    with tempfile.TemporaryDirectory() as tmp_dir:
        urdf_path = Path(tmp_dir) / Path(urdf_archive_member).name
        urdf_path.write_bytes(data)
        return urdf_manifest(urdf_path)


def _load_manifest_for_spec(spec: EmbodimentSpec) -> dict[str, Any]:
    return _cached_urdf_manifest(spec.urdf_package_dir, spec.urdf_archive_member)


def _fk_all_links_world(
    manifest: dict[str, Any],
    chain: KinematicChainSpec,
    q_rad: Sequence[float] | np.ndarray,
    *,
    T_world_base: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    from ..model.kinematics import fk_links

    T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
    joint_map = {
        str(j["name"]): 0.0
        for j in manifest["joints"]
        if j.get("type") != "fixed" and "mimic" not in j
    }
    for name, val in zip(chain.arm_joint_names, q_rad):
        joint_map[name] = float(val)
    return fk_links(manifest, joint_map, T_world_base=T_wb)


def _select_nearest_branch(
    chain: KinematicChainSpec,
    q_sol: np.ndarray,
    q_ref: np.ndarray,
    margin: float = 0.02,
) -> np.ndarray:
    out = np.asarray(q_sol, dtype=np.float64).copy()
    for idx in range(chain.dof):
        lo = float(chain.joint_lower_rad[idx]) + margin
        hi = float(chain.joint_upper_rad[idx]) - margin
        if lo > hi:
            lo, hi = float(chain.joint_lower_rad[idx]), float(chain.joint_upper_rad[idx])
        if idx not in chain.continuous_roll_joint_indices:
            out[idx] = float(np.clip(out[idx], lo, hi))
            continue
        base_val = float(out[idx])
        ref_val = float(q_ref[idx])
        k_center = round((ref_val - base_val) / (2.0 * math.pi))
        best_val = float(np.clip(base_val, lo, hi))
        best_dist = abs(best_val - ref_val)
        for dk in (-2, -1, 0, 1, 2):
            cand = base_val + (k_center + dk) * (2.0 * math.pi)
            if lo - 1e-9 <= cand <= hi + 1e-9:
                c_clamped = float(np.clip(cand, lo, hi))
                dist = abs(c_clamped - ref_val)
                if dist < best_dist:
                    best_dist = dist
                    best_val = c_clamped
        out[idx] = best_val
    return out


def _solve_ndof_chain_ik(
    manifest: dict[str, Any],
    chain: KinematicChainSpec,
    T_target_world: np.ndarray,
    seed_q: np.ndarray,
    *,
    T_world_base: np.ndarray | None = None,
    pos_tol_m: float = 0.002,
    ori_tol_rad: float = 0.05,
    restarts: int = 4,
    margin_rad: float = 0.02,
) -> dict[str, Any]:
    from ..model.kinematics import IKOptions, IKTarget, chain_from_manifest, solve_ik

    assert chain.end_effector is not None
    tb = chain.end_effector.tool_basis
    T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
    T_bw = se3_inverse(T_wb)
    T_base_tip = T_bw @ T_target_world

    shrunk_limits: dict[str, tuple[float, float]] = {}
    for idx, name in enumerate(chain.arm_joint_names):
        lo = float(chain.joint_lower_rad[idx])
        hi = float(chain.joint_upper_rad[idx])
        shrunk_limits[name] = (lo + margin_rad, hi - margin_rad) if (hi - lo > 2.0 * margin_rad + 1e-4) else (lo, hi)

    kin_chain = chain_from_manifest(
        manifest,
        joint_names=chain.arm_joint_names,
        tip_link=tb.tcp_link,
        base_link=str(manifest["base_link"]),
        joint_limits=shrunk_limits,
    )

    is_underactuated = chain.dof < 6
    opts = IKOptions(
        tasks=("pose", "posture") if not is_underactuated else ("position", "orientation"),
        position_weight=1.0,
        orientation_weight=0.35 if is_underactuated else 0.5,
        posture_weight=1e-3,
        max_iterations=180,
        position_tolerance_m=min(pos_tol_m, 1e-3),
        orientation_tolerance_rad=min(ori_tol_rad, 1e-2),
        restarts=max(0, int(restarts)),
        damping="adaptive_lm",
    )
    res = solve_ik(kin_chain, IKTarget(T_base_tip=T_base_tip, posture_rad=seed_q), seed_q, opts).as_dict()
    q_sol = _select_nearest_branch(chain, np.asarray(res["q_rad"], dtype=np.float64), seed_q, margin=margin_rad)
    links = _fk_all_links_world(manifest, chain, q_sol, T_world_base=T_wb)
    T_ach = links[tb.tcp_link]
    pos_err = float(np.linalg.norm(T_ach[:3, 3] - T_target_world[:3, 3]))
    ori_err = float(so3_geodesic_angle_rad(T_ach[:3, :3], T_target_world[:3, :3]))
    eff_ori_tol = max(ori_tol_rad, math.radians(30.0)) if is_underactuated else ori_tol_rad
    converged = bool(pos_err <= pos_tol_m and ori_err <= eff_ori_tol)
    margins = [
        min(float(q_sol[i] - chain.joint_lower_rad[i]), float(chain.joint_upper_rad[i] - q_sol[i]))
        for i in range(chain.dof)
    ]
    return {
        "q_rad": [float(v) for v in q_sol],
        "converged": converged,
        "position_error_m": pos_err,
        "orientation_error_rad": ori_err,
        "T_achieved_world": T_ach,
        "joint_margin_rad": float(min(margins)) if margins else 0.0,
        "wrist_travel_rad": float(np.max(np.abs(q_sol - seed_q))),
    }


def _format_contract_gated_pose_fields(
    spec: EmbodimentSpec,
    ee_spec: EndEffectorSpec,
    T_world_tcp: np.ndarray,
    *,
    p_contact_world: np.ndarray | None = None,
    contact_region: str = "pad_center",
    contact_depth_m: float = 0.0,
    object_width_m: float | None = None,
) -> dict[str, Any]:
    """Emit pose fields strictly gated on ``spec.pose_input_forms`` (CI Gates 1 & 3)."""
    forms = set(spec.pose_input_forms)
    tb = ee_spec.tool_basis
    p_tcp = T_world_tcp[:3, 3]
    R_tcp = T_world_tcp[:3, :3]
    q_wxyz = rotmat_to_quat_wxyz(R_tcp)
    p_contact = (
        np.asarray(p_contact_world, dtype=np.float64)
        if p_contact_world is not None
        else tb.contact_point_from_tcp_pose(p_tcp, q_wxyz, contact_depth_m=contact_depth_m)
    )
    out: dict[str, Any] = {}
    if "tcp_quaternion" in forms or "cartesian_quat" in forms:
        out["position_m"] = [round(float(v), 5) + 0.0 for v in p_tcp]
        out["quaternion_xyzw"] = _quat_wxyz_to_xyzw_list(q_wxyz, digits=6)
    if "grasp_angles" in forms:
        pitch_deg, roll_deg, yaw_deg = tb.quat_wxyz_to_angles_deg(q_wxyz)
        out["grasp_position_m"] = [round(float(v), 5) + 0.0 for v in p_contact]
        out["angles_deg"] = [round(pitch_deg, 4) + 0.0, round(roll_deg, 4) + 0.0, round(yaw_deg, 4) + 0.0]
        if contact_region == "custom":
            out["contact_depth_m"] = round(float(contact_depth_m), 5)
        elif ee_spec.contact_sections is not None:
            out["contact_region"] = contact_region
    if "jaw_grasp_centre" in forms:
        _, _, yaw_deg = tb.quat_wxyz_to_angles_deg(q_wxyz)
        width_val = float(object_width_m if object_width_m is not None else 0.030)
        if ee_spec.ee_id == "so101-rotary-jaw":
            from ..embodiments.so101 import gripper_cad as cad

            off_tcp = np.asarray(cad.grasp_centre_tcp_offset_m(width_val), dtype=np.float64)
            grasp_centre = p_tcp - R_tcp @ off_tcp
        else:
            grasp_centre = p_contact
        out["grasp_centre_m"] = [round(float(v), 5) + 0.0 for v in grasp_centre]
        out["object_width_m"] = round(width_val, 5)
        out["fixed_jaw_yaw_deg"] = round(yaw_deg, 4) + 0.0
    if not out:
        out["position_m"] = [round(float(v), 5) + 0.0 for v in p_tcp]
    return out


def _stage_pose_fields(pose_fields: Mapping[str, Any]) -> dict[str, Any]:
    """Select one mutually exclusive ``move`` stage pose group matching ``robot_action_schema`` ``oneOf``."""
    if "position_m" in pose_fields and "quaternion_xyzw" in pose_fields:
        return {
            "position_m": list(pose_fields["position_m"]),
            "quaternion_xyzw": list(pose_fields["quaternion_xyzw"]),
        }
    if (
        "grasp_centre_m" in pose_fields
        and "object_width_m" in pose_fields
        and "fixed_jaw_yaw_deg" in pose_fields
    ):
        return {
            "grasp_centre_m": list(pose_fields["grasp_centre_m"]),
            "object_width_m": float(pose_fields["object_width_m"]),
            "fixed_jaw_yaw_deg": float(pose_fields["fixed_jaw_yaw_deg"]),
        }
    if "grasp_position_m" in pose_fields and "angles_deg" in pose_fields:
        out: dict[str, Any] = {
            "grasp_position_m": list(pose_fields["grasp_position_m"]),
            "angles_deg": list(pose_fields["angles_deg"]),
        }
        if "contact_depth_m" in pose_fields:
            out["contact_depth_m"] = float(pose_fields["contact_depth_m"])
        elif "contact_region" in pose_fields:
            out["contact_region"] = str(pose_fields["contact_region"])
        return out
    return dict(pose_fields)


def solve_grasp_pose_triad(
    *,
    embodiment_spec: EmbodimentSpec | str,
    contact_point_m: Sequence[float] | np.ndarray,
    approach_axis_world: Sequence[float] | np.ndarray,
    closing_axis_world: Sequence[float] | np.ndarray,
    arm: str | None = None,
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    seed_q_rad: Sequence[float] | np.ndarray | None = None,
    T_world_base: np.ndarray | None = None,
    cradle_plane_normal: Sequence[float] | np.ndarray | None = None,
    held_axis_local: Sequence[float] | np.ndarray | None = None,
    object_width_m: float | None = None,
    allow_symmetry: bool = True,
    allow_tilt: bool = True,
) -> dict[str, Any]:
    """World-triad Gram-Schmidt SE(3) bijection + N-DoF IK solver + slanted-cradle coupling (Roadmap §1.2.3)."""
    spec = _resolve_spec(embodiment_spec)
    arm_id = str(arm or spec.arm_ids[0])
    chain = spec.chain(arm_id)
    if chain.end_effector is None:
        raise ValueError(f"chain_has_no_end_effector:{arm_id}")
    ee_spec = chain.end_effector
    tb = ee_spec.tool_basis
    p_contact = _vec3(contact_point_m, "contact_point_m")
    resolved_region, resolved_depth = _resolve_contact_depth(
        ee_spec, contact_region=contact_region, contact_depth_m=contact_depth_m
    )

    seed = (
        np.asarray(chain.home_q_rad, dtype=np.float64)
        if seed_q_rad is None
        else np.asarray(seed_q_rad, dtype=np.float64).reshape(-1)
    )
    if seed.size != chain.dof or not np.isfinite(seed).all():
        raise ValueError(f"invalid_seed_q_rad_for_{arm_id}")

    L_mat = tb.local_basis_matrix()  # [a_local, c_local, a_local x c_local]
    a_local = np.asarray(tb.approach_axis_local, dtype=np.float64)
    cand_rotations: list[tuple[np.ndarray, int, float]] = []
    cradle_axial_incompatible = False

    if cradle_plane_normal is not None:
        n_raw = _vec3(cradle_plane_normal, "cradle_plane_normal")
        n_surf = _normalize(n_raw, "cradle_plane_normal")
        if float(n_surf[2]) < 0.0:
            n_surf = -n_surf
        g_hat = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        tilt_rad = math.acos(float(np.clip(n_surf[2], -1.0, 1.0)))
        if tilt_rad > math.radians(5.0):
            u_slot = _normalize(g_hat - float(np.dot(g_hat, n_surf)) * n_surf, "cradle_slot_axis")
        else:
            c_hint = _vec3(closing_axis_world, "closing_axis_world")
            cross_hint = np.cross(n_surf, c_hint)
            if float(np.linalg.norm(cross_hint)) >= 1e-3:
                u_slot = _normalize(cross_hint, "cradle_slot_axis")
            else:
                x_proj = np.array([1.0, 0.0, 0.0]) - n_surf[0] * n_surf
                u_slot = _normalize(x_proj, "cradle_slot_axis")

        if held_axis_local is not None:
            s_loc = _normalize(_vec3(held_axis_local, "held_axis_local"), "held_axis_local")
            if abs(float(np.dot(s_loc, a_local))) > math.cos(math.radians(25.0)):
                cradle_axial_incompatible = True
                return {
                    "ok": False,
                    "converged": False,
                    "arm": arm_id,
                    "reason": "infeasible_cradle_grasp_requires_side_body_approach",
                    "cradle_axial_grasp_incompatible": True,
                }
            # Construct R_{tcp, obj} with object X = s_loc and object Z opposing TCP approach a_local
            z_obj_loc = -(a_local - float(np.dot(a_local, s_loc)) * s_loc)
            z_obj_loc = _normalize(z_obj_loc, "held_normal_local")
            y_obj_loc = np.cross(z_obj_loc, s_loc)
            R_tcp_obj = np.column_stack([s_loc, y_obj_loc, z_obj_loc])
            for sign_idx, u_dir in enumerate((u_slot, -u_slot)):
                v_dir = np.cross(n_surf, u_dir)
                R_w_obj = np.column_stack([u_dir, v_dir, n_surf])
                R_place = R_w_obj @ R_tcp_obj.T
                cand_rotations.append((R_place, sign_idx, 0.0))
        else:
            a_w_cradle = -n_surf
            c_w_cradle = _normalize(np.cross(a_w_cradle, u_slot), "cradle_closing_axis")
            for sign_idx, c_sign in enumerate((c_w_cradle, -c_w_cradle)):
                W_mat = np.column_stack([a_w_cradle, c_sign, np.cross(a_w_cradle, c_sign)])
                cand_rotations.append((W_mat @ L_mat.T, sign_idx, 0.0))
    else:
        a_raw = _vec3(approach_axis_world, "approach_axis_world")
        a_hat = _normalize(a_raw, "approach_axis_world")
        if chain.dof <= 4 and abs(float(a_hat[2])) < math.cos(math.radians(30.0)):
            return {
                "ok": False,
                "converged": False,
                "arm": arm_id,
                "reason": "infeasible_approach_for_embodiment",
                "detail": "4dof_chain_requires_vertical_approach",
                "feasible_approaches": ["top_down"],
            }
        if closing_axis_world is None:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(float(a_hat[1])) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
            c_raw = ref
        else:
            c_raw = _vec3(closing_axis_world, "closing_axis_world")
        c_proj = c_raw - float(np.dot(a_hat, c_raw)) * a_hat
        if float(np.linalg.norm(c_proj)) < 1e-3:
            raise ValueError("collinear_triad_axes: approach_axis_world and closing_axis_world are nearly collinear")
        c_hat = c_proj / float(np.linalg.norm(c_proj))
        W_nom = np.column_stack([a_hat, c_hat, np.cross(a_hat, c_hat)])
        R_nom = W_nom @ L_mat.T
        q_nom = rotmat_to_quat_wxyz(R_nom)

        has_even_sym = (tb.rotational_symmetry_order == 0) or (
            tb.rotational_symmetry_order >= 2 and tb.rotational_symmetry_order % 2 == 0
        )
        sym_quats = tb.symmetry_quats_local_wxyz() if (allow_symmetry and has_even_sym) else (tb.symmetry_quats_local_wxyz()[0],)
        tilts = (0.0, -15.0, 15.0, -30.0, 30.0) if allow_tilt else (0.0,)
        for t_deg in tilts:
            q_tilt = np.asarray(tb.tilt_quat_local_wxyz(t_deg), dtype=np.float64)
            for s_idx, q_sym in enumerate(sym_quats):
                q_c = quat_multiply_wxyz(quat_multiply_wxyz(q_nom, q_tilt), np.asarray(q_sym, dtype=np.float64))
                cand_rotations.append((quat_wxyz_to_rotmat(q_c), int(s_idx), float(t_deg)))
            # On asymmetric 5-DoF rotary jaws (e.g. SO-101), also score +/- c_hat when allow_symmetry is True
            if allow_symmetry and not has_even_sym and abs(t_deg) < 1e-9:
                W_flip = np.column_stack([a_hat, -c_hat, np.cross(a_hat, -c_hat)])
                cand_rotations.append((W_flip @ L_mat.T, 1, 0.0))

    manifest = _load_manifest_for_spec(spec)
    best_conv: tuple[tuple[float, float], dict[str, Any]] | None = None
    best_any: tuple[float, dict[str, Any]] | None = None

    for R_cand, sym_idx, tilt_deg in cand_rotations:
        q_cand_wxyz = rotmat_to_quat_wxyz(R_cand)
        if ee_spec.ee_id == "so101-rotary-jaw" and object_width_m is not None:
            from ..embodiments.so101 import gripper_cad as cad

            off_tcp = np.asarray(cad.grasp_centre_tcp_offset_m(float(object_width_m)), dtype=np.float64)
            p_tcp_cand = p_contact + R_cand @ off_tcp
        else:
            p_tcp_cand = tb.tcp_position_from_contact_point(
                p_contact, q_cand_wxyz, contact_depth_m=resolved_depth
            )
        T_cand = np.eye(4, dtype=np.float64)
        T_cand[:3, :3] = R_cand
        T_cand[:3, 3] = p_tcp_cand

        ik_sol = _solve_ndof_chain_ik(
            manifest,
            chain,
            T_cand,
            seed,
            T_world_base=T_world_base,
            pos_tol_m=0.003,
            ori_tol_rad=0.06,
            restarts=2 if (sym_idx == 0 and abs(tilt_deg) < 1e-9) else 0,
        )
        T_use = ik_sol["T_achieved_world"] if (chain.dof < 6 and ik_sol["converged"]) else T_cand
        pose_fields = _format_contract_gated_pose_fields(
            spec,
            ee_spec,
            T_use,
            p_contact_world=p_contact,
            contact_region=resolved_region,
            contact_depth_m=resolved_depth,
            object_width_m=object_width_m,
        )
        entry = {
            "ok": bool(ik_sol["converged"]),
            "converged": bool(ik_sol["converged"]),
            "arm": arm_id,
            "q_rad": [round(float(v), 6) for v in ik_sol["q_rad"]],
            "T_world_tcp": T_use.tolist(),
            "R_world_tcp": T_use[:3, :3].tolist(),
            "joint_margin_rad": round(float(ik_sol["joint_margin_rad"]), 5),
            "wrist_travel_rad": round(float(ik_sol["wrist_travel_rad"]), 5),
            "symmetry_twin_used": bool(sym_idx > 0),
            "selected_symmetry_index": int(sym_idx),
            "tilt_applied_deg": round(float(tilt_deg), 3),
            "position_error_m": round(float(ik_sol["position_error_m"]), 6),
            "orientation_error_rad": round(float(ik_sol["orientation_error_rad"]), 6),
            "cradle_axial_grasp_incompatible": cradle_axial_incompatible,
            "pose": pose_fields,
            **pose_fields,
        }
        err_total = float(ik_sol["position_error_m"]) + 0.25 * float(ik_sol["orientation_error_rad"])
        if best_any is None or err_total < best_any[0]:
            best_any = (err_total, entry)
        if ik_sol["converged"]:
            cost = (
                abs(float(tilt_deg)),
                float(ik_sol["wrist_travel_rad"]) + (0.03 if sym_idx > 0 else 0.0),
            )
            if best_conv is None or cost < best_conv[0]:
                best_conv = (cost, entry)
            if abs(tilt_deg) < 1e-9 and sym_idx == 0 and float(ik_sol["wrist_travel_rad"]) < 0.40:
                break

    if best_conv is not None:
        return best_conv[1]
    assert best_any is not None
    failed = dict(best_any[1], ok=False, converged=False)
    if chain.dof < 6 and failed["orientation_error_rad"] > math.radians(30.0):
        failed["reason"] = "infeasible_approach_for_embodiment"
        failed["feasible_approaches"] = ["top_down"] if chain.dof <= 4 else ["top_down", "radial_side"]
    else:
        failed["reason"] = "ik_unreachable"
    return failed


def compute_in_hand_rigid_offset(
    *,
    p_obj_pre_m: Sequence[float] | np.ndarray,
    p_contact_pre_m: Sequence[float] | np.ndarray,
    T_world_tcp_closed: Sequence[Sequence[float]] | np.ndarray,
    embodiment_spec: EmbodimentSpec | str,
    arm: str | None = None,
    measured_aperture_m: float | None = None,
    object_points_world_m: Sequence[Sequence[float]] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute post-closure TCP-local rigid lever arm ``r_local_m`` & ``held_points_local_m`` (Roadmap §1.2.2)."""
    spec = _resolve_spec(embodiment_spec)
    arm_id = str(arm or spec.arm_ids[0])
    chain = spec.chain(arm_id)
    if chain.end_effector is None:
        raise ValueError(f"chain_has_no_end_effector:{arm_id}")
    ee_spec = chain.end_effector
    tb = ee_spec.tool_basis

    p_obj_pre = _vec3(p_obj_pre_m, "p_obj_pre_m")
    p_con_pre = _vec3(p_contact_pre_m, "p_contact_pre_m")
    T_c = np.asarray(T_world_tcp_closed, dtype=np.float64).reshape(4, 4)
    R_c = T_c[:3, :3]
    p_c = T_c[:3, 3]
    c_local = np.asarray(tb.closing_axis_local, dtype=np.float64)
    a_local = np.asarray(tb.approach_axis_local, dtype=np.float64)
    u_c = R_c @ c_local

    # Jaw-closure shift compensation s_jaw in TCP-local coordinates
    if ee_spec.grasp_reference_mode == "asymmetric_fixed_jaw":
        w_meas = float(measured_aperture_m if measured_aperture_m is not None else 0.020)
        if ee_spec.ee_id == "so101-rotary-jaw":
            from ..embodiments.so101 import gripper_cad as cad

            # grasp_centre_tcp_offset_m returns (p_tcp - p_anchor) in TCP coordinates; negate for (p_anchor - p_tcp)
            s_jaw_local = -np.asarray(cad.grasp_centre_tcp_offset_m(max(0.0, w_meas)), dtype=np.float64)
        else:
            d_fix = float((ee_spec.jaw_grasp_cad or {}).get("fixed_face_x_m", 0.0))
            # Moving jaw closes toward fixed jaw (-c_local when c_local points into the gap)
            s_jaw_local = (0.5 * w_meas - d_fix) * c_local
    else:
        s_jaw_local = float(tb.grasp_point_offset_m) * a_local

    p_anchor = p_c + R_c @ s_jaw_local
    sweep_shift = u_c * float(np.dot(u_c, p_anchor - p_con_pre))
    p_obj_closed = p_obj_pre + sweep_shift
    r_local = R_c.T @ (p_obj_closed - p_c)

    held_pts_local: list[list[float]] | None = None
    if object_points_world_m is not None:
        pts_w = np.asarray(object_points_world_m, dtype=np.float64)
        if pts_w.ndim == 1 and pts_w.size == 3:
            pts_w = pts_w.reshape(1, 3)
        if pts_w.ndim == 2 and pts_w.shape[1] == 3 and len(pts_w) > 0:
            pts_closed = pts_w + sweep_shift[None, :]
            q_loc = (pts_closed - p_c[None, :]) @ R_c
            held_pts_local = [[float(v) for v in row] for row in q_loc]

    return {
        "arm": arm_id,
        "r_local_m": [float(v) for v in r_local],
        "p_obj_closed_world_m": [float(v) for v in p_obj_closed],
        "p_anchor_world_m": [float(v) for v in p_anchor],
        "jaw_closure_shift_local_m": [float(v) for v in s_jaw_local],
        "jaw_sweep_shift_world_m": [float(v) for v in sweep_shift],
        "held_points_local_m": held_pts_local,
    }


def solve_coupled_offset_place_ik(
    *,
    embodiment_spec: EmbodimentSpec | str,
    target_point_m: Sequence[float] | np.ndarray,
    surface_normal_world: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
    nominal_rot_world_tcp: Sequence[Sequence[float]] | Sequence[float] | np.ndarray,
    r_local_m: Sequence[float] | np.ndarray,
    held_points_local_m: Sequence[Sequence[float]] | np.ndarray | None = None,
    release_clearance_m: float = 0.005,
    preserve_held_yaw: bool = True,
    held_symmetry_axis_world: Sequence[float] | np.ndarray | None = None,
    held_symmetry_order: int = 0,
    seed_q_rad: Sequence[float] | np.ndarray | None = None,
    T_world_base: np.ndarray | None = None,
    arm: str | None = None,
    allow_tilt: bool = False,
    object_width_m: float | None = None,
) -> dict[str, Any]:
    """Coupled ``(sym_idx, tilt)`` SE(3) rigid-offset placement IK with ``q_10`` bottom & surface normal (Roadmap §1.2.2).

    Evaluates ``p_tcp(R_cand) = p_t - (I - n n^T)(R_cand r_local) + (c_n - q_10({n^T R_cand q_i})) n``
    INSIDE the candidate orientation loop so 180-deg wrist-symmetry twins NEVER suffer the ``2||r_perp|| ~ 88 mm``
    pre-subtraction error.
    """
    spec = _resolve_spec(embodiment_spec)
    arm_id = str(arm or spec.arm_ids[0])
    chain = spec.chain(arm_id)
    if chain.end_effector is None:
        raise ValueError(f"chain_has_no_end_effector:{arm_id}")
    ee_spec = chain.end_effector
    tb = ee_spec.tool_basis

    p_t = _vec3(target_point_m, "target_point_m")
    n_hat = _normalize(_vec3(surface_normal_world, "surface_normal_world"), "surface_normal_world")
    r_local = _vec3(r_local_m, "r_local_m")
    c_n = max(0.0, float(release_clearance_m))

    rot_arr = np.asarray(nominal_rot_world_tcp, dtype=np.float64)
    if rot_arr.shape == (3, 3):
        R_nom = rot_arr
        q_nom = rotmat_to_quat_wxyz(R_nom)
    elif rot_arr.size == 4:
        # Accept xyzw quaternion convenience input
        xyzw = rot_arr.reshape(4)
        q_nom = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
        q_nom = q_nom / float(np.linalg.norm(q_nom))
        R_nom = quat_wxyz_to_rotmat(q_nom)
    else:
        raise ValueError("invalid_nominal_rot_world_tcp")

    q_pts_local: np.ndarray | None = None
    if held_points_local_m is not None:
        pts_arr = np.asarray(held_points_local_m, dtype=np.float64)
        if pts_arr.ndim == 1 and pts_arr.size == 3:
            pts_arr = pts_arr.reshape(1, 3)
        if pts_arr.ndim == 2 and pts_arr.shape[1] == 3 and len(pts_arr) > 0:
            q_pts_local = pts_arr

    seed = (
        np.asarray(chain.home_q_rad, dtype=np.float64)
        if seed_q_rad is None
        else np.asarray(seed_q_rad, dtype=np.float64).reshape(-1)
    )
    if seed.size != chain.dof or not np.isfinite(seed).all():
        raise ValueError(f"invalid_seed_q_rad_for_{arm_id}")

    # Group-theoretic 180-deg symmetry gate: C_n contains pi iff n == 0 or even n >= 2, AND |s_hat . a_w| >= cos(15 deg)
    ee_even_sym = (tb.rotational_symmetry_order == 0) or (
        tb.rotational_symmetry_order >= 2 and tb.rotational_symmetry_order % 2 == 0
    )
    n_sym = int(held_symmetry_order)
    obj_even_sym = (n_sym == 0) or (n_sym >= 2 and n_sym % 2 == 0)
    a_w = R_nom @ np.asarray(tb.approach_axis_local, dtype=np.float64)
    s_hat = (
        _normalize(_vec3(held_symmetry_axis_world, "held_symmetry_axis_world"), "held_symmetry_axis_world")
        if held_symmetry_axis_world is not None
        else n_hat
    )
    axis_aligned = abs(float(np.dot(s_hat, a_w))) >= math.cos(math.radians(15.0)) - 1e-9
    allow_place_sym = bool(ee_even_sym and obj_even_sym and axis_aligned and (not preserve_held_yaw))

    all_sym_quats = tb.symmetry_quats_local_wxyz()
    if allow_place_sym and len(all_sym_quats) >= 2:
        # Evaluate 0 deg and 180 deg twins (for order == 0 w/ 8 samples, index 4 is pi)
        pi_idx = len(all_sym_quats) // 2
        sym_candidates: list[tuple[int, np.ndarray]] = [
            (0, np.asarray(all_sym_quats[0], dtype=np.float64)),
            (1, np.asarray(all_sym_quats[pi_idx], dtype=np.float64)),
        ]
    else:
        sym_candidates = [(0, np.asarray(all_sym_quats[0], dtype=np.float64))]

    tilts = (0.0, -15.0, 15.0, -30.0, 30.0) if allow_tilt else (0.0,)
    P_tangent = np.eye(3, dtype=np.float64) - np.outer(n_hat, n_hat)
    manifest = _load_manifest_for_spec(spec)

    best_conv: tuple[tuple[float, float], dict[str, Any]] | None = None
    best_any: tuple[float, dict[str, Any]] | None = None
    evaluated_candidates: list[dict[str, Any]] = []

    for tilt_deg in tilts:
        q_tilt = np.asarray(tb.tilt_quat_local_wxyz(tilt_deg), dtype=np.float64)
        for sym_idx, q_sym in sym_candidates:
            q_cand = quat_multiply_wxyz(quat_multiply_wxyz(q_nom, q_tilt), q_sym)
            R_cand = quat_wxyz_to_rotmat(q_cand)

            # Coupled p_tcp(R_cand) computed INSIDE (sym_idx, tilt) loop BEFORE IK!
            r_world = R_cand @ r_local
            if q_pts_local is not None:
                projs = (q_pts_local @ R_cand.T) @ n_hat
                q_10 = float(np.percentile(projs, 10.0))
            else:
                q_10 = float(np.dot(n_hat, r_world))
            p_tcp_cand = p_t - (P_tangent @ r_world) + (c_n - q_10) * n_hat

            T_cand = np.eye(4, dtype=np.float64)
            T_cand[:3, :3] = R_cand
            T_cand[:3, 3] = p_tcp_cand

            ik_sol = _solve_ndof_chain_ik(
                manifest,
                chain,
                T_cand,
                seed,
                T_world_base=T_world_base,
                pos_tol_m=0.002,
                ori_tol_rad=0.05,
                restarts=3 if (sym_idx == 0 and abs(tilt_deg) < 1e-9) else 1,
            )
            # On underactuated <6-DoF chains (e.g. 5-DoF SO-101), R_ach projects onto the feasible submanifold;
            # 2 fast fixed-point updates recouple p_tcp(R_ach) so (R_ach - R_cand) @ r_local vanishes (< 0.1 mm)!
            if chain.dof < 6 and ik_sol["converged"]:
                q_fp = np.asarray(ik_sol["q_rad"], dtype=np.float64)
                for _ in range(2):
                    R_fp = ik_sol["T_achieved_world"][:3, :3]
                    r_w_fp = R_fp @ r_local
                    if q_pts_local is not None:
                        q10_fp = float(np.percentile((q_pts_local @ R_fp.T) @ n_hat, 10.0))
                    else:
                        q10_fp = float(np.dot(n_hat, r_w_fp))
                    T_fp = np.eye(4, dtype=np.float64)
                    T_fp[:3, :3] = R_fp
                    T_fp[:3, 3] = p_t - (P_tangent @ r_w_fp) + (c_n - q10_fp) * n_hat
                    ik_sol_fp = _solve_ndof_chain_ik(
                        manifest,
                        chain,
                        T_fp,
                        q_fp,
                        T_world_base=T_world_base,
                        pos_tol_m=0.001,
                        ori_tol_rad=0.05,
                        restarts=0,
                    )
                    if ik_sol_fp["converged"]:
                        ik_sol = ik_sol_fp
                        T_cand = T_fp
                        q_fp = np.asarray(ik_sol["q_rad"], dtype=np.float64)
                ik_sol["wrist_travel_rad"] = float(np.max(np.abs(np.asarray(ik_sol["q_rad"], dtype=np.float64) - seed)))

            T_ach = ik_sol["T_achieved_world"]
            R_ach = T_ach[:3, :3]
            p_ach = T_ach[:3, 3]
            p_obj_placed = p_ach + R_ach @ r_local
            tangent_err = float(np.linalg.norm(P_tangent @ (p_obj_placed - p_t)))
            if q_pts_local is not None:
                ach_projs = ((p_ach[None, :] + (q_pts_local @ R_ach.T)) - p_t[None, :]) @ n_hat
                bottom_clearance = float(np.percentile(ach_projs, 10.0))
            else:
                bottom_clearance = float(np.dot(p_obj_placed - p_t, n_hat))

            T_emit = T_ach if (chain.dof < 6 and ik_sol["converged"]) else T_cand
            R_emit = T_emit[:3, :3]
            p_emit = T_emit[:3, 3]
            p_obj_emit = p_emit + R_emit @ r_local
            emit_tangent_err = float(np.linalg.norm(P_tangent @ (p_obj_emit - p_t)))
            if q_pts_local is not None:
                emit_projs = ((p_emit[None, :] + (q_pts_local @ R_emit.T)) - p_t[None, :]) @ n_hat
                emit_q10_clearance = float(np.percentile(emit_projs, 10.0))
            else:
                emit_q10_clearance = float(np.dot(p_obj_emit - p_t, n_hat))
            pose_fields = _format_contract_gated_pose_fields(
                spec,
                ee_spec,
                T_emit,
                object_width_m=object_width_m,
            )
            entry = {
                "ok": bool(ik_sol["converged"]),
                "converged": bool(ik_sol["converged"]),
                "arm": arm_id,
                "q_rad": [round(float(v), 6) for v in ik_sol["q_rad"]],
                "p_tcp_world_m": [round(float(v), 6) for v in T_emit[:3, 3]],
                "R_world_tcp": T_emit[:3, :3].tolist(),
                "placed_object_center_world_m": [round(float(v), 6) for v in p_obj_placed],
                "placed_bottom_clearance_m": round(bottom_clearance, 6),
                "tangent_alignment_error_m": round(tangent_err, 6),
                "allow_place_symmetry": allow_place_sym,
                "selected_symmetry_index": int(sym_idx),
                "symmetry_twin_used": bool(sym_idx > 0),
                "selected_tilt_deg": round(float(tilt_deg), 3),
                "wrist_travel_rad": round(float(ik_sol["wrist_travel_rad"]), 5),
                "joint_margin_rad": round(float(ik_sol["joint_margin_rad"]), 5),
                "position_error_m": round(float(ik_sol["position_error_m"]), 6),
                "orientation_error_rad": round(float(ik_sol["orientation_error_rad"]), 6),
                "pose": pose_fields,
                **pose_fields,
            }
            evaluated_candidates.append(
                {
                    "sym_idx": int(sym_idx),
                    "tilt_deg": round(float(tilt_deg), 3),
                    "ok": bool(ik_sol["converged"]),
                    "converged": bool(ik_sol["converged"]),
                    "p_tcp_world_m": entry["p_tcp_world_m"],
                    "R_world_tcp": entry["R_world_tcp"],
                    "tangent_error_m": round(emit_tangent_err, 6),
                    "q10_clearance_m": round(emit_q10_clearance, 6),
                    "achieved_tangent_error_m": round(tangent_err, 6),
                    "achieved_q10_clearance_m": round(bottom_clearance, 6),
                }
            )
            err_score = float(ik_sol["position_error_m"]) + 0.25 * float(ik_sol["orientation_error_rad"])
            if best_any is None or err_score < best_any[0]:
                best_any = (err_score, entry)
            if ik_sol["converged"]:
                cost = (
                    abs(float(tilt_deg)),
                    float(ik_sol["wrist_travel_rad"]) + (0.03 if sym_idx > 0 else 0.0),
                )
                if best_conv is None or cost < best_conv[0]:
                    best_conv = (cost, entry)

    if best_conv is not None:
        return dict(best_conv[1], candidates=evaluated_candidates)
    assert best_any is not None
    return dict(best_any[1], ok=False, converged=False, reason="ik_unreachable", candidates=evaluated_candidates)


def wrist_look_at_objective_loss(
    T_world_camera: np.ndarray,
    target_point_m: Sequence[float] | np.ndarray,
    *,
    standoff_m: float = 0.18,
    q_rad: Sequence[float] | np.ndarray | None = None,
    q_seed_rad: Sequence[float] | np.ndarray | None = None,
    T_world_base: np.ndarray | None = None,
    w_a: float = 10.0,
    w_rho: float = 25.0,
    w_psi: float = 0.25,
    w_q: float = 0.02,
) -> tuple[float, dict[str, Any]]:
    """Monotone, singularity-free optical-axis objective ``w_a(1 - z_c . d_hat) + ...`` (Roadmap §1.2.4, Astra A-2)."""
    T_wc = np.asarray(T_world_camera, dtype=np.float64).reshape(4, 4)
    p_star = _vec3(target_point_m, "target_point_m")
    x_c = T_wc[:3, 0]
    y_c = T_wc[:3, 1]
    z_c = T_wc[:3, 2]
    p_c = T_wc[:3, 3]

    diff = p_star - p_c
    dist = float(np.linalg.norm(diff))
    if dist < 1e-9:
        d_hat = z_c.copy()
    else:
        d_hat = diff / dist

    z_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    nadir_mode = abs(float(np.dot(d_hat, z_w))) > 0.98
    if not nadir_mode:
        u_ref = z_w
    else:
        T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
        u_ref = _normalize(T_wb[:3, 0], "x_base")

    cos_align = float(np.clip(np.dot(z_c, d_hat), -1.0, 1.0))
    loss_align = float(w_a) * (1.0 - cos_align)
    loss_rho = float(w_rho) * ((dist - float(standoff_m)) ** 2)
    loss_psi = float(w_psi) * (float(np.dot(x_c, u_ref)) ** 2)
    # Upright preference (0 deg over +/-180 deg image roll): -y_c . u_ref equals -y_c . u_img (y_c is orthogonal to
    # z_c), so the term is smooth everywhere and fades with the image-plane projection of u_ref instead of normalising
    # a vanishing vector when z_c is (anti)parallel to u_ref (which made the loss discontinuous there).
    loss_psi += 0.5 * float(w_psi) * (1.0 + float(np.dot(y_c, u_ref)))
    # Image roll angle psi relative to u_ref projected onto the image plane (reported only)
    u_img = u_ref - float(np.dot(u_ref, z_c)) * z_c
    u_img_norm = float(np.linalg.norm(u_img))
    if u_img_norm > 1e-6:
        u_img = u_img / u_img_norm
        roll_rad = math.atan2(float(np.dot(x_c, u_img)), float(np.dot(-y_c, u_img)))
    else:
        roll_rad = 0.0
    loss_q = 0.0
    if q_rad is not None and q_seed_rad is not None:
        dq = np.asarray(q_rad, dtype=np.float64) - np.asarray(q_seed_rad, dtype=np.float64)
        loss_q = float(w_q) * float(np.dot(dq, dq))

    total = loss_align + loss_rho + loss_psi + loss_q

    meta = {
        "optical_axis_cos": cos_align,
        "optical_axis_error_deg": math.degrees(math.acos(cos_align)),
        "standoff_achieved_m": dist,
        "nadir_up_ref_used": nadir_mode,
        "image_roll_deg": math.degrees(roll_rad),
    }
    return total, meta


def _resolve_default_camera_parent_link(spec: EmbodimentSpec, manifest: dict[str, Any], arm_id: str) -> str:
    link_names = {str(j["child"]) for j in manifest["joints"]} | {str(manifest["base_link"])}
    if spec.robot_model_id == "libero-franka-panda" and "panda_hand" in link_names:
        return "panda_hand"
    if spec.robot_model_id == "so101" and "gripper_link" in link_names:
        return "gripper_link"
    chain = spec.chain(arm_id)
    if chain.end_effector is not None:
        return chain.end_effector.tool_basis.tcp_link
    return str(manifest["joints"][-1]["child"])


def solve_wrist_look_at_pose(
    *,
    embodiment_spec: EmbodimentSpec | str,
    target_point_m: Sequence[float] | np.ndarray,
    T_link_camera: Sequence[Sequence[float]] | Mapping[str, Any] | np.ndarray,
    standoff_m: float = 0.18,
    seed_q_rad: Sequence[float] | np.ndarray | None = None,
    T_world_base: np.ndarray | None = None,
    arm: str | None = None,
    camera_parent_link: str | None = None,
) -> dict[str, Any]:
    """Monotone ``1 - z_c . d_hat`` 4/5/6/7-DoF active wrist optical-zoom solver (Roadmap §1.2.4, Astra A-2)."""
    spec = _resolve_spec(embodiment_spec)
    arm_id = str(arm or spec.arm_ids[0])
    chain = spec.chain(arm_id)
    if chain.end_effector is None:
        raise ValueError(f"chain_has_no_end_effector:{arm_id}")
    ee_spec = chain.end_effector
    tb = ee_spec.tool_basis
    p_star = _vec3(target_point_m, "target_point_m")
    rho = max(0.05, float(standoff_m))

    explicit_link = camera_parent_link
    if isinstance(T_link_camera, Mapping):
        if explicit_link is None and isinstance(T_link_camera.get("link_name"), str):
            explicit_link = str(T_link_camera["link_name"])
        T_lc = np.asarray(T_link_camera["T_link_camera"], dtype=np.float64).reshape(4, 4)
    else:
        T_lc = np.asarray(T_link_camera, dtype=np.float64).reshape(4, 4)

    manifest = _load_manifest_for_spec(spec)
    cam_link = explicit_link or _resolve_default_camera_parent_link(spec, manifest, arm_id)
    if cam_link not in {str(j["child"]) for j in manifest["joints"]} | {str(manifest["base_link"])}:
        raise ValueError(f"camera_parent_link_not_in_robot_model:{cam_link}")
    T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
    T_bw = se3_inverse(T_wb)

    seed = (
        np.asarray(chain.home_q_rad, dtype=np.float64)
        if seed_q_rad is None
        else np.asarray(seed_q_rad, dtype=np.float64).reshape(-1)
    )
    if seed.size != chain.dof or not np.isfinite(seed).all():
        raise ValueError(f"invalid_seed_q_rad_for_{arm_id}")

    margin = float(chain.joint_limit_margin_rad)
    bounds: list[tuple[float, float]] = []
    for i in range(chain.dof):
        lo = float(chain.joint_lower_rad[i])
        hi = float(chain.joint_upper_rad[i])
        bounds.append((lo + margin, hi - margin) if (hi - lo > 2.0 * margin + 1e-4) else (lo, hi))
    lo_vec = np.array([b[0] for b in bounds], dtype=np.float64)
    hi_vec = np.array([b[1] for b in bounds], dtype=np.float64)

    def _eval_q(q_vec: np.ndarray) -> tuple[float, dict[str, Any], dict[str, np.ndarray]]:
        poses = _fk_all_links_world(manifest, chain, q_vec, T_world_base=T_wb)
        T_wc = poses[cam_link] @ T_lc
        loss_val, meta = wrist_look_at_objective_loss(
            T_wc,
            p_star,
            standoff_m=rho,
            q_rad=q_vec,
            q_seed_rad=seed,
            T_world_base=T_wb,
        )
        return loss_val, meta, poses

    def _objective(q_vec: np.ndarray) -> float:
        return _eval_q(q_vec)[0]

    # Multi-start seeds including antipodal symmetry-breakers so exact 180-deg z_c == -d_hat never stalls!
    p_star_base = (T_bw @ np.array([*p_star, 1.0], dtype=np.float64))[:3]
    pan_angle = math.atan2(float(p_star_base[1]), float(p_star_base[0]))
    seed_clamped = np.clip(seed, lo_vec, hi_vec)
    home_clamped = np.clip(np.asarray(chain.home_q_rad, dtype=np.float64), lo_vec, hi_vec)
    pan_seed = home_clamped.copy()
    pan_seed[0] = float(np.clip(pan_angle, lo_vec[0], hi_vec[0]))

    perturb_a = seed_clamped.copy()
    perturb_b = pan_seed.copy()
    for idx in range(max(0, chain.dof - 3), chain.dof):
        step = 0.35 if (idx % 2 == 0) else -0.35
        perturb_a[idx] = float(np.clip(perturb_a[idx] + step, lo_vec[idx], hi_vec[idx]))
        perturb_b[idx] = float(np.clip(perturb_b[idx] - step, lo_vec[idx], hi_vec[idx]))

    starts = [seed_clamped, pan_seed, perturb_a, perturb_b, home_clamped]
    best_q = seed_clamped
    best_loss = math.inf
    best_meta: dict[str, Any] = {}
    best_poses: dict[str, np.ndarray] = {}

    for q_init in starts:
        opt = minimize(
            _objective,
            q_init,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 90, "ftol": 1e-8},
        )
        q_cand = _select_nearest_branch(chain, np.asarray(opt.x, dtype=np.float64), seed, margin=margin)
        loss_val, meta, poses = _eval_q(q_cand)
        if loss_val < best_loss:
            best_loss = loss_val
            best_q = q_cand
            best_meta = meta
            best_poses = poses
        if meta["optical_axis_error_deg"] <= 1.0 and abs(meta["standoff_achieved_m"] - rho) <= 0.015:
            break

    T_tcp = best_poses[tb.tcp_link]
    T_wc = best_poses[cam_link] @ T_lc
    # Optional Coal self-collision screen of the seed -> solution sweep; None (unchecked) when it cannot run here.
    collision_free: bool | None = None
    try:
        from ..model.universal_pinocchio import get_universal_pinocchio_model

        pin_mod = get_universal_pinocchio_model(spec)
        col_res = pin_mod.check_swept_path_collision(
            arm_id, [seed.tolist(), best_q.tolist()], T_world_base=T_wb, max_step_rad=0.25
        )
        collision_free = not bool(col_res.get("collision", False))
    except Exception:
        collision_free = None

    align_ok = float(best_meta["optical_axis_error_deg"]) <= LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG
    standoff_ok = abs(float(best_meta["standoff_achieved_m"]) - rho) <= LOOK_AT_MAX_STANDOFF_ERROR_M
    converged = bool(align_ok and standoff_ok and collision_free is not False)

    margins = [
        min(float(best_q[i] - chain.joint_lower_rad[i]), float(chain.joint_upper_rad[i] - best_q[i]))
        for i in range(chain.dof)
    ]
    pose_fields = _format_contract_gated_pose_fields(spec, ee_spec, T_tcp)
    move_stage: dict[str, Any] = {
        "id": "look_at_move",
        "kind": "move",
        "arm": arm_id,
        **_stage_pose_fields(pose_fields),
    }
    observe_stage: dict[str, Any] = {
        "id": "look_at_observe",
        "kind": "observe",
        "reason": "wrist_zoom",
    }
    return {
        "ok": converged,
        "converged": converged,
        "collision_free": collision_free,
        "arm": arm_id,
        "camera_parent_link": cam_link,
        "q_rad": [round(float(v), 6) for v in best_q],
        "T_world_tcp": T_tcp.tolist(),
        "T_world_camera": T_wc.tolist(),
        "camera_position_m": [round(float(v), 5) for v in T_wc[:3, 3]],
        "optical_axis_world": [round(float(v), 5) for v in T_wc[:3, 2]],
        "optical_axis_error_deg": round(float(best_meta["optical_axis_error_deg"]), 4),
        "standoff_requested_m": round(rho, 4),
        "standoff_achieved_m": round(float(best_meta["standoff_achieved_m"]), 4),
        # The acceptance bounds behind ok/converged (deg, m), so a refused view states what it was measured against.
        "tolerances": {"optical_axis_deg": LOOK_AT_MAX_OPTICAL_AXIS_ERROR_DEG, "standoff_m": LOOK_AT_MAX_STANDOFF_ERROR_M},
        "image_roll_deg": round(float(best_meta["image_roll_deg"]), 3),
        "nadir_up_ref_used": bool(best_meta["nadir_up_ref_used"]),
        "objective_loss": round(float(best_loss), 6),
        "joint_margin_rad": round(float(min(margins)) if margins else 0.0, 5),
        "wrist_travel_rad": round(float(np.max(np.abs(best_q - seed))), 5),
        "pose": pose_fields,
        "stages": [move_stage, observe_stage],
        **pose_fields,
    }


def resolve_compliance_preset(
    preset_name: str,
    *,
    delta_pos_m: Sequence[float] | np.ndarray | None = None,
    support_normal_world: Sequence[float] | np.ndarray | None = None,
    ee_approach_world: Sequence[float] | np.ndarray | None = None,
    max_position_tolerance_m: float | None = None,
) -> TaskComplianceSpec:
    """Resolve intent-level ``compliance_preset`` into ``TaskComplianceSpec`` (Roadmap §1.2.3).

    Strictly uses ``-n`` support normal (falling back to ``ee_approach_world``) on ``touchdown`` and
    ``insert_seat`` — NEVER diagonal ``delta_pos_m / ||delta_pos_m||``.
    """
    if not isinstance(preset_name, str) or not preset_name.strip():
        raise ValueError("invalid_compliance_preset_name")
    name = preset_name.strip().lower()

    def _clamp_lat(val: float) -> float:
        if max_position_tolerance_m is not None and math.isfinite(float(max_position_tolerance_m)):
            return max(1e-4, min(float(val), float(max_position_tolerance_m)))
        return float(val)

    if name in ("none", "free_space"):
        return TaskComplianceSpec(mode="free_space")

    if name in ("touchdown", "insert_seat"):
        if support_normal_world is not None:
            n_hat = _normalize(_vec3(support_normal_world, "support_normal_world"), "support_normal_world")
            d_c = -n_hat
        elif ee_approach_world is not None:
            d_c = _normalize(_vec3(ee_approach_world, "ee_approach_world"), "ee_approach_world")
        else:
            raise ValueError(
                f"ambiguous_compliance_direction: {name} requires support_normal_world or ee_approach_world"
            )
        d_tup = (float(d_c[0]), float(d_c[1]), float(d_c[2]))
        if name == "touchdown":
            return TaskComplianceSpec(
                mode="directional_contact",
                contact_direction_world=d_tup,
                max_overshoot_past_nominal_m=0.015,
                max_early_shortfall_m=0.045,
                lateral_tolerance_m=_clamp_lat(0.015),
                impedance_overdrive_m=0.020,
                task_stiffness_scale=(0.35, 1.0, 1.0, 1.0, 1.0, 1.0),
                retain_contact_preload_on_hold=True,
                max_preload_hold_m=0.012,
            )
        return TaskComplianceSpec(
            mode="directional_contact",
            contact_direction_world=d_tup,
            max_overshoot_past_nominal_m=0.035,
            max_early_shortfall_m=0.060,
            lateral_tolerance_m=_clamp_lat(0.008),
            impedance_overdrive_m=0.025,
            task_stiffness_scale=(0.45, 0.75, 0.75, 0.85, 0.85, 1.0),
            retain_contact_preload_on_hold=True,
            max_preload_hold_m=0.015,
        )

    if name == "push_planar":
        n_hat = (
            _normalize(_vec3(support_normal_world, "support_normal_world"), "support_normal_world")
            if support_normal_world is not None
            else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        )
        t_proj: np.ndarray | None = None
        if delta_pos_m is not None:
            dp = _vec3(delta_pos_m, "delta_pos_m")
            cand = dp - float(np.dot(dp, n_hat)) * n_hat
            if float(np.linalg.norm(cand)) >= 1e-4:
                t_proj = cand / float(np.linalg.norm(cand))
        if t_proj is None and ee_approach_world is not None:
            aw = _vec3(ee_approach_world, "ee_approach_world")
            cand = aw - float(np.dot(aw, n_hat)) * n_hat
            if float(np.linalg.norm(cand)) >= 1e-4:
                t_proj = cand / float(np.linalg.norm(cand))
        if t_proj is None:
            raise ValueError("ambiguous_compliance_direction: push_planar requires non-normal delta_pos_m")
        return TaskComplianceSpec(
            mode="compliant_push",
            contact_direction_world=(float(t_proj[0]), float(t_proj[1]), float(t_proj[2])),
            max_overshoot_past_nominal_m=0.015,
            max_early_shortfall_m=0.080,
            lateral_tolerance_m=_clamp_lat(0.020),
            impedance_overdrive_m=0.020,
            task_stiffness_scale=(0.65, 1.0, 0.35, 1.0, 1.0, 1.0),
            retain_contact_preload_on_hold=True,
            max_preload_hold_m=0.012,
        )

    if name == "slide_hinge":
        if delta_pos_m is not None and float(np.linalg.norm(_vec3(delta_pos_m, "delta_pos_m"))) >= 1e-4:
            t0 = _normalize(_vec3(delta_pos_m, "delta_pos_m"), "delta_pos_m")
        elif support_normal_world is not None:
            t0 = _normalize(_vec3(support_normal_world, "support_normal_world"), "support_normal_world")
        elif ee_approach_world is not None:
            t0 = -_normalize(_vec3(ee_approach_world, "ee_approach_world"), "ee_approach_world")
        else:
            raise ValueError(
                "ambiguous_compliance_direction: slide_hinge requires delta_pos_m, support_normal_world, or ee_approach_world"
            )
        return TaskComplianceSpec(
            mode="articulated_arc",
            contact_direction_world=(float(t0[0]), float(t0[1]), float(t0[2])),
            max_overshoot_past_nominal_m=0.020,
            max_early_shortfall_m=0.100,
            lateral_tolerance_m=_clamp_lat(0.035),
            impedance_overdrive_m=0.015,
            task_stiffness_scale=(0.80, 0.25, 0.25, 0.35, 0.35, 0.60),
            retain_contact_preload_on_hold=True,
            max_preload_hold_m=0.010,
        )

    raise ValueError(f"unknown_compliance_preset:{preset_name}")


def plan_interaction_waypoints_stages(
    *,
    embodiment_spec: EmbodimentSpec | str,
    interaction_kind: str = "linear_push",
    start_point_m: Sequence[float] | np.ndarray,
    direction_world: Sequence[float] | np.ndarray | None = None,
    end_point_m: Sequence[float] | np.ndarray | None = None,
    stroke_m: float = 0.12,
    support_normal_world: Sequence[float] | np.ndarray = (0.0, 0.0, 1.0),
    hinge_axis_world: Sequence[float] | np.ndarray | None = None,
    hinge_pivot_m: Sequence[float] | np.ndarray | None = None,
    arc_angle_rad: float | None = None,
    approach_axis_world: Sequence[float] | np.ndarray | None = None,
    closing_axis_world: Sequence[float] | np.ndarray | None = None,
    controller_capabilities: ControllerCapabilities | None = None,
    implemented_stage_fields: Sequence[str] | frozenset[str] | set[str] | None = None,
    supports_variable_stiffness: bool | None = None,
    arm: str | None = None,
    seed_q_rad: Sequence[float] | np.ndarray | None = None,
    T_world_base: np.ndarray | None = None,
    grasp_handle: bool = False,
    max_guarded_substeps: int = 6,
) -> dict[str, Any]:
    """Synthesize IK-screened compliant interaction stages across OSC_POSE & position-controlled arms (§1.2.3)."""
    spec = _resolve_spec(embodiment_spec)
    arm_id = str(arm or spec.arm_ids[0])
    p_start = _vec3(start_point_m, "start_point_m")
    n_surf = _normalize(_vec3(support_normal_world, "support_normal_world"), "support_normal_world")

    kind = str(interaction_kind).strip().lower()
    preset_map = {
        "linear_push": "push_planar",
        "planar_push": "push_planar",
        "push_planar": "push_planar",
        "linear_pull": "slide_hinge",
        "prismatic_pull": "slide_hinge",
        "prismatic_push": "slide_hinge",
        "hinge_arc": "slide_hinge",
        "articulated_arc": "slide_hinge",
        "revolute_arc": "slide_hinge",
        "slide_hinge": "slide_hinge",
        "touchdown": "touchdown",
        "insert_seat": "insert_seat",
    }
    if kind not in preset_map:
        raise ValueError(f"unknown_interaction_kind:{interaction_kind}")
    preset_name = preset_map[kind]

    h_axis: np.ndarray | None = (
        _normalize(_vec3(hinge_axis_world, "hinge_axis_world"), "hinge_axis_world")
        if hinge_axis_world is not None
        else None
    )
    pivot: np.ndarray | None = _vec3(hinge_pivot_m, "hinge_pivot_m") if hinge_pivot_m is not None else None
    if arc_angle_rad is not None and not math.isfinite(float(arc_angle_rad)):
        raise ValueError("invalid_arc_angle_rad: expected finite angle")

    is_arc_kind = kind in ("hinge_arc", "articulated_arc", "revolute_arc")
    use_circular_arc = bool(
        h_axis is not None
        and pivot is not None
        and (is_arc_kind or kind == "slide_hinge" or arc_angle_rad is not None)
    )

    total_angle_rad: float | None = None
    r_vec: np.ndarray | None = None
    arc_len = 0.0
    if use_circular_arc:
        assert h_axis is not None and pivot is not None
        r_vec = p_start - pivot
        r_perp_vec = r_vec - float(np.dot(r_vec, h_axis)) * h_axis
        r_perp = float(np.linalg.norm(r_perp_vec))
        if r_perp < 1e-4:
            raise ValueError("degenerate_hinge_radius: start_point_m lies on hinge_axis_world")
        if arc_angle_rad is not None:
            total_angle_rad = float(arc_angle_rad)
            if abs(total_angle_rad) < 1e-4:
                raise ValueError("invalid_arc_angle_rad: expected nonzero finite angle")
        elif end_point_m is not None:
            p_end_in = _vec3(end_point_m, "end_point_m")
            r_end = p_end_in - pivot
            r_end_perp = r_end - float(np.dot(r_end, h_axis)) * h_axis
            r_end_norm = float(np.linalg.norm(r_end_perp))
            if r_end_norm >= 1e-4:
                u0 = r_perp_vec / r_perp
                u1 = r_end_perp / r_end_norm
                total_angle_rad = math.atan2(
                    float(np.dot(h_axis, np.cross(u0, u1))),
                    float(np.clip(np.dot(u0, u1), -1.0, 1.0)),
                )
                if abs(total_angle_rad) < 1e-4:
                    total_angle_rad = math.radians(35.0)
            else:
                total_angle_rad = math.radians(35.0)
        else:
            ang_sign = 1.0
            if direction_world is not None:
                d_hint = _normalize(_vec3(direction_world, "direction_world"), "direction_world")
                t_pos = np.cross(h_axis, r_perp_vec)
                if float(np.linalg.norm(t_pos)) > 1e-6 and float(np.dot(t_pos, d_hint)) < 0.0:
                    ang_sign = -1.0
            raw_ang = float(stroke_m) / r_perp if float(stroke_m) > 0.0 else math.radians(35.0)
            total_angle_rad = ang_sign * min(math.radians(90.0), max(math.radians(5.0), raw_ang))

        t_start_raw = np.cross(h_axis, r_perp_vec)
        t_start_unit = _normalize(t_start_raw, "hinge_tangent") * (1.0 if total_angle_rad >= 0.0 else -1.0)
        arc_len = r_perp * abs(total_angle_rad)
        dp = t_start_unit * max(arc_len, 1e-3)
        p_end = pivot + _rodrigues_rotmat(h_axis, total_angle_rad) @ r_vec
    else:
        if end_point_m is not None:
            p_end = _vec3(end_point_m, "end_point_m")
            dp = p_end - p_start
        else:
            if direction_world is not None:
                d_unit = _normalize(_vec3(direction_world, "direction_world"), "direction_world")
            elif kind in ("touchdown", "insert_seat"):
                d_unit = -n_surf
            elif h_axis is not None:
                cand_d = np.cross(h_axis, n_surf)
                if float(np.linalg.norm(cand_d)) < 1e-4:
                    cand_d = np.cross(h_axis, np.array([1.0, 0.0, 0.0], dtype=np.float64))
                if float(np.linalg.norm(cand_d)) < 1e-4:
                    cand_d = np.cross(h_axis, np.array([0.0, 1.0, 0.0], dtype=np.float64))
                d_unit = _normalize(cand_d, "hinge_tangent")
            else:
                d_unit = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            dp = float(stroke_m) * d_unit
            p_end = p_start + dp

    a_w = (
        _normalize(_vec3(approach_axis_world, "approach_axis_world"), "approach_axis_world")
        if approach_axis_world is not None
        else -n_surf
    )
    if closing_axis_world is not None:
        c_w = _vec3(closing_axis_world, "closing_axis_world")
    else:
        cand_c = np.cross(n_surf, dp) if float(np.linalg.norm(np.cross(n_surf, dp))) > 1e-3 else np.array([-1.0, 0.0, 0.0])
        if abs(float(np.dot(_normalize(cand_c, "c"), a_w))) > 0.98:
            cand_c = np.array([0.0, 1.0, 0.0])
        c_w = cand_c

    comp_spec = resolve_compliance_preset(
        preset_name,
        delta_pos_m=dp,
        support_normal_world=n_surf,
        ee_approach_world=a_w,
        max_position_tolerance_m=spec.max_position_tolerance_m,
    )

    if controller_capabilities is not None:
        is_impedance = bool(
            controller_capabilities.control_mode in ("cartesian_impedance", "hybrid_mobile_osc")
            and (True if supports_variable_stiffness is None else supports_variable_stiffness)
        )
    else:
        base_imp = spec.robot_model_id == "libero-franka-panda"
        is_impedance = bool(base_imp and (True if supports_variable_stiffness is None else supports_variable_stiffness))
    emit_stage_compliance = (
        bool(is_impedance and ("compliance" in implemented_stage_fields))
        if implemented_stage_fields is not None
        else bool(is_impedance)
    )
    has_contact_stop_preset = bool(
        any(k == "contact_stop" for k, _ in spec.stall_guard_presets_m)
        and (implemented_stage_fields is None or "stall_guard_preset" in implemented_stage_fields)
    )
    chain_ee = spec.chain(arm_id).end_effector
    has_non_empty_preset = bool(
        chain_ee is not None
        and chain_ee.empty_close_aperture_m is not None
        and any(k == "non_empty" for k, _ in chain_ee.grip_guard_margins_m)
        and (implemented_stage_fields is None or "grip_guard_preset" in implemented_stage_fields)
    )
    # Position-controlled arms (ARX-X5, SO-101) discretize into guarded micro-waypoint stages;
    # circular hinge arcs discretize into co-moving tangent substeps so the end-effector tracks the arc.
    max_sub = max(1, int(max_guarded_substeps))
    if use_circular_arc:
        assert total_angle_rad is not None
        if is_impedance:
            n_segments = max(
                2 if max_sub >= 2 else 1,
                min(max_sub, int(math.ceil(abs(total_angle_rad) / math.radians(20.0)))),
            )
        else:
            n_segments = max(
                2 if max_sub >= 2 else 1,
                min(
                    max_sub,
                    max(
                        int(math.ceil(abs(total_angle_rad) / math.radians(15.0))),
                        int(math.ceil(arc_len / 0.025)),
                    ),
                ),
            )
    else:
        dist = float(np.linalg.norm(dp))
        n_segments = 1 if is_impedance else max(1, min(max_sub, int(math.ceil(dist / 0.025))))

    start_triad = solve_grasp_pose_triad(
        embodiment_spec=spec,
        contact_point_m=p_start,
        approach_axis_world=a_w,
        closing_axis_world=c_w,
        arm=arm_id,
        seed_q_rad=seed_q_rad,
        T_world_base=T_world_base,
    )
    if not start_triad["ok"]:
        return {
            "ok": False,
            "reason": start_triad.get("reason", "start_pose_unreachable"),
            "arm": arm_id,
            "compliance_preset": preset_name,
            "stages": [],
        }

    stages: list[dict[str, Any]] = [
        {
            "id": "interact_engage",
            "kind": "move",
            "arm": arm_id,
            **({"stall_guard_preset": "contact_stop"} if has_contact_stop_preset else {}),
            **_stage_pose_fields(start_triad["pose"]),
        }
    ]
    if grasp_handle:
        stages.append(
            {
                "id": "interact_grasp",
                "kind": "gripper",
                "arm": arm_id,
                "goal_normalized": 0.0,
                **({"grip_guard_preset": "non_empty"} if has_non_empty_preset else {}),
            }
        )

    cur_seed = start_triad["q_rad"]
    waypoints_m: list[list[float]] = [[round(float(v), 5) for v in p_start]]
    clamped_lat_tol = max(1e-4, min(float(comp_spec.lateral_tolerance_m), float(spec.max_position_tolerance_m)))
    comp_dict = {
        "mode": comp_spec.mode,
        "contact_direction_world": list(comp_spec.contact_direction_world) if comp_spec.contact_direction_world else None,
        "max_overshoot_past_nominal_m": comp_spec.max_overshoot_past_nominal_m,
        "max_early_shortfall_m": comp_spec.max_early_shortfall_m,
        "lateral_tolerance_m": clamped_lat_tol,
        "impedance_overdrive_m": comp_spec.impedance_overdrive_m,
        "task_stiffness_scale": list(comp_spec.task_stiffness_scale),
        "retain_contact_preload_on_hold": comp_spec.retain_contact_preload_on_hold,
        "max_preload_hold_m": comp_spec.max_preload_hold_m,
    }
    stage_comp_dict: dict[str, Any] = {
        "mode": comp_spec.mode,
        "max_overshoot_past_nominal_m": min(0.15, max(0.0, float(comp_spec.max_overshoot_past_nominal_m))),
        "max_early_shortfall_m": min(0.15, max(0.0, float(comp_spec.max_early_shortfall_m))),
        "lateral_tolerance_m": clamped_lat_tol,
        "impedance_overdrive_m": (
            0.0 if comp_spec.mode == "free_space" else min(0.05, max(0.0, float(comp_spec.impedance_overdrive_m)))
        ),
        "retain_contact_preload_on_hold": bool(comp_spec.retain_contact_preload_on_hold),
    }
    if comp_spec.contact_direction_world is not None:
        stage_comp_dict["contact_direction_world"] = [float(v) for v in comp_spec.contact_direction_world]

    prev_wp = p_start
    for seg_i in range(1, n_segments + 1):
        frac = float(seg_i) / float(n_segments)
        if use_circular_arc:
            assert h_axis is not None and pivot is not None and r_vec is not None and total_angle_rad is not None
            ang_k = total_angle_rad * frac
            R_k = _rodrigues_rotmat(h_axis, ang_k)
            wp = pivot + R_k @ r_vec
            a_seg = R_k @ a_w
            c_seg = R_k @ c_w
        else:
            wp = p_start + frac * dp
            a_seg = a_w
            c_seg = c_w

        wp_triad = solve_grasp_pose_triad(
            embodiment_spec=spec,
            contact_point_m=wp,
            approach_axis_world=a_seg,
            closing_axis_world=c_seg,
            arm=arm_id,
            seed_q_rad=cur_seed,
            T_world_base=T_world_base,
            allow_symmetry=False,
        )
        if not wp_triad["ok"] and use_circular_arc:
            # Fallback to constant approach/closing orientation with tilt allowance if co-rotated wrist hits limits
            wp_triad = solve_grasp_pose_triad(
                embodiment_spec=spec,
                contact_point_m=wp,
                approach_axis_world=a_w,
                closing_axis_world=c_w,
                arm=arm_id,
                seed_q_rad=cur_seed,
                T_world_base=T_world_base,
                allow_symmetry=False,
                allow_tilt=True,
            )
        if not wp_triad["ok"]:
            return {
                "ok": False,
                "reason": wp_triad.get("reason", f"waypoint_{seg_i}_unreachable"),
                "failed_segment": seg_i,
                "arm": arm_id,
                "compliance_preset": preset_name,
                "stages": stages,
            }
        cur_seed = wp_triad["q_rad"]
        waypoints_m.append([round(float(v), 5) for v in wp])
        seg_comp = dict(stage_comp_dict)
        if use_circular_arc:
            seg_delta = wp - prev_wp
            seg_norm = float(np.linalg.norm(seg_delta))
            if seg_norm >= 1e-5:
                seg_comp["contact_direction_world"] = [round(float(v), 6) for v in (seg_delta / seg_norm)]
        prev_wp = wp
        stages.append(
            {
                "id": f"interact_arc_{seg_i}" if use_circular_arc else (f"interact_stroke_{seg_i}" if n_segments > 1 else "interact_stroke"),
                "kind": "move",
                "arm": arm_id,
                **({"stall_guard_preset": "contact_stop"} if has_contact_stop_preset else {}),
                **({"compliance": seg_comp} if emit_stage_compliance else {}),
                **_stage_pose_fields(wp_triad["pose"]),
            }
        )

    out_plan: dict[str, Any] = {
        "ok": True,
        "arm": arm_id,
        "interaction_kind": kind,
        "compliance_preset": preset_name,
        "compliance": comp_dict,
        "execution_strategy": "osc_pose_compliant_servo" if is_impedance else "guarded_position_substeps",
        "waypoints_m": waypoints_m,
        "stages": stages,
    }
    if use_circular_arc:
        assert h_axis is not None and pivot is not None and total_angle_rad is not None
        out_plan["hinge_axis_world"] = [round(float(v), 6) for v in h_axis]
        out_plan["hinge_pivot_m"] = [round(float(v), 5) for v in pivot]
        out_plan["arc_angle_rad"] = round(float(total_angle_rad), 6)
    return out_plan


# Convenient cross-module aliases
solve_grasp_pose = solve_grasp_pose_triad
solve_wrist_look_at = solve_wrist_look_at_pose
plan_interaction_waypoints = plan_interaction_waypoints_stages

__all__ = [
    "compute_in_hand_rigid_offset",
    "compute_wiener_shrunk_directional_nudge",
    "plan_interaction_waypoints",
    "plan_interaction_waypoints_stages",
    "resolve_compliance_preset",
    "solve_coupled_offset_place_ik",
    "solve_grasp_pose",
    "solve_grasp_pose_triad",
    "solve_wrist_look_at",
    "solve_wrist_look_at_pose",
    "wrist_look_at_objective_loss",
]
