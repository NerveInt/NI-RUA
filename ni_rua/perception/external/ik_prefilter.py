"""通用 6R 串联机械臂解析正逆运动学、关节行程准入与连杆胶囊净空核（`ik_prefilter.py`）。

核心职责：
1. 纯 NumPy 向量化解析雅可比阻尼最小二乘逆运动学（Batched Analytical-Jacobian DLS IK）：
   以当前实测关节角 `q_seed` 为中心结合均匀确定性正交流形扰动并行求解，无任何面向桌面俯抓的硬编码姿态种子。
2. 支持从运行时 `robot_model` 动态解析任意 6R 串联机械臂的连杆固定变换、任意三维单位旋转轴与关节上下限；
   未传入 `robot_model` 时回退至公开披露的 ARX X5 URDF 硬件几何真值。
3. 零默认桌面高度假设（`table_z_m: float | None = None`），仅当调用方显式给出支撑面高度时检查结构连杆穿透。
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from .pose_math import (
        ARM_IDS,
        CONTACT_DEPTH_PRESETS_M,
        GRASP_POINT_OFFSET_M,
        MAX_CONTACT_DEPTH_M,
        MIN_CONTACT_DEPTH_M,
        angles_deg_to_quat_wxyz,
        quat_multiply,
        quat_slerp_wxyz,
        quat_wxyz_to_angles_deg,
        quat_wxyz_to_matrix,
    )
else:
    from pose_math import (  # type: ignore[no-redef]
        ARM_IDS,
        CONTACT_DEPTH_PRESETS_M,
        GRASP_POINT_OFFSET_M,
        MAX_CONTACT_DEPTH_M,
        MIN_CONTACT_DEPTH_M,
        angles_deg_to_quat_wxyz,
        quat_multiply,
        quat_slerp_wxyz,
        quat_wxyz_to_angles_deg,
        quat_wxyz_to_matrix,
    )

ARMS = ARM_IDS
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

CANONICAL_ANGLE_BOUNDS_DEG = (
    (-180.0, 180.0),
    (-90.0, 90.0),
    (-180.0, 180.0),
)

JOINT_TRAVEL_PRESETS_RAD = {
    "standard": (math.pi, 0.5 * math.pi),
    "extended": (1.5 * math.pi, math.pi),
    "unconstrained": (None, None),
}

if __package__:
    from ...robot.model.kinematics import (
        IKOptions as _GenIKOptions,
        IKTarget as _GenIKTarget,
        chain_from_manifest as _chain_from_manifest,
        chain_max_reach_m as _chain_max_reach_m,
        fk_batch as _fk_batch,
        fk_manifest as _fk_manifest,
        solve_ik as _solve_gen_ik,
        solve_ik_batch as _solve_pink_ik_batch,
        solve_ik_multi_pose_numpy as _solve_ik_multi_pose_numpy,
    )
    from ...robot.motion.reachability import (
        Serial6RChainSpec,
        _CAPSULE_NAMES,
        _CAPSULE_RADII_M,
        _SELF_COLLISION_PAIRS,
        arm_capsules_world,
        build_manifold_perturbation_seeds as _build_manifold_perturbation_seeds,
        capsules_from_fk_base as _capsules_from_fk_base,
        default_arx_x5_chain_spec,
        fk_batch_base,
        resolve_6r_chain_spec,
        resolve_arm_base_transform,
        rotation_log_batch as _rotation_error_vec_base,
        rpy_xyz_to_matrix as _rpy_xyz_to_matrix,
        segment_pair_distances as _segment_pair_distances,
        self_and_table_clearances as _self_and_table_clearances,
        solve_dls_branches as _solve_dls_branches,
    )
else:
    from kinematics import (  # type: ignore[no-redef, import-not-found]
        IKOptions as _GenIKOptions,
        IKTarget as _GenIKTarget,
        chain_from_manifest as _chain_from_manifest,
        chain_max_reach_m as _chain_max_reach_m,
        fk_batch as _fk_batch,
        fk_manifest as _fk_manifest,
        solve_ik as _solve_gen_ik,
        solve_ik_batch as _solve_pink_ik_batch,
        solve_ik_multi_pose_numpy as _solve_ik_multi_pose_numpy,
    )
    from _reachability import (  # type: ignore[no-redef, import-not-found]
        Serial6RChainSpec,
        _CAPSULE_NAMES,
        _CAPSULE_RADII_M,
        _SELF_COLLISION_PAIRS,
        arm_capsules_world,
        build_manifold_perturbation_seeds as _build_manifold_perturbation_seeds,
        capsules_from_fk_base as _capsules_from_fk_base,
        default_arx_x5_chain_spec,
        fk_batch_base,
        resolve_6r_chain_spec,
        resolve_arm_base_transform,
        rotation_log_batch as _rotation_error_vec_base,
        rpy_xyz_to_matrix as _rpy_xyz_to_matrix,
        segment_pair_distances as _segment_pair_distances,
        self_and_table_clearances as _self_and_table_clearances,
        solve_dls_branches as _solve_dls_branches,
    )

_ARX_X5_CHAIN_SPEC_CACHE: Serial6RChainSpec | None = None


def _default_x5_chain_spec() -> Serial6RChainSpec:
    global _ARX_X5_CHAIN_SPEC_CACHE
    if _ARX_X5_CHAIN_SPEC_CACHE is None:
        _ARX_X5_CHAIN_SPEC_CACHE = default_arx_x5_chain_spec()
    return _ARX_X5_CHAIN_SPEC_CACHE


def __getattr__(name: str) -> Any:
    if name == "_ARX_X5_CHAIN_SPEC":
        return _default_x5_chain_spec()
    if name == "DEFAULT_JOINT_LIMITS_RAD":
        return _default_x5_chain_spec().joint_limits_rad.copy()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _finite_vec(values: Any, size: int, name: str) -> np.ndarray:
    """校验并返回指定长度的有限浮点一维向量，非法输入直接抛出 `ValueError`。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"invalid_{name}: expected {size} finite numbers")
    return arr


def _resolve_contact_offset_m(contact_region: str = "pad_center", contact_depth_m: float | None = None) -> float:
    """解析夹爪接触截面相对 `link6` 法兰沿局部 `+X` 轴的轴向偏移距离（单位 `m`）。"""
    if contact_depth_m is not None:
        if type(contact_depth_m) not in (int, float) or not math.isfinite(contact_depth_m):
            raise ValueError("invalid_contact_depth_m: expected finite number")
        depth = float(contact_depth_m)
        if not MIN_CONTACT_DEPTH_M <= depth <= MAX_CONTACT_DEPTH_M:
            raise ValueError(f"contact_depth_m_out_of_range: {depth}")
        return float(GRASP_POINT_OFFSET_M - depth)
    if contact_region not in CONTACT_DEPTH_PRESETS_M:
        raise ValueError(f"invalid_contact_region: {contact_region!r}")
    return float(GRASP_POINT_OFFSET_M - CONTACT_DEPTH_PRESETS_M[contact_region])


_WORKSPACE_SNAP_PATH = Path(__file__).resolve().parent / "_spatial_snapshot.json"
_WORKSPACE_CONTRACT_PATH = Path(__file__).resolve().parent / "_embodiment_contract.json"
_WORKSPACE_KIN_PATH = Path(__file__).resolve().parent / "_kinematics.json"
_SNAPSHOT_CACHE: tuple[int | None, dict[str, Any] | None] | None = None


def _load_sandbox_ndof_files() -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if __package__:
        return None, None
    c_doc = None
    k_doc = None
    if _WORKSPACE_CONTRACT_PATH.is_file():
        try:
            c_doc = json.loads(_WORKSPACE_CONTRACT_PATH.read_text(encoding="utf-8"))
        except Exception:
            c_doc = None
    if _WORKSPACE_KIN_PATH.is_file():
        try:
            k_doc = json.loads(_WORKSPACE_KIN_PATH.read_text(encoding="utf-8"))
        except Exception:
            k_doc = None
    return c_doc, k_doc


def _euler_xyz_deg_to_mat(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _mat_to_euler_xyz_deg(mat: np.ndarray) -> list[float]:
    cos_roll = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
    roll = math.atan2(float(-mat[2, 0]), cos_roll)
    if cos_roll > 1e-6:
        pitch = math.atan2(float(mat[2, 1]), float(mat[2, 2]))
        yaw = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
    else:
        yaw = 0.0
        sign = 1.0 if mat[2, 0] < 0.0 else -1.0
        pitch = math.atan2(sign * float(mat[0, 1]), float(mat[1, 1]))
    p_d = ((math.degrees(pitch) + 180.0) % 360.0) - 180.0
    r_d = float(np.clip(math.degrees(roll), -90.0, 90.0))
    y_d = ((math.degrees(yaw) + 180.0) % 360.0) - 180.0
    return [round(p_d, 4) + 0.0, round(r_d, 4) + 0.0, round(y_d, 4) + 0.0]


def _rodrigues_local(axis_vec: np.ndarray, angle_rad: float) -> np.ndarray:
    u = np.asarray(axis_vec, dtype=np.float64).reshape(3)
    un = float(np.linalg.norm(u))
    if un <= 1e-12 or abs(angle_rad) <= 1e-15:
        return np.eye(3, dtype=np.float64)
    u = u / un
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def _resolve_ndof_context(
    arm: str,
    robot_model: Any,
    robot_state: dict[str, Any] | None,
    q_seed: Any = None,
    joint_limits_rad: Any = None,
) -> dict[str, Any] | None:
    """Resolve an N-DoF (4/5/6/7-DoF+) chain + ToolFrameBasis context when not using the legacy 6R ARX-X5 path."""
    if isinstance(robot_model, Serial6RChainSpec):
        return None

    # 1) Sandbox contract + _kinematics.json path (when running inside isolated program_run workspace)
    c_doc, k_doc = _load_sandbox_ndof_files()
    if isinstance(c_doc, dict) and isinstance(k_doc, dict):
        rid = str(c_doc.get("robot_model_id") or "")
        chains_map = c_doc.get("chains") or {}
        if rid and rid != "arx-x5" and arm in chains_map:
            ch_info = chains_map[arm]
            dof = int(ch_info["dof"])
            j_names = tuple(str(x) for x in ch_info["arm_joint_names"])
            tip_link = str(ch_info["tcp_link"])
            base_link = str(k_doc.get("base_link") or "base_link")
            manifest = {"base_link": base_link, "joints": k_doc["joints"]}
            kin_chains = k_doc.get("chains") or {}
            ch_kin = kin_chains.get(arm) or {}
            lim_dict: dict[str, tuple[float, float]] | None = None
            if joint_limits_rad is not None:
                jl = np.asarray(joint_limits_rad, dtype=np.float64).reshape(dof, 2)
                lim_dict = {jn: (float(jl[i, 0]), float(jl[i, 1])) for i, jn in enumerate(j_names)}
            elif "joint_lower_rad" in ch_kin and "joint_upper_rad" in ch_kin:
                lim_dict = {
                    jn: (float(ch_kin["joint_lower_rad"][i]), float(ch_kin["joint_upper_rad"][i]))
                    for i, jn in enumerate(j_names)
                }
            k_chain = _chain_from_manifest(
                manifest,
                joint_names=j_names,
                tip_link=tip_link,
                base_link=base_link,
                joint_limits=lim_dict,
            )
            home_q = (
                np.asarray(ch_kin["home_q_rad"], dtype=np.float64)
                if "home_q_rad" in ch_kin
                else 0.5 * (k_chain.joint_limits_rad[:, 0] + k_chain.joint_limits_rad[:, 1])
            )
            cs = ch_info.get("contact_sections") or {}
            return {
                "robot_model_id": rid,
                "arm": arm,
                "arm_ids": tuple(str(a) for a in (c_doc.get("arm_ids") or [arm])),
                "dof": dof,
                "joint_names": j_names,
                "k_chain": k_chain,
                "manifest": manifest,
                "base_link": base_link,
                "tip_link": tip_link,
                "limits": k_chain.joint_limits_rad.copy(),
                "home_q": home_q,
                "approach_local": np.asarray(ch_info["approach_axis_local"], dtype=np.float64),
                "closing_local": np.asarray(ch_info["closing_axis_local"], dtype=np.float64),
                "sym_order": int(ch_info.get("rotational_symmetry_order", 2)),
                "grasp_offset_m": float(ch_info.get("grasp_point_offset_m", 0.0)),
                "contact_presets_m": dict(cs.get("presets_m") or {"pad_center": 0.0}),
                "min_depth_m": float(cs.get("min_depth_m", -0.05)),
                "max_depth_m": float(cs.get("max_depth_m", 0.10)),
                "ee_kind": str(ch_info.get("ee_kind") or "parallel_jaw_symmetric"),
                "jaw_grasp_cad": ch_info.get("jaw_grasp_cad"),
                "default_mounts": {},
            }

    # 2) Raw manifest dict with non-6R arm_joint_order
    if isinstance(robot_model, Mapping) and "joints" in robot_model:
        j_order = list(robot_model.get("arm_joint_order") or ())
        if j_order and len(j_order) != 6:
            dof = len(j_order)
            base_link = str(robot_model.get("base_link") or "base_link")
            tip_link = str(robot_model.get("end_effector_link") or robot_model.get("tcp_link") or robot_model["joints"][-1]["child"])
            manifest = {"base_link": base_link, "joints": list(robot_model["joints"])}
            lim_dict = None
            if joint_limits_rad is not None:
                jl = np.asarray(joint_limits_rad, dtype=np.float64).reshape(dof, 2)
                lim_dict = {str(jn): (float(jl[i, 0]), float(jl[i, 1])) for i, jn in enumerate(j_order)}
            k_chain = _chain_from_manifest(
                manifest,
                joint_names=tuple(str(x) for x in j_order),
                tip_link=tip_link,
                base_link=base_link,
                joint_limits=lim_dict,
            )
            return {
                "robot_model_id": str(robot_model.get("robot_model_id") or "custom-ndof"),
                "arm": arm,
                "arm_ids": (arm,),
                "dof": dof,
                "joint_names": tuple(str(x) for x in j_order),
                "k_chain": k_chain,
                "manifest": manifest,
                "base_link": base_link,
                "tip_link": tip_link,
                "limits": k_chain.joint_limits_rad.copy(),
                "home_q": 0.5 * (k_chain.joint_limits_rad[:, 0] + k_chain.joint_limits_rad[:, 1]),
                "approach_local": np.asarray(robot_model.get("approach_axis_local", (0.0, 0.0, 1.0)), dtype=np.float64),
                "closing_local": np.asarray(robot_model.get("closing_axis_local", (0.0, 1.0, 0.0)), dtype=np.float64),
                "sym_order": int(robot_model.get("rotational_symmetry_order", 2)),
                "grasp_offset_m": float(robot_model.get("grasp_point_offset_m", 0.0)),
                "contact_presets_m": {"pad_center": 0.0, "finger_middle": -0.015, "fingertip": -0.03},
                "min_depth_m": -0.05,
                "max_depth_m": 0.10,
                "ee_kind": "parallel_jaw_symmetric",
                "jaw_grasp_cad": None,
                "default_mounts": {},
            }

    if not __package__:
        return None

    # 3) Host package path: EmbodimentSpec / EmbodimentProfile / ResolvedRunContract / str / auto-inferred q_seed/robot_state
    from ...core.embodiment import EmbodimentProfile, get_embodiment_spec, registered_robot_model_ids
    from ...core.specs.embodiment_spec import EmbodimentSpec
    from ._embodiment_adapter import extract_embodiment_spec, extract_run_contract

    spec: EmbodimentSpec | None = None
    if isinstance(robot_model, str) and robot_model in registered_robot_model_ids():
        spec = get_embodiment_spec(robot_model)
    elif isinstance(robot_model, EmbodimentSpec):
        spec = robot_model
    elif robot_model is not None:
        rc = extract_run_contract(robot_model)
        spec = extract_embodiment_spec(rc or robot_model)
        if spec is None and isinstance(robot_model, EmbodimentProfile):
            rid_p = str(robot_model.robot_model_id)
            if rid_p in registered_robot_model_ids():
                spec = get_embodiment_spec(rid_p)
    else:
        # Auto-infer registered non-6R embodiment when q_seed or robot_state carries 5-DoF / 7-DoF joints
        inferred_dof: int | None = None
        inferred_jnames: list[str] = []
        if q_seed is not None:
            try:
                q_tmp = np.asarray(q_seed, dtype=np.float64).reshape(-1)
                if q_tmp.size != 6:
                    inferred_dof = int(q_tmp.size)
            except Exception:
                pass
        if isinstance(robot_state, Mapping):
            arm_d = ((robot_state.get("arms") or {}).get(arm) or {}) if isinstance(robot_state.get("arms"), Mapping) else {}
            if isinstance(arm_d.get("joint_names"), (list, tuple)):
                inferred_jnames = [str(x) for x in arm_d["joint_names"]]
            if inferred_dof is None and isinstance(arm_d.get("q_rad"), (list, tuple)) and len(arm_d["q_rad"]) != 6:
                inferred_dof = len(arm_d["q_rad"])
        if inferred_dof is not None or inferred_jnames:
            for rid_cand in registered_robot_model_ids():
                if rid_cand == "arx-x5":
                    continue
                cand_spec = get_embodiment_spec(rid_cand)
                for ch in cand_spec.chains:
                    if ch.chain_id != arm:
                        continue
                    if inferred_jnames and any(jn in inferred_jnames for jn in ch.arm_joint_names):
                        spec = cand_spec
                        break
                    if inferred_dof is not None and ch.dof == inferred_dof:
                        spec = cand_spec
                        break
                if spec is not None:
                    break

    if spec is None or spec.robot_model_id == "arx-x5":
        return None
    try:
        ch_spec = spec.chain(arm)
    except KeyError:
        raise ValueError(f"invalid_arm: {arm!r}; expected one of {spec.arm_ids}")
    if ch_spec.end_effector is None:
        raise ValueError(f"chain_has_no_end_effector:{arm}")

    from ...robot.model.universal_pinocchio import load_urdf_bundle

    _, manifest, _ = load_urdf_bundle(spec.robot_model_id, spec.urdf_package_dir, spec.urdf_archive_member)
    base_link = str(manifest["base_link"])
    tb = ch_spec.end_effector.tool_basis
    cs = ch_spec.end_effector.contact_sections
    lim_dict = {
        jn: (float(ch_spec.joint_lower_rad[i]), float(ch_spec.joint_upper_rad[i]))
        for i, jn in enumerate(ch_spec.arm_joint_names)
    }
    if joint_limits_rad is not None:
        jl = np.asarray(joint_limits_rad, dtype=np.float64).reshape(ch_spec.dof, 2)
        lim_dict = {jn: (float(jl[i, 0]), float(jl[i, 1])) for i, jn in enumerate(ch_spec.arm_joint_names)}
    k_chain = _chain_from_manifest(
        manifest,
        joint_names=ch_spec.arm_joint_names,
        tip_link=tb.tcp_link,
        base_link=base_link,
        joint_limits=lim_dict,
    )
    presets = cs.presets_dict() if cs is not None else {"pad_center": 0.0}
    return {
        "robot_model_id": spec.robot_model_id,
        "arm": arm,
        "arm_ids": spec.arm_ids,
        "dof": ch_spec.dof,
        "joint_names": ch_spec.arm_joint_names,
        "k_chain": k_chain,
        "manifest": manifest,
        "base_link": base_link,
        "tip_link": tb.tcp_link,
        "limits": k_chain.joint_limits_rad.copy(),
        "home_q": np.asarray(ch_spec.home_q_rad, dtype=np.float64),
        "approach_local": np.asarray(tb.approach_axis_local, dtype=np.float64),
        "closing_local": np.asarray(tb.closing_axis_local, dtype=np.float64),
        "sym_order": tb.rotational_symmetry_order,
        "grasp_offset_m": float(tb.grasp_point_offset_m),
        "contact_presets_m": presets,
        "min_depth_m": float(cs.min_depth_m) if cs is not None else -0.05,
        "max_depth_m": float(cs.max_depth_m) if cs is not None else 0.10,
        "ee_kind": ch_spec.end_effector.kind,
        "jaw_grasp_cad": dict(ch_spec.end_effector.jaw_grasp_cad) if ch_spec.end_effector.jaw_grasp_cad is not None else None,
        "default_mounts": {},
    }


#: Nominal radius (m) of every link of an N-DoF chain in the sandbox table check: only joint frames are staged (no link
#: collision geometry), so ``table_clearance_m`` is the lowest link-frame origin minus this radius minus ``table_z_m``.
NDOF_TABLE_LINK_RADIUS_M = 0.025


def _orientation_components(R_achieved: np.ndarray, R_target: np.ndarray, approach_local: np.ndarray) -> tuple[float, float]:
    """``(approach_err_rad, roll_err_rad)`` of an achieved TCP rotation against a target (3x3, same frame).

    ``approach_err_rad`` (0..pi): angle between the achieved and the target approach axis (``approach_local`` mapped by
    each rotation). ``roll_err_rad`` (0..pi): rotation about the achieved approach axis left after swinging the target
    by the smallest rotation that puts its approach axis on the achieved one (the jaw-direction error seen along the
    approach). Same meaning as robot_action ``approach_tolerance_rad`` / ``roll_tolerance_rad``."""
    a_loc = np.asarray(approach_local, dtype=np.float64)
    a_loc = a_loc / np.linalg.norm(a_loc)
    a_ach = np.asarray(R_achieved, dtype=np.float64) @ a_loc
    a_tgt = np.asarray(R_target, dtype=np.float64) @ a_loc
    approach = math.acos(float(np.clip(a_ach @ a_tgt, -1.0, 1.0)))
    axis = np.cross(a_tgt, a_ach)
    sine = float(np.linalg.norm(axis))
    if sine > 1e-12:
        swing = _rodrigues_local(axis / sine, approach)
    elif a_ach @ a_tgt > 0.0:
        swing = np.eye(3, dtype=np.float64)
    else:  # antiparallel: any half-turn about an axis normal to the approach
        normal = np.cross(a_tgt, [1.0, 0.0, 0.0] if abs(a_tgt[0]) < 0.9 else [0.0, 1.0, 0.0])
        swing = _rodrigues_local(normal / np.linalg.norm(normal), math.pi)
    residual = np.asarray(R_achieved, dtype=np.float64).T @ (swing @ np.asarray(R_target, dtype=np.float64))
    roll = math.acos(float(np.clip((np.trace(residual) - 1.0) / 2.0, -1.0, 1.0)))
    return approach, roll


def _effective_orientation_tolerances(
    rot_tol_rad: float, approach_tol_rad: float | None, roll_tol_rad: float | None
) -> dict[str, float]:
    """The orientation bounds a reachability verdict uses: ``{'rot_tol_rad'}`` (one geodesic angle), or, when either
    split bound is given, ``{'approach_tol_rad', 'roll_tol_rad'}`` with an unset component at ``rot_tol_rad`` (rad;
    a value >= pi leaves that component free)."""
    for name, value in (("approach_tol_rad", approach_tol_rad), ("roll_tol_rad", roll_tol_rad)):
        if value is not None and not (math.isfinite(float(value)) and float(value) > 0.0):
            raise ValueError(f"{name} must be a positive number of radians or None")
    if approach_tol_rad is None and roll_tol_rad is None:
        return {"rot_tol_rad": float(rot_tol_rad)}
    return {
        "approach_tol_rad": float(rot_tol_rad if approach_tol_rad is None else approach_tol_rad),
        "roll_tol_rad": float(rot_tol_rad if roll_tol_rad is None else roll_tol_rad),
    }


def _ndof_top_down_rot(ctx: Mapping[str, Any]) -> np.ndarray:
    a_l = np.asarray(ctx["approach_local"], dtype=np.float64)
    c_l = np.asarray(ctx["closing_local"], dtype=np.float64)
    L = np.column_stack([a_l, c_l, np.cross(a_l, c_l)])
    d_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r_w = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    W = np.column_stack([d_w, r_w, np.cross(d_w, r_w)])
    return W @ L.T


def _ndof_resolve_base_and_seed(
    ctx: Mapping[str, Any],
    eff_rs: dict[str, Any] | None,
    q_seed: Any,
    base_pose_world: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    arm = str(ctx["arm"])
    dof = int(ctx["dof"])
    j_names = tuple(ctx["joint_names"])
    t_wb = np.eye(4, dtype=np.float64)
    if base_pose_world is not None:
        t_wb = np.asarray(base_pose_world, dtype=np.float64).reshape(4, 4)
    elif isinstance(eff_rs, Mapping):
        arm_d = ((eff_rs.get("arms") or {}).get(arm) or {}) if isinstance(eff_rs.get("arms"), Mapping) else {}
        if arm_d.get("T_world_base") is not None:
            t_wb = np.asarray(arm_d["T_world_base"], dtype=np.float64).reshape(4, 4)

    seed_vec: np.ndarray | None = None
    if q_seed is not None:
        seed_vec = _finite_vec(q_seed, dof, "q_seed")
    elif isinstance(eff_rs, Mapping):
        arm_d = ((eff_rs.get("arms") or {}).get(arm) or {}) if isinstance(eff_rs.get("arms"), Mapping) else {}
        q_raw = arm_d.get("q_rad")
        r_names = arm_d.get("joint_names")
        if isinstance(q_raw, (list, tuple)):
            if isinstance(r_names, (list, tuple)) and len(r_names) == len(q_raw):
                by_n = {str(n): float(v) for n, v in zip(r_names, q_raw)}
                if all(jn in by_n for jn in j_names):
                    seed_vec = _finite_vec([by_n[jn] for jn in j_names], dof, "q_rad")
            elif len(q_raw) == dof:
                seed_vec = _finite_vec(q_raw, dof, "q_rad")
    return t_wb, seed_vec


def _check_ndof_pose_reachability(
    ctx: Mapping[str, Any],
    *,
    position_m: Any,
    angles_deg: Any,
    quaternion_xyzw: Any,
    pose_kind: str,
    contact_region: str,
    contact_depth_m: float | None,
    q_seed: Any,
    eff_rs: dict[str, Any] | None,
    base_pose_world: np.ndarray | None,
    eff_table_z: float | None,
    pos_tol_m: float,
    rot_tol_rad: float,
    approach_tol_rad: float | None = None,
    roll_tol_rad: float | None = None,
) -> dict[str, Any]:
    pos_in = _finite_vec(position_m, 3, "position_m")
    dof = int(ctx["dof"])
    R_top = _ndof_top_down_rot(ctx)
    tolerances = _effective_orientation_tolerances(rot_tol_rad, approach_tol_rad, roll_tol_rad)

    if pose_kind == "grasp":
        if angles_deg is None:
            raise ValueError("angles_deg is required when pose_kind='grasp'")
        ang = _finite_vec(angles_deg, 3, "angles_deg")
        for idx, (lo, hi) in enumerate(CANONICAL_ANGLE_BOUNDS_DEG):
            if not (lo - 1e-7 <= ang[idx] <= hi + 1e-7):
                return dict(
                    reachable=False,
                    joint_q_rad=None,
                    pos_err_m=None,
                    rot_err_rad=None,
                    approach_err_rad=None,
                    roll_err_rad=None,
                    achieved_angles_deg=None,
                    min_joint_margin_rad=None,
                    self_clearance_m=None,
                    table_clearance_m=None,
                    joint_travel_from_seed_rad=None,
                    flange_position_m=None,
                    effective_tolerances=dict(pos_tol_m=float(pos_tol_m), **tolerances),
                    reason="angles_out_of_canonical_bounds",
                )
        R_target = _euler_xyz_deg_to_mat(float(ang[0]), float(ang[1]), float(ang[2])) @ R_top
        if contact_depth_m is not None:
            depth = float(contact_depth_m)
            if not (float(ctx["min_depth_m"]) - 1e-6 <= depth <= float(ctx["max_depth_m"]) + 1e-6):
                raise ValueError(f"contact_depth_m_out_of_range: {depth}")
        else:
            presets = ctx["contact_presets_m"]
            depth = float(presets.get(contact_region, presets.get("pad_center", 0.0)))
        offset_m = float(ctx["grasp_offset_m"]) - depth
        a_w = R_target @ np.asarray(ctx["approach_local"], dtype=np.float64)
        flange_world_target = pos_in - offset_m * a_w
    elif pose_kind == "flange":
        if quaternion_xyzw is None:
            raise ValueError("quaternion_xyzw is required when pose_kind='flange'")
        q_xyzw = _finite_vec(quaternion_xyzw, 4, "quaternion_xyzw")
        qn = float(np.linalg.norm(q_xyzw))
        if qn <= 1e-8:
            raise ValueError("quaternion_xyzw must have non-zero norm")
        q_xyzw = q_xyzw / qn
        R_target = quat_wxyz_to_matrix(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
        flange_world_target = pos_in.copy()
    else:
        raise ValueError(f"invalid_pose_kind: {pose_kind!r}; expected 'grasp' or 'flange'")

    t_wb, seed_vec = _ndof_resolve_base_and_seed(ctx, eff_rs, q_seed, base_pose_world)
    r_bw = t_wb[:3, :3].T
    T_base_tip = np.eye(4, dtype=np.float64)
    T_base_tip[:3, :3] = r_bw @ R_target
    T_base_tip[:3, 3] = r_bw @ (flange_world_target - t_wb[:3, 3])

    limits = np.asarray(ctx["limits"], dtype=np.float64)
    lim_lo, lim_hi = limits[:, 0], limits[:, 1]
    q_ref = seed_vec if seed_vec is not None else np.asarray(ctx["home_q"], dtype=np.float64)
    q_anchor = np.clip(q_ref, lim_lo, lim_hi)

    # Orientation is always judged against the caller's bounds; a 4/5-DoF chain gets the position-first task order
    # (position exact, then the closest orientation on that position's manifold) so an unreachable orientation is
    # reported with its residual instead of costing position accuracy.
    opts = _GenIKOptions(
        tasks=("pose", "posture") if dof >= 6 else ("position", "orientation"),
        position_weight=1.0,
        orientation_weight=0.3 if dof <= 5 else 0.5,
        posture_weight=1e-2 if dof >= 7 else 1e-3,
        position_tolerance_m=float(pos_tol_m),
        orientation_tolerance_rad=min(tolerances.values()),
        max_iterations=180,
        restarts=4,
        damping="adaptive_lm",
    )
    res = _solve_gen_ik(ctx["k_chain"], _GenIKTarget(T_base_tip=T_base_tip, posture_rad=q_anchor), q_anchor, opts)
    q_sol = np.asarray(res.q_rad, dtype=np.float64)
    min_margin = float(np.minimum(np.min(q_sol - lim_lo), np.min(lim_hi - q_sol)))

    state_map = {jn: float(val) for jn, val in zip(ctx["joint_names"], q_sol)}
    poses = _fk_manifest(ctx["manifest"], state_map, T_world_base=t_wb, require_source_kind=False)
    T_tip = poses[ctx["tip_link"]]
    R_ach = T_tip[:3, :3]
    pos_err = float(np.linalg.norm(T_tip[:3, 3] - flange_world_target))
    rot_err = math.acos(float(np.clip((np.trace(R_ach.T @ R_target) - 1.0) / 2.0, -1.0, 1.0)))
    approach_err, roll_err = _orientation_components(R_ach, R_target, ctx["approach_local"])

    table_clr: float | None = None
    if eff_table_z is not None:
        zs = [
            float(mat[2, 3]) - NDOF_TABLE_LINK_RADIUS_M
            for lname, mat in poses.items()
            if lname != ctx["base_link"]
        ]
        table_clr = float(min(zs) - eff_table_z) if zs else None

    if "rot_tol_rad" in tolerances:
        orient_ok = rot_err <= tolerances["rot_tol_rad"]
    else:
        orient_ok = approach_err <= tolerances["approach_tol_rad"] and roll_err <= tolerances["roll_tol_rad"]
    pos_ok = pos_err <= float(pos_tol_m)
    lim_ok = min_margin >= -1e-6
    tbl_ok = True if table_clr is None else (table_clr >= 0.0)
    reachable = pos_ok and orient_ok and lim_ok and tbl_ok
    if reachable:
        reason = "ok"
    elif not pos_ok:
        reason = "ik_unconverged"
    elif not lim_ok:
        reason = "joint_limit_exceeded"
    elif not orient_ok:
        reason = "orientation_out_of_tolerance"
    else:
        reason = "arm_body_below_table"

    achieved_angles = _mat_to_euler_xyz_deg(R_ach @ R_top.T)
    return dict(
        reachable=bool(reachable),
        joint_q_rad=[round(float(v), 6) for v in (np.clip(q_sol, lim_lo, lim_hi) if reachable else q_sol)],
        pos_err_m=round(pos_err, 6),
        rot_err_rad=round(rot_err, 6),
        approach_err_rad=round(approach_err, 6),
        roll_err_rad=round(roll_err, 6),
        achieved_angles_deg=achieved_angles,
        min_joint_margin_rad=round(min_margin, 6),
        self_clearance_m=None,  # no link collision geometry is staged for N-DoF chains: not checked
        table_clearance_m=round(float(table_clr), 5) if table_clr is not None else None,
        joint_travel_from_seed_rad=round(float(np.max(np.abs(q_sol - q_ref))), 5) if seed_vec is not None else None,
        flange_position_m=[round(float(v), 5) for v in flange_world_target],
        effective_tolerances=dict(pos_tol_m=float(pos_tol_m), **tolerances),
        reason=reason,
    )


def _autoload_workspace_robot_state() -> dict[str, Any] | None:
    """在沙盒工作区内按文件修改时间缓存读取预载 `_spatial_snapshot.json` 中的实测 `robot_state`（不注入默认桌面高度）。"""
    global _SNAPSHOT_CACHE
    if not _WORKSPACE_SNAP_PATH.is_file():
        _SNAPSHOT_CACHE = (None, None)
        return None
    try:
        st_mtime = _WORKSPACE_SNAP_PATH.stat().st_mtime_ns
    except OSError:
        _SNAPSHOT_CACHE = (None, None)
        return None
    if _SNAPSHOT_CACHE is not None and _SNAPSHOT_CACHE[0] == st_mtime:
        return _SNAPSHOT_CACHE[1]
    _SNAPSHOT_CACHE = (None, None)
    try:
        snap = json.loads(_WORKSPACE_SNAP_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    rs = snap.get("robot_state") if isinstance(snap, dict) else None
    parsed_rs = rs if isinstance(rs, dict) else None
    _SNAPSHOT_CACHE = (st_mtime, parsed_rs)
    return parsed_rs


def _normalize_batch_pose_inputs(
    positions_m: Any,
    angles_deg: Any,
    quaternions_xyzw: Any,
    pose_kind: str,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """校验并广播批量目标位置与姿态数组，返回 ``(pos_arr (M,3), ang_arr (M,3)|None, quat_arr (M,4)|None)``。"""
    if pose_kind not in ("grasp", "flange"):
        raise ValueError(f"invalid_pose_kind: {pose_kind!r}; expected 'grasp' or 'flange'")

    pos_raw = np.asarray(positions_m, dtype=np.float64)
    pos_empty = pos_raw.size == 0
    if pos_empty:
        if pos_raw.ndim not in (1, 2) or (pos_raw.ndim == 2 and pos_raw.shape[1] != 3):
            raise ValueError(f"invalid_positions_m: expected (3,) or (N, 3), got {pos_raw.shape}")
        pos_is_single = False
        pos_2d = np.empty((0, 3), dtype=np.float64)
    elif pos_raw.ndim == 1:
        if pos_raw.shape != (3,):
            raise ValueError(f"invalid_positions_m: expected (3,) or (N, 3), got {pos_raw.shape}")
        pos_is_single = True
        pos_2d = pos_raw.reshape(1, 3)
    elif pos_raw.ndim == 2 and pos_raw.shape[1] == 3:
        pos_is_single = False
        pos_2d = pos_raw
    else:
        raise ValueError(f"invalid_positions_m: expected (3,) or (N, 3), got {pos_raw.shape}")
    if not np.isfinite(pos_2d).all():
        raise ValueError("invalid_positions_m: non-finite values")

    if pose_kind == "grasp":
        if angles_deg is None:
            raise ValueError("angles_deg is required when pose_kind='grasp'")
        ang_raw = np.asarray(angles_deg, dtype=np.float64)
        ang_empty = ang_raw.size == 0
        if ang_empty:
            if ang_raw.ndim not in (1, 2) or (ang_raw.ndim == 2 and ang_raw.shape[1] != 3):
                raise ValueError(f"invalid_angles_deg: expected (3,) or (N, 3), got {ang_raw.shape}")
            if not pos_empty:
                raise ValueError(f"positions_angles_length_mismatch: {pos_2d.shape[0]} vs 0")
            return pos_2d, np.empty((0, 3), dtype=np.float64), None
        if pos_empty:
            n_ang = 1 if ang_raw.ndim == 1 else ang_raw.shape[0]
            raise ValueError(f"positions_angles_length_mismatch: 0 vs {n_ang}")
        if ang_raw.ndim == 1:
            if ang_raw.shape != (3,):
                raise ValueError(f"invalid_angles_deg: expected (3,) or (N, 3), got {ang_raw.shape}")
            ang_2d = np.broadcast_to(ang_raw.reshape(1, 3), (pos_2d.shape[0], 3)).copy()
        elif ang_raw.ndim == 2 and ang_raw.shape[1] == 3:
            if pos_is_single:
                pos_2d = np.broadcast_to(pos_2d, (ang_raw.shape[0], 3)).copy()
            elif ang_raw.shape[0] != pos_2d.shape[0]:
                raise ValueError(f"positions_angles_length_mismatch: {pos_2d.shape[0]} vs {ang_raw.shape[0]}")
            ang_2d = ang_raw
        else:
            raise ValueError(f"invalid_angles_deg: expected (3,) or (N, 3), got {ang_raw.shape}")
        if not np.isfinite(ang_2d).all():
            raise ValueError("invalid_angles_deg: non-finite values")
        return pos_2d, ang_2d, None

    if quaternions_xyzw is None:
        raise ValueError("quaternions_xyzw is required when pose_kind='flange'")
    q_raw = np.asarray(quaternions_xyzw, dtype=np.float64)
    q_empty = q_raw.size == 0
    if q_empty:
        if q_raw.ndim not in (1, 2) or (q_raw.ndim == 2 and q_raw.shape[1] != 4):
            raise ValueError(f"invalid_quaternions_xyzw: expected (4,) or (N, 4), got {q_raw.shape}")
        if not pos_empty:
            raise ValueError(f"positions_quaternions_length_mismatch: {pos_2d.shape[0]} vs 0")
        return pos_2d, None, np.empty((0, 4), dtype=np.float64)
    if pos_empty:
        n_q = 1 if q_raw.ndim == 1 else q_raw.shape[0]
        raise ValueError(f"positions_quaternions_length_mismatch: 0 vs {n_q}")
    if q_raw.ndim == 1:
        if q_raw.shape != (4,):
            raise ValueError(f"invalid_quaternions_xyzw: expected (4,) or (N, 4), got {q_raw.shape}")
        q_2d = np.broadcast_to(q_raw.reshape(1, 4), (pos_2d.shape[0], 4)).copy()
    elif q_raw.ndim == 2 and q_raw.shape[1] == 4:
        if pos_is_single:
            pos_2d = np.broadcast_to(pos_2d, (q_raw.shape[0], 3)).copy()
        elif q_raw.shape[0] != pos_2d.shape[0]:
            raise ValueError(f"positions_quaternions_length_mismatch: {pos_2d.shape[0]} vs {q_raw.shape[0]}")
        q_2d = q_raw
    else:
        raise ValueError(f"invalid_quaternions_xyzw: expected (4,) or (N, 4), got {q_raw.shape}")
    if not np.isfinite(q_2d).all():
        raise ValueError("invalid_quaternions_xyzw: non-finite values")
    norms = np.linalg.norm(q_2d, axis=1, keepdims=True)
    if np.any(norms <= 1e-8):
        raise ValueError("quaternion_xyzw must have non-zero norm")
    return pos_2d, None, q_2d / norms


def _check_6r_poses_batch(
    arm: str,
    pos_2d: np.ndarray,
    ang_2d: np.ndarray | None,
    quat_2d: np.ndarray | None,
    *,
    pose_kind: str,
    contact_region: str,
    contact_depth_m: float | None,
    check_jaw_symmetry: bool,
    q_seed: Any,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None,
    eff_rs: dict[str, Any] | None,
    base_pose_world: np.ndarray | None,
    joint_limits_rad: Any,
    eff_table_z: float | None,
    pos_tol_m: float,
    rot_tol_rad: float,
) -> list[dict[str, Any]]:
    """纯 NumPy 向量化 6R 串联链批量可达性引擎（含三角不等式零假阴性臂展剪枝与 2-Pass 早停）。"""
    n_poses = pos_2d.shape[0]
    if n_poses == 0:
        return []
    if arm not in ARMS:
        raise ValueError(f"invalid_arm: {arm!r}; expected one of {tuple(ARMS)}")
    chain = resolve_6r_chain_spec(arm, robot_model=robot_model, joint_limits_rad=joint_limits_rad)

    if base_pose_world is not None:
        t_wb = np.asarray(base_pose_world, dtype=np.float64)
        if t_wb.shape != (4, 4) or not np.isfinite(t_wb).all():
            raise ValueError("invalid_base_pose_world: expected finite 4x4 matrix")
    else:
        t_wb = resolve_arm_base_transform(arm, eff_rs, robot_model=chain)

    r_bw = t_wb[:3, :3].T
    p_wb = t_wb[:3, 3]
    limits = chain.joint_limits_rad
    lim_lo = limits[:, 0]
    lim_hi = limits[:, 1]

    seed_vec: np.ndarray | None = None
    if q_seed is not None:
        seed_vec = _finite_vec(q_seed, 6, "q_seed")
    elif isinstance(eff_rs, dict):
        arm_q = ((eff_rs.get("arms") or {}).get(arm) or {}).get("q_rad")
        if isinstance(arm_q, (list, tuple)) and len(arm_q) == 6:
            seed_vec = _finite_vec(arm_q, 6, "q_rad")

    q_mid = 0.5 * (lim_lo + lim_hi)
    q_anchor = np.clip(seed_vec, lim_lo, lim_hi) if seed_vec is not None else q_mid
    ref_q = seed_vec if seed_vec is not None else q_mid
    seeds = _build_manifold_perturbation_seeds(q_anchor, lim_lo, lim_hi)
    k_chain = chain.to_kinematic_chain()
    if not (np.array_equal(k_chain.joint_limits_rad[:, 0], lim_lo) and np.array_equal(k_chain.joint_limits_rad[:, 1], lim_hi)):
        k_chain = k_chain.with_limits(np.column_stack([lim_lo, lim_hi]))

    offset_m = _resolve_contact_offset_m(contact_region=contact_region, contact_depth_m=contact_depth_m) if pose_kind == "grasp" else 0.0
    use_sym = bool(check_jaw_symmetry and pose_kind == "grasp")

    results: list[dict[str, Any] | None] = [None] * n_poses
    # 为所有合法位姿构建紧凑目标数组（启用夹爪对称时每个位姿展开为 [原始, 对称] 两条目标同批求解）
    t_pose_idx: list[int] = []
    t_is_twin: list[bool] = []
    t_ang_list: list[list[float] | None] = []
    t_flange_w: list[np.ndarray] = []
    t_pos_b_list: list[np.ndarray] = []
    t_rot_b_list: list[np.ndarray] = []

    for i in range(n_poses):
        pos_i = pos_2d[i]
        if pose_kind == "grasp":
            assert ang_2d is not None
            ang_i = ang_2d[i]
            out_of_bounds = any(
                not (lo_b - 1e-7 <= ang_i[k] <= hi_b + 1e-7)
                for k, (lo_b, hi_b) in enumerate(CANONICAL_ANGLE_BOUNDS_DEG)
            )
            if out_of_bounds:
                oob_rec: dict[str, Any] = dict(
                    reachable=False,
                    joint_q_rad=None,
                    pos_err_m=None,
                    rot_err_rad=None,
                    min_joint_margin_rad=None,
                    self_clearance_m=None,
                    table_clearance_m=None,
                    joint_travel_from_seed_rad=None,
                    flange_position_m=None,
                    reason="angles_out_of_canonical_bounds",
                )
                if use_sym:
                    oob_rec["selected_angles_deg"] = None
                    oob_rec["is_jaw_symmetric_twin"] = False
                results[i] = oob_rec
                continue
            cand_angs = [
                ([round(float(v), 4) for v in ang_i], False),
            ]
            if use_sym:
                cand_angs.append((jaw_symmetric_angles_deg(ang_i), True))
            for ang_c, is_tw in cand_angs:
                q_wxyz = angles_deg_to_quat_wxyz(float(ang_c[0]), float(ang_c[1]), float(ang_c[2]))
                r_w = quat_wxyz_to_matrix(q_wxyz)
                f_w = pos_i - offset_m * r_w[:, 0]
                t_pose_idx.append(i)
                t_is_twin.append(is_tw)
                t_ang_list.append(ang_c)
                t_flange_w.append(f_w)
                t_pos_b_list.append(r_bw @ (f_w - p_wb))
                t_rot_b_list.append(r_bw @ r_w)
        else:
            assert quat_2d is not None
            q_xyzw = quat_2d[i]
            r_w = quat_wxyz_to_matrix(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
            f_w = pos_i.copy()
            t_pose_idx.append(i)
            t_is_twin.append(False)
            t_ang_list.append(None)
            t_flange_w.append(f_w)
            t_pos_b_list.append(r_bw @ (f_w - p_wb))
            t_rot_b_list.append(r_bw @ r_w)

    n_targets = len(t_pose_idx)
    if n_targets == 0:
        return [r for r in results if r is not None]

    pos_b_all = np.asarray(t_pos_b_list, dtype=np.float64)
    rot_b_all = np.asarray(t_rot_b_list, dtype=np.float64)
    pose_idx_arr = np.asarray(t_pose_idx, dtype=np.int64)

    # 严格零假阴性几何臂展剪枝：超过三角不等式最大臂展球的目标直接跳过逆解求解器
    anchor_b, exact_reach_r = _chain_max_reach_m(k_chain)
    dist_anchor = np.linalg.norm(pos_b_all - anchor_b[None, :], axis=1)
    in_sphere = dist_anchor <= (exact_reach_r + pos_tol_m + 1e-4)

    # 逐目标保留最优评估分支（先由 Pass 1 / 几何剪枝填充，再仅对未获可行解的目标跑 Pass 2）
    target_records: list[dict[str, Any] | None] = [None] * n_targets
    target_travel: np.ndarray = np.full(n_targets, np.inf, dtype=np.float64)
    target_feasible: np.ndarray = np.zeros(n_targets, dtype=bool)
    pose_feasible: np.ndarray = np.zeros(n_poses, dtype=bool)

    # 处理球外不可达目标：仅计算一次 q_anchor 的正运动学得到真实有限残差
    out_idx = np.flatnonzero(~in_sphere)
    if out_idx.size > 0:
        p_a, r_a, _, orig_a = fk_batch_base(q_anchor[None, :], chain_spec=chain, prefer_numpy=True)
        p0_a, p1_a = _capsules_from_fk_base(r_a, orig_a, t_wb)
        s_a, tbl_a = _self_and_table_clearances(p0_a, p1_a, eff_table_z, capsule_radii_m=chain.capsule_radii_m)
        min_m_a = float(min(np.min(q_anchor - lim_lo), np.min(lim_hi - q_anchor)))
        pe_out = np.linalg.norm(pos_b_all[out_idx] - p_a[0][None, :], axis=1)
        _, re_out = _rotation_error_vec_base(np.broadcast_to(r_a, (out_idx.size, 3, 3)), rot_b_all[out_idx])
        travel_a = round(float(np.max(np.abs(q_anchor - ref_q))), 5) if seed_vec is not None else None
        q_a_round = [round(float(v), 6) for v in q_anchor]
        sc_a_val = round(float(s_a[0]), 5)
        tc_a_val = round(float(tbl_a[0]), 5) if eff_table_z is not None else None
        for k_pos, ti in enumerate(out_idx):
            target_records[int(ti)] = dict(
                reachable=False,
                joint_q_rad=q_a_round,
                pos_err_m=round(float(pe_out[k_pos]), 6),
                rot_err_rad=round(float(re_out[k_pos]), 6),
                min_joint_margin_rad=round(min_m_a, 6),
                self_clearance_m=sc_a_val,
                table_clearance_m=tc_a_val,
                joint_travel_from_seed_rad=travel_a,
                flange_position_m=[round(float(v), 5) for v in t_flange_w[int(ti)]],
                reason="workspace_out_of_reach",
            )

    def _eval_targets_with_seeds(t_indices: np.ndarray, cand_seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        m_sub = t_indices.size
        k_sub = cand_seeds.shape[0]
        q_mk, _, _ = _solve_ik_multi_pose_numpy(
            k_chain,
            pos_b_all[t_indices],
            rot_b_all[t_indices],
            cand_seeds,
            wrap_ref_rad=ref_q,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            max_iters=25,
        )
        q_flat = q_mk.reshape(m_sub * k_sub, 6)
        p_c, r_c, _, orig_b = fk_batch_base(q_flat, chain_spec=chain, prefer_numpy=True)
        t_pos_rep = np.repeat(pos_b_all[t_indices], k_sub, axis=0)
        t_rot_rep = np.repeat(rot_b_all[t_indices], k_sub, axis=0)
        p_e = np.linalg.norm(t_pos_rep - p_c, axis=1)
        _, r_e = _rotation_error_vec_base(r_c, t_rot_rep)
        min_m = np.minimum(np.min(q_flat - lim_lo[None, :], axis=1), np.min(lim_hi[None, :] - q_flat, axis=1))
        p0w, p1w = _capsules_from_fk_base(r_c, orig_b, t_wb)
        s_clr, t_clr = _self_and_table_clearances(p0w, p1w, eff_table_z, capsule_radii_m=chain.capsule_radii_m)
        c_m = (p_e <= pos_tol_m) & (r_e <= rot_tol_rad)
        l_m = min_m >= -1e-6
        f_m = c_m & l_m & (s_clr >= 0.0) & (t_clr >= 0.0)
        return (
            q_flat.reshape(m_sub, k_sub, 6),
            orig_b.reshape(m_sub, k_sub, 7, 3),
            p_e.reshape(m_sub, k_sub),
            r_e.reshape(m_sub, k_sub),
            min_m.reshape(m_sub, k_sub),
            s_clr.reshape(m_sub, k_sub),
            t_clr.reshape(m_sub, k_sub),
            c_m.reshape(m_sub, k_sub),
            l_m.reshape(m_sub, k_sub),
            f_m.reshape(m_sub, k_sub),
        )

    def _finalize_target_record(
        ti: int,
        qb: np.ndarray,
        orig_b: np.ndarray,
        p_e: np.ndarray,
        r_e: np.ndarray,
        min_m: np.ndarray,
        s_clr: np.ndarray,
        t_clr: np.ndarray,
        c_m: np.ndarray,
        l_m: np.ndarray,
        f_m: np.ndarray,
    ) -> tuple[dict[str, Any], float, bool]:
        travel_ref = np.sum(np.abs(qb - ref_q[None, :]), axis=1)
        if np.any(f_m):
            c_idx = np.flatnonzero(f_m)
            best = int(c_idx[int(np.argmin(travel_ref[c_idx]))])
            reason = "ok"
            reachable = True
        elif np.any(c_m):
            c_idx = np.flatnonzero(c_m)
            best = int(c_idx[int(np.argmin(travel_ref[c_idx]))])
            if not l_m[best]:
                reason = "joint_limit_exceeded"
            elif t_clr[best] < 0.0:
                reason = "arm_body_below_table"
            else:
                reason = "self_collision"
            reachable = False
        else:
            best = int(np.argmin(p_e + 0.20 * r_e))
            j2_pos_b = orig_b[best, 2, :]
            dist_shoulder = float(np.linalg.norm(pos_b_all[ti] - j2_pos_b))
            reason = "workspace_out_of_reach" if dist_shoulder > chain.max_reach_m else "ik_unconverged"
            reachable = False

        q_sel = np.clip(qb[best], lim_lo, lim_hi) if reachable else qb[best]
        rec = dict(
            reachable=bool(reachable),
            joint_q_rad=[round(float(v), 6) for v in q_sel],
            pos_err_m=round(float(p_e[best]), 6),
            rot_err_rad=round(float(r_e[best]), 6),
            min_joint_margin_rad=round(float(min_m[best]), 6),
            self_clearance_m=round(float(s_clr[best]), 5),
            table_clearance_m=round(float(t_clr[best]), 5) if eff_table_z is not None else None,
            joint_travel_from_seed_rad=round(float(np.max(np.abs(q_sel - ref_q))), 5) if seed_vec is not None else None,
            flange_position_m=[round(float(v), 5) for v in t_flange_w[ti]],
            reason=reason,
        )
        return rec, float(travel_ref[best]), reachable

    in_idx = np.flatnonzero(in_sphere)
    if in_idx.size > 0:
        # Pass 1：全体球内目标仅用 2 个主初值并行求解，绝大多数可达目标一次收敛即止
        p1 = _eval_targets_with_seeds(in_idx, seeds[:2])
        p1_has_feas = np.any(p1[9], axis=1)
        for local_i in np.flatnonzero(p1_has_feas):
            ti = int(in_idx[int(local_i)])
            rec, tr_val, is_ok = _finalize_target_record(ti, *(arr[int(local_i)] for arr in p1))
            target_records[ti] = rec
            target_travel[ti] = tr_val
            target_feasible[ti] = is_ok
            if is_ok:
                pose_feasible[int(pose_idx_arr[ti])] = True

        # Pass 2：仅对 Pass 1 未获可行解的位姿目标展开剩余 11 个流形扰动初值
        rem_local = np.flatnonzero(~p1_has_feas & ~pose_feasible[pose_idx_arr[in_idx]])
        if rem_local.size > 0 and seeds.shape[0] > 2:
            rem_t_idx = in_idx[rem_local]
            p2 = _eval_targets_with_seeds(rem_t_idx, seeds[2:])
            for r_i, local_i in enumerate(rem_local):
                ti = int(in_idx[int(local_i)])
                merged = tuple(np.concatenate((p1[k][int(local_i)], p2[k][r_i]), axis=0) for k in range(10))
                rec, tr_val, is_ok = _finalize_target_record(ti, *merged)
                target_records[ti] = rec
                target_travel[ti] = tr_val
                target_feasible[ti] = is_ok
                if is_ok:
                    pose_feasible[int(pose_idx_arr[ti])] = True

        # 若对称目标因孪生分支已在 Pass 1 成功而跳过 Pass 2，补齐其 Pass 1 诊断记录
        for local_i in np.flatnonzero(~p1_has_feas):
            ti = int(in_idx[int(local_i)])
            if target_records[ti] is None:
                rec, tr_val, is_ok = _finalize_target_record(ti, *(arr[int(local_i)] for arr in p1))
                target_records[ti] = rec
                target_travel[ti] = tr_val
                target_feasible[ti] = is_ok

    # 按原始位姿索引汇总结果（启用夹爪对称时，优先保留行程更短的可行分支，同行程优先原始朝向）
    pose_to_targets: dict[int, list[int]] = {}
    for ti, pi in enumerate(t_pose_idx):
        pose_to_targets.setdefault(pi, []).append(ti)

    for pi, t_list in pose_to_targets.items():
        if not use_sym:
            results[pi] = target_records[t_list[0]]
            continue
        feas_t = [ti for ti in t_list if target_feasible[ti]]
        if feas_t:
            win_ti = min(feas_t, key=lambda ti: (round(float(target_travel[ti]), 6), 1 if t_is_twin[ti] else 0))
            rec_out = dict(target_records[win_ti] or {})
            rec_out["selected_angles_deg"] = t_ang_list[win_ti]
            rec_out["is_jaw_symmetric_twin"] = bool(t_is_twin[win_ti])
            results[pi] = rec_out
        else:
            prim_ti = t_list[0]
            rec_out = dict(target_records[prim_ti] or {})
            rec_out["selected_angles_deg"] = None
            rec_out["is_jaw_symmetric_twin"] = False
            results[pi] = rec_out

    return [r for r in results if r is not None]


def _check_ndof_poses_batch(
    ndof_ctx: Mapping[str, Any],
    pos_2d: np.ndarray,
    ang_2d: np.ndarray | None,
    quat_2d: np.ndarray | None,
    *,
    pose_kind: str,
    contact_region: str,
    contact_depth_m: float | None,
    check_jaw_symmetry: bool,
    q_seed: Any,
    eff_rs: dict[str, Any] | None,
    base_pose_world: np.ndarray | None,
    eff_table_z: float | None,
    pos_tol_m: float,
    rot_tol_rad: float,
    approach_tol_rad: float | None,
    roll_tol_rad: float | None,
) -> list[dict[str, Any]]:
    """N 自由度通用串联链批量可达性检查：``dof >= 6`` 走纯 NumPy 向量化多初值内核，``dof < 6`` 走位置优先精确求解。"""
    n_poses = pos_2d.shape[0]
    if n_poses == 0:
        return []
    dof = int(ndof_ctx["dof"])
    sym_order = int(ndof_ctx["sym_order"])
    has_pi_sym = sym_order == 0 or (sym_order >= 2 and sym_order % 2 == 0)
    use_sym = bool(check_jaw_symmetry and pose_kind == "grasp")
    R_top = _ndof_top_down_rot(ndof_ctx)
    R_top_inv = R_top.T
    a_loc = np.asarray(ndof_ctx["approach_local"], dtype=np.float64)
    R_sym_loc = _rodrigues_local(a_loc, math.pi) if has_pi_sym else np.eye(3, dtype=np.float64)
    tolerances = _effective_orientation_tolerances(rot_tol_rad, approach_tol_rad, roll_tol_rad)

    # 少于 6 自由度（如 5 轴 SO-101）保留严格位置优先任务序，确保姿态不可达时位置残差仍精确
    if dof < 6:
        out_low: list[dict[str, Any]] = []
        for i in range(n_poses):
            res = _check_ndof_pose_reachability(
                ndof_ctx,
                position_m=pos_2d[i],
                angles_deg=(ang_2d[i] if ang_2d is not None else None),
                quaternion_xyzw=(quat_2d[i] if quat_2d is not None else None),
                pose_kind=pose_kind,
                contact_region=contact_region,
                contact_depth_m=contact_depth_m,
                q_seed=q_seed,
                eff_rs=eff_rs,
                base_pose_world=base_pose_world,
                eff_table_z=eff_table_z,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
                approach_tol_rad=approach_tol_rad,
                roll_tol_rad=roll_tol_rad,
            )
            if use_sym:
                res["selected_angles_deg"] = res["achieved_angles_deg"] if res["reachable"] else None
                res["is_jaw_symmetric_twin"] = False
            out_low.append(res)
        return out_low

    # dof >= 6（如 7 轴 Franka Panda）：批量纯 NumPy 向量化多初值求解 + 零假阴性臂展剪枝
    t_wb, seed_vec = _ndof_resolve_base_and_seed(ndof_ctx, eff_rs, q_seed, base_pose_world)
    r_wb = t_wb[:3, :3]
    p_wb = t_wb[:3, 3]
    r_bw = r_wb.T
    limits = np.asarray(ndof_ctx["limits"], dtype=np.float64)
    lim_lo, lim_hi = limits[:, 0], limits[:, 1]
    q_ref = seed_vec if seed_vec is not None else np.asarray(ndof_ctx["home_q"], dtype=np.float64)
    q_anchor = np.clip(q_ref, lim_lo, lim_hi)
    k_chain = ndof_ctx["k_chain"]
    seeds = _build_manifold_perturbation_seeds(q_anchor, lim_lo, lim_hi)

    if pose_kind == "grasp":
        if contact_depth_m is not None:
            depth = float(contact_depth_m)
            if not (float(ndof_ctx["min_depth_m"]) - 1e-6 <= depth <= float(ndof_ctx["max_depth_m"]) + 1e-6):
                raise ValueError(f"contact_depth_m_out_of_range: {depth}")
        else:
            presets = ndof_ctx["contact_presets_m"]
            depth = float(presets.get(contact_region, presets.get("pad_center", 0.0)))
        offset_m = float(ndof_ctx["grasp_offset_m"]) - depth
    else:
        offset_m = 0.0

    results: list[dict[str, Any] | None] = [None] * n_poses
    t_pose_idx: list[int] = []
    t_is_twin: list[bool] = []
    t_flange_w: list[np.ndarray] = []
    t_rot_w: list[np.ndarray] = []
    t_pos_b_list: list[np.ndarray] = []
    t_rot_b_list: list[np.ndarray] = []

    for i in range(n_poses):
        pos_i = pos_2d[i]
        if pose_kind == "grasp":
            assert ang_2d is not None
            ang_i = ang_2d[i]
            if any(not (lo_b - 1e-7 <= ang_i[k] <= hi_b + 1e-7) for k, (lo_b, hi_b) in enumerate(CANONICAL_ANGLE_BOUNDS_DEG)):
                oob = dict(
                    reachable=False,
                    joint_q_rad=None,
                    pos_err_m=None,
                    rot_err_rad=None,
                    approach_err_rad=None,
                    roll_err_rad=None,
                    achieved_angles_deg=None,
                    min_joint_margin_rad=None,
                    self_clearance_m=None,
                    table_clearance_m=None,
                    joint_travel_from_seed_rad=None,
                    flange_position_m=None,
                    effective_tolerances=dict(pos_tol_m=float(pos_tol_m), **tolerances),
                    reason="angles_out_of_canonical_bounds",
                )
                if use_sym:
                    oob["selected_angles_deg"] = None
                    oob["is_jaw_symmetric_twin"] = False
                results[i] = oob
                continue
            r_orig = _euler_xyz_deg_to_mat(float(ang_i[0]), float(ang_i[1]), float(ang_i[2])) @ R_top
            cands = [(r_orig, False)]
            if use_sym and has_pi_sym:
                cands.append((r_orig @ R_sym_loc, True))
            for r_w, is_tw in cands:
                f_w = pos_i - offset_m * (r_w @ a_loc)
                t_pose_idx.append(i)
                t_is_twin.append(is_tw)
                t_flange_w.append(f_w)
                t_rot_w.append(r_w)
                t_pos_b_list.append(r_bw @ (f_w - p_wb))
                t_rot_b_list.append(r_bw @ r_w)
        else:
            assert quat_2d is not None
            q_xyzw = quat_2d[i]
            r_w = quat_wxyz_to_matrix(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
            f_w = pos_i.copy()
            t_pose_idx.append(i)
            t_is_twin.append(False)
            t_flange_w.append(f_w)
            t_rot_w.append(r_w)
            t_pos_b_list.append(r_bw @ (f_w - p_wb))
            t_rot_b_list.append(r_bw @ r_w)

    n_targets = len(t_pose_idx)
    if n_targets == 0:
        return [r for r in results if r is not None]

    pos_b_all = np.asarray(t_pos_b_list, dtype=np.float64)
    rot_b_all = np.asarray(t_rot_b_list, dtype=np.float64)
    rot_w_all = np.asarray(t_rot_w, dtype=np.float64)
    flange_w_all = np.asarray(t_flange_w, dtype=np.float64)
    ori_tol_solve = min(tolerances.values())

    anchor_b, exact_reach_r = _chain_max_reach_m(k_chain)
    in_sphere = np.linalg.norm(pos_b_all - anchor_b[None, :], axis=1) <= (exact_reach_r + pos_tol_m + 1e-4)

    target_records: list[dict[str, Any] | None] = [None] * n_targets
    target_travel = np.full(n_targets, np.inf, dtype=np.float64)
    target_feasible = np.zeros(n_targets, dtype=bool)

    def _build_ndof_record(ti: int, q_sol: np.ndarray, pos_b_ach: np.ndarray, rot_b_ach: np.ndarray) -> tuple[dict[str, Any], float, bool]:
        r_ach = r_wb @ rot_b_ach
        p_ach = r_wb @ pos_b_ach + p_wb
        pos_err = float(np.linalg.norm(p_ach - flange_w_all[ti]))
        rot_err = math.acos(float(np.clip((np.trace(r_ach.T @ rot_w_all[ti]) - 1.0) / 2.0, -1.0, 1.0)))
        app_err, r_err = _orientation_components(r_ach, rot_w_all[ti], a_loc)
        min_margin = float(min(np.min(q_sol - lim_lo), np.min(lim_hi - q_sol)))
        table_clr: float | None = None
        if eff_table_z is not None:
            # 与 _check_ndof_pose_reachability 同源：经 _fk_manifest 校验全部子连杆（含末端关节、手掌、指爪与相机连杆）杜绝假阳性
            state_map = {jn: float(val) for jn, val in zip(ndof_ctx["joint_names"], q_sol)}
            poses = _fk_manifest(ndof_ctx["manifest"], state_map, T_world_base=t_wb, require_source_kind=False)
            zs = [
                float(mat[2, 3]) - NDOF_TABLE_LINK_RADIUS_M
                for lname, mat in poses.items()
                if lname != ndof_ctx["base_link"]
            ]
            table_clr = float(min(zs) - eff_table_z) if zs else None
        if "rot_tol_rad" in tolerances:
            orient_ok = rot_err <= tolerances["rot_tol_rad"]
        else:
            orient_ok = app_err <= tolerances["approach_tol_rad"] and r_err <= tolerances["roll_tol_rad"]
        pos_ok = pos_err <= float(pos_tol_m)
        lim_ok = min_margin >= -1e-6
        tbl_ok = True if table_clr is None else (table_clr >= 0.0)
        reachable = pos_ok and orient_ok and lim_ok and tbl_ok
        if reachable:
            reason = "ok"
        elif not pos_ok:
            reason = "ik_unconverged"
        elif not lim_ok:
            reason = "joint_limit_exceeded"
        elif not orient_ok:
            reason = "orientation_out_of_tolerance"
        else:
            reason = "arm_body_below_table"
        q_sel = np.clip(q_sol, lim_lo, lim_hi) if reachable else q_sol
        rec = dict(
            reachable=bool(reachable),
            joint_q_rad=[round(float(v), 6) for v in q_sel],
            pos_err_m=round(pos_err, 6),
            rot_err_rad=round(rot_err, 6),
            approach_err_rad=round(app_err, 6),
            roll_err_rad=round(r_err, 6),
            achieved_angles_deg=_mat_to_euler_xyz_deg(r_ach @ R_top_inv),
            min_joint_margin_rad=round(min_margin, 6),
            self_clearance_m=None,
            table_clearance_m=round(float(table_clr), 5) if table_clr is not None else None,
            joint_travel_from_seed_rad=round(float(np.max(np.abs(q_sel - q_ref))), 5) if seed_vec is not None else None,
            flange_position_m=[round(float(v), 5) for v in flange_w_all[ti]],
            effective_tolerances=dict(pos_tol_m=float(pos_tol_m), **tolerances),
            reason=reason,
        )
        return rec, float(np.sum(np.abs(q_sel - q_ref))), reachable

    out_idx = np.flatnonzero(~in_sphere)
    if out_idx.size > 0:
        p_a, r_a, _, _ = _fk_batch(k_chain, q_anchor[None, :], prefer_numpy=True)
        for ti in out_idx:
            rec, tr_v, ok_v = _build_ndof_record(int(ti), q_anchor, p_a[0], r_a[0])
            target_records[int(ti)] = rec
            target_travel[int(ti)] = tr_v
            target_feasible[int(ti)] = ok_v

    in_idx = np.flatnonzero(in_sphere)
    if in_idx.size > 0:
        def _eval_ndof_pass(t_sub: np.ndarray, s_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            m_s = t_sub.size
            k_s = s_sub.shape[0]
            q_mk, _, _ = _solve_ik_multi_pose_numpy(
                k_chain,
                pos_b_all[t_sub],
                rot_b_all[t_sub],
                s_sub,
                wrap_ref_rad=q_ref,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=ori_tol_solve,
                max_iters=35,
            )
            q_flat = q_mk.reshape(m_s * k_s, dof)
            p_c, r_c, _, _ = _fk_batch(k_chain, q_flat, prefer_numpy=True)
            t_pos_rep = np.repeat(pos_b_all[t_sub], k_s, axis=0)
            t_rot_rep = np.repeat(rot_b_all[t_sub], k_s, axis=0)
            pe = np.linalg.norm(t_pos_rep - p_c, axis=1)
            _, re = _rotation_error_vec_base(r_c, t_rot_rep)
            return (
                q_flat.reshape(m_s, k_s, dof),
                p_c.reshape(m_s, k_s, 3),
                r_c.reshape(m_s, k_s, 3, 3),
                pe.reshape(m_s, k_s),
                re.reshape(m_s, k_s),
            )

        p1 = _eval_ndof_pass(in_idx, seeds[:2])
        p1_done = np.zeros(in_idx.size, dtype=bool)
        for li in range(in_idx.size):
            ti = int(in_idx[li])
            best_ok: tuple[float, dict[str, Any]] | None = None
            for ki in range(p1[0].shape[1]):
                rec, tr_v, ok_v = _build_ndof_record(ti, p1[0][li, ki], p1[1][li, ki], p1[2][li, ki])
                if ok_v and (best_ok is None or tr_v < best_ok[0]):
                    best_ok = (tr_v, rec)
            if best_ok is not None:
                p1_done[li] = True
                target_records[ti] = best_ok[1]
                target_travel[ti] = best_ok[0]
                target_feasible[ti] = True

        rem_li = np.flatnonzero(~p1_done)
        if rem_li.size > 0:
            p2 = _eval_ndof_pass(in_idx[rem_li], seeds[2:8])
            for ri, li in enumerate(rem_li):
                ti = int(in_idx[int(li)])
                q_all = np.concatenate((p1[0][int(li)], p2[0][ri]), axis=0)
                p_all = np.concatenate((p1[1][int(li)], p2[1][ri]), axis=0)
                r_all = np.concatenate((p1[2][int(li)], p2[2][ri]), axis=0)
                pe_all = np.concatenate((p1[3][int(li)], p2[3][ri]), axis=0)
                re_all = np.concatenate((p1[4][int(li)], p2[4][ri]), axis=0)
                best_ok = None
                for ki in range(q_all.shape[0]):
                    rec, tr_v, ok_v = _build_ndof_record(ti, q_all[ki], p_all[ki], r_all[ki])
                    if ok_v and (best_ok is None or tr_v < best_ok[0]):
                        best_ok = (tr_v, rec)
                if best_ok is not None:
                    target_records[ti] = best_ok[1]
                    target_travel[ti] = best_ok[0]
                    target_feasible[ti] = True
                else:
                    best_k = int(np.argmin(pe_all + 0.20 * re_all))
                    rec, tr_v, ok_v = _build_ndof_record(ti, q_all[best_k], p_all[best_k], r_all[best_k])
                    target_records[ti] = rec
                    target_travel[ti] = tr_v
                    target_feasible[ti] = ok_v

    pose_to_targets: dict[int, list[int]] = {}
    for ti, pi in enumerate(t_pose_idx):
        pose_to_targets.setdefault(pi, []).append(ti)
    for pi, t_list in pose_to_targets.items():
        if not use_sym:
            results[pi] = target_records[t_list[0]]
            continue
        feas_t = [ti for ti in t_list if target_feasible[ti]]
        if feas_t:
            win_ti = min(feas_t, key=lambda ti: (round(float(target_travel[ti]), 6), 1 if t_is_twin[ti] else 0))
            rec_out = dict(target_records[win_ti] or {})
            rec_out["selected_angles_deg"] = rec_out["achieved_angles_deg"]
            rec_out["is_jaw_symmetric_twin"] = bool(t_is_twin[win_ti])
            results[pi] = rec_out
        else:
            rec_out = dict(target_records[t_list[0]] or {})
            rec_out["selected_angles_deg"] = None
            rec_out["is_jaw_symmetric_twin"] = False
            results[pi] = rec_out

    return [r for r in results if r is not None]


def check_poses_reachability_batch(
    arm: str,
    positions_m: Any,
    angles_deg: Any = None,
    *,
    quaternions_xyzw: Any = None,
    pose_kind: str = "grasp",
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    check_jaw_symmetry: bool = False,
    q_seed: Any = None,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None = None,
    robot_state: dict[str, Any] | None = None,
    base_pose_world: np.ndarray | None = None,
    joint_limits_rad: Any = None,
    table_z_m: float | None = None,
    pos_tol_m: float = 0.002,
    rot_tol_rad: float = 0.02,
    approach_tol_rad: float | None = None,
    roll_tol_rad: float | None = None,
) -> list[dict[str, Any]]:
    """批量向量化检验单臂一组三维目标位姿的逆运动学可达性、关节限位裕度与单臂自碰撞净空。

    参数:
        arm: 目标机械臂名称（本机器人臂名，如 `'left'` 或 `'right'`）。
        positions_m: 形状 `(N, 3)` 或 `(3,)`（自动广播）的世界系目标位置，单位 `m`。
        angles_deg: 形状 `(N, 3)` 或 `(3,)`（自动广播）的夹爪姿态角 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`（`pose_kind='grasp'` 时必填）。
        quaternions_xyzw: 形状 `(N, 4)` 或 `(4,)` 的法兰四元数 `[qx, qy, qz, qw]`（`pose_kind='flange'` 时必填）。
        pose_kind: 位姿语义模式，`'grasp'`（默认）或 `'flange'`。
        contact_region: 接触截面名称（`'pad_center'` | `'finger_middle'` | `'fingertip'`），默认 `'pad_center'`。
        contact_depth_m: 可选自定义接触截面深度偏移，单位 `m`，默认 `None`。
        check_jaw_symmetry: 是否同时评估绕接近轴 `180 deg` 翻转的平行夹爪对称等价姿态，默认 `False`。
        q_seed: 可选逆解初值关节角，单位 `rad`；省略时从 `robot_state` 或工作区快照读取。
        robot_model: 可选运行时机器人运动学模型字典或 `Serial6RChainSpec`。
        robot_state: 可选实测机器人状态字典；省略时尝试读取沙盒 `_spatial_snapshot.json`。
        base_pose_world: 可选显式 `4x4` `T_world_base` 基座齐次变换矩阵（平移单位 `m`）。
        joint_limits_rad: 可选 `(N_dof, 2)` 关节角上下限数组，单位 `rad`。
        table_z_m: 可选显式支撑面高度，单位 `m`；默认 `None`。
        pos_tol_m: 可达位置残差上限，单位 `m`（`> 0`），默认 `0.002 m`。
        rot_tol_rad: 可达姿态测地角残差上限，单位 `rad`（`> 0`），默认 `0.02 rad`。
        approach_tol_rad / roll_tol_rad: 可选分量姿态上限，单位 `rad`（仅 N 自由度链支持）。

    返回:
        与输入一一对应的结果字典列表，元素结构同 `check_pose_reachability`；
        当 `check_jaw_symmetry=True` 时额外包含 `selected_angles_deg`（`deg`）与 `is_jaw_symmetric_twin`（`bool`）。

    示例:
        `res = check_poses_reachability_batch('right', [[0.18, -0.15, 0.82], [0.22, -0.15, 0.85]], [0.0, 0.0, -30.0])`
    """
    if pos_tol_m <= 0 or rot_tol_rad <= 0:
        raise ValueError("pos_tol_m and rot_tol_rad must be positive")
    _effective_orientation_tolerances(rot_tol_rad, approach_tol_rad, roll_tol_rad)
    eff_table_z: float | None = None
    if table_z_m is not None:
        eff_table_z = float(table_z_m)
        if not math.isfinite(eff_table_z):
            raise ValueError("invalid_table_z_m: expected finite number or None")

    pos_2d, ang_2d, quat_2d = _normalize_batch_pose_inputs(positions_m, angles_deg, quaternions_xyzw, pose_kind)
    if pos_2d.shape[0] == 0:
        return []

    eff_rs = (
        robot_state
        if robot_state is not None
        else (_autoload_workspace_robot_state() if (base_pose_world is None or q_seed is None) else None)
    )
    ndof_ctx = _resolve_ndof_context(arm, robot_model, eff_rs, q_seed=q_seed, joint_limits_rad=joint_limits_rad)
    if ndof_ctx is not None:
        return _check_ndof_poses_batch(
            ndof_ctx,
            pos_2d,
            ang_2d,
            quat_2d,
            pose_kind=pose_kind,
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            check_jaw_symmetry=check_jaw_symmetry,
            q_seed=q_seed,
            eff_rs=eff_rs,
            base_pose_world=base_pose_world,
            eff_table_z=eff_table_z,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            approach_tol_rad=approach_tol_rad,
            roll_tol_rad=roll_tol_rad,
        )
    if approach_tol_rad is not None or roll_tol_rad is not None:
        raise ValueError("approach_tol_rad_and_roll_tol_rad_need_an_ndof_chain: the 6R check judges orientation with rot_tol_rad")
    return _check_6r_poses_batch(
        arm,
        pos_2d,
        ang_2d,
        quat_2d,
        pose_kind=pose_kind,
        contact_region=contact_region,
        contact_depth_m=contact_depth_m,
        check_jaw_symmetry=check_jaw_symmetry,
        q_seed=q_seed,
        robot_model=robot_model,
        eff_rs=eff_rs,
        base_pose_world=base_pose_world,
        joint_limits_rad=joint_limits_rad,
        eff_table_z=eff_table_z,
        pos_tol_m=pos_tol_m,
        rot_tol_rad=rot_tol_rad,
    )


def check_pose_reachability(
    arm: str,
    position_m: Any,
    angles_deg: Any = None,
    *,
    quaternion_xyzw: Any = None,
    pose_kind: str = "grasp",
    contact_region: str = "pad_center",
    contact_depth_m: float | None = None,
    q_seed: Any = None,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None = None,
    robot_state: dict[str, Any] | None = None,
    base_pose_world: np.ndarray | None = None,
    joint_limits_rad: Any = None,
    table_z_m: float | None = None,
    pos_tol_m: float = 0.002,
    rot_tol_rad: float = 0.02,
    approach_tol_rad: float | None = None,
    roll_tol_rad: float | None = None,
) -> dict[str, Any]:
    """检验单臂三维目标位姿的逆运动学可达性（ARX X5 为 6R 解析链，其余机器人为其 N 自由度运动学链）、关节限位裕度、
    单臂自碰撞（仅 6R 链有连杆胶囊模型；N 自由度链 `self_clearance_m=None` 表示未检查）及可选支撑面净空。

    参数:
        arm: 目标机械臂名称，取值 `'left'` 或 `'right'`。
        position_m: 目标三维坐标 `[x, y, z]`，单位 `m`（`env_origin` 世界系）。`pose_kind='grasp'` 时为夹爪接触参考点；
            `pose_kind='flange'` 时为 `link6` 法兰中心。
        angles_deg: 夹爪姿态角 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`（规范域 `[-180,180] x [-90,90] x [-180,180]`）；
            `pose_kind='grasp'` 时必填。
        quaternion_xyzw: 可选 `link6` 法兰单位四元数 `[qx, qy, qz, qw]`（无量纲），`pose_kind='flange'` 时必填。
        pose_kind: 位姿语义模式，`'grasp'`（默认）或 `'flange'`。
        contact_region: 接触截面名称（`'pad_center'` | `'finger_middle'` | `'fingertip'`），默认 `'pad_center'`。
        contact_depth_m: 可选自定义接触截面深度偏移，单位 `m`（范围 `[-0.0075, 0.0625]`），默认 `None`。
        q_seed: 可选逆解初值 6 轴关节角 `[q1..q6]`，单位 `rad`；省略时从 `robot_state` 读取，再无则取关节限位中点并做均匀确定性流形扰动。
        robot_model: 可选运行时机器人运动学模型字典或 `Serial6RChainSpec`；省略时使用 ARX X5 URDF 硬件规格。
        robot_state: 可选实测机器人状态字典；省略时在沙盒内尝试读取预载 `_spatial_snapshot.json`。
        base_pose_world: 可选显式 `4x4` `T_world_base` 齐次变换矩阵（平移单位 `m`）。
        joint_limits_rad: 可选 `(6, 2)` 关节角上下限数组，单位 `rad`。
        table_z_m: 可选显式支撑面高度，单位 `m`；默认 `None`（不假设任何固定桌面高度，仅显式给定时检查结构件潜入支撑面）。
        pos_tol_m: 运动学可达位置残差上限，单位 `m`（`> 0`），默认 `0.002 m`。
        rot_tol_rad: 运动学可达姿态残差上限（达成与目标姿态间的测地角），单位 `rad`（`> 0`），默认 `0.02 rad`；
            原样生效，不按自由度放宽。
        approach_tol_rad: 可选接近轴夹角上限，单位 `rad`（`> 0`，`>= pi` 表示接近方向自由）；与 `roll_tol_rad`
            任一给定时改为分量判定（未给定分量取 `rot_tol_rad`），语义同 robot_action `approach_tolerance_rad`。
            仅 N 自由度链支持（ARX X5 6R 链给定时报错）。例：5 自由度臂远处俯视抓取 `approach_tol_rad=0.35`。
        roll_tol_rad: 可选绕接近轴滚转残差上限，单位 `rad`（`> 0`，`>= pi` 表示夹爪朝向自由），语义同
            robot_action `roll_tolerance_rad`；仅 N 自由度链支持。

    返回:
        字典 `{reachable, joint_q_rad, pos_err_m, rot_err_rad, min_joint_margin_rad, self_clearance_m, table_clearance_m, joint_travel_from_seed_rad, flange_position_m, reason}`；
        N 自由度链另含 `approach_err_rad`、`roll_err_rad`（`rad`，同上分量定义）、`achieved_angles_deg`（逆解关节角正解得到的
        实际姿态角 `deg`）与 `effective_tolerances`（实际使用的判定上限）。`reason` 取值 `ok`、`ik_unconverged`（位置未达）、
        `joint_limit_exceeded`、`orientation_out_of_tolerance`（位置可达但姿态超限）、`arm_body_below_table`、
        `angles_out_of_canonical_bounds`。

    示例:
        `res = check_pose_reachability('right', [0.18, -0.15, 0.82], [0.0, 0.0, -30.0])`
    """
    pos_in = _finite_vec(position_m, 3, "position_m")
    if pos_tol_m <= 0 or rot_tol_rad <= 0:
        raise ValueError("pos_tol_m and rot_tol_rad must be positive")
    _effective_orientation_tolerances(rot_tol_rad, approach_tol_rad, roll_tol_rad)
    eff_table_z: float | None = None
    if table_z_m is not None:
        eff_table_z = float(table_z_m)
        if not math.isfinite(eff_table_z):
            raise ValueError("invalid_table_z_m: expected finite number or None")

    eff_rs = (
        robot_state
        if robot_state is not None
        else (_autoload_workspace_robot_state() if (base_pose_world is None or q_seed is None) else None)
    )
    ndof_ctx = _resolve_ndof_context(arm, robot_model, eff_rs, q_seed=q_seed, joint_limits_rad=joint_limits_rad)
    if ndof_ctx is not None:
        return _check_ndof_pose_reachability(
            ndof_ctx,
            position_m=pos_in,
            angles_deg=angles_deg,
            quaternion_xyzw=quaternion_xyzw,
            pose_kind=pose_kind,
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            q_seed=q_seed,
            eff_rs=eff_rs,
            base_pose_world=base_pose_world,
            eff_table_z=eff_table_z,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            approach_tol_rad=approach_tol_rad,
            roll_tol_rad=roll_tol_rad,
        )
    if approach_tol_rad is not None or roll_tol_rad is not None:
        raise ValueError("approach_tol_rad_and_roll_tol_rad_need_an_ndof_chain: the 6R check judges orientation with rot_tol_rad")
    if pose_kind == "grasp":
        if angles_deg is None:
            raise ValueError("angles_deg is required when pose_kind='grasp'")
        ang_2d = _finite_vec(angles_deg, 3, "angles_deg").reshape(1, 3)
        quat_2d = None
    elif pose_kind == "flange":
        if quaternion_xyzw is None:
            raise ValueError("quaternion_xyzw is required when pose_kind='flange'")
        q_xyzw = _finite_vec(quaternion_xyzw, 4, "quaternion_xyzw")
        q_norm = float(np.linalg.norm(q_xyzw))
        if q_norm <= 1e-8:
            raise ValueError("quaternion_xyzw must have non-zero norm")
        ang_2d = None
        quat_2d = (q_xyzw / q_norm).reshape(1, 4)
    else:
        raise ValueError(f"invalid_pose_kind: {pose_kind!r}; expected 'grasp' or 'flange'")

    return _check_6r_poses_batch(
        arm,
        pos_in.reshape(1, 3),
        ang_2d,
        quat_2d,
        pose_kind=pose_kind,
        contact_region=contact_region,
        contact_depth_m=contact_depth_m,
        check_jaw_symmetry=False,
        q_seed=q_seed,
        robot_model=robot_model,
        eff_rs=eff_rs,
        base_pose_world=base_pose_world,
        joint_limits_rad=joint_limits_rad,
        eff_table_z=eff_table_z,
        pos_tol_m=pos_tol_m,
        rot_tol_rad=rot_tol_rad,
    )[0]


_DEFAULT_CHECK_POSE_REACHABILITY = check_pose_reachability


def _check_joint_travel_admission(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    limits: np.ndarray,
    joint_names: tuple[str, ...] = JOINT_NAMES,
    joint_travel_preset: str | None = None,
    max_joint_travel_rad: float | None = None,
    max_backtracking_rad: float | None = None,
) -> tuple[bool, float, list[dict[str, Any]]]:
    """复刻 `motion_safety.py` 的单段关节行程与周期缠绕准入判定，返回 `(ok, max_travel_rad, witnesses)`。"""
    preset = "standard" if joint_travel_preset is None else str(joint_travel_preset)
    if preset not in JOINT_TRAVEL_PRESETS_RAD:
        raise ValueError(f"invalid_joint_travel_preset: {preset!r}")
    min_travel, min_excess = JOINT_TRAVEL_PRESETS_RAD[preset]
    if max_joint_travel_rad is not None:
        if type(max_joint_travel_rad) not in (int, float) or not math.isfinite(max_joint_travel_rad) or max_joint_travel_rad <= 0:
            raise ValueError("invalid_max_joint_travel_rad")
        min_travel = float(max_joint_travel_rad)
    if max_backtracking_rad is not None:
        if type(max_backtracking_rad) not in (int, float) or not math.isfinite(max_backtracking_rad) or max_backtracking_rad <= 0:
            raise ValueError("invalid_max_backtracking_rad")
        min_excess = float(max_backtracking_rad)

    net = q_goal - q_start
    travel = np.abs(net)
    max_step_travel = float(np.max(travel))
    witnesses: list[dict[str, Any]] = []
    if min_travel is None or min_excess is None:
        return True, max_step_travel, witnesses

    for i, j_name in enumerate(joint_names):
        wrapped = ((float(net[i]) + math.pi) % math.tau) - math.pi
        winding_excess = abs(float(net[i])) - abs(wrapped)
        equiv = float(q_start[i] + wrapped)
        lo, hi = float(limits[i, 0]), float(limits[i, 1])
        eligible = (lo - 1e-9 <= float(q_start[i]) <= hi + 1e-9) and (lo - 1e-9 <= equiv <= hi + 1e-9)
        if float(travel[i]) > min_travel + 1e-9 and eligible and winding_excess >= min_excess - 1e-9:
            witnesses.append(
                dict(
                    joint_name=j_name,
                    joint_index=i,
                    start_q_rad=round(float(q_start[i]), 5),
                    goal_q_rad=round(float(q_goal[i]), 5),
                    total_travel_rad=round(float(travel[i]), 5),
                    periodic_excess_rad=round(float(winding_excess), 5),
                )
            )
    return len(witnesses) == 0, max_step_travel, witnesses


def _build_coal_capsule(coal_mod: Any, p0: np.ndarray, p1: np.ndarray, radius_m: float) -> tuple[Any, Any]:
    diff = p1 - p0
    lz = float(np.linalg.norm(diff))
    r_val = float(radius_m)
    if lz <= 1e-9:
        return coal_mod.Sphere(r_val), coal_mod.Transform3s(np.eye(3, dtype=np.float64), p0)
    u = diff / lz
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_ax = np.cross(ref, u)
    x_ax /= float(np.linalg.norm(x_ax))
    y_ax = np.cross(u, x_ax)
    rot = np.column_stack([x_ax, y_ax, u])
    return coal_mod.Capsule(r_val, lz), coal_mod.Transform3s(rot, 0.5 * (p0 + p1))


def bimanual_capsule_clearance_m(
    q_left_batch: np.ndarray,
    q_right_batch: np.ndarray,
    t_wb_left: np.ndarray,
    t_wb_right: np.ndarray,
    *,
    left_chain: Serial6RChainSpec | None = None,
    right_chain: Serial6RChainSpec | None = None,
) -> tuple[float, tuple[str, str] | None]:
    """批量计算双臂同步轨迹采样点 `(S, 6)` 之间的 `6x6` `coal.Capsule` 包络精确有符号最小净空距离（单位 `m`）及最近连杆对名称。"""
    import coal

    lc = _default_x5_chain_spec() if left_chain is None else left_chain
    rc = _default_x5_chain_spec() if right_chain is None else right_chain
    p0_l, p1_l = arm_capsules_world(q_left_batch, t_wb_left, chain_spec=lc)
    p0_r, p1_r = arm_capsules_world(q_right_batch, t_wb_right, chain_spec=rc)
    req = coal.DistanceRequest(True)
    n_samples = p0_l.shape[0]
    min_clr = float("inf")
    best_pair: tuple[int, int] = (0, 0)

    for s_idx in range(n_samples):
        left_caps = [_build_coal_capsule(coal, p0_l[s_idx, i], p1_l[s_idx, i], float(lc.capsule_radii_m[i])) for i in range(6)]
        right_caps = [_build_coal_capsule(coal, p0_r[s_idx, j], p1_r[s_idx, j], float(rc.capsule_radii_m[j])) for j in range(6)]
        for i, (g_l, tf_l) in enumerate(left_caps):
            for j, (g_r, tf_r) in enumerate(right_caps):
                res = coal.DistanceResult()
                dist = float(coal.distance(g_l, tf_l, g_r, tf_r, req, res))
                if dist < min_clr:
                    min_clr = dist
                    best_pair = (i, j)

    return min_clr, (_CAPSULE_NAMES[best_pair[0]], _CAPSULE_NAMES[best_pair[1]])


def _jaw_grasp_centre_tcp_pose(ctx: Mapping[str, Any], st: Mapping[str, Any], sid: str) -> tuple[np.ndarray, np.ndarray]:
    """TCP target ``(position_m, quaternion_xyzw)`` of a robot_action ``grasp_centre_m`` move (one fixed and one moving
    jaw, ``jaw_grasp_cad`` in the staged contract), by the published conversion: TCP position = ``grasp_centre_m`` +
    R(orientation) @ ``[object_width_m/2 + fixed_jaw_clearance_m - fixed_face_x_m, 0, grasp_depth_m]`` (m, TCP axes);
    ``fixed_jaw_yaw_deg`` (deg) stands for ``quaternion_xyzw = [cos(yaw/2), sin(yaw/2), 0, 0]`` (straight down)."""
    cad = ctx.get("jaw_grasp_cad")
    if not isinstance(cad, Mapping):
        raise ValueError(f"move stage {sid!r}: grasp_centre_m needs a gripper with one fixed and one moving jaw "
                         f"({ctx['robot_model_id']} arm {ctx['arm']} has none); give position_m + quaternion_xyzw")
    centre = _finite_vec(st["grasp_centre_m"], 3, "grasp_centre_m")
    if "object_width_m" not in st:
        raise ValueError(f"move stage {sid!r}: object_width_m (m) is required with grasp_centre_m")
    width = float(st["object_width_m"])
    clearance = float(st.get("fixed_jaw_clearance_m", 0.0))
    depth = float(st.get("grasp_depth_m", 0.0))
    if not (math.isfinite(width) and width >= 0.0 and math.isfinite(clearance) and clearance >= 0.0 and math.isfinite(depth)):
        raise ValueError(f"move stage {sid!r}: object_width_m and fixed_jaw_clearance_m must be finite >= 0 m, grasp_depth_m finite")
    if ("quaternion_xyzw" in st) == ("fixed_jaw_yaw_deg" in st):
        raise ValueError(f"move stage {sid!r}: give exactly one orientation with grasp_centre_m: quaternion_xyzw or fixed_jaw_yaw_deg")
    if "fixed_jaw_yaw_deg" in st:
        half = 0.5 * math.radians(float(st["fixed_jaw_yaw_deg"]))
        q_xyzw = np.array([math.cos(half), math.sin(half), 0.0, 0.0], dtype=np.float64)
    else:
        q_xyzw = _finite_vec(st["quaternion_xyzw"], 4, "quaternion_xyzw")
        q_xyzw = q_xyzw / float(np.linalg.norm(q_xyzw))
    rot = quat_wxyz_to_matrix(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))
    offset = np.array([0.5 * width + clearance - float(cad.get("fixed_face_x_m", 0.0)), 0.0, depth], dtype=np.float64)
    return centre + rot @ offset, q_xyzw


def _ndof_path_table_clearance_m(ctx: Mapping[str, Any], q_path: np.ndarray, t_wb: np.ndarray, table_z: float) -> float:
    """Lowest link-frame origin minus ``NDOF_TABLE_LINK_RADIUS_M`` minus ``table_z`` (m) over joint-space samples."""
    lowest = math.inf
    for q in q_path:
        poses = _fk_manifest(ctx["manifest"], dict(zip(ctx["joint_names"], (float(v) for v in q))), T_world_base=t_wb,
                             require_source_kind=False)
        for lname, mat in poses.items():
            if lname != ctx["base_link"]:
                lowest = min(lowest, float(mat[2, 3]) - NDOF_TABLE_LINK_RADIUS_M)
    return lowest - float(table_z)


def _prefilter_stages_ndof(
    stages: list[dict[str, Any]],
    eff_rs: dict[str, Any] | None,
    first_ctx: Mapping[str, Any],
    *,
    robot_model: Any,
    joint_limits_rad: Any,
    eff_table_z: float | None,
    pos_tol_m: float,
    rot_tol_rad: float,
    approach_tol_rad: float | None,
    roll_tol_rad: float | None,
    n_samples: int,
    batch_joint_travel_preset: str | None,
) -> dict[str, Any]:
    """``prefilter_stages_kinematics`` for an N-DoF embodiment (every robot but the ARX X5): per-arm IK on that arm's
    own chain, joint-travel admission and the optional table check along the joint-space path. No link collision
    geometry is staged for these chains, so self- and inter-arm clearances are not checked (``None``)."""
    arm_ids = tuple(str(a) for a in first_ctx["arm_ids"])
    ctxs: dict[str, Mapping[str, Any]] = {str(first_ctx["arm"]): first_ctx}
    t_wb: dict[str, np.ndarray] = {}
    q_cur: dict[str, np.ndarray] = {}

    def _arm(arm: Any, sid: str) -> str:
        if arm not in arm_ids:
            raise ValueError(f"stage {sid!r} requires arm in {arm_ids}")
        if arm not in ctxs:
            ctx = _resolve_ndof_context(arm, robot_model, eff_rs, joint_limits_rad=joint_limits_rad)
            if ctx is None:
                raise ValueError(f"stage {sid!r}: no kinematic chain for arm {arm!r}")
            ctxs[arm] = ctx
        if arm not in q_cur:
            base, seed = _ndof_resolve_base_and_seed(ctxs[arm], eff_rs, None, None)
            t_wb[arm] = base
            q_cur[arm] = seed if seed is not None else np.asarray(ctxs[arm]["home_q"], dtype=np.float64).copy()
        return arm

    alphas = np.linspace(0.0, 1.0, max(2, int(n_samples)), dtype=np.float64)[:, None]
    stage_reports: list[dict[str, Any]] = []
    blocking_ids: list[str] = []
    reason_set: list[str] = []
    min_table_all = math.inf
    max_step_travel_all = 0.0
    for idx, st in enumerate(stages):
        if not isinstance(st, dict):
            raise ValueError(f"stage[{idx}] must be a dict")
        sid = str(st.get("id") or f"stage_{idx + 1}")
        kind = st.get("kind")
        if kind not in ("move", "gripper", "observe"):
            raise ValueError(f"unsupported_stage_kind: {kind!r} in stage {sid!r}")
        if kind != "move":
            arm_opt = st.get("arm")
            if kind == "gripper" or arm_opt is not None:
                _arm(arm_opt, sid)
            stage_reports.append(dict(id=sid, kind=kind, arm=arm_opt, valid=True, reason="ok"))
            continue
        arm = _arm(st.get("arm"), sid)
        ctx = ctxs[arm]
        common = dict(q_seed=q_cur[arm], eff_rs=eff_rs, base_pose_world=t_wb[arm], eff_table_z=eff_table_z,
                      pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, approach_tol_rad=approach_tol_rad,
                      roll_tol_rad=roll_tol_rad, contact_depth_m=st.get("contact_depth_m"),
                      contact_region=st.get("contact_region", "pad_center"))
        tcp_target: dict[str, Any] | None = None
        if "grasp_centre_m" in st:
            tcp_pos, tcp_quat = _jaw_grasp_centre_tcp_pose(ctx, st, sid)
            tcp_target = dict(position_m=[round(float(v), 5) for v in tcp_pos],
                              quaternion_xyzw=[round(float(v), 6) for v in tcp_quat])
            reach = _check_ndof_pose_reachability(ctx, position_m=tcp_pos, angles_deg=None, quaternion_xyzw=tcp_quat,
                                                  pose_kind="flange", **common)
        elif "grasp_position_m" in st:
            reach = _check_ndof_pose_reachability(ctx, position_m=st["grasp_position_m"], angles_deg=st.get("angles_deg"),
                                                  quaternion_xyzw=None, pose_kind="grasp", **common)
        elif "position_m" in st and "quaternion_xyzw" in st:
            reach = _check_ndof_pose_reachability(ctx, position_m=st["position_m"], angles_deg=None,
                                                  quaternion_xyzw=st["quaternion_xyzw"], pose_kind="flange", **common)
        else:
            raise ValueError(f"move stage {sid!r} requires (grasp_position_m, angles_deg), (position_m, quaternion_xyzw)"
                             + (" or (grasp_centre_m, object_width_m, quaternion_xyzw | fixed_jaw_yaw_deg)"
                                if ctx.get("jaw_grasp_cad") else ""))

        stage_valid = bool(reach["reachable"])
        stage_reason = str(reach["reason"])
        q_start = q_cur[arm].copy()
        q_goal = np.asarray(reach["joint_q_rad"], dtype=np.float64) if reach["joint_q_rad"] is not None else q_start.copy()
        travel_ok, max_step_t, travel_witnesses = _check_joint_travel_admission(
            q_start,
            q_goal,
            limits=np.asarray(ctx["limits"], dtype=np.float64),
            joint_names=tuple(ctx["joint_names"]),
            joint_travel_preset=st.get("joint_travel_preset", batch_joint_travel_preset),
            max_joint_travel_rad=st.get("max_joint_travel_rad"),
            max_backtracking_rad=st.get("max_backtracking_rad"),
        )
        max_step_travel_all = max(max_step_travel_all, max_step_t)
        path_table: float | None = None
        if eff_table_z is not None:
            path_table = _ndof_path_table_clearance_m(ctx, (1.0 - alphas) * q_start[None, :] + alphas * q_goal[None, :],
                                                      t_wb[arm], eff_table_z)
            min_table_all = min(min_table_all, path_table)
        if stage_valid and not travel_ok:
            stage_valid, stage_reason = False, "abnormal_joint_travel"
        elif stage_valid and path_table is not None and path_table < 0.0:
            stage_valid, stage_reason = False, "arm_body_below_table"
        if stage_valid:
            q_cur[arm] = q_goal

        rep = dict(
            id=sid,
            kind="move",
            arm=arm,
            valid=stage_valid,
            reason=stage_reason,
            joint_q_rad=reach["joint_q_rad"],
            pos_err_m=reach["pos_err_m"],
            rot_err_rad=reach["rot_err_rad"],
            approach_err_rad=reach["approach_err_rad"],
            roll_err_rad=reach["roll_err_rad"],
            min_joint_margin_rad=reach["min_joint_margin_rad"],
            self_clearance_m=None,
            table_clearance_m=round(path_table, 5) if path_table is not None else None,
            max_joint_travel_rad=round(max_step_t, 5),
            effective_tolerances=reach["effective_tolerances"],
        )
        if tcp_target is not None:
            rep["tcp_target"] = tcp_target
        if travel_witnesses:
            rep["travel_witnesses"] = travel_witnesses
        stage_reports.append(rep)
        if not stage_valid:
            blocking_ids.append(sid)
            if stage_reason not in reason_set:
                reason_set.append(stage_reason)

    return dict(
        valid=len(blocking_ids) == 0,
        blocking_stage_ids=blocking_ids,
        reasons=reason_set,
        min_bimanual_clearance_m=None,
        min_self_clearance_m=None,
        min_table_clearance_m=round(min_table_all, 5) if math.isfinite(min_table_all) else None,
        max_joint_step_travel_rad=round(max_step_travel_all, 5),
        stage_reports=stage_reports,
        terminal_joint_q_rad={arm: [round(float(v), 6) for v in q] for arm, q in q_cur.items()},
    )


def prefilter_stages_kinematics(
    stages: list[dict[str, Any]],
    initial_robot_state: dict[str, Any] | None = None,
    *,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None = None,
    joint_limits_rad: Any = None,
    table_z_m: float | None = None,
    pos_tol_m: float = 0.002,
    rot_tol_rad: float = 0.02,
    bimanual_min_clearance_m: float = 0.0,
    num_interp_samples: int = 7,
    batch_joint_travel_preset: str | None = None,
    approach_tol_rad: float | None = None,
    roll_tol_rad: float | None = None,
) -> dict[str, Any]:
    """对整批 `robot_action` 阶段执行逆运动学、关节行程准入与可选支撑面穿透核验；ARX X5（6R 解析链）另核验单臂自碰撞与
    双臂互碰撞。其余机器人按各臂自身 N 自由度运动学链逆解，未建模连杆碰撞几何：`min_self_clearance_m` /
    `min_bimanual_clearance_m` / 各阶段 `self_clearance_m` 为 `None`（未检查，不代表无碰撞），各阶段另报
    `approach_err_rad`、`roll_err_rad` 与 `effective_tolerances`；一固定一活动指的夹爪（如 SO-101）另接受
    robot_action 的 `grasp_centre_m` + `object_width_m` +（`quaternion_xyzw` | `fixed_jaw_yaw_deg`）移动阶段并在报告
    `tcp_target` 中给出换算后的 TCP 目标。

    参数:
        stages: 标准 `robot_action` 阶段字典列表（支持 `kind='move' | 'gripper' | 'observe'` 及 `depends_on`）。
        initial_robot_state: 可选起始实测 `robot_state` 字典（含双臂 `q_rad` `rad` 与 `ee_pose` `m`）；
            省略时尝试从沙盒 `_spatial_snapshot.json` 预载。
        robot_model: 可选运行时机器人运动学模型字典或 `Serial6RChainSpec`；省略时使用 ARX X5 URDF 硬件规格。
        joint_limits_rad: 可选 `(6, 2)` 关节角上下限数组，单位 `rad`。
        table_z_m: 可选显式支撑面高度，单位 `m`；默认 `None`（仅显式提供时检查结构连杆潜入支撑面）。
        pos_tol_m: 逆解收敛位置容差，单位 `m`，默认 `0.002 m`。
        rot_tol_rad: 逆解收敛姿态容差，单位 `rad`，默认 `0.02 rad`。
        bimanual_min_clearance_m: 双臂连杆胶囊包络最小安全间距阈值，单位 `m`，默认 `0.0 m`。
        num_interp_samples: 每段关节空间轨迹插值碰撞采样点数（`>= 2`），默认 `7`。
        batch_joint_travel_preset: 批次级默认关节行程预设（`'standard'` | `'extended'` | `'unconstrained'`），默认 `None`。
        approach_tol_rad / roll_tol_rad: 可选分量姿态上限，单位 `rad`，语义同 `check_pose_reachability`（仅 N 自由度链）。

    返回:
        字典 `{valid, blocking_stage_ids, reasons, min_bimanual_clearance_m, min_self_clearance_m, min_table_clearance_m, max_joint_step_travel_rad, stage_reports, terminal_joint_q_rad}`。

    示例:
        `pf = prefilter_stages_kinematics(stages)`
    """
    if not isinstance(stages, list) or not stages:
        raise ValueError("stages must be a non-empty list of stage dicts")
    n_samples = max(2, int(num_interp_samples))
    eff_table_z: float | None = None
    if table_z_m is not None:
        eff_table_z = float(table_z_m)
        if not math.isfinite(eff_table_z):
            raise ValueError("invalid_table_z_m: expected finite number or None")
    _effective_orientation_tolerances(rot_tol_rad, approach_tol_rad, roll_tol_rad)

    eff_rs = initial_robot_state if initial_robot_state is not None else _autoload_workspace_robot_state()
    probe_arm = next((st.get("arm") for st in stages if isinstance(st, dict) and st.get("kind") == "move"),
                     tuple(ARMS)[0])
    first_ctx = _resolve_ndof_context(str(probe_arm), robot_model, eff_rs, joint_limits_rad=joint_limits_rad)
    if first_ctx is not None:
        return _prefilter_stages_ndof(
            stages, eff_rs, first_ctx, robot_model=robot_model, joint_limits_rad=joint_limits_rad,
            eff_table_z=eff_table_z, pos_tol_m=pos_tol_m, rot_tol_rad=rot_tol_rad, approach_tol_rad=approach_tol_rad,
            roll_tol_rad=roll_tol_rad, n_samples=n_samples, batch_joint_travel_preset=batch_joint_travel_preset)
    if approach_tol_rad is not None or roll_tol_rad is not None:
        raise ValueError("approach_tol_rad_and_roll_tol_rad_need_an_ndof_chain: the 6R check judges orientation with rot_tol_rad")
    chains = {
        arm: resolve_6r_chain_spec(arm, robot_model=robot_model, joint_limits_rad=joint_limits_rad)
        for arm in ARMS
    }
    t_wb = {arm: resolve_arm_base_transform(arm, eff_rs, robot_model=chains[arm]) for arm in ARMS}
    q_cur: dict[str, np.ndarray] = {}
    for arm in ARMS:
        arm_q = (((eff_rs or {}).get("arms") or {}).get(arm) or {}).get("q_rad") if isinstance(eff_rs, dict) else None
        if isinstance(arm_q, (list, tuple)) and len(arm_q) == 6:
            q_cur[arm] = _finite_vec(arm_q, 6, f"{arm}_q_rad")
        else:
            q_cur[arm] = 0.5 * (chains[arm].joint_limits_rad[:, 0] + chains[arm].joint_limits_rad[:, 1])

    alphas = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)[:, None]
    stage_reports: list[dict[str, Any]] = []
    blocking_ids: list[str] = []
    reason_set: list[str] = []
    min_self_all = float("inf")
    min_table_all = float("inf")
    min_bimanual_all = float("inf")
    max_step_travel_all = 0.0

    stage_finish_wave: dict[str, int] = {}
    arm_wave = {"left": 0, "right": 0}
    wave_segments: dict[int, dict[str, tuple[str, np.ndarray, np.ndarray]]] = {}
    wave_start_q: dict[int, dict[str, np.ndarray]] = {}

    for idx, st in enumerate(stages):
        if not isinstance(st, dict):
            raise ValueError(f"stage[{idx}] must be a dict")
        sid = str(st.get("id") or f"stage_{idx + 1}")
        kind = st.get("kind")
        if kind not in ("move", "gripper", "observe"):
            raise ValueError(f"unsupported_stage_kind: {kind!r} in stage {sid!r}")

        deps = st.get("depends_on") or ()
        dep_wave = max((stage_finish_wave.get(str(d), 0) for d in deps), default=0)

        if kind in ("gripper", "observe"):
            arm_opt = st.get("arm")
            if kind == "gripper" and arm_opt not in ARMS:
                raise ValueError(f"gripper stage {sid!r} requires valid arm ('left' or 'right')")
            sync_w = max(dep_wave, arm_wave[arm_opt] if arm_opt in ARMS else max(arm_wave.values()))
            stage_finish_wave[sid] = sync_w
            if arm_opt in ARMS:
                arm_wave[arm_opt] = sync_w
            else:
                arm_wave["left"] = sync_w
                arm_wave["right"] = sync_w
            stage_reports.append(dict(id=sid, kind=kind, arm=arm_opt, valid=True, reason="ok"))
            continue

        arm = st.get("arm")
        if arm not in ARMS:
            raise ValueError(f"move stage {sid!r} requires valid arm ('left' or 'right')")

        wave_idx = max(arm_wave[arm], dep_wave)
        wave_start_q.setdefault(wave_idx, {"left": q_cur["left"].copy(), "right": q_cur["right"].copy()})
        wave_start_q[wave_idx][arm] = q_cur[arm].copy()

        if "grasp_position_m" in st:
            reach = check_pose_reachability(
                arm=arm,
                position_m=st["grasp_position_m"],
                angles_deg=st.get("angles_deg"),
                pose_kind="grasp",
                contact_region=st.get("contact_region", "pad_center"),
                contact_depth_m=st.get("contact_depth_m"),
                q_seed=q_cur[arm],
                robot_model=chains[arm],
                robot_state=eff_rs,
                base_pose_world=t_wb[arm],
                table_z_m=eff_table_z,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
        elif "position_m" in st and "quaternion_xyzw" in st:
            reach = check_pose_reachability(
                arm=arm,
                position_m=st["position_m"],
                quaternion_xyzw=st["quaternion_xyzw"],
                pose_kind="flange",
                q_seed=q_cur[arm],
                robot_model=chains[arm],
                robot_state=eff_rs,
                base_pose_world=t_wb[arm],
                table_z_m=eff_table_z,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
        else:
            raise ValueError(f"move stage {sid!r} requires (grasp_position_m, angles_deg) or (position_m, quaternion_xyzw)")

        stage_valid = bool(reach["reachable"])
        stage_reason = str(reach["reason"])
        q_start_arm = q_cur[arm].copy()
        q_goal_arm = np.asarray(reach["joint_q_rad"], dtype=np.float64) if reach["joint_q_rad"] is not None else q_start_arm.copy()

        q_interp = (1.0 - alphas) * q_start_arm[None, :] + alphas * q_goal_arm[None, :]
        p0_path, p1_path = arm_capsules_world(q_interp, t_wb[arm], chain_spec=chains[arm])
        self_path, table_path = _self_and_table_clearances(
            p0_path, p1_path, eff_table_z, capsule_radii_m=chains[arm].capsule_radii_m
        )
        seg_min_self = float(np.min(self_path))
        seg_min_table = float(np.min(table_path))
        min_self_all = min(min_self_all, seg_min_self)
        if eff_table_z is not None:
            min_table_all = min(min_table_all, seg_min_table)

        travel_ok, max_step_t, travel_witnesses = _check_joint_travel_admission(
            q_start_arm,
            q_goal_arm,
            limits=chains[arm].joint_limits_rad,
            joint_names=chains[arm].joint_names,
            joint_travel_preset=st.get("joint_travel_preset", batch_joint_travel_preset),
            max_joint_travel_rad=st.get("max_joint_travel_rad"),
            max_backtracking_rad=st.get("max_backtracking_rad"),
        )
        max_step_travel_all = max(max_step_travel_all, max_step_t)

        if stage_valid and not travel_ok:
            stage_valid = False
            stage_reason = "abnormal_joint_travel"
        elif stage_valid and eff_table_z is not None and seg_min_table < 0.0:
            stage_valid = False
            stage_reason = "arm_body_below_table"
        elif stage_valid and seg_min_self < 0.0:
            stage_valid = False
            stage_reason = "self_collision"

        wave_segments.setdefault(wave_idx, {})[arm] = (sid, q_start_arm, q_goal_arm)
        if stage_valid:
            q_cur[arm] = q_goal_arm
        arm_wave[arm] = wave_idx + 1
        stage_finish_wave[sid] = wave_idx + 1

        rep = dict(
            id=sid,
            kind="move",
            arm=arm,
            valid=stage_valid,
            reason=stage_reason,
            joint_q_rad=reach["joint_q_rad"],
            pos_err_m=reach["pos_err_m"],
            rot_err_rad=reach["rot_err_rad"],
            min_joint_margin_rad=reach["min_joint_margin_rad"],
            self_clearance_m=round(seg_min_self, 5),
            table_clearance_m=round(seg_min_table, 5) if eff_table_z is not None else None,
            max_joint_travel_rad=round(max_step_t, 5),
        )
        if travel_witnesses:
            rep["travel_witnesses"] = travel_witnesses
        stage_reports.append(rep)
        if not stage_valid:
            blocking_ids.append(sid)
            if stage_reason not in reason_set:
                reason_set.append(stage_reason)

    report_by_id = {r["id"]: r for r in stage_reports}
    if not wave_segments:
        biman_clr, _ = bimanual_capsule_clearance_m(
            q_cur["left"][None, :],
            q_cur["right"][None, :],
            t_wb["left"],
            t_wb["right"],
            left_chain=chains["left"],
            right_chain=chains["right"],
        )
        min_bimanual_all = biman_clr
    else:
        running_q = {
            "left": wave_start_q[min(wave_start_q)]["left"].copy(),
            "right": wave_start_q[min(wave_start_q)]["right"].copy(),
        }
        for w_idx in sorted(wave_segments):
            segs = wave_segments[w_idx]
            if "left" in segs:
                _, ql0, ql1 = segs["left"]
                ql_seq = (1.0 - alphas) * ql0[None, :] + alphas * ql1[None, :]
                running_q["left"] = ql1
            else:
                ql_seq = np.broadcast_to(running_q["left"][None, :], (n_samples, 6))
            if "right" in segs:
                _, qr0, qr1 = segs["right"]
                qr_seq = (1.0 - alphas) * qr0[None, :] + alphas * qr1[None, :]
                running_q["right"] = qr1
            else:
                qr_seq = np.broadcast_to(running_q["right"][None, :], (n_samples, 6))

            biman_clr, pair_names = bimanual_capsule_clearance_m(
                ql_seq,
                qr_seq,
                t_wb["left"],
                t_wb["right"],
                left_chain=chains["left"],
                right_chain=chains["right"],
            )
            min_bimanual_all = min(min_bimanual_all, biman_clr)
            for _, (sid_w, _, _) in segs.items():
                report_by_id[sid_w]["bimanual_clearance_m"] = round(biman_clr, 5)
                if biman_clr < float(bimanual_min_clearance_m):
                    report_by_id[sid_w]["valid"] = False
                    if report_by_id[sid_w]["reason"] == "ok":
                        report_by_id[sid_w]["reason"] = "bimanual_arm_collision"
                    report_by_id[sid_w]["colliding_links"] = list(pair_names) if pair_names else []
                    if sid_w not in blocking_ids:
                        blocking_ids.append(sid_w)
                    if "bimanual_arm_collision" not in reason_set:
                        reason_set.append("bimanual_arm_collision")

    return dict(
        valid=len(blocking_ids) == 0,
        blocking_stage_ids=blocking_ids,
        reasons=reason_set,
        min_bimanual_clearance_m=round(min_bimanual_all, 5) if math.isfinite(min_bimanual_all) else None,
        min_self_clearance_m=round(min_self_all, 5) if math.isfinite(min_self_all) else None,
        min_table_clearance_m=round(min_table_all, 5) if (eff_table_z is not None and math.isfinite(min_table_all)) else None,
        max_joint_step_travel_rad=round(max_step_travel_all, 5),
        stage_reports=stage_reports,
        terminal_joint_q_rad={
            "left": [round(float(v), 6) for v in q_cur["left"]],
            "right": [round(float(v), 6) for v in q_cur["right"]],
        },
    )


_JAW_SYMMETRY_QUAT_WXYZ = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)


def jaw_symmetric_angles_deg(angles_deg: Any, arm: str | None = None, *, robot_model: Any = None) -> list[float]:
    """求解任意三维夹爪姿态角 `angles_deg` 精确的 $SO(3)$ 平行夹爪对称等价姿态（绕局部接近轴 `+X_local` 滚转 `180 deg`）。

    物理含义：
    平行双指夹爪绕局部手指伸出轴 `+X_local` 旋转 `180 deg` 后，两片对称指垫互换位置，
    三维接触点 `grasp_position_m`、法兰中心 `flange_position_m`、接近轴 `approach_dir` 与闭合直线 `closing_dir`
    均保持严格不变，但第 6 关节 (`joint6`) 解耦翻转 `pi rad`。适用于任意水平、侧向或三维倾斜姿态
    （注意当 `pitch != 0` 或 `roll != 0` 时，真实对称姿态并非简单 `yaw +- 180`）。

    参数:
        angles_deg: 夹爪姿态角 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`。
        arm: 可选机械臂名称；默认 `None` 取本机器人第一条臂（N 自由度链按该臂的接近轴求对称姿态）。
        robot_model: 可选运行时机器人模型（同 `check_pose_reachability`），默认 `None`。

    返回:
        规约至标准主值域 `[-180, 180] x [-90, 90] x [-180, 180]` 的等价姿态角列表 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`。
        夹爪绕接近轴 `180 deg` 不对称（`rotational_symmetry_order` 为奇数，如 SO-101 一固定一活动指）时没有等价姿态，
        抛出 `ValueError('jaw_has_no_180deg_twin: ...')`。

    示例:
        `twin = jaw_symmetric_angles_deg([90.0, 0.0, 0.0])  # -> [-90.0, 0.0, -180.0]`
    """
    ang = _finite_vec(angles_deg, 3, "angles_deg")
    eff_arm = str(arm) if arm is not None else str(tuple(ARMS)[0])
    ndof_ctx = _resolve_ndof_context(eff_arm, robot_model, None)
    if ndof_ctx is not None:
        sym_order = int(ndof_ctx["sym_order"])
        if not (sym_order == 0 or (sym_order >= 2 and sym_order % 2 == 0)):
            raise ValueError(
                f"jaw_has_no_180deg_twin: {ndof_ctx['robot_model_id']} arm {eff_arm} has rotational_symmetry_order "
                f"{sym_order}; a half-turn about the approach axis swaps the fixed and the moving jaw")
        R_top = _ndof_top_down_rot(ndof_ctx)
        R_twin = (_euler_xyz_deg_to_mat(float(ang[0]), float(ang[1]), float(ang[2])) @ R_top
                  @ _rodrigues_local(np.asarray(ndof_ctx["approach_local"], dtype=np.float64), math.pi))
        return _mat_to_euler_xyz_deg(R_twin @ R_top.T)
    q_orig = angles_deg_to_quat_wxyz(float(ang[0]), float(ang[1]), float(ang[2]))
    q_twin = quat_multiply(q_orig, _JAW_SYMMETRY_QUAT_WXYZ)
    p_deg, r_deg, y_deg = quat_wxyz_to_angles_deg(q_twin)
    return [round(float(p_deg), 4), round(float(r_deg), 4), round(float(y_deg), 4)]


def _quat_slerp_midpoint_xyzw(q0_xyzw: np.ndarray, q1_xyzw: np.ndarray) -> list[float]:
    """计算两个单位四元数 `[qx, qy, qz, qw]` 的最短弧球面中点（返回归一化 `[qx, qy, qz, qw]`）。"""
    qa_wxyz = np.array([q0_xyzw[3], q0_xyzw[0], q0_xyzw[1], q0_xyzw[2]], dtype=np.float64)
    qb_wxyz = np.array([q1_xyzw[3], q1_xyzw[0], q1_xyzw[1], q1_xyzw[2]], dtype=np.float64)
    qm_wxyz = quat_slerp_wxyz(qa_wxyz, qb_wxyz, 0.5)
    return [round(float(qm_wxyz[1]), 6), round(float(qm_wxyz[2]), 6), round(float(qm_wxyz[3]), 6), round(float(qm_wxyz[0]), 6)]


DEFAULT_APPROACH_TILT_OFFSETS_DEG: tuple[float, ...] = (
    0.0,
    -20.0,
    20.0,
    -35.0,
    35.0,
    -50.0,
    50.0,
    -65.0,
    65.0,
)


def solve_reachable_pose(
    arm: str,
    position_m: Any,
    angles_deg: Any,
    contact_region: str = "pad_center",
    *,
    include_jaw_symmetry: bool = True,
    approach_tilt_offsets_deg: tuple[float, ...] | list[float] = DEFAULT_APPROACH_TILT_OFFSETS_DEG,
    yaw_offsets_deg: tuple[float, ...] | list[float] = (0.0,),
    candidate_angles_deg: list[Any] | tuple[Any, ...] | None = None,
    contact_depth_m: float | None = None,
    q_seed: Any = None,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None = None,
    robot_state: dict[str, Any] | None = None,
    base_pose_world: Any = None,
    joint_limits_rad: Any = None,
    table_z_m: float | None = None,
    pos_tol_m: float = 0.002,
    rot_tol_rad: float = 0.02,
    joint_travel_preset: str | None = "standard",
    approach_tol_rad: float | None = None,
    roll_tol_rad: float | None = None,
) -> dict[str, Any]:
    """在固定三维抓取接触点 `position_m` 处并行搜索无自碰撞、关节限位与行程合规的最优可达 6R 夹爪姿态。

    物理机制：
    1. 优先评估原始姿态 `angles_deg` 及其精确 $SO(3)$ 平行夹爪对称姿态 `jaw_symmetric_angles_deg(angles_deg)`（零几何偏差）；
    2. 当远端臂展或腕部折叠导致纯俯视/原角度发生连杆自碰 (`self_collision`) 或超限位时，绕局部指间闭合轴 `Y_local`
       施加 `approach_tilt_offsets_deg` 俯仰倾角（保持三维夹持闭合线 `closing_dir` 与指间中面法向 100% 不变，同时将法兰向肩部拉近以展开肘腕连杆）；
    3. 在所有可达候选中优先保留零角度偏差的原始/对称姿态，其次最小化俯仰偏角，并兼顾连杆自碰余量 `self_clearance_m`、
       关节限位余量 `min_joint_margin_rad` 与相对当前实测关节角的行程代价。

    参数:
        arm: 机械臂名称（`'left'` 或 `'right'`）。
        position_m: 目标抓取接触点三维坐标 `[x, y, z]`，单位 `m`（`env_origin` 世界系）。
        angles_deg: 参考夹爪姿态角 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`。
        contact_region: 接触截面名称（`'pad_center'` | `'finger_middle'` | `'fingertip'`），默认 `'pad_center'`。
        include_jaw_symmetry: 是否自动纳入绕接近轴 `180 deg` 翻转的平行夹爪对称姿态，默认 `True`。
        approach_tilt_offsets_deg: 绕指间闭合轴的接近角倾角候选序列，单位 `deg`，默认 `(0.0, -20.0, 20.0, -35.0, 35.0, -50.0, 50.0, -65.0, 65.0)`。
        yaw_offsets_deg: 绕世界竖直轴 `Z` 的偏航微调候选序列，单位 `deg`，默认 `(0.0,)`。
        candidate_angles_deg: 可选显式附加评估的姿态角列表 `[[p, r, y], ...]`，单位 `deg`，默认 `None`。
        contact_depth_m: 可选自定义接触截面深度偏移，单位 `m`（范围 `[-0.0075, 0.0625]`），默认 `None`。
        q_seed: 可选起始 6 轴关节角 `[q1..q6]`，单位 `rad`；省略时自动从 `robot_state` 或工作区快照读取。
        robot_model: 可选运行时机器人运动学模型字典或 `Serial6RChainSpec`，默认 `None`。
        robot_state: 可选实测机器人状态字典，默认 `None`。
        base_pose_world: 可选显式 `4x4` `T_world_base` 基座齐次矩阵，单位 `m`，默认 `None`。
        joint_limits_rad: 可选显式 `(6, 2)` 关节上下限，单位 `rad`，默认 `None`。
        table_z_m: 可选显式支撑台面高度，单位 `m`，默认 `None`（不做隐式桌面高度假设）。
        pos_tol_m: 逆解收敛位置容差，单位 `m`（`> 0`），默认 `0.002 m`。
        rot_tol_rad: 逆解收敛姿态容差，单位 `rad`（`> 0`），默认 `0.02 rad`。
        joint_travel_preset: 关节行程准入预设（`'standard'` | `'extended'` | `'unconstrained'`），默认 `'standard'`。
        approach_tol_rad / roll_tol_rad: 可选分量姿态上限，单位 `rad`，语义同 `check_pose_reachability`（仅 N 自由度链）。

    N 自由度链（非 ARX X5）：`selected_angles_deg` 为所选候选逆解后正解得到的实际姿态角（`requested_angles_deg` 为该
    候选的请求姿态角）；仅当夹爪绕接近轴 `180 deg` 对称（`rotational_symmetry_order` 为偶数）时评估对称姿态，否则
    `jaw_symmetric_twin_angles_deg=None`；`self_clearance_m=None`（未建模连杆自碰）。

    返回:
        字典 `{reachable, selected_angles_deg, is_jaw_symmetric_twin, approach_tilt_deg, yaw_offset_deg, joint_q_rad, pos_err_m, rot_err_rad, min_joint_margin_rad, self_clearance_m, table_clearance_m, max_joint_travel_rad, joint_travel_admissible, recommended_joint_travel_preset, jaw_symmetric_twin_angles_deg, candidates, reason}`。

    示例:
        `sol = solve_reachable_pose('left', [-0.145, -0.056, 0.90], [0.0, 0.0, -36.0])`
    """
    pos_in = _finite_vec(position_m, 3, "position_m")
    ang_in = _finite_vec(angles_deg, 3, "angles_deg")
    _effective_orientation_tolerances(rot_tol_rad, approach_tol_rad, roll_tol_rad)

    eff_rs = (
        robot_state
        if robot_state is not None
        else (_autoload_workspace_robot_state() if (base_pose_world is None or q_seed is None) else None)
    )
    ndof_ctx = _resolve_ndof_context(arm, robot_model, eff_rs, q_seed=q_seed, joint_limits_rad=joint_limits_rad)
    if ndof_ctx is not None:
        R_top = _ndof_top_down_rot(ndof_ctx)
        R_top_inv = R_top.T
        R_0 = _euler_xyz_deg_to_mat(float(ang_in[0]), float(ang_in[1]), float(ang_in[2])) @ R_top
        a_loc = np.asarray(ndof_ctx["approach_local"], dtype=np.float64)
        c_loc = np.asarray(ndof_ctx["closing_local"], dtype=np.float64)
        sym_order = int(ndof_ctx["sym_order"])
        has_pi_sym = sym_order == 0 or (sym_order >= 2 and sym_order % 2 == 0)
        R_sym_loc = _rodrigues_local(a_loc, math.pi) if has_pi_sym else np.eye(3, dtype=np.float64)
        R_twin_0 = R_0 @ R_sym_loc
        twin_ang_ndof = _mat_to_euler_xyz_deg(R_twin_0 @ R_top_inv) if has_pi_sym else None
        flips_nd = (False, True) if (include_jaw_symmetry and has_pi_sym) else (False,)
        tilts_nd = [float(v) for v in approach_tilt_offsets_deg]
        yaws_nd = [float(v) for v in yaw_offsets_deg]
        if 0.0 not in tilts_nd:
            tilts_nd = [0.0, *tilts_nd]
        if 0.0 not in yaws_nd:
            yaws_nd = [0.0, *yaws_nd]
        _, seed_nd = _ndof_resolve_base_and_seed(ndof_ctx, eff_rs, q_seed, base_pose_world)

        ordered_nd = sorted(
            [(t_d, y_d) for t_d in tilts_nd for y_d in yaws_nd],
            key=lambda item: (abs(item[0]) + abs(item[1]), abs(item[0]), abs(item[1])),
        )
        # (angles_deg, is_twin, tilt_deg, yaw_deg, deviation_deg): the grid around the request (and its jaw twin), then
        # every explicit candidate_angles_deg entry (tilt/yaw 0, deviation = geodesic angle to the request or its twin).
        specs_nd: list[tuple[list[float], bool, float, float, float]] = []
        seen_R: list[np.ndarray] = []

        def _add_spec_nd(R_cand: np.ndarray, spec: tuple[list[float], bool, float, float, float]) -> None:
            if any(float(np.trace(R_cand.T @ prev)) > 2.9998 for prev in seen_R):
                return
            seen_R.append(R_cand)
            specs_nd.append(spec)

        for t_d, y_d in ordered_nd:
            R_tilt_loc = _rodrigues_local(c_loc, math.radians(t_d))
            R_yaw_w = _rodrigues_local(np.array([0.0, 0.0, 1.0]), math.radians(y_d))
            dev_d = round(math.hypot(t_d, y_d), 3)
            for flip in flips_nd:
                R_cand = R_yaw_w @ (R_0 @ R_tilt_loc @ (R_sym_loc if flip else np.eye(3)))
                c_ang = (
                    (twin_ang_ndof if flip else [round(float(v), 4) for v in ang_in])
                    if (t_d == 0.0 and y_d == 0.0)
                    else _mat_to_euler_xyz_deg(R_cand @ R_top_inv)
                )
                _add_spec_nd(R_cand, (c_ang, bool(flip), float(t_d), float(y_d), dev_d))
        for extra_ang in candidate_angles_deg or ():
            ea = _finite_vec(extra_ang, 3, "candidate_angles_deg")
            R_extra = _euler_xyz_deg_to_mat(float(ea[0]), float(ea[1]), float(ea[2])) @ R_top
            geo = [math.degrees(math.acos(float(np.clip((np.trace(R_extra.T @ R_ref) - 1.0) / 2.0, -1.0, 1.0))))
                   for R_ref in ((R_0, R_twin_0) if (include_jaw_symmetry and has_pi_sym) else (R_0,))]
            _add_spec_nd(R_extra, ([round(float(v), 4) for v in ea], len(geo) == 2 and geo[1] < geo[0] - 1e-6, 0.0, 0.0,
                                   round(min(geo), 3)))

        cands_nd: list[dict[str, Any]] = []
        batch_res_nd = _check_ndof_poses_batch(
            ndof_ctx,
            np.broadcast_to(pos_in.reshape(1, 3), (len(specs_nd), 3)).copy(),
            np.asarray([item[0] for item in specs_nd], dtype=np.float64),
            None,
            pose_kind="grasp",
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            check_jaw_symmetry=False,
            q_seed=seed_nd,
            eff_rs=eff_rs,
            base_pose_world=base_pose_world,
            eff_table_z=float(table_z_m) if table_z_m is not None else None,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            approach_tol_rad=approach_tol_rad,
            roll_tol_rad=roll_tol_rad,
        )
        for (c_ang, flip, t_d, y_d, dev_d), res_c in zip(specs_nd, batch_res_nd):
            tr_ok = True
            ex_ok = True
            max_tr = res_c["joint_travel_from_seed_rad"]
            rec_pr = joint_travel_preset or "standard"
            if seed_nd is not None and res_c["joint_q_rad"] is not None:
                q_g = np.asarray(res_c["joint_q_rad"], dtype=np.float64)
                tr_ok, max_tv, _ = _check_joint_travel_admission(
                    seed_nd,
                    q_g,
                    limits=ndof_ctx["limits"],
                    joint_names=ndof_ctx["joint_names"],
                    joint_travel_preset=joint_travel_preset,
                )
                max_tr = round(float(max_tv), 5)
                if not tr_ok:
                    ex_ok, _, _ = _check_joint_travel_admission(
                        seed_nd,
                        q_g,
                        limits=ndof_ctx["limits"],
                        joint_names=ndof_ctx["joint_names"],
                        joint_travel_preset="extended",
                    )
                    rec_pr = "extended" if ex_ok else "unconstrained"
            cands_nd.append(
                dict(
                    angles_deg=c_ang,
                    achieved_angles_deg=res_c["achieved_angles_deg"],
                    is_jaw_symmetric_twin=bool(flip),
                    approach_tilt_deg=round(float(t_d), 2),
                    yaw_offset_deg=round(float(y_d), 2),
                    orientation_deviation_deg=dev_d,
                    reachable=bool(res_c["reachable"]),
                    joint_travel_admissible=bool(tr_ok),
                    extended_travel_admissible=bool(ex_ok),
                    recommended_joint_travel_preset=rec_pr,
                    joint_q_rad=res_c["joint_q_rad"],
                    pos_err_m=res_c["pos_err_m"],
                    rot_err_rad=res_c["rot_err_rad"],
                    approach_err_rad=res_c["approach_err_rad"],
                    roll_err_rad=res_c["roll_err_rad"],
                    min_joint_margin_rad=res_c["min_joint_margin_rad"],
                    self_clearance_m=res_c["self_clearance_m"],
                    table_clearance_m=res_c["table_clearance_m"],
                    max_joint_travel_rad=max_tr,
                    reason=res_c["reason"],
                )
            )
        feas_nd = [c for c in cands_nd if c["reachable"]]
        if feas_nd:
            feas_nd.sort(
                key=lambda it: (
                    0 if (it["orientation_deviation_deg"] < 1e-3 and it["joint_travel_admissible"]) else 1,
                    float(it["orientation_deviation_deg"]),
                    float(it["max_joint_travel_rad"] or 0.0) - 1.5 * min(float(it["min_joint_margin_rad"] or 0.0), 0.3),
                )
            )
            best_nd = feas_nd[0]
            return dict(
                reachable=True,
                selected_angles_deg=best_nd["achieved_angles_deg"],
                requested_angles_deg=best_nd["angles_deg"],
                is_jaw_symmetric_twin=best_nd["is_jaw_symmetric_twin"],
                approach_tilt_deg=best_nd["approach_tilt_deg"],
                yaw_offset_deg=best_nd["yaw_offset_deg"],
                joint_q_rad=best_nd["joint_q_rad"],
                pos_err_m=best_nd["pos_err_m"],
                rot_err_rad=best_nd["rot_err_rad"],
                approach_err_rad=best_nd["approach_err_rad"],
                roll_err_rad=best_nd["roll_err_rad"],
                min_joint_margin_rad=best_nd["min_joint_margin_rad"],
                self_clearance_m=best_nd["self_clearance_m"],
                table_clearance_m=best_nd["table_clearance_m"],
                max_joint_travel_rad=best_nd["max_joint_travel_rad"],
                joint_travel_admissible=best_nd["joint_travel_admissible"],
                recommended_joint_travel_preset=best_nd["recommended_joint_travel_preset"],
                jaw_symmetric_twin_angles_deg=twin_ang_ndof,
                candidates=[*feas_nd, *(c for c in cands_nd if not c["reachable"])],
                reason="ok",
            )
        prim_nd = cands_nd[0]
        return dict(
            reachable=False,
            selected_angles_deg=None,
            requested_angles_deg=None,
            is_jaw_symmetric_twin=False,
            approach_tilt_deg=0.0,
            yaw_offset_deg=0.0,
            joint_q_rad=prim_nd["joint_q_rad"],
            pos_err_m=prim_nd["pos_err_m"],
            rot_err_rad=prim_nd["rot_err_rad"],
            approach_err_rad=prim_nd["approach_err_rad"],
            roll_err_rad=prim_nd["roll_err_rad"],
            min_joint_margin_rad=prim_nd["min_joint_margin_rad"],
            self_clearance_m=prim_nd["self_clearance_m"],
            table_clearance_m=prim_nd["table_clearance_m"],
            max_joint_travel_rad=prim_nd["max_joint_travel_rad"],
            joint_travel_admissible=False,
            recommended_joint_travel_preset=joint_travel_preset or "standard",
            jaw_symmetric_twin_angles_deg=twin_ang_ndof,
            candidates=cands_nd,
            reason=prim_nd["reason"],
        )

    if approach_tol_rad is not None or roll_tol_rad is not None:
        raise ValueError("approach_tol_rad_and_roll_tol_rad_need_an_ndof_chain: the 6R check judges orientation with rot_tol_rad")
    if arm not in ARMS:
        raise ValueError(f"invalid_arm: {arm!r}; expected one of {tuple(ARMS)}")
    chain = resolve_6r_chain_spec(arm, robot_model=robot_model, joint_limits_rad=joint_limits_rad)
    t_wb = (
        np.asarray(base_pose_world, dtype=np.float64)
        if base_pose_world is not None
        else resolve_arm_base_transform(arm, eff_rs, robot_model=chain)
    )
    seed_vec: np.ndarray | None = None
    if q_seed is not None:
        seed_vec = _finite_vec(q_seed, 6, "q_seed")
    elif isinstance(eff_rs, dict):
        arm_q = ((eff_rs.get("arms") or {}).get(arm) or {}).get("q_rad")
        if isinstance(arm_q, (list, tuple)) and len(arm_q) == 6:
            seed_vec = _finite_vec(arm_q, 6, "q_rad")

    q_orig = angles_deg_to_quat_wxyz(float(ang_in[0]), float(ang_in[1]), float(ang_in[2]))
    q_twin_orig = quat_multiply(q_orig, _JAW_SYMMETRY_QUAT_WXYZ)
    twin_ang = jaw_symmetric_angles_deg(ang_in)
    flips = (False, True) if include_jaw_symmetry else (False,)
    tilts = [float(v) for v in approach_tilt_offsets_deg]
    yaws = [float(v) for v in yaw_offsets_deg]
    if 0.0 not in tilts:
        tilts = [0.0, *tilts]
    if 0.0 not in yaws:
        yaws = [0.0, *yaws]

    raw_specs: list[tuple[list[float], np.ndarray, bool, float, float, float]] = []
    seen_quats: list[np.ndarray] = []

    def _add_candidate(
        c_ang: list[float],
        c_quat: np.ndarray,
        is_twin: bool,
        t_deg: float,
        y_deg: float,
        dev_deg_val: float,
    ) -> None:
        qn = c_quat / max(float(np.linalg.norm(c_quat)), 1e-9)
        for prev in seen_quats:
            if abs(float(np.dot(qn, prev))) > 0.99995:
                return
        seen_quats.append(qn)
        raw_specs.append((c_ang, qn, is_twin, t_deg, y_deg, dev_deg_val))

    # 先放入零偏移原姿态与精确平行夹爪对称姿态，再按俯仰/偏航幅度从小到大扩展
    ordered_pairs = sorted(
        [(t_d, y_d) for t_d in tilts for y_d in yaws],
        key=lambda item: (abs(item[0]) + abs(item[1]), abs(item[0]), abs(item[1])),
    )
    for t_d, y_d in ordered_pairs:
        half_t = 0.5 * math.radians(t_d)
        q_tilt = np.array([math.cos(half_t), 0.0, math.sin(half_t), 0.0], dtype=np.float64)
        half_y = 0.5 * math.radians(y_d)
        q_yaw = np.array([math.cos(half_y), 0.0, 0.0, math.sin(half_y)], dtype=np.float64)
        grid_dev = round(math.hypot(t_d, y_d), 3)
        for flip in flips:
            q_base = q_twin_orig if flip else q_orig
            q_cand = quat_multiply(q_yaw, quat_multiply(q_base, q_tilt))
            if t_d == 0.0 and y_d == 0.0:
                c_ang = twin_ang if flip else [round(float(v), 4) for v in ang_in]
            else:
                p_c, r_c, y_c = quat_wxyz_to_angles_deg(q_cand)
                c_ang = [round(float(p_c), 4), round(float(r_c), 4), round(float(y_c), 4)]
            _add_candidate(c_ang, q_cand, flip, t_d, y_d, grid_dev)

    if candidate_angles_deg is not None:
        for extra_ang in candidate_angles_deg:
            ea = _finite_vec(extra_ang, 3, "candidate_angles_deg")
            eq = angles_deg_to_quat_wxyz(float(ea[0]), float(ea[1]), float(ea[2]))
            eq_norm = eq / max(float(np.linalg.norm(eq)), 1e-9)
            dot_orig = min(1.0, abs(float(np.dot(eq_norm, q_orig))))
            dot_twin = min(1.0, abs(float(np.dot(eq_norm, q_twin_orig))))
            is_twin_cand = bool(include_jaw_symmetry and dot_twin > dot_orig + 1e-6)
            best_dot = max(dot_orig, dot_twin) if include_jaw_symmetry else dot_orig
            geodesic_deg = round(math.degrees(2.0 * math.acos(best_dot)), 3)
            _add_candidate([round(float(v), 4) for v in ea], eq_norm, is_twin_cand, 0.0, 0.0, geodesic_deg)

    candidates_out: list[dict[str, Any]] = []
    if check_pose_reachability is _DEFAULT_CHECK_POSE_REACHABILITY:
        batch_res_6r = _check_6r_poses_batch(
            arm,
            np.broadcast_to(pos_in.reshape(1, 3), (len(raw_specs), 3)).copy(),
            np.asarray([item[0] for item in raw_specs], dtype=np.float64),
            None,
            pose_kind="grasp",
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            check_jaw_symmetry=False,
            q_seed=seed_vec,
            robot_model=chain,
            eff_rs=eff_rs,
            base_pose_world=t_wb,
            joint_limits_rad=None,
            eff_table_z=float(table_z_m) if table_z_m is not None else None,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
        )
    else:
        batch_res_6r = [
            check_pose_reachability(
                arm=arm,
                position_m=pos_in,
                angles_deg=c_ang,
                pose_kind="grasp",
                contact_region=contact_region,
                contact_depth_m=contact_depth_m,
                q_seed=seed_vec,
                robot_model=chain,
                robot_state=eff_rs,
                base_pose_world=t_wb,
                table_z_m=table_z_m,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
            for c_ang, _, _, _, _, _ in raw_specs
        ]
    for (c_ang, _, is_twin, t_d, y_d, dev_deg), res in zip(raw_specs, batch_res_6r):
        travel_ok = True
        ext_ok = True
        max_travel = res["joint_travel_from_seed_rad"]
        rec_preset = joint_travel_preset or "standard"
        if seed_vec is not None and res["joint_q_rad"] is not None:
            q_goal = np.asarray(res["joint_q_rad"], dtype=np.float64)
            travel_ok, max_t_val, _ = _check_joint_travel_admission(
                seed_vec,
                q_goal,
                limits=chain.joint_limits_rad,
                joint_names=chain.joint_names,
                joint_travel_preset=joint_travel_preset,
            )
            max_travel = round(float(max_t_val), 5)
            if not travel_ok:
                ext_ok, _, _ = _check_joint_travel_admission(
                    seed_vec,
                    q_goal,
                    limits=chain.joint_limits_rad,
                    joint_names=chain.joint_names,
                    joint_travel_preset="extended",
                )
                rec_preset = "extended" if ext_ok else "unconstrained"

        entry = dict(
            angles_deg=c_ang,
            is_jaw_symmetric_twin=bool(is_twin),
            approach_tilt_deg=round(float(t_d), 2),
            yaw_offset_deg=round(float(y_d), 2),
            orientation_deviation_deg=dev_deg,
            reachable=bool(res["reachable"]),
            joint_travel_admissible=bool(travel_ok),
            extended_travel_admissible=bool(ext_ok),
            recommended_joint_travel_preset=rec_preset,
            joint_q_rad=res["joint_q_rad"],
            pos_err_m=res["pos_err_m"],
            rot_err_rad=res["rot_err_rad"],
            min_joint_margin_rad=res["min_joint_margin_rad"],
            self_clearance_m=res["self_clearance_m"],
            table_clearance_m=res["table_clearance_m"],
            max_joint_travel_rad=max_travel,
            reason=res["reason"],
        )
        candidates_out.append(entry)

    feasible = [c for c in candidates_out if c["reachable"]]
    if feasible:
        def _rank_key(item: dict[str, Any]) -> tuple[int, float, float]:
            adm_rank = 0 if item["joint_travel_admissible"] else (1 if item["extended_travel_admissible"] else 2)
            dev = float(item["orientation_deviation_deg"])
            # 零倾角/零偏航的精确姿态（含 180° 平行夹爪对称等价姿态）在 standard 或 extended 行程可达时严格优先于倾斜回退解
            exact_pri = (
                0
                if (dev < 1e-3 and item["joint_travel_admissible"])
                else (1 if (dev < 1e-3 and item["extended_travel_admissible"]) else (2 + adm_rank))
            )
            sc = min(float(item["self_clearance_m"] or 0.0), 0.030)
            mg = min(float(item["min_joint_margin_rad"] or 0.0), 0.30)
            tr = float(item["max_joint_travel_rad"] or 0.0)
            cost = -10.0 * sc - 1.5 * mg + 0.20 * tr
            return (exact_pri, dev, cost)

        feasible_sorted = sorted(feasible, key=_rank_key)
        best = feasible_sorted[0]
        non_feasible = [c for c in candidates_out if not c["reachable"]]
        ordered_all = [*feasible_sorted, *non_feasible]
        return dict(
            reachable=True,
            selected_angles_deg=best["angles_deg"],
            is_jaw_symmetric_twin=best["is_jaw_symmetric_twin"],
            approach_tilt_deg=best["approach_tilt_deg"],
            yaw_offset_deg=best["yaw_offset_deg"],
            joint_q_rad=best["joint_q_rad"],
            pos_err_m=best["pos_err_m"],
            rot_err_rad=best["rot_err_rad"],
            min_joint_margin_rad=best["min_joint_margin_rad"],
            self_clearance_m=best["self_clearance_m"],
            table_clearance_m=best["table_clearance_m"],
            max_joint_travel_rad=best["max_joint_travel_rad"],
            joint_travel_admissible=best["joint_travel_admissible"],
            recommended_joint_travel_preset=best["recommended_joint_travel_preset"],
            jaw_symmetric_twin_angles_deg=twin_ang,
            candidates=ordered_all,
            reason="ok",
        )

    primary = candidates_out[0]
    return dict(
        reachable=False,
        selected_angles_deg=None,
        is_jaw_symmetric_twin=False,
        approach_tilt_deg=0.0,
        yaw_offset_deg=0.0,
        joint_q_rad=primary["joint_q_rad"],
        pos_err_m=primary["pos_err_m"],
        rot_err_rad=primary["rot_err_rad"],
        min_joint_margin_rad=primary["min_joint_margin_rad"],
        self_clearance_m=primary["self_clearance_m"],
        table_clearance_m=primary["table_clearance_m"],
        max_joint_travel_rad=primary["max_joint_travel_rad"],
        joint_travel_admissible=False,
        recommended_joint_travel_preset=joint_travel_preset or "standard",
        jaw_symmetric_twin_angles_deg=twin_ang,
        candidates=candidates_out,
        reason=primary["reason"],
    )


def check_source_to_dest(
    source_pos_m: tuple[float, ...] | list[float] | np.ndarray,
    source_angles_deg: tuple[float, ...] | list[float] | np.ndarray,
    dest_pos_m: tuple[float, ...] | list[float] | np.ndarray,
    dest_angles_deg: tuple[float, ...] | list[float] | np.ndarray | None = None,
    contact_region: str = "pad_center",
    *,
    dest_contact_region: str | None = None,
    arms: tuple[str, ...] | list[str] | None = None,
    include_jaw_symmetry: bool = True,
    dest_include_jaw_symmetry: bool | None = None,
    approach_tilt_offsets_deg: tuple[float, ...] | list[float] = DEFAULT_APPROACH_TILT_OFFSETS_DEG,
    yaw_offsets_deg: tuple[float, ...] | list[float] = (0.0,),
    contact_depth_m: float | None = None,
    dest_contact_depth_m: float | None = None,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None = None,
    robot_state: dict[str, Any] | None = None,
    table_z_m: float | None = None,
    pos_tol_m: float = 0.002,
    rot_tol_rad: float = 0.02,
    joint_travel_preset: str | None = "standard",
    approach_tol_rad: float | None = None,
    roll_tol_rad: float | None = None,
) -> dict[str, Any]:
    """双臂源点至目标点全链路单臂直达性与选臂核验（纯 6R 正逆运动学、$SO(3)$ 平行夹爪对称与关节行程准入）。

    物理机制：
    对每条候选机械臂依次求解源抓取位姿 `source`（以当前实测 `q_rad` 为初值）与目标放置/插入位姿 `dest`
    （当源点可达时以源点逆解关节角 `q_src` 为初值，精确计量源到目标的真实关节行程 `rad` 并筛选最优防缠绕对称分支），
    在执行任何物理接近前毫秒级判断是否存在单臂同时直达源点与目标点，避免因仅检查源点可达而误选机械臂引发不必要换手。

    参数:
        source_pos_m: 源抓取接触点三维世界坐标 `[x, y, z]`，单位 `m`（`env_origin` 世界系）。
        source_angles_deg: 源抓取参考姿态角 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`。
        dest_pos_m: 目标放置/插入接触点三维世界坐标 `[x, y, z]`，单位 `m`（`env_origin` 世界系）。
        dest_angles_deg: 可选目标参考姿态角 `[pitch_deg, roll_deg, yaw_deg]`，单位 `deg`；默认 `None` 表示保持 `source_angles_deg`。
        contact_region: 源点接触截面名称（`'pad_center'` | `'finger_middle'` | `'fingertip'`），默认 `'pad_center'`。
        dest_contact_region: 可选目标点接触截面名称；默认 `None` 表示沿用 `contact_region`。
        arms: 待评估机械臂列表，取自本机器人的臂名；默认 `None` 评估全部臂（ARX X5 为 `('left', 'right')`）。
        include_jaw_symmetry: 源点是否自动评估绕接近轴 `180 deg` 翻转的对称等价姿态，默认 `True`。
        dest_include_jaw_symmetry: 目标点是否评估平行夹爪对称等价姿态；默认 `None` 表示沿用 `include_jaw_symmetry`。
        approach_tilt_offsets_deg: 绕指间闭合轴的接近角倾角候选，单位 `deg`，默认 `(0.0, -20.0, 20.0, -35.0, 35.0, -50.0, 50.0, -65.0, 65.0)`。
        yaw_offsets_deg: 绕世界竖直轴 `Z` 的偏航微调候选，单位 `deg`，默认 `(0.0,)`。
        contact_depth_m: 可选源点自定义接触截面深度偏移，单位 `m`（范围 `[-0.0075, 0.0625]`），默认 `None`。
        dest_contact_depth_m: 可选目标点自定义接触截面深度偏移，单位 `m`；默认 `None`（当 `dest_contact_region` 未单独指定时沿用 `contact_depth_m`）。
        robot_model: 可选运行时机器人运动学模型字典或 `Serial6RChainSpec`，默认 `None`。
        robot_state: 可选实测双臂状态字典；省略时自动从沙盒 `_spatial_snapshot.json` 预载。
        table_z_m: 可选显式支撑台面高度，单位 `m`，默认 `None`（不做隐式桌面高度假设）。
        pos_tol_m: 逆解收敛位置容差，单位 `m`（`> 0`），默认 `0.002 m`。
        rot_tol_rad: 逆解收敛姿态容差，单位 `rad`（`> 0`），默认 `0.02 rad`。
        joint_travel_preset: 关节行程准入预设（`'standard'` | `'extended'` | `'unconstrained'`），默认 `'standard'`。
        approach_tol_rad / roll_tol_rad: 可选分量姿态上限，单位 `rad`，语义同 `check_pose_reachability`（仅 N 自由度链）。

    返回:
        字典 `{single_arm_candidates, recommended_arm, requires_handoff, source_reachable_arms, dest_reachable_arms, arms}`：
        - `single_arm_candidates`: 可单臂同时直达源点与目标点的机械臂列表（按姿态偏差 `deg`、关节行程 `rad` 与自碰净空 `m` 排序）；
        - `recommended_arm`: 最优单臂直达机械臂名称或 `None`；
        - `requires_handoff`: 布尔值，当无单臂可同时直达源与目标时为 `True`（单臂机器人无从换手，恒为 `False`）；
        - `source_reachable_arms` / `dest_reachable_arms`: 分别可达源点与目标点的机械臂列表；
        - `arms`: 每条机械臂的详细诊断（含选定 `source_angles_deg`/`dest_angles_deg` `deg`、`source_to_dest_joint_travel_rad` `rad`、`recommended_joint_travel_preset`）。

    示例:
        `route = check_source_to_dest([-0.13, -0.11, 0.87], [0.0, 0.0, -90.0], [0.16, -0.14, 0.96], [0.0, 0.0, 90.0])`
    """
    src_pos = _finite_vec(source_pos_m, 3, "source_pos_m")
    src_ang = _finite_vec(source_angles_deg, 3, "source_angles_deg")
    dst_pos = _finite_vec(dest_pos_m, 3, "dest_pos_m")
    dst_ang = _finite_vec(dest_angles_deg, 3, "dest_angles_deg") if dest_angles_deg is not None else src_ang.copy()

    req_arms: list[str] = []
    for arm_name in (tuple(ARMS) if arms is None else arms):
        if arm_name not in ARMS:
            raise ValueError(f"invalid_arm_in_arms: {arm_name!r}; expected subset of {tuple(ARMS)}")
        if arm_name not in req_arms:
            req_arms.append(arm_name)
    if not req_arms:
        raise ValueError("arms must be non-empty")

    eff_rs = robot_state if robot_state is not None else _autoload_workspace_robot_state()
    eff_dst_region = dest_contact_region if dest_contact_region is not None else contact_region
    eff_dst_sym = include_jaw_symmetry if dest_include_jaw_symmetry is None else bool(dest_include_jaw_symmetry)
    eff_dst_depth = (
        dest_contact_depth_m
        if dest_contact_depth_m is not None
        else (contact_depth_m if dest_contact_region is None else None)
    )
    preset_rank_map = {"standard": 0, "extended": 1, "unconstrained": 2}

    def _compact_pose_report(sol: Mapping[str, Any]) -> dict[str, Any]:
        return dict(
            reachable=bool(sol["reachable"]),
            selected_angles_deg=sol["selected_angles_deg"],
            is_jaw_symmetric_twin=bool(sol["is_jaw_symmetric_twin"]),
            approach_tilt_deg=sol["approach_tilt_deg"],
            yaw_offset_deg=sol["yaw_offset_deg"],
            joint_q_rad=sol["joint_q_rad"],
            pos_err_m=sol["pos_err_m"],
            rot_err_rad=sol["rot_err_rad"],
            min_joint_margin_rad=sol["min_joint_margin_rad"],
            self_clearance_m=sol["self_clearance_m"],
            table_clearance_m=sol["table_clearance_m"],
            max_joint_travel_rad=sol["max_joint_travel_rad"],
            joint_travel_admissible=bool(sol["joint_travel_admissible"]),
            recommended_joint_travel_preset=sol["recommended_joint_travel_preset"],
            reason=sol["reason"],
        )

    arm_reports: dict[str, dict[str, Any]] = {}
    source_reachable_arms: list[str] = []
    dest_reachable_arms: list[str] = []
    ranked_single_arms: list[tuple[tuple[int, float, float], str]] = []

    for arm_name in req_arms:
        src_sol = solve_reachable_pose(
            arm=arm_name,
            position_m=src_pos,
            angles_deg=src_ang,
            contact_region=contact_region,
            include_jaw_symmetry=include_jaw_symmetry,
            approach_tilt_offsets_deg=approach_tilt_offsets_deg,
            yaw_offsets_deg=yaw_offsets_deg,
            contact_depth_m=contact_depth_m,
            robot_model=robot_model,
            robot_state=eff_rs,
            table_z_m=table_z_m,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            joint_travel_preset=joint_travel_preset,
            approach_tol_rad=approach_tol_rad,
            roll_tol_rad=roll_tol_rad,
        )
        dst_seed = src_sol["joint_q_rad"] if src_sol["reachable"] else None
        dst_sol = solve_reachable_pose(
            arm=arm_name,
            position_m=dst_pos,
            angles_deg=dst_ang,
            contact_region=eff_dst_region,
            include_jaw_symmetry=eff_dst_sym,
            approach_tilt_offsets_deg=approach_tilt_offsets_deg,
            yaw_offsets_deg=yaw_offsets_deg,
            contact_depth_m=eff_dst_depth,
            q_seed=dst_seed,
            robot_model=robot_model,
            robot_state=eff_rs,
            table_z_m=table_z_m,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
            joint_travel_preset=joint_travel_preset,
            approach_tol_rad=approach_tol_rad,
            roll_tol_rad=roll_tol_rad,
        )
        src_ok = bool(src_sol["reachable"])
        dst_ok = bool(dst_sol["reachable"])
        both_ok = src_ok and dst_ok
        if src_ok:
            source_reachable_arms.append(arm_name)
        if dst_ok:
            dest_reachable_arms.append(arm_name)

        src_preset = str(src_sol["recommended_joint_travel_preset"] or "standard")
        dst_preset = str(dst_sol["recommended_joint_travel_preset"] or "standard")
        comb_preset = src_preset if preset_rank_map.get(src_preset, 0) >= preset_rank_map.get(dst_preset, 0) else dst_preset
        src_to_dst_travel = dst_sol["max_joint_travel_rad"] if both_ok else None
        min_sc = (
            round(min(float(src_sol["self_clearance_m"]), float(dst_sol["self_clearance_m"])), 5)
            if both_ok and src_sol["self_clearance_m"] is not None and dst_sol["self_clearance_m"] is not None
            else None  # not reachable, or no self-collision model for this chain
        )
        min_mg = (
            round(min(float(src_sol["min_joint_margin_rad"] or 0.0), float(dst_sol["min_joint_margin_rad"] or 0.0)), 5)
            if both_ok
            else None
        )

        arm_reports[arm_name] = dict(
            both_reachable=both_ok,
            source_reachable=src_ok,
            dest_reachable=dst_ok,
            source_angles_deg=src_sol["selected_angles_deg"],
            dest_angles_deg=dst_sol["selected_angles_deg"],
            source_to_dest_joint_travel_rad=src_to_dst_travel,
            recommended_joint_travel_preset=comb_preset,
            min_self_clearance_m=min_sc,
            min_joint_margin_rad=min_mg,
            source=_compact_pose_report(src_sol),
            dest=_compact_pose_report(dst_sol),
        )

        if both_ok:
            src_dev = math.hypot(float(src_sol["approach_tilt_deg"]), float(src_sol["yaw_offset_deg"]))
            dst_dev = math.hypot(float(dst_sol["approach_tilt_deg"]), float(dst_sol["yaw_offset_deg"]))
            tot_dev = round(src_dev + dst_dev, 3)
            tot_tr = float(src_sol["max_joint_travel_rad"] or 0.0) + float(dst_sol["max_joint_travel_rad"] or 0.0)
            cost = tot_tr - 5.0 * min(float(min_sc or 0.0), 0.030) - 0.5 * min(float(min_mg or 0.0), 0.30)
            zero_dev_pri = (
                0
                if (tot_dev < 1e-3 and comb_preset == "standard")
                else (1 if (tot_dev < 1e-3 and comb_preset == "extended") else (2 + preset_rank_map.get(comb_preset, 2)))
            )
            ranked_single_arms.append(((zero_dev_pri, tot_dev, cost), arm_name))

    ranked_single_arms.sort(key=lambda item: item[0])
    single_arm_candidates = [arm_name for _, arm_name in ranked_single_arms]
    return dict(
        single_arm_candidates=single_arm_candidates,
        recommended_arm=single_arm_candidates[0] if single_arm_candidates else None,
        requires_handoff=bool(len(single_arm_candidates) == 0 and len(tuple(ARMS)) > 1),
        source_reachable_arms=source_reachable_arms,
        dest_reachable_arms=dest_reachable_arms,
        arms=arm_reports,
    )


def _extract_robot_state_dict(state_or_obs: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(state_or_obs, Mapping):
        return None
    if isinstance(state_or_obs.get("robot_state"), Mapping):
        return dict(state_or_obs["robot_state"])
    return dict(state_or_obs)


def _arm_joint_vector(entry: Mapping[str, Any], joint_names: tuple[str, ...], label: str) -> np.ndarray | None:
    """The arm's ``q_rad`` (rad) in ``joint_names`` order: matched by name when the entry names every chain joint (it
    may also list gripper joints), else taken as is when it has exactly one value per joint; None otherwise."""
    q_raw = entry.get("q_rad")
    if not isinstance(q_raw, (list, tuple)):
        return None
    names = entry.get("joint_names")
    if isinstance(names, (list, tuple)) and len(names) == len(q_raw):
        by_name = {str(n): v for n, v in zip(names, q_raw)}
        if all(jn in by_name for jn in joint_names):
            return _finite_vec([by_name[jn] for jn in joint_names], len(joint_names), label)
    return _finite_vec(q_raw, len(joint_names), label) if len(q_raw) == len(joint_names) else None


def _arm_limits_and_joint_names(arm: str, robot_model: Any, robot_state: Any) -> tuple[np.ndarray, tuple[str, ...]]:
    """``(limits (dof, 2) rad, joint names)`` of ``arm``: its N-DoF chain, or the 6R chain on the ARX X5."""
    ctx = _resolve_ndof_context(arm, robot_model, robot_state)
    if ctx is not None:
        return np.asarray(ctx["limits"], dtype=np.float64), tuple(str(n) for n in ctx["joint_names"])
    chain = resolve_6r_chain_spec(arm, robot_model=robot_model)
    return chain.joint_limits_rad, tuple(chain.joint_names)


def _extract_arm_target_pose(rs_dict: Mapping[str, Any], arm: str, joint_names: tuple[str, ...] = JOINT_NAMES) -> dict[str, Any] | None:
    arms_map = rs_dict.get("arms") if isinstance(rs_dict.get("arms"), Mapping) else rs_dict
    if not isinstance(arms_map, Mapping):
        return None
    entry = arms_map.get(arm)
    if not isinstance(entry, Mapping):
        return None
    saved_vec = _arm_joint_vector(entry, joint_names, f"{arm}_q_rad")
    saved_q: list[float] | None = [float(v) for v in saved_vec] if saved_vec is not None else None
    ee = entry.get("ee_pose") if isinstance(entry.get("ee_pose"), Mapping) else entry
    if "position_m" in ee and "quaternion_xyzw" in ee:
        pos = [round(float(v), 5) for v in _finite_vec(ee["position_m"], 3, f"{arm}_position_m")]
        quat = [round(float(v), 6) for v in _finite_vec(ee["quaternion_xyzw"], 4, f"{arm}_quaternion_xyzw")]
        return dict(kind="flange", position_m=pos, quaternion_xyzw=quat, saved_q_rad=saved_q)
    if "grasp_position_m" in ee and "angles_deg" in ee:
        pos = [round(float(v), 5) for v in _finite_vec(ee["grasp_position_m"], 3, f"{arm}_grasp_position_m")]
        ang = [round(float(v), 3) for v in _finite_vec(ee["angles_deg"], 3, f"{arm}_angles_deg")]
        return dict(
            kind="grasp",
            grasp_position_m=pos,
            angles_deg=ang,
            contact_region=str(ee.get("contact_region", "pad_center")),
            saved_q_rad=saved_q,
        )
    return None


def plan_joint_safe_return(
    target_robot_state: Mapping[str, Any],
    current_robot_state: Mapping[str, Any] | None = None,
    *,
    arms: tuple[str, ...] | list[str] | None = None,
    stage_prefix: str = "return_home",
    intermediate_z_offset_m: float = 0.08,
    bimanual_min_clearance_m: float = 0.02,
    robot_model: Mapping[str, Any] | Serial6RChainSpec | None = None,
    table_z_m: float | None = None,
) -> dict[str, Any]:
    """生成经逆运动学、关节行程缠绕准入（ARX X5 另含双臂胶囊净空）核验的安全复位 `stages` 序列（适用任意自由度的臂，
    按 `prefilter_stages` 的各机器人运动学链核验；单臂机器人无双臂串行化）。

    物理机制：
    1. 支持传入完整初始观测 `obs`、`obs['robot_state']` 或单/双臂实测位姿字典，直接生成标准 `move` 阶段；
    2. 若长距离操作或腕部大角度旋转导致单段直返触发 `abnormal_joint_travel`（`> pi rad`），自动按需附加
       `joint_travel_preset='extended'` 或插入抬升中点过渡路点（高度抬升 `intermediate_z_offset_m`，四元数球面最短弧中点）
       解缠绕并避开低处残余障碍；
    3. 若双臂同步回位轨迹之间的连杆胶囊最小净空低于 `bimanual_min_clearance_m`，自动通过 `depends_on` 串行化双臂回位顺序。

    参数:
        target_robot_state: 目标复位状态字典（可为初始观测 `obs_1`、`obs_1['robot_state']` 或 `{arm: {'position_m', 'quaternion_xyzw'}}`；位置单位 `m`）。
        current_robot_state: 可选当前实测状态字典（格式同上）；省略时自动从沙盒工作区 `_spatial_snapshot.json` 预载。
        arms: 需要复位的机械臂列表，取自本机器人的臂名；默认 `None` 复位全部臂（ARX X5 为 `('left', 'right')`）。
        stage_prefix: 生成阶段 `id` 的命名前缀，默认 `'return_home'`。
        intermediate_z_offset_m: 当单段直返受阻时自动插入的过渡路点相对起止点最高处的抬升量，单位 `m`（`>= 0`），默认 `0.08 m`。
        bimanual_min_clearance_m: 双臂同步回位允许的最小连杆胶囊净空，单位 `m`，默认 `0.02 m`。
        robot_model: 可选运行时机器人运动学模型字典或 `Serial6RChainSpec`，默认 `None`。
        table_z_m: 可选显式支撑台面高度，单位 `m`，默认 `None`。

    返回:
        字典 `{valid, stages, sequenced_bimanual, recommended_joint_travel_preset, prefilter_report}`。

    示例:
        `ret = plan_joint_safe_return(initial_obs['robot_state'])`
        `if ret['valid']: client.robot_action(mode='preview', observation_id=obs_id, stages=ret['stages'])`
    """
    if not isinstance(target_robot_state, Mapping):
        raise TypeError("target_robot_state must be a mapping (obs, robot_state, or per-arm pose dict)")
    z_lift = float(intermediate_z_offset_m)
    if not math.isfinite(z_lift) or z_lift < 0.0:
        raise ValueError("intermediate_z_offset_m must be finite and >= 0")

    tgt_rs = _extract_robot_state_dict(target_robot_state) or {}
    cur_rs = _extract_robot_state_dict(current_robot_state) if current_robot_state is not None else _autoload_workspace_robot_state()

    req_arms: list[str] = []
    for a in (tuple(ARMS) if arms is None else arms):
        if a not in ARMS:
            raise ValueError(f"invalid_arm_in_arms: {a!r}; expected subset of {tuple(ARMS)}")
        if a not in req_arms:
            req_arms.append(a)
    if not req_arms:
        raise ValueError("arms must be non-empty")

    arm_chain = {a: _arm_limits_and_joint_names(a, robot_model, cur_rs if isinstance(cur_rs, Mapping) else tgt_rs)
                 for a in req_arms}
    targets: dict[str, dict[str, Any]] = {}
    for a in req_arms:
        tp = _extract_arm_target_pose(tgt_rs, a, arm_chain[a][1])
        if tp is not None:
            targets[a] = tp
    if not targets:
        raise ValueError("target_robot_state contains no valid arm target poses")

    def _make_goal_stage(arm_name: str, preset: str | None = None, deps: list[str] | None = None) -> dict[str, Any]:
        tp = targets[arm_name]
        st: dict[str, Any] = dict(
            id=f"{stage_prefix}_{arm_name}",
            kind="move",
            arm=arm_name,
            tolerance_preset="coarse",
        )
        if tp["kind"] == "flange":
            st["position_m"] = list(tp["position_m"])
            st["quaternion_xyzw"] = list(tp["quaternion_xyzw"])
        else:
            st["grasp_position_m"] = list(tp["grasp_position_m"])
            st["angles_deg"] = list(tp["angles_deg"])
            st["contact_region"] = tp["contact_region"]
        if preset is not None:
            st["joint_travel_preset"] = preset
        if deps:
            st["depends_on"] = list(deps)
        return st

    def _make_arm_sequence(arm_name: str, preset: str | None = None, use_via: bool = False, deps: list[str] | None = None) -> list[dict[str, Any]]:
        cur_pose = _extract_arm_target_pose(cur_rs, arm_name, arm_chain[arm_name][1]) if isinstance(cur_rs, Mapping) else None
        tp = targets[arm_name]
        if use_via and cur_pose is not None and cur_pose["kind"] == "flange" and tp["kind"] == "flange":
            p0 = np.asarray(cur_pose["position_m"], dtype=np.float64)
            p1 = np.asarray(tp["position_m"], dtype=np.float64)
            q0 = np.asarray(cur_pose["quaternion_xyzw"], dtype=np.float64)
            q1 = np.asarray(tp["quaternion_xyzw"], dtype=np.float64)
            via_pos = [
                round(0.5 * float(p0[0] + p1[0]), 5),
                round(0.5 * float(p0[1] + p1[1]), 5),
                round(max(float(p0[2]), float(p1[2])) + max(z_lift, 0.04), 5),
            ]
            via_quat = _quat_slerp_midpoint_xyzw(q0, q1)
            via_id = f"{stage_prefix}_{arm_name}_lift"
            via_st: dict[str, Any] = dict(
                id=via_id,
                kind="move",
                arm=arm_name,
                position_m=via_pos,
                quaternion_xyzw=via_quat,
                tolerance_preset="coarse",
            )
            if preset is not None:
                via_st["joint_travel_preset"] = preset
            if deps:
                via_st["depends_on"] = list(deps)
            goal_st = _make_goal_stage(arm_name, preset=preset, deps=None)
            return [via_st, goal_st]
        return [_make_goal_stage(arm_name, preset=preset, deps=deps)]

    # 1. 先逐臂检查单段直返，按需升级 extended 或添加抬升过渡中点
    arm_presets: dict[str, str | None] = {a: None for a in targets}
    arm_use_via: dict[str, bool] = {a: False for a in targets}
    rec_preset = "standard"

    for a in targets:
        limits_a, names_a = arm_chain[a]
        cur_arm_entry = ((cur_rs or {}).get("arms") or {}).get(a) if isinstance(cur_rs, Mapping) else None
        cur_q_vec = _arm_joint_vector(cur_arm_entry, names_a, f"{a}_cur_q") if isinstance(cur_arm_entry, Mapping) else None
        saved_goal_q = np.asarray(targets[a]["saved_q_rad"], dtype=np.float64) if targets[a].get("saved_q_rad") is not None else None

        def _saved_branch_ok(preset_name: str | None) -> bool:
            if cur_q_vec is None or saved_goal_q is None:
                return True
            ok_br, _, _ = _check_joint_travel_admission(
                cur_q_vec,
                saved_goal_q,
                limits=limits_a,
                joint_names=names_a,
                joint_travel_preset=preset_name,
            )
            return ok_br

        st_std = _make_arm_sequence(a, preset=None, use_via=False)
        pf_std = prefilter_stages_kinematics(
            st_std,
            initial_robot_state=cur_rs,
            robot_model=robot_model,
            table_z_m=table_z_m,
            bimanual_min_clearance_m=-1.0,
        )
        if pf_std["valid"] and _saved_branch_ok("standard"):
            continue
        if ("abnormal_joint_travel" in pf_std["reasons"]) or not _saved_branch_ok("standard"):
            st_ext = _make_arm_sequence(a, preset="extended", use_via=False)
            pf_ext = prefilter_stages_kinematics(
                st_ext,
                initial_robot_state=cur_rs,
                robot_model=robot_model,
                table_z_m=table_z_m,
                bimanual_min_clearance_m=-1.0,
            )
            if pf_ext["valid"] and _saved_branch_ok("extended"):
                arm_presets[a] = "extended"
                if rec_preset == "standard":
                    rec_preset = "extended"
                continue
        st_via = _make_arm_sequence(a, preset="extended", use_via=True)
        pf_via = prefilter_stages_kinematics(
            st_via,
            initial_robot_state=cur_rs,
            robot_model=robot_model,
            table_z_m=table_z_m,
            bimanual_min_clearance_m=-1.0,
        )
        if pf_via["valid"] and _saved_branch_ok("extended"):
            arm_presets[a] = "extended"
            arm_use_via[a] = True
            if rec_preset == "standard":
                rec_preset = "extended"
        else:
            st_unc = _make_arm_sequence(a, preset="unconstrained", use_via=True)
            pf_unc = prefilter_stages_kinematics(
                st_unc,
                initial_robot_state=cur_rs,
                robot_model=robot_model,
                table_z_m=table_z_m,
                bimanual_min_clearance_m=-1.0,
            )
            if pf_unc["valid"]:
                arm_presets[a] = "unconstrained"
                arm_use_via[a] = True
                rec_preset = "unconstrained"

    # 2. 组装同步回位批次并检验双臂互碰撞净空；若互碰则自动通过 depends_on 串行化
    sim_stages: list[dict[str, Any]] = []
    for a in req_arms:
        if a in targets:
            sim_stages.extend(_make_arm_sequence(a, preset=arm_presets[a], use_via=arm_use_via[a]))

    pf_sim = prefilter_stages_kinematics(
        sim_stages,
        initial_robot_state=cur_rs,
        robot_model=robot_model,
        table_z_m=table_z_m,
        bimanual_min_clearance_m=bimanual_min_clearance_m,
    )
    if pf_sim["valid"] or len(targets) < 2:
        return dict(
            valid=bool(pf_sim["valid"]),
            stages=sim_stages,
            sequenced_bimanual=False,
            recommended_joint_travel_preset=rec_preset,
            prefilter_report=pf_sim,
        )

    # 尝试左右先后两种串行顺序，选取净空更优且通过核验的方案
    ordered_arms = [a for a in req_arms if a in targets]
    best_seq_stages = sim_stages
    best_seq_pf = pf_sim
    for first_a, second_a in ((ordered_arms[0], ordered_arms[1]), (ordered_arms[1], ordered_arms[0])):
        s1 = _make_arm_sequence(first_a, preset=arm_presets[first_a], use_via=arm_use_via[first_a])
        s2 = _make_arm_sequence(
            second_a,
            preset=arm_presets[second_a],
            use_via=arm_use_via[second_a],
            deps=[s1[-1]["id"]],
        )
        cand_stages = [*s1, *s2]
        pf_seq = prefilter_stages_kinematics(
            cand_stages,
            initial_robot_state=cur_rs,
            robot_model=robot_model,
            table_z_m=table_z_m,
            bimanual_min_clearance_m=bimanual_min_clearance_m,
        )
        if pf_seq["valid"]:
            return dict(
                valid=True,
                stages=cand_stages,
                sequenced_bimanual=True,
                recommended_joint_travel_preset=rec_preset,
                prefilter_report=pf_seq,
            )
        if (pf_seq["min_bimanual_clearance_m"] or -1.0) > (best_seq_pf["min_bimanual_clearance_m"] or -1.0):
            best_seq_stages = cand_stages
            best_seq_pf = pf_seq

    return dict(
        valid=bool(best_seq_pf["valid"]),
        stages=best_seq_stages,
        sequenced_bimanual=best_seq_stages is not sim_stages,
        recommended_joint_travel_preset=rec_preset,
        prefilter_report=best_seq_pf,
    )
