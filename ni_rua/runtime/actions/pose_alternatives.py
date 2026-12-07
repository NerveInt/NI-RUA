"""robot_action 备选位姿列表（``pose_alternatives``）与 ``path_infeasible`` 批量 IK 可达性栅格（P1-3）。

设计准则：
1. 严格透明与零隐式搜索：规划器先试主位姿（索引 0），再严格按模型声明顺序尝试 ``pose_alternatives``（索引 1..K，上限 8），
   采用首个运动学可行且安全检查干净的候选；绝不在模型显式列表之外暗自搜索或篡改参数。
2. 主值分支归一：所有角度偏移运算结果统一折叠至主值分支 ``[-180, 180)`` deg（等价 ``[-pi, pi)`` rad），防旋转关节缠绕。
3. 纯客观 advisory 可达性栅格：仅在出现 ``path_infeasible`` 失败时，在请求目标点上通过批量 IK 评估 ``yaw × pitch``
   运动学可行性事实表并附于 ``failure_feedback.reachability_grid``，绝不阻断或覆盖显式控制参数。
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import json
import math
from typing import Any

import numpy as np

MAX_POSE_ALTERNATIVES = 8
MAX_REACHABILITY_GRID_CELLS = 96

DEFAULT_YAW_RANGE_DEG = (-180.0, 180.0)
DEFAULT_YAW_STEP_DEG = 45.0
DEFAULT_PITCH_RANGE_DEG = (-30.0, 30.0)
DEFAULT_PITCH_STEP_DEG = 15.0

_OFFSET_POS_FIELD = "position_offset_m"
_DELTA_POS_FIELD = "delta_position_m"
_OFFSET_POS_FIELDS = (_OFFSET_POS_FIELD, _DELTA_POS_FIELD)
_OFFSET_ANGLE_FIELDS = ("pitch_offset_deg", "roll_offset_deg", "yaw_offset_deg")
_GROUP_FIELD = "group"
_APPROACH_TILT_FIELD = "approach_tilt_deg"
_JAW_SYMMETRY_FIELD = "allow_jaw_symmetry"
_DEFAULT_ANCHORED_PITCH_DELTAS_DEG = (-30.0, -15.0, 0.0, 15.0, 30.0)
_DEFAULT_ANCHORED_YAW_DELTAS_DEG = (0.0, 180.0, -45.0, 45.0, -90.0, 90.0, -135.0, 135.0)
_DEFAULT_APPROACH_TILT_PROBES_DEG = (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)
_GRASP_POSE_FIELDS = ("grasp_position_m", "angles_deg", "contact_region", "contact_depth_m")
_TCP_POSE_FIELDS = ("position_m", "quaternion_xyzw")
_JAW_CENTRE_POSE_FIELDS = (
    "grasp_centre_m",
    "object_width_m",
    "fixed_jaw_clearance_m",
    "grasp_depth_m",
    "fixed_jaw_yaw_deg",
)


def _compose_closing_axis_tilt_angles_deg(
    angles_deg: list[float],
    tilt_deg: float,
    *,
    jaw_flip_180: bool = False,
) -> list[float]:
    """按非交换精确顺序 ``q_cand = q_0 * q_tilt(Y_local) * q_sym(X_local)`` 计算倾斜及可选 180° 平行夹爪对称姿态。

    与 ``ToolFrameBasis.compose_candidate_pose`` 保持 100% 同源旋转代数：先绕局部闭合轴 ``Y_local=(0,1,0)``
    倾斜 ``tilt_deg``（单位 ``deg``），再在 ``jaw_flip_180=True`` 时右乘局部接近轴 ``X_local=(1,0,0)`` 的 180°
    旋转 ``[0, 1, 0, 0]``，保证任意水平/倾斜位姿下 ``jaw_flip_180=True/False`` 朝同一世界接近方向倾斜且零偏差。
    """
    from ...core.pose_math import angles_deg_to_quat_wxyz, quat_wxyz_to_angles_deg

    q0 = angles_deg_to_quat_wxyz(float(angles_deg[0]), float(angles_deg[1]), float(angles_deg[2]))
    half = 0.5 * math.radians(float(tilt_deg))
    c, s = math.cos(half), math.sin(half)
    # 1) 右乘局部闭合轴 Y_local=(0,1,0) 单位四元数 [c, 0, s, 0]（wxyz）
    w0, x0, y0, z0 = float(q0[0]), float(q0[1]), float(q0[2]), float(q0[3])
    w1 = w0 * c - y0 * s
    x1 = x0 * c - z0 * s
    y1 = y0 * c + w0 * s
    z1 = z0 * c + x0 * s
    # 2) 可选右乘局部接近轴 X_local=(1,0,0) 180° 对称四元数 [0, 1, 0, 0]（wxyz）
    if jaw_flip_180:
        q_cand = np.array([-x1, w1, z1, -y1], dtype=np.float64)
    else:
        q_cand = np.array([w1, x1, y1, z1], dtype=np.float64)
    p_deg, r_deg, y_deg = quat_wxyz_to_angles_deg(q_cand)
    r_round = round(float(r_deg), 4) + 0.0
    if not (-90.0 <= r_round <= 90.0):
        raise ValueError("pose_alternative_roll_out_of_bounds")
    return [wrap_deg_principal(p_deg), r_round, wrap_deg_principal(y_deg)]


def _apply_closing_axis_tilt_deg(angles_deg: list[float], tilt_deg: float) -> list[float]:
    """绕夹爪局部闭合轴 ``Y_local=(0,1,0)`` 倾斜 ``tilt_deg``（单位 ``deg``），保持接触中心与指间闭合线不变。"""
    return _compose_closing_axis_tilt_angles_deg(angles_deg, tilt_deg, jaw_flip_180=False)


def _profile_has_180_jaw_symmetry(profile: Any, *, arm: str | None = None) -> bool:
    """判断给定具身夹爪是否具有 180° 旋转对称性（``rotational_symmetry_order == 0`` 或偶整数 ``>= 2``）。"""
    order = getattr(profile, "rotational_symmetry_order", None)
    if order is None:
        gripper = getattr(profile, "gripper", None)
        order = getattr(gripper, "rotational_symmetry_order", None)
    if order is None:
        chains = getattr(profile, "chains", None)
        if chains:
            ee = next(
                (
                    ch.end_effector
                    for ch in chains
                    if getattr(ch, "end_effector", None) is not None
                    and (arm is None or getattr(ch, "chain_id", None) == arm)
                ),
                None,
            )
            if ee is None:
                ee = next((ch.end_effector for ch in chains if getattr(ch, "end_effector", None) is not None), None)
            if ee is not None:
                order = getattr(getattr(ee, "tool_basis", None), "rotational_symmetry_order", None)
    if order is None:
        rid = getattr(profile, "robot_model_id", None)
        if isinstance(rid, str) and rid.strip():
            from ...core.embodiment import get_embodiment_spec, registered_robot_model_ids
            from ...robot import embodiments as _embodiments  # noqa: F401
            if rid.strip() in registered_robot_model_ids():
                spec = get_embodiment_spec(rid.strip())
                ee = next(
                    (
                        ch.end_effector
                        for ch in spec.chains
                        if ch.end_effector is not None and (arm is None or ch.chain_id == arm)
                    ),
                    None,
                )
                if ee is None:
                    ee = next((ch.end_effector for ch in spec.chains if ch.end_effector is not None), None)
                if ee is not None:
                    order = ee.tool_basis.rotational_symmetry_order
    if isinstance(order, int) and not isinstance(order, bool):
        return order == 0 or (order >= 2 and order % 2 == 0)
    return False


def wrap_deg_principal(angle_deg: float) -> float:
    """将角度（deg）归一到主值分支 ``[-180, 180)``（等价 ``[-pi, pi)`` rad）。"""
    val = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    if val >= 180.0 or math.isclose(val, 180.0, abs_tol=1e-9):
        val = -180.0
    return round(val, 4) + 0.0


def _exclusive_fields(first: str, second: str) -> dict[str, Any]:
    return {"not": {"required": [first, second]}}


def _finite_vec(values: Any, size: int, name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or len(values) != size:
        raise ValueError(f"invalid_{name}")
    out: list[float] = []
    for item in values:
        if type(item) not in (int, float) or not math.isfinite(float(item)):
            raise ValueError(f"invalid_{name}")
        out.append(float(item))
    return out


def _euler_xyz_deg_to_rot(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """外旋世界系 +x/+y/+z（pitch, roll, yaw，单位 deg）旋转矩阵。"""
    rx, ry, rz = math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def _quat_xyzw_to_rot(q_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = q_xyzw
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-8:
        raise ValueError("invalid_quaternion_xyzw")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_to_quat_xyzw(rot: np.ndarray) -> list[float]:
    tr = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (float(rot[2, 1]) - float(rot[1, 2])) / s
        y = (float(rot[0, 2]) - float(rot[2, 0])) / s
        z = (float(rot[1, 0]) - float(rot[0, 1])) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + float(rot[0, 0]) - float(rot[1, 1]) - float(rot[2, 2])) * 2.0
        w = (float(rot[2, 1]) - float(rot[1, 2])) / s
        x = 0.25 * s
        y = (float(rot[0, 1]) + float(rot[1, 0])) / s
        z = (float(rot[0, 2]) + float(rot[2, 0])) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + float(rot[1, 1]) - float(rot[0, 0]) - float(rot[2, 2])) * 2.0
        w = (float(rot[0, 2]) - float(rot[2, 0])) / s
        x = (float(rot[0, 1]) + float(rot[1, 0])) / s
        y = 0.25 * s
        z = (float(rot[1, 2]) + float(rot[2, 1])) / s
    else:
        s = math.sqrt(1.0 + float(rot[2, 2]) - float(rot[0, 0]) - float(rot[1, 1])) * 2.0
        w = (float(rot[1, 0]) - float(rot[0, 1])) / s
        x = (float(rot[0, 2]) + float(rot[2, 0])) / s
        y = (float(rot[1, 2]) + float(rot[2, 1])) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [round(x / norm, 6) + 0.0, round(y / norm, 6) + 0.0, round(z / norm, 6) + 0.0, round(w / norm, 6) + 0.0]


# ---- 同源 Schema 生成 -----------------------------------------------------------------------------------------
def pose_alternatives_schema(
    profile,
    *,
    frame: str,
    grasp_angles: bool,
    sections: bool,
    cs: Any,
    jaw_grasp: Any,
    has_jaw_symmetry: bool = False,
) -> dict[str, Any]:
    """生成 ``stages[i].pose_alternatives`` 的 JSON Schema 与完整字段说明（同源供文档与校验使用）。"""
    num = {"type": "number"}
    vec3 = {"type": "array", "items": num, "minItems": 3, "maxItems": 3}
    quat4 = {"type": "array", "items": num, "minItems": 4, "maxItems": 4}
    offset_vec3 = {
        "type": "array",
        "items": {"type": "number", "minimum": -0.5, "maximum": 0.5},
        "minItems": 3,
        "maxItems": 3,
        "description": f"Relative offset [dx,dy,dz] in {frame} m ([-0.5,0.5] each); exclusive with explicit position.",
    }

    item_props: dict[str, Any] = {
        _GROUP_FIELD: {
            "type": "string",
            "minLength": 1,
            "maxLength": 64,
            "description": (
                "Optional coupling group label (e.g. 'pick'); stages sharing a group advance synchronously "
                "to the same alternative index when any stage in the group fails planning or swept-collision review."
            ),
        },
        "position_offset_m": offset_vec3,
        _DELTA_POS_FIELD: {
            "type": "array",
            "items": {"type": "number", "minimum": -0.5, "maximum": 0.5},
            "minItems": 3,
            "maxItems": 3,
            "description": f"Relative position offset [dx,dy,dz] in {frame} m ([-0.5,0.5] each); alias of position_offset_m, exclusive with explicit position.",
        },
        "yaw_offset_deg": {
            "type": "number",
            "minimum": -180,
            "maximum": 180,
            "description": "World +z yaw offset in deg [-180,180] (wrapped to [-180,180) deg / [-pi,pi) rad; default 0).",
        },
        "pitch_offset_deg": {
            "type": "number",
            "minimum": -180,
            "maximum": 180,
            "description": "World +x pitch offset in deg [-180,180] (wrapped to [-180,180) deg / [-pi,pi) rad; default 0).",
        },
        "roll_offset_deg": {
            "type": "number",
            "minimum": -90,
            "maximum": 90,
            "description": "World +y roll offset in deg [-90,90] (default 0).",
        },
        "position_m": dict(
            vec3,
            description=f"Alternative TCP target [x,y,z] in {frame} m.",
        ),
        "quaternion_xyzw": dict(
            quat4,
            description=f"Alternative unit TCP quaternion [qx,qy,qz,qw] in {frame}.",
        ),
    }
    exclusions = [
        _exclusive_fields("position_offset_m", _DELTA_POS_FIELD),
        _exclusive_fields("position_offset_m", "position_m"),
        _exclusive_fields(_DELTA_POS_FIELD, "position_m"),
        _exclusive_fields("quaternion_xyzw", "yaw_offset_deg"),
        _exclusive_fields("quaternion_xyzw", "pitch_offset_deg"),
        _exclusive_fields("quaternion_xyzw", "roll_offset_deg"),
    ]

    if grasp_angles:
        from ...robot.model.roboprobe_pose import ANGLE_BOUNDS

        item_props["grasp_position_m"] = dict(
            vec3,
            description=f"Explicit alternative grasp contact center [x, y, z] in {frame} metres; overrides primary grasp_position_m.",
        )
        item_props["angles_deg"] = {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "prefixItems": [
                {"type": "number", "minimum": lower, "maximum": upper}
                for lower, upper in ANGLE_BOUNDS.values()
            ],
            "items": num,
            "description": (
                "Explicit alternative grasp angles [pitch_deg, roll_deg, yaw_deg] in degrees from top-down reference "
                "(bounds [-180,180], [-90,90], [-180,180]; pitch and yaw wrapped into principal branch [-180, 180) deg)."
            ),
        }
        item_props[_APPROACH_TILT_FIELD] = {
            "type": "number",
            "minimum": -90,
            "maximum": 90,
            "description": (
                "Tilt angle in deg [-90,90] about local gripper closing axis (Y_local) from primary pose, "
                "keeping contact center and jaw line fixed (resolves wrist self-collision); combinable with yaw_offset_deg."
            ),
        }
        exclusions.extend([
            _exclusive_fields("position_offset_m", "grasp_position_m"),
            _exclusive_fields(_DELTA_POS_FIELD, "grasp_position_m"),
            _exclusive_fields("grasp_position_m", "position_m"),
            _exclusive_fields("angles_deg", "quaternion_xyzw"),
            _exclusive_fields("angles_deg", "yaw_offset_deg"),
            _exclusive_fields("angles_deg", "pitch_offset_deg"),
            _exclusive_fields("angles_deg", "roll_offset_deg"),
            _exclusive_fields(_APPROACH_TILT_FIELD, "angles_deg"),
            _exclusive_fields(_APPROACH_TILT_FIELD, "quaternion_xyzw"),
            _exclusive_fields(_APPROACH_TILT_FIELD, "pitch_offset_deg"),
            _exclusive_fields(_APPROACH_TILT_FIELD, "roll_offset_deg"),
        ])
        if sections and cs is not None:
            section_names = [name for name, _ in cs.presets_m]
            item_props["contact_region"] = {
                "type": "string",
                "enum": section_names,
                "description": f"Optional contact section override ({', '.join(section_names)}); mutually exclusive with contact_depth_m.",
            }
            item_props["contact_depth_m"] = {
                "type": "number",
                "minimum": cs.min_depth_m,
                "maximum": cs.max_depth_m,
                "description": f"Optional contact depth override from pad_center in metres [{cs.min_depth_m}, {cs.max_depth_m}].",
            }
            exclusions.append(_exclusive_fields("contact_region", "contact_depth_m"))

    if has_jaw_symmetry:
        item_props[_JAW_SYMMETRY_FIELD] = {
            "type": "boolean",
            "description": "Optional per-alternative flag to enable 180 deg parallel-jaw symmetry search on this candidate (default false).",
        }

    if jaw_grasp is not None:
        item_props["grasp_centre_m"] = dict(
            vec3,
            description=f"Explicit alternative grasp centre [x, y, z] in {frame} metres; overrides primary grasp_centre_m.",
        )
        item_props["fixed_jaw_yaw_deg"] = {
            "type": "number",
            "minimum": -180,
            "maximum": 180,
            "description": (
                "Explicit alternative straight-down fixed-jaw yaw in degrees [-180, 180] "
                "(wrapped into principal branch [-180, 180) deg)."
            ),
        }
        item_props["grasp_depth_m"] = {
            "type": "number",
            "minimum": jaw_grasp.min_grasp_depth_m,
            "maximum": jaw_grasp.max_grasp_depth_m,
            "description": f"Optional grasp depth override in metres [{jaw_grasp.min_grasp_depth_m}, {jaw_grasp.max_grasp_depth_m}].",
        }
        item_props["fixed_jaw_clearance_m"] = {
            "type": "number",
            "minimum": 0,
            "maximum": jaw_grasp.max_gap_m,
            "description": f"Optional fixed-jaw clearance override in metres [0, {jaw_grasp.max_gap_m}].",
        }
        exclusions.extend([
            _exclusive_fields("position_offset_m", "grasp_centre_m"),
            _exclusive_fields(_DELTA_POS_FIELD, "grasp_centre_m"),
            _exclusive_fields("grasp_centre_m", "position_m"),
            _exclusive_fields("fixed_jaw_yaw_deg", "quaternion_xyzw"),
            _exclusive_fields("fixed_jaw_yaw_deg", "yaw_offset_deg"),
            _exclusive_fields("fixed_jaw_yaw_deg", "pitch_offset_deg"),
            _exclusive_fields("fixed_jaw_yaw_deg", "roll_offset_deg"),
        ])

    example = (
        '[{"group":"pick","approach_tilt_deg":25},{"group":"pick","delta_position_m":[0,0,0.03],"yaw_offset_deg":180}]'
        if grasp_angles
        else '[{"group":"pick","yaw_offset_deg":90},{"delta_position_m":[0,0,0.03]}]'
    )
    sym_clause = (
        " (allow_jaw_symmetry defaults false unless set on batch/stage/alt)."
        if has_jaw_symmetry
        else "."
    )
    hint_fields = "group, approach_tilt_deg; " if grasp_angles else "group syncs stages; "
    return {
        "type": "array",
        "minItems": 1,
        "maxItems": MAX_POSE_ALTERNATIVES,
        "items": {
            "type": "object",
            "additionalProperties": False,
            "minProperties": 1,
            "properties": item_props,
            "allOf": exclusions,
        },
        "description": (
            f"Move: 1..{MAX_POSE_ALTERNATIVES} alt poses ({hint_fields}deg/m); tries 0..K on reject. "
            f"Coordinates in {frame} m, deg wrapped to [-180,180); covers planning & swept-collision" + sym_clause
            + " Reports effective_pose_index & pose_alternatives_report. Ex: " + example + "."
        ),
    }


def reachability_probe_schema(frame: str) -> dict[str, Any]:
    """生成批次级可选参数 ``reachability_probe`` 的 JSON Schema 与完整字段说明。"""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "enabled": {
                "type": "boolean",
                "description": (
                    "Attach advisory IK reachability_grid in failure_feedback on reason='path_infeasible' "
                    "(default true; set false to omit)."
                ),
            },
            "yaw_range_deg": {
                "type": "array",
                "items": {"type": "number", "minimum": -180, "maximum": 180},
                "minItems": 2,
                "maxItems": 2,
                "description": (
                    "Optional inclusive [min_deg, max_deg] yaw sweep bounds in [-180, 180] deg; "
                    "omitted anchors on failed stage yaw_0 +/- [0,45,90,135,180] deg."
                ),
            },
            "yaw_step_deg": {
                "type": "number",
                "minimum": 10,
                "maximum": 180,
                "description": "Yaw step in deg [10, 180] when yaw_range_deg is set (default 45 deg).",
            },
            "pitch_range_deg": {
                "type": "array",
                "items": {"type": "number", "minimum": -90, "maximum": 90},
                "minItems": 2,
                "maxItems": 2,
                "description": (
                    "Optional inclusive [min_deg, max_deg] pitch sweep bounds in [-90, 90] deg; "
                    "omitted anchors on failed stage pitch_0 +/- [0,15,30] deg."
                ),
            },
            "pitch_step_deg": {
                "type": "number",
                "minimum": 5,
                "maximum": 90,
                "description": "Pitch step in deg [5, 90] when pitch_range_deg is set (default 15 deg).",
            },
            "roll_deg": {
                "type": "number",
                "minimum": -90,
                "maximum": 90,
                "description": (
                    "Fixed roll in deg [-90, 90] across probe grid; default inherits failed stage roll_deg (or 0)."
                ),
            },
        },
        "description": (
            f"Advisory IK grid on path_infeasible (default true, {frame} m)."
        ),
    }


# ---- 校验与候选物化 -------------------------------------------------------------------------------------------
def _sweep_values(bounds: tuple[float, float], step_deg: float, *, wrap_360: bool = False) -> list[float]:
    lo, hi = float(bounds[0]), float(bounds[1])
    step = float(step_deg)
    if lo > hi:
        raise ValueError("invalid_reachability_probe_range")
    if step <= 0 or not math.isfinite(step):
        raise ValueError("invalid_reachability_probe_step")
    values: list[float] = []
    seen: set[float] = set()
    cur = lo
    # 最多枚举上限 + 2 步，防止浮点死循环
    for _ in range(MAX_REACHABILITY_GRID_CELLS + 4):
        if cur > hi + 1e-6:
            break
        val = wrap_deg_principal(cur) if wrap_360 else round(cur, 4) + 0.0
        if val not in seen:
            seen.add(val)
            values.append(val)
        cur += step
    if not values:
        val = wrap_deg_principal(lo) if wrap_360 else round(lo, 4) + 0.0
        values.append(val)
    return values


def resolve_reachability_probe_config(probe: Any) -> dict[str, Any]:
    """校验并归一化 ``reachability_probe`` 配置；非法输入立即抛 ValueError。"""
    if probe is None:
        return {
            "enabled": True,
            "yaw_range_deg": list(DEFAULT_YAW_RANGE_DEG),
            "yaw_step_deg": DEFAULT_YAW_STEP_DEG,
            "pitch_range_deg": list(DEFAULT_PITCH_RANGE_DEG),
            "pitch_step_deg": DEFAULT_PITCH_STEP_DEG,
            "roll_deg": None,
        }
    if not isinstance(probe, Mapping):
        raise ValueError("invalid_reachability_probe")
    allowed = {"enabled", "yaw_range_deg", "yaw_step_deg", "pitch_range_deg", "pitch_step_deg", "roll_deg"}
    if set(probe) - allowed:
        raise ValueError("invalid_reachability_probe_fields")
    enabled = probe.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError("invalid_reachability_probe_enabled")

    yaw_range = _finite_vec(probe.get("yaw_range_deg", list(DEFAULT_YAW_RANGE_DEG)), 2, "reachability_probe_yaw_range")
    if yaw_range[0] < -180.0 or yaw_range[1] > 180.0 or yaw_range[0] > yaw_range[1]:
        raise ValueError("invalid_reachability_probe_yaw_range")
    yaw_step = probe.get("yaw_step_deg", DEFAULT_YAW_STEP_DEG)
    if type(yaw_step) not in (int, float) or not math.isfinite(float(yaw_step)) or not (10.0 <= float(yaw_step) <= 180.0):
        raise ValueError("invalid_reachability_probe_yaw_step")

    pitch_range = _finite_vec(
        probe.get("pitch_range_deg", list(DEFAULT_PITCH_RANGE_DEG)), 2, "reachability_probe_pitch_range"
    )
    if pitch_range[0] < -90.0 or pitch_range[1] > 90.0 or pitch_range[0] > pitch_range[1]:
        raise ValueError("invalid_reachability_probe_pitch_range")
    pitch_step = probe.get("pitch_step_deg", DEFAULT_PITCH_STEP_DEG)
    if type(pitch_step) not in (int, float) or not math.isfinite(float(pitch_step)) or not (5.0 <= float(pitch_step) <= 90.0):
        raise ValueError("invalid_reachability_probe_pitch_step")

    roll_deg = probe.get("roll_deg", None)
    if roll_deg is not None:
        if type(roll_deg) not in (int, float) or not math.isfinite(float(roll_deg)) or not (-90.0 <= float(roll_deg) <= 90.0):
            raise ValueError("invalid_reachability_probe_roll")
        roll_deg = round(float(roll_deg), 4) + 0.0

    yaws = _sweep_values((yaw_range[0], yaw_range[1]), float(yaw_step), wrap_360=True)
    pitches = _sweep_values((pitch_range[0], pitch_range[1]), float(pitch_step), wrap_360=False)
    if len(yaws) * len(pitches) > MAX_REACHABILITY_GRID_CELLS:
        raise ValueError("reachability_probe_grid_too_large")

    return {
        "enabled": enabled,
        "yaw_range_deg": [round(yaw_range[0], 4) + 0.0, round(yaw_range[1], 4) + 0.0],
        "yaw_step_deg": round(float(yaw_step), 4) + 0.0,
        "pitch_range_deg": [round(pitch_range[0], 4) + 0.0, round(pitch_range[1], 4) + 0.0],
        "pitch_step_deg": round(float(pitch_step), 4) + 0.0,
        "roll_deg": roll_deg,
    }


def _pose_summary(stage: Mapping[str, Any], *, include_jaw_symmetry: bool = False) -> dict[str, Any]:
    """提取阶段当前的公开位姿字段作为透明回执记录。"""
    keys = (
        "grasp_position_m",
        "angles_deg",
        "contact_region",
        "contact_depth_m",
        "position_m",
        "quaternion_xyzw",
        "grasp_centre_m",
        "object_width_m",
        "fixed_jaw_clearance_m",
        "grasp_depth_m",
        "fixed_jaw_yaw_deg",
    )
    out = {k: deepcopy(stage[k]) for k in keys if k in stage}
    if include_jaw_symmetry and _JAW_SYMMETRY_FIELD in stage:
        out[_JAW_SYMMETRY_FIELD] = bool(stage[_JAW_SYMMETRY_FIELD])
    return out


def _alt_group(alt: Mapping[str, Any] | None) -> str | None:
    """读取备选项的可选耦合组标签 ``group``；非法类型或空串立即抛 ValueError。"""
    if not isinstance(alt, Mapping) or _GROUP_FIELD not in alt:
        return None
    grp = alt[_GROUP_FIELD]
    if not isinstance(grp, str) or not (1 <= len(grp) <= 64):
        raise ValueError("invalid_pose_alternative_group")
    return grp


def materialize_pose_candidate(stage: Mapping[str, Any], alt: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据主阶段与备选项 ``alt``（``None`` 表示主位姿 0）生成具体可执行阶段字典及位姿摘要。"""
    base = {k: deepcopy(v) for k, v in stage.items() if k != "pose_alternatives"}
    if alt is None:
        return base, _pose_summary(base)
    if not isinstance(alt, Mapping) or not alt:
        raise ValueError("invalid_pose_alternative")

    # 校验可选耦合组标签（仅用于规划期同步切换，不写入下发阶段）
    _alt_group(alt)

    # 校验可选显式平行夹爪对称翻转开关（默认保持关闭，绝不暗自搜索）
    has_explicit_sym = _JAW_SYMMETRY_FIELD in alt
    if has_explicit_sym:
        if not isinstance(alt[_JAW_SYMMETRY_FIELD], bool):
            raise ValueError("invalid_pose_alternative_allow_jaw_symmetry")
        base[_JAW_SYMMETRY_FIELD] = alt[_JAW_SYMMETRY_FIELD]

    has_grasp = "grasp_position_m" in base or "angles_deg" in base
    has_jaw_centre = "grasp_centre_m" in base
    has_tcp = "position_m" in base or "quaternion_xyzw" in base

    alt_has_grasp = any(k in alt for k in ("grasp_position_m", "angles_deg"))
    alt_has_tcp = any(k in alt for k in ("position_m", "quaternion_xyzw"))
    alt_has_jaw_centre = any(k in alt for k in ("grasp_centre_m", "fixed_jaw_yaw_deg"))
    if alt_has_grasp and alt_has_tcp:
        raise ValueError("pose_alternative_mixed_pose_conventions")

    # 1. 若备选显式切换到另一套完整位姿约定，清理旧约定字段
    if alt_has_tcp and has_grasp:
        if not ("position_m" in alt and "quaternion_xyzw" in alt):
            raise ValueError("pose_alternative_incomplete_tcp_pose")
        for key in _GRASP_POSE_FIELDS:
            base.pop(key, None)
        base["position_m"] = _finite_vec(alt["position_m"], 3, "position_m")
        base["quaternion_xyzw"] = _finite_vec(alt["quaternion_xyzw"], 4, "quaternion_xyzw")
        return base, _pose_summary(base, include_jaw_symmetry=has_explicit_sym)

    if alt_has_grasp and has_tcp and not has_jaw_centre:
        if not ("grasp_position_m" in alt and "angles_deg" in alt):
            raise ValueError("pose_alternative_incomplete_grasp_pose")
        for key in _TCP_POSE_FIELDS:
            base.pop(key, None)

    # 2. 位置覆写或相对位移偏移（支持 position_offset_m 与 delta_position_m，二者互斥）
    present_pos_offsets = [k for k in _OFFSET_POS_FIELDS if k in alt]
    if len(present_pos_offsets) > 1:
        raise ValueError("pose_alternative_conflicting_position_fields")
    if present_pos_offsets:
        offset_key = present_pos_offsets[0]
        if any(k in alt for k in ("grasp_position_m", "position_m", "grasp_centre_m")):
            raise ValueError("pose_alternative_conflicting_position_fields")
        delta = _finite_vec(alt[offset_key], 3, offset_key)
        if any(abs(v) > 0.5 + 1e-9 for v in delta):
            raise ValueError("pose_alternative_offset_out_of_bounds")
        pos_key = "grasp_position_m" if "grasp_position_m" in base else ("grasp_centre_m" if "grasp_centre_m" in base else "position_m")
        if pos_key not in base:
            raise ValueError("pose_alternative_offset_requires_primary_position")
        orig_pos = _finite_vec(base[pos_key], 3, pos_key)
        base[pos_key] = [round(orig_pos[i] + delta[i], 6) + 0.0 for i in range(3)]
    else:
        for pos_key in ("grasp_position_m", "position_m", "grasp_centre_m"):
            if pos_key in alt:
                base[pos_key] = _finite_vec(alt[pos_key], 3, pos_key)

    # 3. 接触截面 / 夹爪深度覆写
    if "contact_region" in alt and "contact_depth_m" in alt:
        raise ValueError("pose_alternative_conflicting_contact_fields")
    if "contact_region" in alt:
        base.pop("contact_depth_m", None)
        base["contact_region"] = alt["contact_region"]
    elif "contact_depth_m" in alt:
        base.pop("contact_region", None)
        base["contact_depth_m"] = float(alt["contact_depth_m"])
    for jaw_key in ("grasp_depth_m", "fixed_jaw_clearance_m"):
        if jaw_key in alt:
            base[jaw_key] = float(alt[jaw_key])

    # 4. 姿态覆写、主值分支偏移或绕夹爪局部闭合轴倾斜（approach_tilt_deg）
    has_angle_offsets = any(k in alt for k in _OFFSET_ANGLE_FIELDS)
    has_approach_tilt = _APPROACH_TILT_FIELD in alt
    if has_angle_offsets and any(k in alt for k in ("angles_deg", "quaternion_xyzw", "fixed_jaw_yaw_deg")):
        raise ValueError("pose_alternative_conflicting_orientation_fields")
    if has_approach_tilt and any(k in alt for k in ("angles_deg", "quaternion_xyzw", "fixed_jaw_yaw_deg", "pitch_offset_deg", "roll_offset_deg")):
        raise ValueError("pose_alternative_conflicting_orientation_fields")

    if "angles_deg" in alt:
        ang = _finite_vec(alt["angles_deg"], 3, "angles_deg")
        if not (-90.0 <= ang[1] <= 90.0):
            raise ValueError("pose_alternative_roll_out_of_bounds")
        base["angles_deg"] = [wrap_deg_principal(ang[0]), round(ang[1], 4) + 0.0, wrap_deg_principal(ang[2])]
    elif "fixed_jaw_yaw_deg" in alt:
        val = float(alt["fixed_jaw_yaw_deg"])
        if not math.isfinite(val):
            raise ValueError("invalid_fixed_jaw_yaw_deg")
        base.pop("quaternion_xyzw", None)
        base["fixed_jaw_yaw_deg"] = wrap_deg_principal(val)
    elif "quaternion_xyzw" in alt:
        q = _finite_vec(alt["quaternion_xyzw"], 4, "quaternion_xyzw")
        _quat_xyzw_to_rot(q)  # 核验非零范数
        if alt_has_jaw_centre or has_jaw_centre:
            base.pop("fixed_jaw_yaw_deg", None)
        base["quaternion_xyzw"] = q
    elif has_approach_tilt:
        tilt_raw = alt[_APPROACH_TILT_FIELD]
        if type(tilt_raw) not in (int, float) or not math.isfinite(float(tilt_raw)) or not (-90.0 <= float(tilt_raw) <= 90.0):
            raise ValueError("invalid_pose_alternative_approach_tilt_deg")
        if "angles_deg" not in base:
            raise ValueError("pose_alternative_approach_tilt_requires_angles_deg")
        p0, r0, y0 = _finite_vec(base["angles_deg"], 3, "angles_deg")
        if "yaw_offset_deg" in alt:
            dyaw = alt["yaw_offset_deg"]
            if type(dyaw) not in (int, float) or not math.isfinite(float(dyaw)):
                raise ValueError("invalid_pose_alternative_angle_offset")
            y0 = wrap_deg_principal(y0 + float(dyaw))
        base["angles_deg"] = _apply_closing_axis_tilt_deg([p0, r0, y0], float(tilt_raw))
    elif has_angle_offsets:
        dpitch = float(alt.get("pitch_offset_deg", 0.0))
        droll = float(alt.get("roll_offset_deg", 0.0))
        dyaw = float(alt.get("yaw_offset_deg", 0.0))
        if not all(math.isfinite(v) for v in (dpitch, droll, dyaw)):
            raise ValueError("invalid_pose_alternative_angle_offset")
        if "angles_deg" in base:
            p0, r0, y0 = _finite_vec(base["angles_deg"], 3, "angles_deg")
            new_roll = round(r0 + droll, 4) + 0.0
            if not (-90.0 <= new_roll <= 90.0):
                raise ValueError("pose_alternative_roll_out_of_bounds")
            base["angles_deg"] = [
                wrap_deg_principal(p0 + dpitch),
                new_roll,
                wrap_deg_principal(y0 + dyaw),
            ]
        elif "fixed_jaw_yaw_deg" in base:
            if abs(dpitch) > 1e-9 or abs(droll) > 1e-9:
                raise ValueError("pose_alternative_pitch_roll_unsupported_for_fixed_jaw_yaw")
            base["fixed_jaw_yaw_deg"] = wrap_deg_principal(float(base["fixed_jaw_yaw_deg"]) + dyaw)
        elif "quaternion_xyzw" in base:
            r_primary = _quat_xyzw_to_rot(_finite_vec(base["quaternion_xyzw"], 4, "quaternion_xyzw"))
            r_delta = _euler_xyz_deg_to_rot(dpitch, droll, dyaw)
            base["quaternion_xyzw"] = _rot_to_quat_xyzw(r_delta @ r_primary)
        else:
            raise ValueError("pose_alternative_offset_requires_primary_orientation")

    return base, _pose_summary(base, include_jaw_symmetry=has_explicit_sym)


def validate_pose_alternatives_in_args(args: Mapping[str, Any]) -> None:
    """在执行或规划前校验批次内所有阶段的 ``pose_alternatives`` 与 ``reachability_probe``。"""
    if "reachability_probe" in args and args["reachability_probe"] is not None:
        resolve_reachability_probe_config(args["reachability_probe"])
    stages = args.get("stages")
    if not isinstance(stages, list):
        return
    for stage in stages:
        if not isinstance(stage, Mapping) or "pose_alternatives" not in stage:
            continue
        if stage.get("kind") != "move":
            raise ValueError("pose_alternatives_requires_move_stage")
        alts = stage["pose_alternatives"]
        if not isinstance(alts, list) or not (1 <= len(alts) <= MAX_POSE_ALTERNATIVES):
            raise ValueError("invalid_pose_alternatives_count")
        for alt in alts:
            materialize_pose_candidate(stage, alt)


# ---- 严格按序规划与回执组装 -----------------------------------------------------------------------------------
def _canonical_stage_id(stage_id: str | None, tracked_ids: set[str]) -> str | None:
    if not isinstance(stage_id, str) or not stage_id:
        return None
    if stage_id in tracked_ids:
        return stage_id
    if stage_id.endswith("/motion") and stage_id[:-7] in tracked_ids:
        return stage_id[:-7]
    return None


def _diagnose_trial_rejection(
    raw: Mapping[str, Any], tracked_ids: set[str]
) -> tuple[str | None, str, Any]:
    """检查单次 preview_batch 结果是否运动学可行且安全检查干净；不干净则返回 ``(stage_id, reason, detail)``。"""
    if raw.get("status") != "planned":
        reason = str(raw.get("reason") or raw.get("status") or "planning_failed")
        sid = _canonical_stage_id(raw.get("failed_stage_id"), tracked_ids)
        detail: Any = None
        checks = raw.get("motion_safety_checks")
        if sid is None and isinstance(checks, list):
            for chk in checks:
                if isinstance(chk, Mapping) and chk.get("enabled") and chk.get("status") == "reject":
                    cand = _canonical_stage_id(chk.get("stage_id"), tracked_ids)
                    if cand is not None:
                        sid = cand
                        detail = {
                            arm: info.get("reasons")
                            for arm, info in (chk.get("arms") or {}).items()
                            if isinstance(info, Mapping) and info.get("status") == "reject"
                        }
                        break
        elif isinstance(checks, list) and reason == "motion_safety_rejected":
            for chk in checks:
                if isinstance(chk, Mapping) and _canonical_stage_id(chk.get("stage_id"), tracked_ids) == sid:
                    detail = {
                        arm: info.get("reasons")
                        for arm, info in (chk.get("arms") or {}).items()
                        if isinstance(info, Mapping) and info.get("status") == "reject"
                    }
                    break
        if detail is None and isinstance(raw.get("failure_feedback"), Mapping):
            fb = raw["failure_feedback"]
            ik_info = fb.get("ik") if isinstance(fb.get("ik"), Mapping) else None
            if ik_info is not None:
                detail = {k: deepcopy(ik_info[k]) for k in ("position_error_m", "orientation_error_rad", "reason") if k in ik_info}
        return sid, reason, detail

    checks = raw.get("motion_safety_checks")
    if isinstance(checks, list):
        for chk in checks:
            if isinstance(chk, Mapping) and chk.get("enabled") and chk.get("status") == "reject":
                sid = _canonical_stage_id(chk.get("stage_id"), tracked_ids)
                detail = {
                    arm: info.get("reasons")
                    for arm, info in (chk.get("arms") or {}).items()
                    if isinstance(info, Mapping) and info.get("status") == "reject"
                }
                return sid, "motion_safety_rejected", detail

    path_check = raw.get("path_check")
    if isinstance(path_check, Mapping) and path_check.get("status") == "collisions":
        colliding = path_check.get("colliding_stage_ids") or []
        for cid in colliding:
            sid = _canonical_stage_id(cid, tracked_ids)
            if sid is not None:
                return sid, "path_check_collisions", {"colliding_stage_ids": list(colliding)}

    return None, "", None


def _advance_stage_or_group(
    failed_sid: str,
    alt_map: Mapping[str, list[dict[str, Any]]],
    current_idx: dict[str, int],
) -> tuple[bool, str | None, list[str]]:
    """按确定性顺序推进失败阶段候选；若下一候选属于耦合组 ``group``，则同步推进同组各阶段至同索引。"""
    next_idx = current_idx[failed_sid] + 1
    if next_idx > len(alt_map[failed_sid]):
        return False, None, []
    grp = _alt_group(alt_map[failed_sid][next_idx - 1])
    current_idx[failed_sid] = next_idx
    coupled: list[str] = [failed_sid]
    if grp is not None:
        for peer_sid, peer_alts in alt_map.items():
            if peer_sid == failed_sid:
                continue
            if next_idx <= len(peer_alts) and _alt_group(peer_alts[next_idx - 1]) == grp:
                if current_idx[peer_sid] < next_idx:
                    current_idx[peer_sid] = next_idx
                coupled.append(peer_sid)
    return True, grp, coupled


def _diagnose_post_preview_audit_rejection(
    grasp_3d_review: Any,
    tracked_ids: set[str],
    alt_map: Mapping[str, list[dict[str, Any]]],
    current_idx: Mapping[str, int],
) -> tuple[str | None, str, Any]:
    """检查 ``audit_batch_grasp_3d`` 是否报 ``swept_envelope_lateral_collision`` 且对应阶段仍有剩余显式备选。"""
    if not isinstance(grasp_3d_review, Mapping):
        return None, "", None
    risks = grasp_3d_review.get("blocking_risks")
    if not isinstance(risks, list):
        return None, "", None
    for risk in risks:
        if not isinstance(risk, Mapping) or risk.get("code") != "swept_envelope_lateral_collision":
            continue
        sid = _canonical_stage_id(risk.get("stage_id"), tracked_ids)
        if sid is not None and current_idx.get(sid, 0) < len(alt_map.get(sid, ())):
            detail = {
                k: deepcopy(risk[k])
                for k in (
                    "object_id",
                    "lateral_sweep_m",
                    "xy_penetration_m",
                    "below_top_z_m",
                    "object_top_z_m",
                    "suggested_clearance_z_m",
                )
                if k in risk
            }
            return sid, "swept_envelope_lateral_collision", detail
    return None, "", None


def plan_batch_with_pose_alternatives(
    resolved_args: dict[str, Any],
    plan_once,
    *,
    post_preview_auditor=None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]] | None]:
    """先试主位姿，再严格按模型声明顺序尝试 ``pose_alternatives``；返回 ``(raw, action, row_boxes, chosen_args, report)``。

    ``plan_once(trial_args)`` 负责编译并调用一次 ``preview_batch``，返回 ``(raw, action, row_boxes)``。
    可选 ``post_preview_auditor(raw, action, trial_args)`` 在规划通过后运行 3D 扫掠碰撞审查；仅当碰撞阶段存在
    模型显式声明的剩余 ``pose_alternatives`` 时按序切至下一备选（同 ``group`` 联动），无剩余备选时原样保留阻断。
    """
    stages = resolved_args.get("stages")
    alt_map: dict[str, list[dict[str, Any]]] = {}
    if isinstance(stages, list):
        for st in stages:
            if isinstance(st, Mapping) and isinstance(st.get("pose_alternatives"), list) and st["pose_alternatives"]:
                alt_map[str(st["id"])] = [dict(item) for item in st["pose_alternatives"]]

    if not alt_map:
        raw, action, row_boxes = plan_once(resolved_args)
        if post_preview_auditor is not None and raw.get("status") == "planned":
            post_preview_auditor(raw, action, resolved_args)
        return raw, action, row_boxes, resolved_args, None

    tracked_ids = set(alt_map)
    current_idx: dict[str, int] = {sid: 0 for sid in alt_map}
    rejected: dict[str, list[dict[str, Any]]] = {sid: [] for sid in alt_map}
    group_members: dict[str, list[str]] = {}
    for sid, alts in alt_map.items():
        for alt in alts:
            grp = _alt_group(alt)
            if grp is not None:
                members = group_members.setdefault(grp, [])
                if sid not in members:
                    members.append(sid)
    explicit_batch_jaw_sym = "allow_jaw_symmetry" in resolved_args

    while True:
        trial_stages: list[dict[str, Any]] = []
        pose_by_sid: dict[str, dict[str, Any]] = {}
        active_group_by_sid: dict[str, str | None] = {}
        for st in stages:
            sid = str(st.get("id")) if isinstance(st, Mapping) and "id" in st else None
            if sid is not None and sid in alt_map:
                idx = current_idx[sid]
                alt = None if idx == 0 else alt_map[sid][idx - 1]
                active_group_by_sid[sid] = _alt_group(alt)
                mat_stage, pose_snap = materialize_pose_candidate(st, alt)
                # 严禁在模型显式列表外暗自搜索：除非模型在批次/阶段/当前备选项中显式设 allow_jaw_symmetry，否则关闭隐式 180° 翻转
                alt_explicit_sym = isinstance(alt, Mapping) and _JAW_SYMMETRY_FIELD in alt
                if not alt_explicit_sym and _JAW_SYMMETRY_FIELD not in st and not explicit_batch_jaw_sym:
                    mat_stage[_JAW_SYMMETRY_FIELD] = False
                trial_stages.append(mat_stage)
                pose_by_sid[sid] = pose_snap
            else:
                trial_stages.append(deepcopy(st))

        trial_args = dict(resolved_args, stages=trial_stages)
        raw, action, row_boxes = plan_once(trial_args)
        failed_sid, reason, detail = _diagnose_trial_rejection(raw, tracked_ids)

        if not reason and post_preview_auditor is not None and raw.get("status") == "planned":
            audit_res = post_preview_auditor(raw, action, trial_args)
            review = audit_res[0] if isinstance(audit_res, tuple) and audit_res else audit_res
            failed_sid, reason, detail = _diagnose_post_preview_audit_rejection(
                review, tracked_ids, alt_map, current_idx
            )

        if not reason:
            report: dict[str, dict[str, Any]] = {}
            for sid in alt_map:
                entry: dict[str, Any] = {
                    "effective_pose_index": current_idx[sid],
                    "tried_count": current_idx[sid] + 1,
                    "selected_pose": deepcopy(pose_by_sid[sid]),
                    "rejected_candidates": deepcopy(rejected[sid]),
                }
                grp = active_group_by_sid.get(sid)
                if grp is not None:
                    entry["group"] = grp
                    if len(group_members.get(grp, ())) > 1:
                        entry["coupled_stage_ids"] = list(group_members[grp])
                report[sid] = entry
            return raw, action, row_boxes, trial_args, report

        if failed_sid is not None and failed_sid in alt_map:
            rej_entry: dict[str, Any] = {
                "pose_index": current_idx[failed_sid],
                "reason": reason,
                "pose": deepcopy(pose_by_sid[failed_sid]),
            }
            if detail is not None:
                rej_entry["detail"] = deepcopy(detail)
            rejected[failed_sid].append(rej_entry)
            advanced, _, _ = _advance_stage_or_group(failed_sid, alt_map, current_idx)
            if advanced:
                continue

        # 候选全部被拒，或非 pose_alternatives 阶段失败：诚实返回最终失败结果与完整拒斥明细
        report = {}
        for sid in alt_map:
            is_failed_sid = sid == failed_sid
            entry = {
                "effective_pose_index": None if is_failed_sid else current_idx[sid],
                "tried_count": len(rejected[sid]) if is_failed_sid else current_idx[sid] + 1,
                "selected_pose": None if is_failed_sid else deepcopy(pose_by_sid[sid]),
                "rejected_candidates": deepcopy(rejected[sid]),
            }
            grp = active_group_by_sid.get(sid)
            if grp is not None:
                entry["group"] = grp
                if len(group_members.get(grp, ())) > 1:
                    entry["coupled_stage_ids"] = list(group_members[grp])
            report[sid] = entry
        return raw, action, row_boxes, trial_args, report


# ---- path_infeasible 因果分流诊断（替代统一 "undetermined"）------------------------------------------------------
def classify_path_infeasible_feedback(feedback: Any) -> dict[str, Any] | None:
    """从 ``failure_feedback`` 原生求解器摘要与碰撞/限位证人中提炼客观因果分流，绝不猜测或伪造证据。

    分流类别 ``infeasibility_kind``：
    - ``endpoint_self_collision``：IK 阶段失败且证人检出连杆自碰（透出 ``colliding_link_pairs``）。
    - ``endpoint_ik_unreachable``：IK 阶段失败且无自碰证人（工作空间/限位不可达）。
    - ``path_planning_blocked``：终点 IK 已收敛可达（``endpoint_ik_reachable=True``），仅起止路径规划受阻。
    - ``path_planning_self_collision``：路径规划阶段候选轨迹检出自碰。
    """
    if not isinstance(feedback, Mapping):
        return None
    failure_stage = feedback.get("failure_stage")
    if failure_stage not in ("inverse_kinematics", "path_planning"):
        return None

    # 1. 提取自碰撞连杆对（按最大穿透深度降序去重）与限位越界关节
    pair_max_pen: dict[tuple[str, str], float] = {}
    limit_viol_joints: list[str] = []
    seen_limit_joints: set[str] = set()
    best_ik_pos_err: float | None = None
    best_ik_ori_err: float | None = None

    candidates = feedback.get("candidates")
    ik_cand_reachable = False
    if isinstance(candidates, list):
        for cand in candidates:
            if not isinstance(cand, Mapping):
                continue
            if cand.get("stage") == "ik":
                pe = cand.get("position_error_m")
                oe = cand.get("orientation_error_rad")
                if isinstance(pe, (int, float)) and math.isfinite(float(pe)):
                    best_ik_pos_err = float(pe) if best_ik_pos_err is None else min(best_ik_pos_err, float(pe))
                if isinstance(oe, (int, float)) and math.isfinite(float(oe)):
                    best_ik_ori_err = float(oe) if best_ik_ori_err is None else min(best_ik_ori_err, float(oe))
                # 仅依据求解器真实成功/可行标志，或候选自身携带的显式容差（严禁写死全局魔法数）
                cand_succ = cand.get("solver_success")
                cand_feas = cand.get("solver_feasible")
                if cand_succ is True or cand_feas is True or bool(cand.get("feasible_q_rads")):
                    ik_cand_reachable = True
                elif cand_succ is not False and cand_feas is not False:
                    cand_ptol = cand.get("position_tolerance_m")
                    cand_otol = cand.get("orientation_tolerance_rad")
                    if (
                        isinstance(cand_ptol, (int, float))
                        and isinstance(cand_otol, (int, float))
                        and isinstance(pe, (int, float))
                        and isinstance(oe, (int, float))
                        and float(pe) <= float(cand_ptol)
                        and float(oe) <= float(cand_otol)
                    ):
                        ik_cand_reachable = True
            witness = cand.get("constraint_witness")
            if not isinstance(witness, Mapping):
                continue
            for item in witness.get("collision_model_witnesses") or ():
                if not isinstance(item, Mapping) or item.get("kind") != "self_collision":
                    continue
                links = item.get("link_names")
                if isinstance(links, (list, tuple)) and len(links) == 2 and all(isinstance(x, str) and x for x in links):
                    pair = tuple(sorted((links[0], links[1])))
                    pen = float(item.get("penetration_m") or 0.0)
                    if pair not in pair_max_pen or pen > pair_max_pen[pair]:
                        pair_max_pen[pair] = pen
            for item in witness.get("joint_limit_violations") or ():
                if not isinstance(item, Mapping):
                    continue
                jname = item.get("joint_name")
                if isinstance(jname, str) and jname and jname not in seen_limit_joints:
                    seen_limit_joints.add(jname)
                    limit_viol_joints.append(jname)

    colliding_link_pairs = [
        [a, b] for (a, b), _ in sorted(pair_max_pen.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    # 2. 提取 solver_summary 中 IK 成功/可行计数与最小误差
    ik_succ = 0
    ik_feas = 0
    solver_summary = feedback.get("solver_summary")
    if isinstance(solver_summary, list):
        for item in solver_summary:
            if not isinstance(item, Mapping) or item.get("stage") != "ik":
                continue
            ik_succ += int(item.get("successful_seed_count") or 0)
            ik_feas += int(item.get("feasible_seed_count") or 0)
            pe = item.get("min_position_error_m")
            oe = item.get("min_orientation_error_rad")
            if isinstance(pe, (int, float)) and math.isfinite(float(pe)):
                best_ik_pos_err = float(pe) if best_ik_pos_err is None else min(best_ik_pos_err, float(pe))
            if isinstance(oe, (int, float)) and math.isfinite(float(oe)):
                best_ik_ori_err = float(oe) if best_ik_ori_err is None else min(best_ik_ori_err, float(oe))

    if failure_stage == "inverse_kinematics":
        endpoint_ik_reachable = False
        if colliding_link_pairs:
            kind = "endpoint_self_collision"
            cause_status = "self_collision_witnessed"
            pairs_str = ", ".join(f"{a}-{b}" for a, b in colliding_link_pairs[:3])
            hint = (
                f"Endpoint IK failed with witnessed self-collision ({pairs_str}); "
                "adjusting approach_tilt_deg, contact_region, yaw, or arm avoids wrist fold."
            )
        elif limit_viol_joints:
            kind = "endpoint_ik_unreachable"
            cause_status = "joint_limit_violation_witnessed"
            hint = (
                f"Endpoint IK failed near/beyond joint limits ({', '.join(limit_viol_joints[:4])}); "
                "adjust orientation, position, or arm."
            )
        else:
            kind = "endpoint_ik_unreachable"
            cause_status = "ik_unconverged"
            hint = "Endpoint IK did not converge within tolerances; adjust target pose, contact_region, or arm."
    else:
        # path_planning 阶段失败：仅凭求解器真实 IK 成功/可行证人判定 endpoint_ik_reachable，零魔法数
        endpoint_ik_reachable = bool(
            (ik_succ > 0 or ik_feas > 0 or ik_cand_reachable)
            and not colliding_link_pairs
            and not limit_viol_joints
        )
        if colliding_link_pairs:
            kind = "path_planning_self_collision"
            cause_status = "self_collision_witnessed"
            pairs_str = ", ".join(f"{a}-{b}" for a, b in colliding_link_pairs[:3])
            hint = (
                f"Path planning candidate encountered self-collision ({pairs_str}); "
                "add an intermediate waypoint or adjust orientation."
            )
        elif endpoint_ik_reachable:
            kind = "path_planning_blocked"
            cause_status = "endpoint_ik_feasible_path_blocked"
            hint = (
                "Endpoint IK is reachable (endpoint_ik_reachable=true), but direct trajectory planning "
                "between start and target failed; keep target pose and add an intermediate waypoint or relax joint_travel_preset."
            )
        else:
            kind = "path_planning_blocked"
            cause_status = "path_planning_failed"
            hint = "Direct path planning failed; consider an intermediate waypoint or revised posture."

    result: dict[str, Any] = {
        "infeasibility_kind": kind,
        "cause_status": cause_status,
        "endpoint_ik_reachable": endpoint_ik_reachable,
        "diagnostic_hint": hint,
    }
    if colliding_link_pairs:
        result["colliding_link_pairs"] = colliding_link_pairs
    if limit_viol_joints:
        result["joint_limit_violation_joints"] = limit_viol_joints
    if best_ik_pos_err is not None or best_ik_ori_err is not None:
        result["best_ik_error"] = {
            **({"position_error_m": round(best_ik_pos_err, 6) + 0.0} if best_ik_pos_err is not None else {}),
            **({"orientation_error_rad": round(best_ik_ori_err, 6) + 0.0} if best_ik_ori_err is not None else {}),
        }
    return result


def enrich_path_infeasible_feedback(feedback: Any) -> dict[str, Any] | None:
    """将 ``classify_path_infeasible_feedback`` 诊断结果就地写入 ``failure_feedback`` 并返回诊断摘要。"""
    if not isinstance(feedback, dict):
        return None
    diag = classify_path_infeasible_feedback(feedback)
    if diag is None:
        return None
    feedback["infeasibility_kind"] = diag["infeasibility_kind"]
    feedback["endpoint_ik_reachable"] = diag["endpoint_ik_reachable"]
    if feedback.get("cause_status") in (None, "undetermined"):
        feedback["cause_status"] = diag["cause_status"]
    if "colliding_link_pairs" in diag:
        feedback["colliding_link_pairs"] = deepcopy(diag["colliding_link_pairs"])
    if "joint_limit_violation_joints" in diag:
        feedback["joint_limit_violation_joints"] = deepcopy(diag["joint_limit_violation_joints"])
    if "best_ik_error" in diag:
        feedback["best_ik_error"] = deepcopy(diag["best_ik_error"])
    hint = diag["diagnostic_hint"]
    adjustments = feedback.get("suggested_adjustments")
    if isinstance(adjustments, list):
        if hint not in adjustments:
            feedback["suggested_adjustments"] = [hint, *adjustments]
    else:
        feedback["suggested_adjustments"] = [hint]
    return diag


def attach_pose_alternatives_report(
    target: dict[str, Any], report: dict[str, dict[str, Any]] | None
) -> None:
    """将 ``effective_pose_index`` 与 ``pose_alternatives_report`` 透明写入计划摘要或动作回执。"""
    if not report or not isinstance(target, dict):
        return
    target["effective_pose_index"] = {sid: info["effective_pose_index"] for sid, info in report.items()}
    target["pose_alternatives_report"] = deepcopy(report)
    for container_key in ("stage_costs", "stage_plans", "stages"):
        container = target.get(container_key)
        if not isinstance(container, dict):
            continue
        for sid, info in report.items():
            for lookup_key in (sid, f"{sid}/motion"):
                entry = container.get(lookup_key)
                if isinstance(entry, dict):
                    entry["effective_pose_index"] = info["effective_pose_index"]
                    if info["rejected_candidates"]:
                        entry["rejected_pose_candidates"] = deepcopy(info["rejected_candidates"])


# ---- path_infeasible 纯客观 advisory yaw × pitch 批量 IK 可达性栅格 --------------------------------------------
def _read_obs_json_field(harness, observation: Mapping[str, Any], inline_key: str, ref_key: str) -> dict[str, Any] | None:
    val = observation.get(inline_key)
    if isinstance(val, dict):
        return val
    ref = observation.get(ref_key)
    store = getattr(harness, "store", None)
    if isinstance(ref, str) and ref and store is not None and hasattr(store, "resolve_artifact"):
        try:
            _, raw_bytes = store.resolve_artifact(ref, allowed_scopes=("actor",))
            parsed = json.loads(raw_bytes)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def _find_failed_stage_spec(resolved_args: Mapping[str, Any], failed_stage_id: str | None) -> dict[str, Any] | None:
    stages = resolved_args.get("stages")
    if not isinstance(stages, list):
        return None
    candidates = [failed_stage_id]
    if isinstance(failed_stage_id, str) and failed_stage_id.endswith("/motion"):
        candidates.append(failed_stage_id[:-7])
    for st in stages:
        if isinstance(st, Mapping) and st.get("id") in candidates:
            return dict(st)
    for st in stages:
        if isinstance(st, Mapping) and st.get("kind") == "move":
            return dict(st)
    return None


def _eval_grasp_poses_ik(
    ik_mod,
    arm: str,
    positions_m: list[list[float]],
    angles_deg_list: list[list[float]],
    *,
    contact_region: str,
    contact_depth_m: float | None,
    robot_model: Any,
    robot_state: Any,
    pos_tol_m: float,
    rot_tol_rad: float,
) -> list[dict[str, Any]]:
    """优先走 ``p3a-vec-ik`` 向量化批查接口 ``check_poses_reachability_batch``，缺失时无感降级为逐点调用。"""
    batch_fn = getattr(ik_mod, "check_poses_reachability_batch", None)
    if callable(batch_fn):
        return list(
            batch_fn(
                arm,
                positions_m,
                angles_deg_list,
                contact_region=contact_region,
                contact_depth_m=contact_depth_m,
                check_jaw_symmetry=False,
                robot_model=robot_model,
                robot_state=robot_state,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
        )
    return [
        ik_mod.check_pose_reachability(
            arm,
            pos,
            ang,
            pose_kind="grasp",
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            robot_model=robot_model,
            robot_state=robot_state,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
        )
        for pos, ang in zip(positions_m, angles_deg_list)
    ]


def build_path_infeasible_reachability_grid(
    harness,
    observation: Mapping[str, Any],
    resolved_args: Mapping[str, Any],
    raw_failure: Mapping[str, Any],
    *,
    profile,
    probe_args: Any = None,
) -> dict[str, Any] | None:
    """仅在 ``reason == 'path_infeasible'`` 时计算请求目标点的可达性事实表（纯 advisory，零覆盖显式参数）。

    - 显式传入 ``yaw_range_deg`` / ``yaw_step_deg`` / ``pitch_range_deg`` / ``pitch_step_deg`` 时 100% 严格按显式边界扫描；
    - 缺省默认探针时：若已确认 ``endpoint_ik_reachable=True``（``path_planning_blocked``）则跳过冗余 IK 扫描；
      否则以失败阶段请求位姿 ``[pitch_0, roll_0, yaw_0]`` 为锚点扫描局部 ``pitch × yaw``，并附带同批绕闭合轴
      ``approach_tilt``、``fingertip`` 接触截面、对侧臂及 ``z+0.03m`` 事实表。
    """
    if raw_failure.get("reason") != "path_infeasible":
        return None
    cfg = resolve_reachability_probe_config(probe_args)
    if not cfg["enabled"]:
        return None

    failed_stage_id = raw_failure.get("failed_stage_id")
    stage = _find_failed_stage_spec(resolved_args, failed_stage_id)
    if stage is None:
        return {"advisory": True, "status": "unavailable", "reason": "failed_stage_not_found"}

    arm = raw_failure.get("failed_arm") or stage.get("arm")
    if not isinstance(arm, str) or not arm:
        return {"advisory": True, "status": "unavailable", "reason": "failed_arm_unknown"}

    explicit_yaw = isinstance(probe_args, Mapping) and ("yaw_range_deg" in probe_args or "yaw_step_deg" in probe_args)
    explicit_pitch = isinstance(probe_args, Mapping) and ("pitch_range_deg" in probe_args or "pitch_step_deg" in probe_args)
    is_default_probe = not explicit_yaw and not explicit_pitch

    # 终点 IK 已确认可达（path_planning_blocked）时，默认探针跳过冗余 IK 扫格并直接回报事实
    fb = raw_failure.get("failure_feedback")
    if (
        is_default_probe
        and isinstance(fb, Mapping)
        and fb.get("infeasibility_kind") == "path_planning_blocked"
        and fb.get("endpoint_ik_reachable") is True
    ):
        return {
            "advisory": True,
            "status": "skipped",
            "reason": "endpoint_ik_already_reachable",
            "endpoint_ik_reachable": True,
            "arm": arm,
            "stage_id": failed_stage_id or stage.get("id"),
        }

    grasp_angles = "grasp_angles" in getattr(profile, "pose_inputs", ())
    if "grasp_position_m" in stage:
        pose_kind = "grasp"
        target_pos = _finite_vec(stage["grasp_position_m"], 3, "grasp_position_m")
    elif "grasp_centre_m" in stage:
        pose_kind = "flange"
        target_pos = _finite_vec(stage["grasp_centre_m"], 3, "grasp_centre_m")
    elif "position_m" in stage:
        pose_kind = "grasp" if grasp_angles and "angles_deg" in stage else "flange"
        target_pos = _finite_vec(stage["position_m"], 3, "position_m")
    else:
        return {"advisory": True, "status": "unavailable", "reason": "target_position_unavailable"}

    requested_pitch_deg = 0.0
    requested_yaw_deg = 0.0
    requested_angles: list[float] | None = None
    roll_deg = cfg["roll_deg"]
    if isinstance(stage.get("angles_deg"), (list, tuple)) and len(stage["angles_deg"]) == 3:
        requested_pitch_deg = wrap_deg_principal(float(stage["angles_deg"][0]))
        requested_roll_deg = round(float(stage["angles_deg"][1]), 4) + 0.0
        requested_yaw_deg = wrap_deg_principal(float(stage["angles_deg"][2]))
        requested_angles = [requested_pitch_deg, requested_roll_deg, requested_yaw_deg]
        if roll_deg is None:
            roll_deg = requested_roll_deg
    elif roll_deg is None:
        roll_deg = 0.0

    # 显式边界原样生效；缺省边界按 pitch_deg 规范域 [-180, 180) 与 yaw_deg 规范域 [-180, 180) 锚定失败阶段请求姿态
    if explicit_yaw:
        yaws = _sweep_values(tuple(cfg["yaw_range_deg"]), float(cfg["yaw_step_deg"]), wrap_360=True)
    else:
        yaws = sorted({wrap_deg_principal(requested_yaw_deg + d) for d in _DEFAULT_ANCHORED_YAW_DELTAS_DEG})

    if explicit_pitch:
        pitches = _sweep_values(tuple(cfg["pitch_range_deg"]), float(cfg["pitch_step_deg"]), wrap_360=False)
    else:
        pitches = sorted({wrap_deg_principal(requested_pitch_deg + d) for d in _DEFAULT_ANCHORED_PITCH_DELTAS_DEG})

    robot_state = _read_obs_json_field(harness, observation, "robot_state", "robot_state_ref")
    robot_model = _read_obs_json_field(harness, observation, "robot_model", "robot_model_ref")

    from ...perception.external import ik_prefilter as _ik_prefilter
    from ...perception.external.pose_math import angles_deg_to_quat_wxyz
    from ...robot.motion.motion_tolerance import resolve_stage_tolerance

    tol = resolve_stage_tolerance(stage, resolved_args, profile=profile)
    pos_tol_m = float(tol.get("position_tolerance_m") or profile.default_tolerance.position_m)
    rot_tol_rad = float(tol.get("orientation_tolerance_rad") or profile.default_tolerance.orientation_rad)
    contact_region = str(stage.get("contact_region") or "pad_center")
    contact_depth_m = stage.get("contact_depth_m")

    grid_angles = [[pitch_deg, roll_deg, yaw_deg] for pitch_deg in pitches for yaw_deg in yaws]
    try:
        if pose_kind == "grasp":
            grid_results = _eval_grasp_poses_ik(
                _ik_prefilter,
                arm,
                [target_pos] * len(grid_angles),
                grid_angles,
                contact_region=contact_region,
                contact_depth_m=contact_depth_m,
                robot_model=robot_model,
                robot_state=robot_state,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
        else:
            grid_results = []
            for pitch_deg, r_deg, yaw_deg in grid_angles:
                qw, qx, qy, qz = angles_deg_to_quat_wxyz(pitch_deg, r_deg, yaw_deg)
                grid_results.append(
                    _ik_prefilter.check_pose_reachability(
                        arm,
                        target_pos,
                        pose_kind="flange",
                        quaternion_xyzw=[float(qx), float(qy), float(qz), float(qw)],
                        robot_model=robot_model,
                        robot_state=robot_state,
                        pos_tol_m=pos_tol_m,
                        rot_tol_rad=rot_tol_rad,
                    )
                )
    except Exception as err:
        return {
            "advisory": True,
            "status": "unavailable",
            "reason": f"ik_probe_unavailable:{type(err).__name__}",
            "arm": arm,
            "stage_id": failed_stage_id or stage.get("id"),
        }

    feasible_mask: list[list[bool]] = []
    feasible_angles: list[list[float]] = []
    reason_counts: dict[str, int] = {}
    n_yaws = len(yaws)
    for row_i, pitch_deg in enumerate(pitches):
        row_flags: list[bool] = []
        for col_i, yaw_deg in enumerate(yaws):
            res = grid_results[row_i * n_yaws + col_i]
            ok = bool(res.get("reachable"))
            row_flags.append(ok)
            if ok:
                feasible_angles.append([pitch_deg, roll_deg, yaw_deg])
            else:
                r_code = str(res.get("reason") or "infeasible")
                reason_counts[r_code] = reason_counts.get(r_code, 0) + 1
        feasible_mask.append(row_flags)

    # 纯确定性距离排序（距失败阶段请求 pitch/yaw 最近优先，按主值分支圆周角距计算），不引入启发式打分
    def _pitch_dist(p_deg: float) -> float:
        return abs(wrap_deg_principal(p_deg - requested_pitch_deg))

    def _yaw_dist(y_deg: float) -> float:
        return abs(wrap_deg_principal(y_deg - requested_yaw_deg))

    feasible_angles.sort(
        key=lambda triple: (
            round(_pitch_dist(triple[0]), 4),
            round(_yaw_dist(triple[2]), 4),
            abs(triple[0]),
            triple[2],
        )
    )

    grid_out: dict[str, Any] = {
        "advisory": True,
        "status": "ok",
        "arm": arm,
        "stage_id": failed_stage_id or stage.get("id"),
        "pose_kind": pose_kind,
        "anchored_to_requested_pose": is_default_probe,
        "target_position_m": [round(v, 5) + 0.0 for v in target_pos],
        "angle_convention": "extrinsic_world_xyz_from_top_down_deg",
        "roll_deg": roll_deg,
        "yaw_deg_values": yaws,
        "pitch_deg_values": pitches,
        "feasible_mask": feasible_mask,
        "feasible_count": len(feasible_angles),
        "total_cells": len(yaws) * len(pitches),
        "feasible_angles_deg": feasible_angles[:16],
        "infeasible_reason_counts": reason_counts,
        "probe_config": {
            "yaw_range_deg": [yaws[0], yaws[-1]] if not explicit_yaw else cfg["yaw_range_deg"],
            "yaw_step_deg": cfg["yaw_step_deg"],
            "pitch_range_deg": [pitches[0], pitches[-1]] if not explicit_pitch else cfg["pitch_range_deg"],
            "pitch_step_deg": cfg["pitch_step_deg"],
            "roll_deg": roll_deg,
        },
    }

    # 默认探针下补充同批客观几何事实（绕闭合轴倾斜、fingertip、对侧臂、微抬 +0.03m），绝不自动改位姿
    if is_default_probe and pose_kind == "grasp" and requested_angles is not None:
        grid_out["requested_angles_deg"] = list(requested_angles)

        # 1) 绕局部闭合轴 approach_tilt 事实探针（严格按 q_0 * q_tilt(Y_local) * q_sym(X_local)；仅对称夹爪探测 jaw_flipped=True）
        has_jaw_sym = _profile_has_180_jaw_symmetry(profile, arm=arm)
        flip_modes = (False, True) if has_jaw_sym else (False,)
        tilt_meta: list[tuple[float, bool, list[float]]] = []
        for tilt_deg in _DEFAULT_APPROACH_TILT_PROBES_DEG:
            for jaw_flipped in flip_modes:
                try:
                    cand_ang = _compose_closing_axis_tilt_angles_deg(
                        requested_angles, tilt_deg, jaw_flip_180=jaw_flipped
                    )
                except ValueError:
                    continue
                tilt_meta.append((tilt_deg, jaw_flipped, cand_ang))
        if tilt_meta:
            tilt_res = _eval_grasp_poses_ik(
                _ik_prefilter,
                arm,
                [target_pos] * len(tilt_meta),
                [m[2] for m in tilt_meta],
                contact_region=contact_region,
                contact_depth_m=contact_depth_m,
                robot_model=robot_model,
                robot_state=robot_state,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )
            feasible_tilts: list[dict[str, Any]] = []
            for (tilt_deg, jaw_flipped, cand_ang), res in zip(tilt_meta, tilt_res):
                if bool(res.get("reachable")):
                    item: dict[str, Any] = {
                        "approach_tilt_deg": tilt_deg,
                        "jaw_flipped": jaw_flipped,
                        "angles_deg": cand_ang,
                    }
                    if isinstance(res.get("min_joint_margin_rad"), (int, float)):
                        item["min_joint_margin_rad"] = round(float(res["min_joint_margin_rad"]), 4) + 0.0
                    feasible_tilts.append(item)
            feasible_tilts.sort(key=lambda it: (abs(it["approach_tilt_deg"]), it["jaw_flipped"], it["approach_tilt_deg"]))
            grid_out["feasible_approach_tilts"] = feasible_tilts[:8]

        # 2) fingertip 接触截面事实探针（仅当前支持接触截面且非 fingertip、未指定 contact_depth_m 时）
        has_contact_sections = getattr(getattr(profile, "gripper", None), "contact_sections", None) is not None
        if has_contact_sections and contact_region != "fingertip" and contact_depth_m is None:
            ft_res = _eval_grasp_poses_ik(
                _ik_prefilter,
                arm,
                [target_pos],
                [requested_angles],
                contact_region="fingertip",
                contact_depth_m=None,
                robot_model=robot_model,
                robot_state=robot_state,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )[0]
            grid_out["fingertip_reachable"] = bool(ft_res.get("reachable"))

        # 3) 对侧机械臂可达性事实探针（双臂本体）
        profile_arms = tuple(getattr(profile, "arms", ()) or ())
        other_arm = next((a for a in profile_arms if a != arm), None)
        if isinstance(other_arm, str) and other_arm:
            oa_res = _eval_grasp_poses_ik(
                _ik_prefilter,
                other_arm,
                [target_pos],
                [requested_angles],
                contact_region=contact_region,
                contact_depth_m=contact_depth_m,
                robot_model=robot_model,
                robot_state=robot_state,
                pos_tol_m=pos_tol_m,
                rot_tol_rad=rot_tol_rad,
            )[0]
            grid_out["other_arm_reachable"] = {
                "arm": other_arm,
                "reachable": bool(oa_res.get("reachable")),
                "reason": str(oa_res.get("reason") or ("ok" if oa_res.get("reachable") else "infeasible")),
            }

        # 4) 请求位姿 +0.03m 高度邻域探针
        lifted_pos = [target_pos[0], target_pos[1], round(target_pos[2] + 0.03, 5) + 0.0]
        z_res = _eval_grasp_poses_ik(
            _ik_prefilter,
            arm,
            [lifted_pos],
            [requested_angles],
            contact_region=contact_region,
            contact_depth_m=contact_depth_m,
            robot_model=robot_model,
            robot_state=robot_state,
            pos_tol_m=pos_tol_m,
            rot_tol_rad=rot_tol_rad,
        )[0]
        grid_out["z_plus_0_03m_reachable"] = bool(z_res.get("reachable"))

    return grid_out
