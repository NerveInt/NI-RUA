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
_OFFSET_ANGLE_FIELDS = ("pitch_offset_deg", "roll_offset_deg", "yaw_offset_deg")
_GRASP_POSE_FIELDS = ("grasp_position_m", "angles_deg", "contact_region", "contact_depth_m")
_TCP_POSE_FIELDS = ("position_m", "quaternion_xyzw")
_JAW_CENTRE_POSE_FIELDS = (
    "grasp_centre_m",
    "object_width_m",
    "fixed_jaw_clearance_m",
    "grasp_depth_m",
    "fixed_jaw_yaw_deg",
)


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
        "description": (
            f"Relative Cartesian position offset [dx, dy, dz] in {frame} metres (each component in [-0.5, 0.5] m) "
            "added to the stage's primary target position. Mutually exclusive with explicit position fields."
        ),
    }

    item_props: dict[str, Any] = {
        "position_offset_m": offset_vec3,
        "yaw_offset_deg": {
            "type": "number",
            "minimum": -180,
            "maximum": 180,
            "description": (
                f"Relative extrinsic world +z yaw offset in degrees [-180, 180] added to the primary orientation "
                f"and wrapped into the principal branch [-180, 180) deg ([-pi, pi) rad). Default 0 deg when omitted."
            ),
        },
        "pitch_offset_deg": {
            "type": "number",
            "minimum": -180,
            "maximum": 180,
            "description": (
                "Relative extrinsic world +x pitch offset in degrees [-180, 180] added to the primary orientation "
                "and wrapped into the principal branch [-180, 180) deg ([-pi, pi) rad). Default 0 deg when omitted."
            ),
        },
        "roll_offset_deg": {
            "type": "number",
            "minimum": -90,
            "maximum": 90,
            "description": (
                "Relative extrinsic world +y roll offset in degrees [-90, 90] added to the primary orientation"
                + (" (final roll on angles_deg stages must stay in [-90, 90] deg)." if grasp_angles else ".")
                + " Default 0 deg when omitted."
            ),
        },
        "position_m": dict(
            vec3,
            description=f"Explicit alternative TCP target [x, y, z] in {frame} metres; overrides primary position_m.",
        ),
        "quaternion_xyzw": dict(
            quat4,
            description=f"Explicit alternative unit TCP quaternion [qx, qy, qz, qw] (dimensionless) in {frame}.",
        ),
    }
    exclusions = [
        _exclusive_fields("position_offset_m", "position_m"),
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
        exclusions.extend([
            _exclusive_fields("position_offset_m", "grasp_position_m"),
            _exclusive_fields("grasp_position_m", "position_m"),
            _exclusive_fields("angles_deg", "quaternion_xyzw"),
            _exclusive_fields("angles_deg", "yaw_offset_deg"),
            _exclusive_fields("angles_deg", "pitch_offset_deg"),
            _exclusive_fields("angles_deg", "roll_offset_deg"),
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
            _exclusive_fields("grasp_centre_m", "position_m"),
            _exclusive_fields("fixed_jaw_yaw_deg", "quaternion_xyzw"),
            _exclusive_fields("fixed_jaw_yaw_deg", "yaw_offset_deg"),
            _exclusive_fields("fixed_jaw_yaw_deg", "pitch_offset_deg"),
            _exclusive_fields("fixed_jaw_yaw_deg", "roll_offset_deg"),
        ])

    example = (
        '[{"angles_deg":[-15,0,-60]},{"yaw_offset_deg":180},{"position_offset_m":[0,0,0.01]}]'
        if grasp_angles
        else '[{"yaw_offset_deg":90},{"yaw_offset_deg":180},{"position_offset_m":[0,0,0.01]}]'
    )
    sym_clause = (
        " (implicit allow_jaw_symmetry twin search is suppressed unless you explicitly set allow_jaw_symmetry=true)."
        if has_jaw_symmetry
        else "."
    )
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
            f"Move only: optional ordered list of 1..{MAX_POSE_ALTERNATIVES} model-declared alternative poses or "
            f"offsets (units: deg in principal branch [-180, 180) / [-pi, pi) rad, and m in {frame}). "
            "Default omitted (only the stage's primary pose is tried). Planning tries index 0 (primary) first, then "
            "strictly pose_alternatives[0..K-1] in declared order, adopting the first kinematically feasible candidate "
            "with clean safety checks; never searches outside your list" + sym_clause + " Receipts report "
            "effective_pose_index (0=primary, 1..K=alternative, null=all rejected) and pose_alternatives_report. "
            f"Example: {example}."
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
                    "Whether to attach the advisory yaw x pitch batch IK reachability_grid inside failure_feedback "
                    "when planning fails with reason='path_infeasible'. Default true; set false to omit."
                ),
            },
            "yaw_range_deg": {
                "type": "array",
                "items": {"type": "number", "minimum": -180, "maximum": 180},
                "minItems": 2,
                "maxItems": 2,
                "description": (
                    "Inclusive [min_deg, max_deg] yaw sweep bounds in degrees within [-180, 180] "
                    "(min_deg <= max_deg; full [-180, 180] deduplicates +180 into principal branch [-180, 180)). "
                    "Default [-180, 180]."
                ),
            },
            "yaw_step_deg": {
                "type": "number",
                "minimum": 10,
                "maximum": 180,
                "description": "Yaw grid step in degrees [10, 180], default 45 deg (8 yaw samples over [-180, 180)).",
            },
            "pitch_range_deg": {
                "type": "array",
                "items": {"type": "number", "minimum": -90, "maximum": 90},
                "minItems": 2,
                "maxItems": 2,
                "description": (
                    "Inclusive [min_deg, max_deg] pitch sweep bounds in degrees within [-90, 90] "
                    "(min_deg <= max_deg). Default [-30, 30]."
                ),
            },
            "pitch_step_deg": {
                "type": "number",
                "minimum": 5,
                "maximum": 90,
                "description": "Pitch grid step in degrees [5, 90], default 15 deg (5 pitch samples over [-30, 30]).",
            },
            "roll_deg": {
                "type": "number",
                "minimum": -90,
                "maximum": 90,
                "description": (
                    "Fixed roll angle in degrees [-90, 90] held constant across the yaw x pitch probe grid; "
                    "default inherits the failed stage's requested roll_deg (or 0 deg)."
                ),
            },
        },
        "description": (
            "Preview/preflight/execute_if_clean/direct only: optional controls for the purely objective advisory "
            f"yaw x pitch batch IK reachability grid computed at the failed target position ({frame} m) ONLY when "
            "planning fails with reason='path_infeasible' (never runs on successful plans or other failure reasons; "
            "never blocks or alters commands). Default when omitted: enabled=true, yaw_range_deg=[-180,180], "
            "yaw_step_deg=45, pitch_range_deg=[-30,30], pitch_step_deg=15 (40 cells; total yaw x pitch cells capped "
            f"at {MAX_REACHABILITY_GRID_CELLS}). "
            'Example: {"yaw_range_deg":[-180,180],"yaw_step_deg":30,"pitch_range_deg":[-30,15],"pitch_step_deg":15}.'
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


def _pose_summary(stage: Mapping[str, Any]) -> dict[str, Any]:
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
    return {k: deepcopy(stage[k]) for k in keys if k in stage}


def materialize_pose_candidate(stage: Mapping[str, Any], alt: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """根据主阶段与备选项 ``alt``（``None`` 表示主位姿 0）生成具体可执行阶段字典及位姿摘要。"""
    base = {k: deepcopy(v) for k, v in stage.items() if k != "pose_alternatives"}
    if alt is None:
        return base, _pose_summary(base)
    if not isinstance(alt, Mapping) or not alt:
        raise ValueError("invalid_pose_alternative")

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
        return base, _pose_summary(base)

    if alt_has_grasp and has_tcp and not has_jaw_centre:
        if not ("grasp_position_m" in alt and "angles_deg" in alt):
            raise ValueError("pose_alternative_incomplete_grasp_pose")
        for key in _TCP_POSE_FIELDS:
            base.pop(key, None)

    # 2. 位置覆写或相对位移偏移
    if _OFFSET_POS_FIELD in alt:
        if any(k in alt for k in ("grasp_position_m", "position_m", "grasp_centre_m")):
            raise ValueError("pose_alternative_conflicting_position_fields")
        delta = _finite_vec(alt[_OFFSET_POS_FIELD], 3, _OFFSET_POS_FIELD)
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

    # 4. 姿态覆写或主值分支偏移
    has_angle_offsets = any(k in alt for k in _OFFSET_ANGLE_FIELDS)
    if has_angle_offsets and any(k in alt for k in ("angles_deg", "quaternion_xyzw", "fixed_jaw_yaw_deg")):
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

    return base, _pose_summary(base)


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


def plan_batch_with_pose_alternatives(
    resolved_args: dict[str, Any],
    plan_once,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, dict[str, Any]] | None]:
    """先试主位姿，再严格按模型声明顺序尝试 ``pose_alternatives``；返回 ``(raw, action, row_boxes, chosen_args, report)``。

    ``plan_once(trial_args)`` 负责编译并调用一次 ``preview_batch``，返回 ``(raw, action, row_boxes)``。
    """
    stages = resolved_args.get("stages")
    alt_map: dict[str, list[dict[str, Any]]] = {}
    if isinstance(stages, list):
        for st in stages:
            if isinstance(st, Mapping) and isinstance(st.get("pose_alternatives"), list) and st["pose_alternatives"]:
                alt_map[str(st["id"])] = [dict(item) for item in st["pose_alternatives"]]

    if not alt_map:
        raw, action, row_boxes = plan_once(resolved_args)
        return raw, action, row_boxes, resolved_args, None

    tracked_ids = set(alt_map)
    current_idx: dict[str, int] = {sid: 0 for sid in alt_map}
    rejected: dict[str, list[dict[str, Any]]] = {sid: [] for sid in alt_map}
    explicit_batch_jaw_sym = "allow_jaw_symmetry" in resolved_args

    while True:
        trial_stages: list[dict[str, Any]] = []
        pose_by_sid: dict[str, dict[str, Any]] = {}
        for st in stages:
            sid = str(st.get("id")) if isinstance(st, Mapping) and "id" in st else None
            if sid is not None and sid in alt_map:
                idx = current_idx[sid]
                alt = None if idx == 0 else alt_map[sid][idx - 1]
                mat_stage, pose_snap = materialize_pose_candidate(st, alt)
                # 严禁在模型显式列表外暗自搜索：除非模型显式传 allow_jaw_symmetry，否则关闭隐式 180° 翻转搜索
                if "allow_jaw_symmetry" not in st and not explicit_batch_jaw_sym:
                    mat_stage["allow_jaw_symmetry"] = False
                trial_stages.append(mat_stage)
                pose_by_sid[sid] = pose_snap
            else:
                trial_stages.append(deepcopy(st))

        trial_args = dict(resolved_args, stages=trial_stages)
        raw, action, row_boxes = plan_once(trial_args)
        failed_sid, reason, detail = _diagnose_trial_rejection(raw, tracked_ids)

        if not reason:
            report = {
                sid: {
                    "effective_pose_index": current_idx[sid],
                    "tried_count": current_idx[sid] + 1,
                    "selected_pose": deepcopy(pose_by_sid[sid]),
                    "rejected_candidates": deepcopy(rejected[sid]),
                }
                for sid in alt_map
            }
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
            if current_idx[failed_sid] < len(alt_map[failed_sid]):
                current_idx[failed_sid] += 1
                continue

        # 候选全部被拒，或非 pose_alternatives 阶段失败：诚实返回最终失败结果与完整拒斥明细
        report = {}
        for sid in alt_map:
            is_failed_sid = sid == failed_sid
            report[sid] = {
                "effective_pose_index": None if is_failed_sid else current_idx[sid],
                "tried_count": len(rejected[sid]) if is_failed_sid else current_idx[sid] + 1,
                "selected_pose": None if is_failed_sid else deepcopy(pose_by_sid[sid]),
                "rejected_candidates": deepcopy(rejected[sid]),
            }
        return raw, action, row_boxes, trial_args, report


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


def build_path_infeasible_reachability_grid(
    harness,
    observation: Mapping[str, Any],
    resolved_args: Mapping[str, Any],
    raw_failure: Mapping[str, Any],
    *,
    profile,
    probe_args: Any = None,
) -> dict[str, Any] | None:
    """仅在 ``reason == 'path_infeasible'`` 时，计算请求目标点的 ``yaw × pitch`` 批量 IK 可达性事实栅格（纯 advisory）。"""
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

    requested_yaw_deg = 0.0
    roll_deg = cfg["roll_deg"]
    if isinstance(stage.get("angles_deg"), (list, tuple)) and len(stage["angles_deg"]) == 3:
        requested_yaw_deg = float(stage["angles_deg"][2])
        if roll_deg is None:
            roll_deg = round(float(stage["angles_deg"][1]), 4) + 0.0
    elif roll_deg is None:
        roll_deg = 0.0

    yaws = _sweep_values(tuple(cfg["yaw_range_deg"]), float(cfg["yaw_step_deg"]), wrap_360=True)
    pitches = _sweep_values(tuple(cfg["pitch_range_deg"]), float(cfg["pitch_step_deg"]), wrap_360=False)

    robot_state = _read_obs_json_field(harness, observation, "robot_state", "robot_state_ref")
    robot_model = _read_obs_json_field(harness, observation, "robot_model", "robot_model_ref")

    from ...perception.external.ik_prefilter import check_pose_reachability
    from ...perception.external.pose_math import angles_deg_to_quat_wxyz
    from ...robot.motion.motion_tolerance import resolve_stage_tolerance

    tol = resolve_stage_tolerance(stage, resolved_args, profile=profile)
    pos_tol_m = float(tol.get("position_tolerance_m") or profile.default_tolerance.position_m)
    rot_tol_rad = float(tol.get("orientation_tolerance_rad") or profile.default_tolerance.orientation_rad)
    contact_region = str(stage.get("contact_region") or "pad_center")
    contact_depth_m = stage.get("contact_depth_m")

    feasible_mask: list[list[bool]] = []
    feasible_angles: list[list[float]] = []
    reason_counts: dict[str, int] = {}

    for pitch_deg in pitches:
        row_flags: list[bool] = []
        for yaw_deg in yaws:
            try:
                if pose_kind == "grasp":
                    res = check_pose_reachability(
                        arm,
                        target_pos,
                        [pitch_deg, roll_deg, yaw_deg],
                        pose_kind="grasp",
                        contact_region=contact_region,
                        contact_depth_m=contact_depth_m,
                        robot_model=robot_model,
                        robot_state=robot_state,
                        pos_tol_m=pos_tol_m,
                        rot_tol_rad=rot_tol_rad,
                    )
                else:
                    qw, qx, qy, qz = angles_deg_to_quat_wxyz(pitch_deg, roll_deg, yaw_deg)
                    res = check_pose_reachability(
                        arm,
                        target_pos,
                        pose_kind="flange",
                        quaternion_xyzw=[float(qx), float(qy), float(qz), float(qw)],
                        robot_model=robot_model,
                        robot_state=robot_state,
                        pos_tol_m=pos_tol_m,
                        rot_tol_rad=rot_tol_rad,
                    )
            except Exception as err:
                return {
                    "advisory": True,
                    "status": "unavailable",
                    "reason": f"ik_probe_unavailable:{type(err).__name__}",
                    "arm": arm,
                    "stage_id": failed_stage_id or stage.get("id"),
                }
            ok = bool(res.get("reachable"))
            row_flags.append(ok)
            if ok:
                feasible_angles.append([pitch_deg, roll_deg, yaw_deg])
            else:
                r_code = str(res.get("reason") or "infeasible")
                reason_counts[r_code] = reason_counts.get(r_code, 0) + 1
        feasible_mask.append(row_flags)

    # 纯确定性排序（先按 |pitch| 最小，再按距请求 yaw 最近），不引入启发式打分
    def _yaw_dist(y_deg: float) -> float:
        return abs(wrap_deg_principal(y_deg - requested_yaw_deg))

    feasible_angles.sort(key=lambda triple: (abs(triple[0]), _yaw_dist(triple[2]), triple[2]))

    return {
        "advisory": True,
        "status": "ok",
        "arm": arm,
        "stage_id": failed_stage_id or stage.get("id"),
        "pose_kind": pose_kind,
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
            "yaw_range_deg": cfg["yaw_range_deg"],
            "yaw_step_deg": cfg["yaw_step_deg"],
            "pitch_range_deg": cfg["pitch_range_deg"],
            "pitch_step_deg": cfg["pitch_step_deg"],
            "roll_deg": roll_deg,
        },
    }
