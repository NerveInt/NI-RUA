"""显式阶段边界门（``continue_if``）运行时契约、紧凑 Schema 构建器与输入校验器。

核心无状态求值器与 IPC 协议对象位于 ``ni_rua.robot.motion.stage_boundary_gate``（零向上依赖）；
本模块完整重导出核心契约，并提供面向 ``robot_action_schema.py``、``catalog_guide.py`` 与
``unified_actions.py`` 集成的极度紧凑同源 Schema、冷区文档摘要与输入校验器，确保集成后：
- Codex Pass-2 顶层属性增量 = 0 字节（``continue_if`` 挂载于 ``stages[]``）；
- ``layered_v3`` 冷区摘要（``stages[].continue_if``）仅占 ~140 字符，零冲击 80k 字符预算；
- ``tool_reference.md`` 完整披露每个字段的物理含义、单位、默认行为、典型范围与调用示例。
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...robot.motion.stage_boundary_gate import (
    APERTURE_M_BOUNDS,
    ARM_OVERLAP_EXEMPT_BOUNDS,
    BOUNDARY_TIMEOUT_S_BOUNDS,
    CONTINUE_IF_ALLOWED_KEYS,
    CONTINUE_IF_FIELD,
    CONTINUE_IF_REASON_PREFIX,
    CO_MOVED_FRAC_BOUNDS,
    DEFAULT_BOUNDARY_TIMEOUT_S,
    EE_ORI_ERR_RAD_BOUNDS,
    EE_POS_ERR_M_BOUNDS,
    JOINT_SPEED_RAD_S_BOUNDS,
    OCCLUSION_POLICIES,
    PAD_DRIFT_M_BOUNDS,
    PROPRIO_PREDICATE_KEYS,
    TARGET_SHIFT_M_BOUNDS,
    TRACK_CONFIDENCE_BOUNDS,
    VISUAL_PREDICATE_KEYS,
    ContinueIfSpec,
    HostStageBoundaryEvaluator,
    InProcessStageBoundaryBridge,
    StageBoundaryEnvelope,
    StageBoundaryEvaluator,
    StageBoundaryRequest,
    StageBoundaryResponse,
    VisualBoundaryMeasurement,
    build_rollout_visual_boundary_provider,
    evaluate_proprio_boundary_predicates,
    evaluate_stage_boundary_gate,
    evaluate_visual_boundary_predicates,
    extract_max_joint_speed_rad_s,
    format_continue_if_stop_message,
    is_stop_confirmed,
    resolve_stage_continue_if,
    validate_continue_if,
)

# 供 catalog_guide._COLD_ROBOT_ACTION 登记的冷区路径（保证 Turn-0 仅展示紧凑 gist，完整嵌套见 tool_reference.md）
CONTINUE_IF_COLD_FIELD_PATH = "stages[].continue_if"


def continue_if_cold_gist() -> str:
    """返回 <=96 字符的冷区单行摘要（对齐 ``catalog_guide.GIST_LIMIT=100``，零截断乱码）。"""
    return "Optional settled boundary gate (off if omitted); stops before next stage if predicates fail."


def continue_if_field_help() -> str:
    """返回 ``stages[].continue_if`` 同源契约说明（首句对齐冷区 gist，后含单位、默认行为与示例）。"""
    return (
        f"{continue_if_cold_gist()} "
        "Move/gripper only; zero default thresholds (must set >=1 explicit predicate). "
        "Requires stop_confirmed=true (else status=unknown); checks explicit proprio (m, rad, rad/s) "
        'and SAM 3.1 visual predicates (m, s; occlusion_policy default "stop", missing/stale/occluded stops). '
        'Ex: {"min_aperture_m":0.01,"max_joint_speed_rad_s":0.05,"target_id":"o3","require_tracked":true,"max_pad_drift_m":0.02}.'
    )


def continue_if_json_schema(*, description: str | None = None, compact: bool = False) -> dict[str, Any]:
    """返回与运行时校验 100% 同源的 ``stages[].continue_if`` JSON Schema。

    Parameters:
        description: 可选自定义顶层描述，默认使用 ``continue_if_field_help()``。
        compact: ``True`` 时返回极简对象占位（~160 B），供极端紧凑线缆预算场景使用。
    """
    if compact:
        return {
            "type": "object",
            "minProperties": 1,
            "description": description or continue_if_cold_gist(),
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "minProperties": 1,
        "description": description or continue_if_field_help(),
        "properties": {
            "max_joint_speed_rad_s": {
                "type": "number",
                "minimum": JOINT_SPEED_RAD_S_BOUNDS[0],
                "maximum": JOINT_SPEED_RAD_S_BOUNDS[1],
                "description": (
                    f"Max settled joint speed in rad/s (omitted=off, typical 0.02..0.15, "
                    f"range [{JOINT_SPEED_RAD_S_BOUNDS[0]:g},{JOINT_SPEED_RAD_S_BOUNDS[1]:g}])."
                ),
            },
            "min_aperture_m": {
                "type": "number",
                "minimum": APERTURE_M_BOUNDS[0],
                "maximum": APERTURE_M_BOUNDS[1],
                "description": (
                    f"Min fingertip aperture in m at stage end (omitted=off, typical 0.004..0.06, "
                    f"range [{APERTURE_M_BOUNDS[0]:g},{APERTURE_M_BOUNDS[1]:g}])."
                ),
            },
            "max_aperture_m": {
                "type": "number",
                "minimum": APERTURE_M_BOUNDS[0],
                "maximum": APERTURE_M_BOUNDS[1],
                "description": (
                    f"Max fingertip aperture in m at stage end (omitted=off, typical 0.02..0.08, "
                    f"range [{APERTURE_M_BOUNDS[0]:g},{APERTURE_M_BOUNDS[1]:g}])."
                ),
            },
            "max_ee_pos_err_m": {
                "type": "number",
                "exclusiveMinimum": EE_POS_ERR_M_BOUNDS[0],
                "maximum": EE_POS_ERR_M_BOUNDS[1],
                "description": (
                    f"Max EE position error in m vs stage target (omitted=off, typical 0.005..0.02, "
                    f"range (0,{EE_POS_ERR_M_BOUNDS[1]:g}])."
                ),
            },
            "max_ee_ori_err_rad": {
                "type": "number",
                "exclusiveMinimum": EE_ORI_ERR_RAD_BOUNDS[0],
                "maximum": round(EE_ORI_ERR_RAD_BOUNDS[1], 4),
                "description": (
                    "Max EE orientation error in rad vs stage target (omitted=off, typical 0.05..0.2, range (0,pi])."
                ),
            },
            "target_id": {
                "type": "string",
                "minLength": 1,
                "description": 'SAM 3.1 tracked object short_id (e.g. "o3"); required if any visual predicate is set (omitted=off).',
            },
            "require_tracked": {
                "type": "boolean",
                "description": "Require target_id tracked at boundary (omitted=off; true stops if lost or occluded).",
            },
            "min_track_confidence": {
                "type": "number",
                "minimum": TRACK_CONFIDENCE_BOUNDS[0],
                "maximum": TRACK_CONFIDENCE_BOUNDS[1],
                "description": "Min SAM 3.1 track confidence in [0,1] (omitted=off, typical 0.6..0.9).",
            },
            "min_co_moved_frac": {
                "type": "number",
                "minimum": CO_MOVED_FRAC_BOUNDS[0],
                "maximum": CO_MOVED_FRAC_BOUNDS[1],
                "description": "Min held co-motion fraction in [0,1] over stage (omitted=off, typical 0.7..0.95).",
            },
            "max_pad_drift_m": {
                "type": "number",
                "exclusiveMinimum": PAD_DRIFT_M_BOUNDS[0],
                "maximum": PAD_DRIFT_M_BOUNDS[1],
                "description": (
                    f"Max 3D target-to-pad drift in m at boundary (omitted=off, typical 0.01..0.03, "
                    f"range (0,{PAD_DRIFT_M_BOUNDS[1]:g}])."
                ),
            },
            "max_target_shift_m": {
                "type": "number",
                "exclusiveMinimum": TARGET_SHIFT_M_BOUNDS[0],
                "maximum": TARGET_SHIFT_M_BOUNDS[1],
                "description": (
                    f"Max 3D target shift in m from stage start (omitted=off, typical 0.01..0.05, "
                    f"range (0,{TARGET_SHIFT_M_BOUNDS[1]:g}])."
                ),
            },
            "occlusion_policy": {
                "type": "string",
                "enum": list(OCCLUSION_POLICIES),
                "description": (
                    'Occlusion policy: "stop" (default, fail-closed) or "exempt_arm_overlap" '
                    "(exempts visual predicates only when arm_overlap_frac>=arm_overlap_exempt_gte)."
                ),
            },
            "arm_overlap_exempt_gte": {
                "type": "number",
                "minimum": ARM_OVERLAP_EXEMPT_BOUNDS[0],
                "maximum": ARM_OVERLAP_EXEMPT_BOUNDS[1],
                "description": (
                    'Arm FK overlap fraction in [0,1] for occlusion exemption (omitted=off, typical 0.65..0.85; '
                    'requires occlusion_policy="exempt_arm_overlap").'
                ),
            },
            "timeout_s": {
                "type": "number",
                "minimum": BOUNDARY_TIMEOUT_S_BOUNDS[0],
                "maximum": BOUNDARY_TIMEOUT_S_BOUNDS[1],
                "description": (
                    f"Host boundary eval timeout in s (default {DEFAULT_BOUNDARY_TIMEOUT_S:g} for visual checks, "
                    f"typical 0.5..3.0, range [{BOUNDARY_TIMEOUT_S_BOUNDS[0]:g},{BOUNDARY_TIMEOUT_S_BOUNDS[1]:g}])."
                ),
            },
        },
    }


def validate_stage_continue_if_args(args: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """校验 ``robot_action`` 原始入参中所有阶段的 ``continue_if``，返回 ``{stage_id: effective_continue_if}``。"""
    stages = args.get("stages")
    if not isinstance(stages, list):
        return {}
    validated: dict[str, dict[str, Any]] = {}
    for stage in stages:
        if not isinstance(stage, Mapping) or CONTINUE_IF_FIELD not in stage or stage[CONTINUE_IF_FIELD] is None:
            continue
        if stage.get("kind") == "observe":
            raise ValueError("invalid_continue_if_on_observe_stage")
        effective = validate_continue_if(stage[CONTINUE_IF_FIELD])
        stage_id = stage.get("id")
        if isinstance(stage_id, str) and stage_id:
            validated[stage_id] = effective
    return validated


def extract_compiled_stage_continue_if(
    raw_stage: Mapping[str, Any],
    *,
    stage_kind: str,
) -> dict[str, Any] | None:
    """供 ``compile_request`` 集成调用：校验并提取编译后阶段应携带的规范化 ``continue_if``。"""
    if CONTINUE_IF_FIELD not in raw_stage or raw_stage[CONTINUE_IF_FIELD] is None:
        return None
    if stage_kind == "observe":
        raise ValueError("invalid_continue_if_on_observe_stage")
    return validate_continue_if(raw_stage[CONTINUE_IF_FIELD])


__all__ = [
    "APERTURE_M_BOUNDS",
    "ARM_OVERLAP_EXEMPT_BOUNDS",
    "BOUNDARY_TIMEOUT_S_BOUNDS",
    "CONTINUE_IF_ALLOWED_KEYS",
    "CONTINUE_IF_COLD_FIELD_PATH",
    "CONTINUE_IF_FIELD",
    "CONTINUE_IF_REASON_PREFIX",
    "CO_MOVED_FRAC_BOUNDS",
    "DEFAULT_BOUNDARY_TIMEOUT_S",
    "EE_ORI_ERR_RAD_BOUNDS",
    "EE_POS_ERR_M_BOUNDS",
    "JOINT_SPEED_RAD_S_BOUNDS",
    "OCCLUSION_POLICIES",
    "PAD_DRIFT_M_BOUNDS",
    "PROPRIO_PREDICATE_KEYS",
    "TARGET_SHIFT_M_BOUNDS",
    "TRACK_CONFIDENCE_BOUNDS",
    "VISUAL_PREDICATE_KEYS",
    "ContinueIfSpec",
    "HostStageBoundaryEvaluator",
    "InProcessStageBoundaryBridge",
    "StageBoundaryEnvelope",
    "StageBoundaryEvaluator",
    "StageBoundaryRequest",
    "StageBoundaryResponse",
    "VisualBoundaryMeasurement",
    "build_rollout_visual_boundary_provider",
    "continue_if_cold_gist",
    "continue_if_field_help",
    "continue_if_json_schema",
    "evaluate_proprio_boundary_predicates",
    "evaluate_stage_boundary_gate",
    "evaluate_visual_boundary_predicates",
    "extract_compiled_stage_continue_if",
    "extract_max_joint_speed_rad_s",
    "format_continue_if_stop_message",
    "is_stop_confirmed",
    "resolve_stage_continue_if",
    "validate_continue_if",
    "validate_stage_continue_if_args",
]
