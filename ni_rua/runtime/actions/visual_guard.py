"""显式可配置视觉护栏（visual_guard）运行时入口与同源 JSON Schema 契约。

核心无状态求值器与测量协议位于 ``ni_rua.robot.motion.visual_guard``（零向上依赖）；
本模块完整重导出核心类型并提供与运行时校验同源的 ``robot_action`` Schema 与帮助文本。
"""
from __future__ import annotations

from typing import Any

from ...robot.motion.visual_guard import (
    ARM_OVERLAP_BOUNDS,
    CONSECUTIVE_FRAMES_BOUNDS,
    DEFAULT_CONSECUTIVE_FRAMES,
    DEFAULT_IGNORE_ARM_OVERLAP_GTE,
    DEFAULT_MAX_EE_DRIFT_PX,
    DEFAULT_MIN_COVERAGE_HZ,
    DEFAULT_MIN_OBJ_LOGIT,
    MAX_EE_DRIFT_PX_BOUNDS,
    MIN_COVERAGE_HZ_BOUNDS,
    MIN_OBJ_LOGIT_BOUNDS,
    VISUAL_GUARD_ALLOWED_KEYS,
    VISUAL_GUARD_FIELD,
    VISUAL_GUARD_MODES,
    VISUAL_GUARD_REASON,
    VisualGuardMeasurementSource,
    VisualGuardMonitor,
    VisualGuardSample,
    VisualGuardSpec,
    evaluate_visual_guard,
    evaluate_visual_guard_sample,
    format_visual_guard_pause_message,
    poll_visual_guard_source,
    resolve_visual_guard,
    source_effective_hz,
    validate_visual_guard,
)


def visual_guard_field_help() -> str:
    """返回 robot_action.visual_guard 顶层契约说明（同源生成，含单位、默认行为、范围与示例）。"""
    return (
        'Preview/direct only: optional visual co-motion guard (default mode="off"). '
        'mode="co_motion_loss" stops (checkpoint_reason_code="visual_guard_co_motion_loss", no auto-regrasp) '
        'when target_id exceeds max_ee_drift_px (px) or drops below min_obj_logit for consecutive_frames; '
        'arm-occluded (arm_overlap_frac>=ignore_when_arm_overlap_gte) and clock_sync!="matched" frames are exempt; '
        'reports effective_visual_guard and coverage_status ("insufficient_coverage" if effective_hz<min_coverage_hz). '
        'Ex: {"mode":"co_motion_loss","target_id":"o3","max_ee_drift_px":24,"min_obj_logit":-1,"consecutive_frames":2}.'
    )


def visual_guard_json_schema(*, description: str | None = None) -> dict[str, Any]:
    """返回与运行时校验同源的 visual_guard JSON Schema。"""
    return {
        "type": "object",
        "additionalProperties": False,
        "description": description or visual_guard_field_help(),
        "properties": {
            "mode": {
                "type": "string",
                "enum": list(VISUAL_GUARD_MODES),
                "description": '"off" (default) or "co_motion_loss" (monitor target_id drift/logit).',
            },
            "target_id": {
                "type": "string",
                "minLength": 1,
                "description": 'Tracked object short_id (e.g. "o3"); required if mode="co_motion_loss".',
            },
            "max_ee_drift_px": {
                "type": "number",
                "exclusiveMinimum": MAX_EE_DRIFT_PX_BOUNDS[0],
                "maximum": MAX_EE_DRIFT_PX_BOUNDS[1],
                "description": f"Max co-motion drift in px (default {DEFAULT_MAX_EE_DRIFT_PX:g}, typical 12..40, range (0,{MAX_EE_DRIFT_PX_BOUNDS[1]:g}]).",
            },
            "min_obj_logit": {
                "type": "number",
                "minimum": MIN_OBJ_LOGIT_BOUNDS[0],
                "maximum": MIN_OBJ_LOGIT_BOUNDS[1],
                "description": f"Min SAM 3.1 presence logit (default {DEFAULT_MIN_OBJ_LOGIT:g}, typical -2..1, range [{MIN_OBJ_LOGIT_BOUNDS[0]:g},{MIN_OBJ_LOGIT_BOUNDS[1]:g}]).",
            },
            "consecutive_frames": {
                "type": "integer",
                "minimum": CONSECUTIVE_FRAMES_BOUNDS[0],
                "maximum": CONSECUTIVE_FRAMES_BOUNDS[1],
                "description": f"Consecutive valid frames to stop (default {DEFAULT_CONSECUTIVE_FRAMES}, typical 2..4, range [{CONSECUTIVE_FRAMES_BOUNDS[0]},{CONSECUTIVE_FRAMES_BOUNDS[1]}]).",
            },
            "ignore_when_arm_overlap_gte": {
                "type": "number",
                "minimum": ARM_OVERLAP_BOUNDS[0],
                "maximum": ARM_OVERLAP_BOUNDS[1],
                "description": f"Arm FK overlap fraction in [0,1] exempting occluded frames (default {DEFAULT_IGNORE_ARM_OVERLAP_GTE:g}, typical 0.6..0.9).",
            },
            "min_coverage_hz": {
                "type": "number",
                "minimum": MIN_COVERAGE_HZ_BOUNDS[0],
                "maximum": MIN_COVERAGE_HZ_BOUNDS[1],
                "description": f"Min visual eval rate in Hz (default {DEFAULT_MIN_COVERAGE_HZ:g}, typical 1..5, range [0,{MIN_COVERAGE_HZ_BOUNDS[1]:g}]; below reports insufficient_coverage).",
            },
        },
    }


__all__ = [
    "ARM_OVERLAP_BOUNDS",
    "CONSECUTIVE_FRAMES_BOUNDS",
    "DEFAULT_CONSECUTIVE_FRAMES",
    "DEFAULT_IGNORE_ARM_OVERLAP_GTE",
    "DEFAULT_MAX_EE_DRIFT_PX",
    "DEFAULT_MIN_COVERAGE_HZ",
    "DEFAULT_MIN_OBJ_LOGIT",
    "MAX_EE_DRIFT_PX_BOUNDS",
    "MIN_COVERAGE_HZ_BOUNDS",
    "MIN_OBJ_LOGIT_BOUNDS",
    "VISUAL_GUARD_ALLOWED_KEYS",
    "VISUAL_GUARD_FIELD",
    "VISUAL_GUARD_MODES",
    "VISUAL_GUARD_REASON",
    "VisualGuardMeasurementSource",
    "VisualGuardMonitor",
    "VisualGuardSample",
    "VisualGuardSpec",
    "evaluate_visual_guard",
    "evaluate_visual_guard_sample",
    "format_visual_guard_pause_message",
    "poll_visual_guard_source",
    "resolve_visual_guard",
    "source_effective_hz",
    "validate_visual_guard",
    "visual_guard_field_help",
    "visual_guard_json_schema",
]
