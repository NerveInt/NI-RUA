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
        'Preview/direct only: optional explicit visual co-motion guard object (strictly default mode="off" when omitted; '
        'never implicitly enabled). When mode="co_motion_loss", monitors L1 tracked object co-motion relative to the end effector '
        'for target_id and performs a controlled stop-only pause (checkpoint_reason_code="visual_guard_co_motion_loss", '
        'never auto-regrasps or undoes) if ee_drift_px > max_ee_drift_px (px) or obj_logit < min_obj_logit for '
        'consecutive_frames valid frames. Frames occluded by the arm (arm_overlap_frac >= ignore_when_arm_overlap_gte) or '
        'with clock_sync != "matched" are strictly exempt and never increment the trigger streak. Preview and execute receipts '
        'echo effective_visual_guard verbatim plus evaluated frames, exempt counts, effective_hz, and coverage_status '
        '("insufficient_coverage" whenever effective_hz < min_coverage_hz). '
        'Example: {"visual_guard":{"mode":"co_motion_loss","target_id":"o3","max_ee_drift_px":24.0,'
        '"min_obj_logit":-1.0,"consecutive_frames":2,"ignore_when_arm_overlap_gte":0.75,"min_coverage_hz":2.0}}.'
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
                "description": (
                    'Visual guard operating mode: "off" (default, zero visual interruption) or '
                    '"co_motion_loss" (monitors target_id visual-kinematic co-motion residual and presence logit).'
                ),
            },
            "target_id": {
                "type": "string",
                "minLength": 1,
                "description": (
                    'Tracked object short_id/track_id to monitor (e.g. "o3"). Required when mode="co_motion_loss".'
                ),
            },
            "max_ee_drift_px": {
                "type": "number",
                "exclusiveMinimum": MAX_EE_DRIFT_PX_BOUNDS[0],
                "maximum": MAX_EE_DRIFT_PX_BOUNDS[1],
                "description": (
                    f"Maximum allowed visual-kinematic co-motion residual in image pixels (px), "
                    f"default {DEFAULT_MAX_EE_DRIFT_PX:g} px, typical range 12..40 px, allowed (0, {MAX_EE_DRIFT_PX_BOUNDS[1]:g}]."
                ),
            },
            "min_obj_logit": {
                "type": "number",
                "minimum": MIN_OBJ_LOGIT_BOUNDS[0],
                "maximum": MIN_OBJ_LOGIT_BOUNDS[1],
                "description": (
                    f"Minimum allowed raw SAM 3.1 object presence score logit (dimensionless), "
                    f"default {DEFAULT_MIN_OBJ_LOGIT:g}, typical range -2.0..1.0, allowed [{MIN_OBJ_LOGIT_BOUNDS[0]:g}, {MIN_OBJ_LOGIT_BOUNDS[1]:g}]."
                ),
            },
            "consecutive_frames": {
                "type": "integer",
                "minimum": CONSECUTIVE_FRAMES_BOUNDS[0],
                "maximum": CONSECUTIVE_FRAMES_BOUNDS[1],
                "description": (
                    f"Number of consecutive valid non-occluded clock-matched frames (unit: frames) exceeding thresholds "
                    f"required to trigger controlled stop, default {DEFAULT_CONSECUTIVE_FRAMES}, typical range 2..4, "
                    f"allowed [{CONSECUTIVE_FRAMES_BOUNDS[0]}, {CONSECUTIVE_FRAMES_BOUNDS[1]}]."
                ),
            },
            "ignore_when_arm_overlap_gte": {
                "type": "number",
                "minimum": ARM_OVERLAP_BOUNDS[0],
                "maximum": ARM_OVERLAP_BOUNDS[1],
                "description": (
                    f"FK arm-mask overlap fraction threshold in [0, 1] (dimensionless) at or above which frames are "
                    f"occluded-exempt and excluded from trigger streaks, default {DEFAULT_IGNORE_ARM_OVERLAP_GTE:g}, "
                    f"typical range 0.6..0.9."
                ),
            },
            "min_coverage_hz": {
                "type": "number",
                "minimum": MIN_COVERAGE_HZ_BOUNDS[0],
                "maximum": MIN_COVERAGE_HZ_BOUNDS[1],
                "description": (
                    f"Minimum expected visual evaluation rate in Hertz (Hz), default {DEFAULT_MIN_COVERAGE_HZ:g} Hz, "
                    f"typical range 1.0..5.0 Hz, allowed [0, {MIN_COVERAGE_HZ_BOUNDS[1]:g}]; "
                    f'if observed effective_hz < min_coverage_hz, receipt honestly reports coverage_status="insufficient_coverage".'
                ),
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
