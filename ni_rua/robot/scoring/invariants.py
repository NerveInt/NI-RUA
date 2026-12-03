"""Reusable invariant verification helpers for unbiased outcome-decomposition scorers.

Pure Python 3.10+ stdlib (Gate 0B compliant).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping

from .contracts import OutcomeScoreReport, TaskOutcomeSpec
from .engine import OutcomeDecompositionScorer

DEFAULT_ESPR_PARTIAL_SCALE = 1.0 / 6.0
MAX_ESPR_PARTIAL_REWARD = 1.0 / 12.0


def compute_reference_espr_partial(
    subgoal_summary: Mapping[str, Any] | None,
    *,
    partial_scale: float = DEFAULT_ESPR_PARTIAL_SCALE,
) -> float:
    """Reference E-SPR formula matching ``embodied-rl/eai/harness/rewards.py``."""
    if not isinstance(subgoal_summary, Mapping):
        return 0.0
    scale = float(partial_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        return 0.0
    if not bool(subgoal_summary.get("all_initial_maintained", False)):
        return 0.0
    if not bool(subgoal_summary.get("workspace_bounds_ok", False)):
        return 0.0
    m_active = int(subgoal_summary.get("initial_unsatisfied_count", 0) or 0)
    p_delta = int(subgoal_summary.get("newly_satisfied_count", 0) or 0)
    cap = min(0.5 * scale, MAX_ESPR_PARTIAL_REWARD)
    if m_active >= 2 and p_delta >= 1:
        p_eff = min(p_delta, m_active)
        return float(min(scale * (float(p_eff) / float(p_eff + m_active)), cap))
    dpr = subgoal_summary.get("delta_process_ratio")
    if dpr is not None:
        raw_total = subgoal_summary.get("total_clauses")
        total_clauses = int(raw_total) if raw_total is not None else None
        if total_clauses == 1 or m_active == 1:
            return 0.0
        val = float(dpr)
        if math.isfinite(val) and val > 0.0:
            r = min(1.0, val)
            return float(min(scale * (r / (1.0 + r)), cap))
    return 0.0


def verify_zero_action_invariance(
    spec: TaskOutcomeSpec,
    env: Any,
    *,
    enable_articulation_progress: bool | None = None,
    partial_scale: float = DEFAULT_ESPR_PARTIAL_SCALE,
) -> OutcomeScoreReport:
    """Assert that resetting and immediately evaluating with zero actions yields strictly 0.0 partial reward."""
    scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=enable_articulation_progress)
    scorer.on_reset(env)
    report = scorer.evaluate(env, task_success=False, valid_episode=True)
    partial = compute_reference_espr_partial(report.to_subgoal_summary(), partial_scale=partial_scale)
    if partial != 0.0 or report.native_process_score != 0.0:
        raise AssertionError(
            f"Zero-action invariance violated for {spec.task_name!r}: "
            f"partial={partial}, native_process_score={report.native_process_score}, "
            f"summary={report.to_subgoal_summary()}"
        )
    return report


def verify_necessity_invariant(
    spec: TaskOutcomeSpec,
    env_at_reset: Any,
    env_at_success: Any,
    *,
    enable_articulation_progress: bool | None = None,
) -> OutcomeScoreReport:
    """Assert that when official ``task_success=True``, all declared goal clauses hold and necessity_consistent is True."""
    scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=enable_articulation_progress)
    scorer.on_reset(env_at_reset)
    report = scorer.evaluate(env_at_success, task_success=True, valid_episode=True)
    if not report.necessity_consistent:
        raise AssertionError(
            f"Necessity invariant violated for {spec.task_name!r}: "
            f"clauses={dict(zip(report.clause_names, report.final_clause_mask))}, "
            f"guards={dict(zip(report.guard_names, report.final_guard_mask))}"
        )
    return report


def verify_adversarial_push_invariance(
    spec: TaskOutcomeSpec,
    env: Any,
    perturb_fn: Callable[[Any], None],
    *,
    enable_articulation_progress: bool | None = None,
    partial_scale: float = DEFAULT_ESPR_PARTIAL_SCALE,
) -> OutcomeScoreReport:
    """Assert that knocking/pushing objects away from goals yields strictly 0.0 partial credit."""
    scorer = OutcomeDecompositionScorer(spec, enable_articulation_progress=enable_articulation_progress)
    scorer.on_reset(env)
    perturb_fn(env)
    report = scorer.evaluate(env, task_success=False, valid_episode=True)
    partial = compute_reference_espr_partial(report.to_subgoal_summary(), partial_scale=partial_scale)
    if partial != 0.0:
        raise AssertionError(
            f"Adversarial push invariance violated for {spec.task_name!r}: "
            f"partial={partial}, summary={report.to_subgoal_summary()}"
        )
    return report


def verify_espr_cliff_bound(
    report: OutcomeScoreReport,
    *,
    partial_scale: float = DEFAULT_ESPR_PARTIAL_SCALE,
    max_allowed_partial: float | None = None,
) -> float:
    """Assert failed-episode partial reward stays strictly below the E-SPR cliff cap."""
    partial = compute_reference_espr_partial(report.to_subgoal_summary(), partial_scale=partial_scale)
    cap = min(0.5 * float(partial_scale), MAX_ESPR_PARTIAL_REWARD)
    limit = cap if max_allowed_partial is None else min(cap, float(max_allowed_partial))
    if not report.task_success and partial > limit + 1e-12:
        raise AssertionError(
            f"E-SPR cliff bound violated for {report.task_name!r}: "
            f"partial={partial} > limit={limit} (summary={report.to_subgoal_summary()})"
        )
    return partial


__all__ = [
    "DEFAULT_ESPR_PARTIAL_SCALE",
    "MAX_ESPR_PARTIAL_REWARD",
    "compute_reference_espr_partial",
    "verify_adversarial_push_invariance",
    "verify_espr_cliff_bound",
    "verify_necessity_invariant",
    "verify_zero_action_invariance",
]
