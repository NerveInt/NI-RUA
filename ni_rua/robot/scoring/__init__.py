"""Observer-only unbiased outcome-decomposition scoring package (cross-environment).

Strictly observer-only — NEVER exposed to actor observations or tool responses.
Pure Python 3.10+ stdlib + NumPy (Gate 0B compliant).
"""
from __future__ import annotations

from .contracts import (
    ArticulationProgressSpec,
    MaintenanceGuard,
    OutcomeClause,
    OutcomeScoreReport,
    TaskOutcomeSpec,
)
from .engine import (
    ARTICULATION_PROGRESS_ENV_VAR,
    OutcomeDecompositionScorer,
    resolve_articulation_progress_enabled,
)
from .invariants import (
    verify_adversarial_push_invariance,
    verify_espr_cliff_bound,
    verify_necessity_invariant,
    verify_zero_action_invariance,
)

__all__ = [
    "ARTICULATION_PROGRESS_ENV_VAR",
    "ArticulationProgressSpec",
    "MaintenanceGuard",
    "OutcomeClause",
    "OutcomeDecompositionScorer",
    "OutcomeScoreReport",
    "TaskOutcomeSpec",
    "resolve_articulation_progress_enabled",
    "verify_adversarial_push_invariance",
    "verify_espr_cliff_bound",
    "verify_necessity_invariant",
    "verify_zero_action_invariance",
]
