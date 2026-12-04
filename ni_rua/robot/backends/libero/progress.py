"""Observer-only E-SPR outcome-decomposition progress tracker for LIBERO.

Thin wrapper delegating all E-SPR outcome decomposition to the standalone
cross-environment ``ni_rua.robot.scoring`` module (strictly observer-only —
NEVER exposed to actor observations).

Pure Python 3.10+ stdlib (Gate 0B compliant).
"""
from __future__ import annotations

from typing import Any

from ...scoring import OutcomeDecompositionScorer, OutcomeScoreReport, TaskOutcomeSpec
from ...scoring.contracts import not_applicable_process_telemetry
from ...scoring.specs.libero import (
    MALFORMED_BDDL_NOTE,
    _eval_domain_predicate,
    _sim_forward_preserving_warmstart,
    extract_bddl_clauses,
    get_libero_task_outcome_spec,
    unwrap_libero_domain,
)


class LiberoProgressTracker:
    """Per-episode observer-only LIBERO scorer delegating to ``ni_rua.robot.scoring``."""

    def __init__(
        self,
        task_name: str = "",
        *,
        enable_articulation_progress: bool | None = None,
    ) -> None:
        self.task_name = str(task_name or "")
        self._enable_articulation_progress = enable_articulation_progress
        self._spec: TaskOutcomeSpec = TaskOutcomeSpec(
            task_name=self.task_name or "unknown_libero_task",
            goal_clauses=(),
            notes=MALFORMED_BDDL_NOTE,
        )
        self._scorer: OutcomeDecompositionScorer = OutcomeDecompositionScorer(
            self._spec,
            enable_articulation_progress=enable_articulation_progress,
        )
        self._bddl_valid: bool = False

    @property
    def scorer(self) -> OutcomeDecompositionScorer:
        return self._scorer

    @property
    def spec(self) -> TaskOutcomeSpec:
        return self._spec

    @property
    def bddl_valid(self) -> bool:
        return self._bddl_valid

    @property
    def initial_clause_mask(self) -> list[bool]:
        if not self._bddl_valid or not self._spec.goal_clauses:
            return []
        return list(self._scorer.initial_clause_mask)

    def _domain_goal_still_valid(self, env: Any) -> bool:
        """Verify live ``parsed_problem['goal_state']`` is still structurally valid (guards tests/mutations)."""
        domain = unwrap_libero_domain(env)
        if domain is None:
            return False
        parsed = getattr(domain, "parsed_problem", None)
        eval_fn = getattr(domain, "_eval_predicate", None)
        if not isinstance(parsed, dict) or not callable(eval_fn):
            return False
        clauses = extract_bddl_clauses(parsed.get("goal_state", []))
        if clauses is None:
            return False
        # Also verify every raw clause still evaluates without raising or returning None.
        for clause in clauses:
            val = _eval_domain_predicate(env, clause)
            if val is None:
                return False
        return True

    def on_reset(
        self,
        env: Any,
        *,
        task_name: str | None = None,
        sim_override: Any = None,
    ) -> list[bool]:
        """Build BDDL-driven spec from reset state, freeze initial masks/ratios, and return initial clause mask."""
        if task_name is not None:
            self.task_name = str(task_name)
        self._spec = get_libero_task_outcome_spec(
            env,
            task_name=self.task_name,
            sim_override=sim_override,
        )
        self._bddl_valid = (
            self._spec.notes != MALFORMED_BDDL_NOTE
            and bool(self._spec.goal_clauses)
        )
        self._scorer = OutcomeDecompositionScorer(
            self._spec,
            enable_articulation_progress=self._enable_articulation_progress,
        )
        if self._bddl_valid:
            self._scorer.on_reset(env)
            return list(self._scorer.initial_clause_mask)
        return []

    def current_clause_mask(self, env: Any, *, sim_override: Any = None) -> list[bool]:
        """Evaluate current outcome-clause boolean mask (preserving MuJoCo ``qacc_warmstart``)."""
        if env is None:
            return []
        _sim_forward_preserving_warmstart(env, sim_override=sim_override)
        if not self._bddl_valid or not self._spec.goal_clauses:
            return []
        if not self._domain_goal_still_valid(env):
            return []
        return self._scorer.current_clause_mask(env)

    def sample_process_telemetry(self, env: Any, *, step: int) -> None:
        """Forward a sparse actor-step sample to the observer-only shadow telemetry (never raises)."""
        if env is None or not self._bddl_valid:
            return
        self._scorer.sample_process_telemetry(env, step=step)

    def evaluate(
        self,
        env: Any,
        *,
        task_success: bool,
        workspace_bounds_ok: bool = True,
        sim_override: Any = None,
        telemetry_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute canonical E-SPR ``subgoal_summary``, ``native_process_score``, and final clause mask.

        ``telemetry_context`` (terminal reason, settle flag, ...) only feeds the observer-only
        ``process_telemetry`` sub-dict and never affects any scored field.
        """
        success = bool(task_success)
        bounds_ok = bool(workspace_bounds_ok)

        if env is not None:
            _sim_forward_preserving_warmstart(env, sim_override=sim_override)

        if not self._bddl_valid or not self._spec.goal_clauses or not self._domain_goal_still_valid(env):
            return {
                "subgoal_summary": {
                    "total_clauses": 0,
                    "initial_unsatisfied_count": 0,
                    "newly_satisfied_count": 0,
                    "all_initial_maintained": True,
                    "workspace_bounds_ok": bounds_ok,
                    "necessity_consistent": True,
                    "scoring_mode": "malformed_bddl_fallback",
                    "process_telemetry": not_applicable_process_telemetry("malformed_bddl"),
                },
                "native_process_score": 100.0 if success else 0.0,
                "final_clause_mask": [],
            }

        report: OutcomeScoreReport = self._scorer.evaluate(
            env,
            task_success=success,
            valid_episode=bounds_ok,
            telemetry_context=telemetry_context,
        )
        return {
            "subgoal_summary": report.to_subgoal_summary(),
            "native_process_score": float(report.native_process_score),
            "final_clause_mask": list(report.final_clause_mask),
            "report": report,
        }


__all__ = [
    "LiberoProgressTracker",
]
