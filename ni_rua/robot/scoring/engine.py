"""Observer-only unbiased outcome decomposition scoring engine.

Enforces the 4 Outcome-Scoring Axioms:
1. Reset Freezing: ``on_reset(env)`` captures initial goal clauses, maintenance guards,
   and initial articulation ratio so zero-action episodes ALWAYS yield 0.0 partial credit.
2. Official Necessity Consistency: whenever ``task_success=True``, checks that all declared
   goal clauses are True (emits ``necessity_consistent`` diagnostic without ever overriding
   official ``task_success``).
3. Maintenance Preservation: every goal clause AND every maintenance guard that started True
   at reset MUST remain True at evaluation; any regression sets ``all_initial_maintained=False``
   (strictly 0.0 partial credit).
4. Strict Multi-Goal / Low-Weight Articulation / Atomic Separation:
   - Multi-goal (``len(goal_clauses) >= 2``): exact discrete E-SPR counts.
   - Single-DoF articulation (``articulation_spec is not None``):
     - Enabled (``NI_RUA_ARTICULATION_PROGRESS`` default ``True``): deadzone + low-weight
       clamped ``delta_process_ratio`` with ``total_clauses=0, initial_unsatisfied_count=0``
       on failure so ``rewards.py`` applies ``r/(1+r)`` cleanly (<= 0.03 at scale=0.15).
     - Disabled (``NI_RUA_ARTICULATION_PROGRESS=0/false/off``): emits ``total_clauses=1,
       initial_unsatisfied_count=1, newly_satisfied_count=0, delta_process_ratio=None`` -> 0.0.
   - Atomic single-goal tasks: ``total_clauses=1, initial_unsatisfied_count=1,
     newly_satisfied_count=(1 if task_success else 0)`` -> strictly 0.0 on failure.

Observer-only shadow telemetry: if ``spec.process_telemetry`` carries a probe, its payload is
attached to the report AFTER all scored fields are computed (``subgoal_summary["process_telemetry"]``,
``version="proc_tel.v1"``). It never changes scores, clause masks or ``scoring_mode``; probe failures
degrade to ``{"applicable": False, "error": <type>}``. ``NI_RUA_PROCESS_TELEMETRY=0`` disables it.

Pure Python 3.10+ stdlib (Gate 0B compliant).
"""
from __future__ import annotations

import dataclasses
import math
import os
from typing import Any

from .contracts import (
    OutcomeScoreReport,
    TaskOutcomeSpec,
    not_applicable_process_telemetry,
    process_telemetry_error,
)

ARTICULATION_PROGRESS_ENV_VAR = "NI_RUA_ARTICULATION_PROGRESS"
PROCESS_TELEMETRY_ENV_VAR = "NI_RUA_PROCESS_TELEMETRY"
_FALSE_TOKENS = frozenset({"0", "false", "off", "no", "disabled"})
_TRUE_TOKENS = frozenset({"1", "true", "on", "yes", "enabled"})


def resolve_articulation_progress_enabled(explicit: bool | None = None) -> bool:
    """Resolve articulation progress toggle from explicit bool or ``NI_RUA_ARTICULATION_PROGRESS`` (default True)."""
    if explicit is not None:
        return bool(explicit)
    raw = os.environ.get(ARTICULATION_PROGRESS_ENV_VAR)
    if raw is None or not raw.strip():
        return True
    token = raw.strip().lower()
    if token in _FALSE_TOKENS:
        return False
    if token in _TRUE_TOKENS:
        return True
    return True


def resolve_process_telemetry_enabled() -> bool:
    """Resolve observer-only shadow telemetry toggle from ``NI_RUA_PROCESS_TELEMETRY`` (default True)."""
    raw = os.environ.get(PROCESS_TELEMETRY_ENV_VAR)
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _FALSE_TOKENS


def _safe_check(fn: Any, env: Any) -> bool:
    if env is None or not callable(fn):
        return False
    try:
        return bool(fn(env))
    except Exception:
        return False


def _safe_ratio(fn: Any, env: Any) -> float:
    if env is None or not callable(fn):
        return 0.0
    try:
        val = float(fn(env))
    except Exception:
        return 0.0
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, val))


class OutcomeDecompositionScorer:
    """Stateful per-episode observer-only scorer enforcing unbiased outcome-decomposition axioms."""

    def __init__(
        self,
        spec: TaskOutcomeSpec,
        *,
        enable_articulation_progress: bool | None = None,
    ) -> None:
        self.spec = spec
        self._explicit_articulation_progress = enable_articulation_progress
        self._init_clauses: tuple[bool, ...] = tuple(False for _ in spec.goal_clauses)
        self._init_guards: tuple[bool, ...] = tuple(False for _ in spec.maintenance_guards)
        self._init_art_ratio: float | None = 0.0 if spec.articulation_spec is not None else None
        self._reset_called: bool = False
        self._telemetry_enabled: bool = resolve_process_telemetry_enabled()
        self._telemetry_error: str | None = None

    @property
    def articulation_progress_enabled(self) -> bool:
        return resolve_articulation_progress_enabled(self._explicit_articulation_progress)

    @property
    def initial_clause_mask(self) -> tuple[bool, ...]:
        if self._init_clauses:
            return self._init_clauses
        return (False,)

    def on_reset(self, env: Any) -> None:
        """Freeze initial goal clauses, maintenance guards, and articulation ratio at reset."""
        self._init_clauses = tuple(_safe_check(c.check_fn, env) for c in self.spec.goal_clauses)
        self._init_guards = tuple(_safe_check(g.check_fn, env) for g in self.spec.maintenance_guards)
        if self.spec.articulation_spec is not None:
            self._init_art_ratio = _safe_ratio(self.spec.articulation_spec.read_ratio_fn, env)
        else:
            self._init_art_ratio = None
        self._reset_called = True
        self._telemetry_error = None
        probe = self.spec.process_telemetry
        if probe is not None and self._telemetry_enabled:
            try:
                probe.on_reset(env)
            except Exception as exc:  # observer-only telemetry must never affect scoring
                self._telemetry_error = type(exc).__name__

    def sample_process_telemetry(self, env: Any, *, step: int) -> None:
        """Forward a sparse trajectory sample to the observer-only telemetry probe (never raises)."""
        probe = self.spec.process_telemetry
        if probe is None or not self._telemetry_enabled or self._telemetry_error is not None or env is None:
            return
        try:
            probe.sample(env, step=int(step))
        except Exception as exc:
            self._telemetry_error = type(exc).__name__

    def _finalize_process_telemetry(
        self,
        env: Any,
        *,
        task_success: bool,
        scoring_mode: str,
        context: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        probe = self.spec.process_telemetry
        if probe is None:
            return None
        if not self._telemetry_enabled:
            return not_applicable_process_telemetry("disabled")
        if self._telemetry_error is not None:
            return process_telemetry_error(self._telemetry_error)
        try:
            payload = probe.finalize(
                env,
                task_success=bool(task_success),
                scoring_mode=str(scoring_mode),
                context=dict(context) if context else None,
            )
        except Exception as exc:
            return process_telemetry_error(exc)
        if not isinstance(payload, dict):
            return process_telemetry_error("InvalidPayload")
        return payload

    def current_clause_mask(self, env: Any, *, task_success: bool = False) -> list[bool]:
        """Read current clause boolean mask for GiGPO anchor bitstrings (non-mutating)."""
        if not self.spec.goal_clauses:
            return [bool(task_success)]
        return [_safe_check(c.check_fn, env) for c in self.spec.goal_clauses]

    def current_clause_bits(self, env: Any, *, task_success: bool = False) -> str:
        """Return compact non-mutating bitstring of current goal clause satisfaction."""
        return "".join("1" if ok else "0" for ok in self.current_clause_mask(env, task_success=task_success))

    def evaluate(
        self,
        env: Any,
        *,
        task_success: bool,
        valid_episode: bool = True,
        telemetry_context: dict[str, Any] | None = None,
    ) -> OutcomeScoreReport:
        """Evaluate terminal episode state and emit an unbiased ``OutcomeScoreReport``.

        Observer-only shadow telemetry (if the spec carries a probe) is attached to the report AFTER
        scoring, so every scored field is computed exactly as without telemetry.
        """
        report = self._evaluate_scores(env, task_success=task_success, valid_episode=valid_episode)
        telemetry = self._finalize_process_telemetry(
            env,
            task_success=report.task_success,
            scoring_mode=report.scoring_mode,
            context=telemetry_context,
        )
        if telemetry is None:
            return report
        return dataclasses.replace(report, process_telemetry=telemetry)

    def _evaluate_scores(
        self,
        env: Any,
        *,
        task_success: bool,
        valid_episode: bool = True,
    ) -> OutcomeScoreReport:
        success = bool(task_success)
        valid = bool(valid_episode)

        final_clauses = tuple(_safe_check(c.check_fn, env) for c in self.spec.goal_clauses)
        final_guards = tuple(_safe_check(g.check_fn, env) for g in self.spec.maintenance_guards)

        init_clauses = (
            self._init_clauses
            if len(self._init_clauses) == len(final_clauses)
            else tuple(False for _ in final_clauses)
        )
        init_guards = (
            self._init_guards
            if len(self._init_guards) == len(final_guards)
            else tuple(False for _ in final_guards)
        )

        # Axiom 2: Necessity consistency check (diagnostic only — never overrides official task_success).
        if success and final_clauses:
            clauses_consistent = all(final_clauses)
            guards_consistent = all(final_guards) if final_guards else True
            necessity_consistent = bool(clauses_consistent and guards_consistent)
        else:
            necessity_consistent = True

        # Axiom 3: Maintenance preservation across BOTH initially-True goal clauses AND maintenance guards.
        clauses_maintained = all(
            fin_ok for init_ok, fin_ok in zip(init_clauses, final_clauses) if init_ok
        )
        guards_maintained = all(
            fin_ok for init_ok, fin_ok in zip(init_guards, final_guards) if init_ok
        )
        all_initial_maintained = bool(clauses_maintained and guards_maintained)

        clause_names = tuple(c.name for c in self.spec.goal_clauses)
        guard_names = tuple(g.name for g in self.spec.maintenance_guards)
        diagnostics: dict[str, Any] = {
            "reset_called": bool(self._reset_called),
            "clauses_maintained": bool(clauses_maintained),
            "guards_maintained": bool(guards_maintained),
        }

        # Case A: Discrete Multi-Goal Decomposition (len(goal_clauses) >= 2)
        if len(final_clauses) >= 2:
            total_clauses = len(final_clauses)
            initial_unsatisfied = sum(1 for ok in init_clauses if not ok)
            newly_satisfied = sum(
                1 for init_ok, fin_ok in zip(init_clauses, final_clauses) if (not init_ok) and fin_ok
            )
            if success:
                native_score = 100.0
            elif initial_unsatisfied >= 2 and newly_satisfied > 0 and all_initial_maintained and valid:
                native_score = round(100.0 * newly_satisfied / float(initial_unsatisfied), 4)
            else:
                native_score = 0.0
            return OutcomeScoreReport(
                task_name=self.spec.task_name,
                task_success=success,
                valid_episode=valid,
                total_clauses=total_clauses,
                initial_unsatisfied_count=initial_unsatisfied,
                newly_satisfied_count=newly_satisfied,
                all_initial_maintained=all_initial_maintained,
                workspace_bounds_ok=valid,
                delta_process_ratio=None,
                native_process_score=float(native_score),
                necessity_consistent=necessity_consistent,
                scoring_mode="multi_goal_discrete",
                clause_names=clause_names,
                initial_clause_mask=init_clauses,
                final_clause_mask=final_clauses,
                guard_names=guard_names,
                initial_guard_mask=init_guards,
                final_guard_mask=final_guards,
                diagnostics=diagnostics,
            )

        # Case B: Single-DoF Articulation Task (low-weight bounded switch)
        if self.spec.articulation_spec is not None:
            art_spec = self.spec.articulation_spec
            init_r = 0.0 if self._init_art_ratio is None else float(self._init_art_ratio)
            cur_r = _safe_ratio(art_spec.read_ratio_fn, env)
            art_enabled = self.articulation_progress_enabled
            diagnostics["articulation_enabled"] = bool(art_enabled)
            diagnostics["articulation_name"] = art_spec.name

            if art_enabled and not success:
                delta_q = max(0.0, cur_r - init_r)
                deadzone = float(art_spec.deadzone)
                low_weight = float(art_spec.low_weight)
                if delta_q < deadzone or not all_initial_maintained or not valid:
                    dpr = 0.0
                else:
                    scaled = min(1.0, (delta_q - deadzone) / (1.0 - deadzone))
                    dpr = round(low_weight * scaled, 6)
                # Emit total_clauses=0, initial_unsatisfied_count=0 so rewards.py:322
                # does NOT short-circuit delta_process_ratio as an atomic 1-clause task.
                return OutcomeScoreReport(
                    task_name=self.spec.task_name,
                    task_success=False,
                    valid_episode=valid,
                    total_clauses=0,
                    initial_unsatisfied_count=0,
                    newly_satisfied_count=0,
                    all_initial_maintained=all_initial_maintained,
                    workspace_bounds_ok=valid,
                    delta_process_ratio=float(dpr),
                    native_process_score=round(100.0 * float(dpr), 4),
                    necessity_consistent=necessity_consistent,
                    scoring_mode="articulation_low_weight",
                    clause_names=clause_names,
                    initial_clause_mask=init_clauses,
                    final_clause_mask=final_clauses,
                    guard_names=guard_names,
                    initial_guard_mask=init_guards,
                    final_guard_mask=final_guards,
                    initial_articulation_ratio=init_r,
                    final_articulation_ratio=cur_r,
                    diagnostics=diagnostics,
                )

            if success:
                return OutcomeScoreReport(
                    task_name=self.spec.task_name,
                    task_success=True,
                    valid_episode=valid,
                    total_clauses=1,
                    initial_unsatisfied_count=1,
                    newly_satisfied_count=1,
                    all_initial_maintained=all_initial_maintained,
                    workspace_bounds_ok=valid,
                    delta_process_ratio=None,
                    native_process_score=100.0,
                    necessity_consistent=necessity_consistent,
                    scoring_mode="articulation_low_weight" if art_enabled else "articulation_disabled_atomic",
                    clause_names=clause_names,
                    initial_clause_mask=init_clauses,
                    final_clause_mask=final_clauses,
                    guard_names=guard_names,
                    initial_guard_mask=init_guards,
                    final_guard_mask=final_guards,
                    initial_articulation_ratio=init_r,
                    final_articulation_ratio=cur_r,
                    diagnostics=diagnostics,
                )

            # Articulation switch disabled on failed episode -> strict atomic 0.0
            return OutcomeScoreReport(
                task_name=self.spec.task_name,
                task_success=False,
                valid_episode=valid,
                total_clauses=1,
                initial_unsatisfied_count=1,
                newly_satisfied_count=0,
                all_initial_maintained=all_initial_maintained,
                workspace_bounds_ok=valid,
                delta_process_ratio=None,
                native_process_score=0.0,
                necessity_consistent=necessity_consistent,
                scoring_mode="articulation_disabled_atomic",
                clause_names=clause_names,
                initial_clause_mask=init_clauses,
                final_clause_mask=final_clauses,
                guard_names=guard_names,
                initial_guard_mask=init_guards,
                final_guard_mask=final_guards,
                initial_articulation_ratio=init_r,
                final_articulation_ratio=cur_r,
                diagnostics=diagnostics,
            )

        # Case C: Atomic Single-Goal Task -> strictly 0.0 on failure, 100.0 on success
        return OutcomeScoreReport(
            task_name=self.spec.task_name,
            task_success=success,
            valid_episode=valid,
            total_clauses=1,
            initial_unsatisfied_count=1,
            newly_satisfied_count=1 if success else 0,
            all_initial_maintained=all_initial_maintained,
            workspace_bounds_ok=valid,
            delta_process_ratio=None,
            native_process_score=100.0 if success else 0.0,
            necessity_consistent=necessity_consistent,
            scoring_mode="atomic_binary",
            clause_names=clause_names,
            initial_clause_mask=init_clauses,
            final_clause_mask=final_clauses,
            guard_names=guard_names,
            initial_guard_mask=init_guards,
            final_guard_mask=final_guards,
            diagnostics=diagnostics,
        )


__all__ = [
    "ARTICULATION_PROGRESS_ENV_VAR",
    "OutcomeDecompositionScorer",
    "PROCESS_TELEMETRY_ENV_VAR",
    "resolve_articulation_progress_enabled",
    "resolve_process_telemetry_enabled",
]
