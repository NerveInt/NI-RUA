"""Core data contracts for observer-only unbiased outcome-decomposition scoring.

Strictly observer-only — never serialized into actor observations.
Pure Python 3.10+ stdlib (Gate 0B compliant).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class OutcomeClause:
    """A single verifiable goal conjunct extracted verbatim from official task success criteria."""

    name: str
    check_fn: Callable[[Any], bool]


@dataclass(frozen=True)
class MaintenanceGuard:
    """An invariant that must remain satisfied if satisfied at reset (e.g. grippers open/released)."""

    name: str
    check_fn: Callable[[Any], bool]


@dataclass(frozen=True)
class ArticulationProgressSpec:
    """Bounded low-weight continuous progress specification for single-DoF articulation tasks."""

    name: str
    read_ratio_fn: Callable[[Any], float]
    deadzone: float = 0.15
    low_weight: float = 0.25

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.deadzone) < 1.0):
            raise ValueError(f"deadzone must be in [0.0, 1.0): got {self.deadzone!r}")
        if not (0.0 < float(self.low_weight) <= 1.0):
            raise ValueError(f"low_weight must be in (0.0, 1.0]: got {self.low_weight!r}")


@dataclass(frozen=True)
class TaskOutcomeSpec:
    """Complete observer-only outcome decomposition specification for a single task."""

    task_name: str
    goal_clauses: tuple[OutcomeClause, ...] = ()
    maintenance_guards: tuple[MaintenanceGuard, ...] = ()
    articulation_spec: ArticulationProgressSpec | None = None
    notes: str = ""

    @property
    def is_multi_goal(self) -> bool:
        return len(self.goal_clauses) >= 2

    @property
    def is_articulation(self) -> bool:
        return self.articulation_spec is not None and len(self.goal_clauses) < 2


@dataclass(frozen=True)
class OutcomeScoreReport:
    """Structured observer-only outcome evaluation report compatible with E-SPR ``subgoal_summary``."""

    task_name: str
    task_success: bool
    valid_episode: bool
    total_clauses: int
    initial_unsatisfied_count: int
    newly_satisfied_count: int
    all_initial_maintained: bool
    workspace_bounds_ok: bool
    delta_process_ratio: float | None
    native_process_score: float
    necessity_consistent: bool
    scoring_mode: str
    clause_names: tuple[str, ...] = ()
    initial_clause_mask: tuple[bool, ...] = ()
    final_clause_mask: tuple[bool, ...] = ()
    guard_names: tuple[str, ...] = ()
    initial_guard_mask: tuple[bool, ...] = ()
    final_guard_mask: tuple[bool, ...] = ()
    initial_articulation_ratio: float | None = None
    final_articulation_ratio: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def clause_bits(self) -> str:
        if self.final_clause_mask:
            return "".join("1" if ok else "0" for ok in self.final_clause_mask)
        return "1" if self.task_success else "0"

    def to_subgoal_summary(self) -> dict[str, Any]:
        """Serialize to canonical E-SPR ``subgoal_summary`` dict consumed by ``rewards.py``."""
        summary: dict[str, Any] = {
            "total_clauses": int(self.total_clauses),
            "initial_unsatisfied_count": int(self.initial_unsatisfied_count),
            "newly_satisfied_count": int(self.newly_satisfied_count),
            "all_initial_maintained": bool(self.all_initial_maintained),
            "workspace_bounds_ok": bool(self.workspace_bounds_ok),
            "necessity_consistent": bool(self.necessity_consistent),
            "scoring_mode": str(self.scoring_mode),
        }
        if self.delta_process_ratio is not None:
            summary["delta_process_ratio"] = float(self.delta_process_ratio)
        return summary


__all__ = [
    "ArticulationProgressSpec",
    "MaintenanceGuard",
    "OutcomeClause",
    "OutcomeScoreReport",
    "TaskOutcomeSpec",
]
