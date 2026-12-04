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


PROCESS_TELEMETRY_VERSION = "proc_tel.v1"


class ProcessTelemetryProbe:
    """Observer-only shadow process telemetry attached to a ``TaskOutcomeSpec`` (never part of any score).

    A probe records per-episode diagnostics (e.g. near-miss / lift / departure events) for offline
    analysis. It MUST NOT influence ``goal_clauses``, ``scoring_mode``, clause masks, rewards, or
    the physics: implementations only read simulator state. ``OutcomeDecompositionScorer`` calls the
    three hooks below inside exception guards, so a failing probe degrades to an
    ``{"applicable": False, "error": <type>}`` payload instead of affecting the episode.
    """

    def on_reset(self, env: Any) -> None:
        """Freeze reset-time reference state (called after official initial state settles)."""

    def sample(self, env: Any, *, step: int) -> None:
        """Record trajectory events at actor control step ``step`` (called sparsely by the backend)."""

    def finalize(
        self,
        env: Any,
        *,
        task_success: bool,
        scoring_mode: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return the JSON-native ``process_telemetry`` payload for the terminal state."""
        return not_applicable_process_telemetry("no_probe")


class NotApplicableProcessTelemetry(ProcessTelemetryProbe):
    """Probe for tasks outside the telemetry scope; always reports ``applicable=False`` with a reason."""

    def __init__(self, reason: str) -> None:
        self.reason = str(reason)

    def finalize(
        self,
        env: Any,
        *,
        task_success: bool,
        scoring_mode: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return not_applicable_process_telemetry(self.reason)


def not_applicable_process_telemetry(reason: str) -> dict[str, Any]:
    return {"version": PROCESS_TELEMETRY_VERSION, "applicable": False, "reason": str(reason)}


def process_telemetry_error(exc: BaseException | str) -> dict[str, Any]:
    """Payload emitted when telemetry itself fails; scoring and the episode continue unchanged."""
    err = exc if isinstance(exc, str) else type(exc).__name__
    return {"version": PROCESS_TELEMETRY_VERSION, "applicable": False, "error": str(err)}


@dataclass(frozen=True)
class TaskOutcomeSpec:
    """Complete observer-only outcome decomposition specification for a single task."""

    task_name: str
    goal_clauses: tuple[OutcomeClause, ...] = ()
    maintenance_guards: tuple[MaintenanceGuard, ...] = ()
    articulation_spec: ArticulationProgressSpec | None = None
    notes: str = ""
    # Observer-only shadow telemetry (never a goal clause, never scored); ``None`` emits nothing.
    process_telemetry: ProcessTelemetryProbe | None = None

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
    process_telemetry: dict[str, Any] | None = None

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
        if self.process_telemetry is not None:
            # Observer-only shadow telemetry; reward consumers read only the fixed keys above.
            summary["process_telemetry"] = dict(self.process_telemetry)
        return summary


__all__ = [
    "ArticulationProgressSpec",
    "MaintenanceGuard",
    "NotApplicableProcessTelemetry",
    "OutcomeClause",
    "OutcomeScoreReport",
    "PROCESS_TELEMETRY_VERSION",
    "ProcessTelemetryProbe",
    "TaskOutcomeSpec",
    "not_applicable_process_telemetry",
    "process_telemetry_error",
]
