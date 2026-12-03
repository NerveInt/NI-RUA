"""Environment-specific verbatim outcome decomposition specifications (observer-only)."""
from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ARTICULATION_TASKS": (".robotwin", "ARTICULATION_TASKS"),
    "COMPOSITIONAL_MULTI_GOAL_TASKS": (".robotwin", "COMPOSITIONAL_MULTI_GOAL_TASKS"),
    "MALFORMED_BDDL_NOTE": (".libero", "MALFORMED_BDDL_NOTE"),
    "STATE_PREREQUISITE_BASKET_TASKS": (".robotwin", "STATE_PREREQUISITE_BASKET_TASKS"),
    "extract_bddl_clauses": (".libero", "extract_bddl_clauses"),
    "get_libero_task_outcome_spec": (".libero", "get_libero_task_outcome_spec"),
    "get_robotwin_task_outcome_spec": (".robotwin", "get_robotwin_task_outcome_spec"),
    "unwrap_libero_domain": (".libero", "unwrap_libero_domain"),
}

__all__ = [
    "ARTICULATION_TASKS",
    "COMPOSITIONAL_MULTI_GOAL_TASKS",
    "MALFORMED_BDDL_NOTE",
    "STATE_PREREQUISITE_BASKET_TASKS",
    "extract_bddl_clauses",
    "get_libero_task_outcome_spec",
    "get_robotwin_task_outcome_spec",
    "unwrap_libero_domain",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    rel_mod, attr = target
    mod = import_module(rel_mod, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
