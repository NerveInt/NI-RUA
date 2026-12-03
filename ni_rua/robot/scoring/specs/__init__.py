"""Environment-specific verbatim outcome decomposition specifications (observer-only)."""
from __future__ import annotations

from .robotwin import (
    ARTICULATION_TASKS,
    COMPOSITIONAL_MULTI_GOAL_TASKS,
    STATE_PREREQUISITE_BASKET_TASKS,
    get_robotwin_task_outcome_spec,
)

__all__ = [
    "ARTICULATION_TASKS",
    "COMPOSITIONAL_MULTI_GOAL_TASKS",
    "STATE_PREREQUISITE_BASKET_TASKS",
    "get_robotwin_task_outcome_spec",
]
