"""Detect sustained following error for one kinematic chain without issuing robot commands.

Supports arbitrary ``N``-DoF chains via ``ChainLayout`` or explicit ``dof`` (eliminating hardcoded ``dof == 6``).
"""
from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{name} must be a finite real number") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def _joints(values: Any, name: str, expected_dof: int | None = None) -> list[float]:
    try:
        n = len(values)
        if n < 1 or (expected_dof is not None and n != expected_dof):
            msg_dof = f"exactly {expected_dof}" if expected_dof is not None else "at least one"
            raise ValueError(f"{name} must contain {msg_dof} arm joints")
        result = [_finite_real(value, name) for value in values]
    except TypeError as error:
        msg_dof = f"exactly {expected_dof}" if expected_dof is not None else "finite"
        raise ValueError(f"{name} must contain {msg_dof} arm joints") from error
    if expected_dof is not None and len(result) != expected_dof:
        raise ValueError(f"{name} must contain exactly {expected_dof} arm joints")
    return result


class TrackingGuard:
    """Observe one measured sample after each native row for an ``N``-DoF kinematic chain."""

    def __init__(
        self,
        threshold_rad: float = 0.5,
        consecutive_steps: int = 5,
        *,
        dof: int | None = None,
        layout: Any = None,
    ) -> None:
        self.threshold_rad = _finite_real(threshold_rad, "threshold_rad")
        if self.threshold_rad <= 0:
            raise ValueError("threshold_rad must be positive")
        if (
            isinstance(consecutive_steps, bool)
            or not isinstance(consecutive_steps, Integral)
            or consecutive_steps < 1
        ):
            raise ValueError("consecutive_steps must be a positive integer")
        resolved_dof = int(layout.dof) if layout is not None and hasattr(layout, "dof") else dof
        if resolved_dof is not None and (isinstance(resolved_dof, bool) or not isinstance(resolved_dof, Integral) or int(resolved_dof) < 1):
            raise ValueError("dof must be a positive integer")
        self.dof: int | None = int(resolved_dof) if resolved_dof is not None else None
        self.layout = layout
        self.consecutive_steps = int(consecutive_steps)
        self._streak = 0

    def observe(self, command: Any, measured: Any) -> dict[str, Any] | None:
        commanded = _joints(command, "command", self.dof)
        actual = _joints(measured, "measured", self.dof if self.dof is not None else len(commanded))
        if len(commanded) != len(actual):
            raise ValueError("command and measured joint dimensions must match")
        residuals = [abs(goal - value) for goal, value in zip(commanded, actual)]
        if not all(math.isfinite(value) for value in residuals):
            raise ValueError("joint residual must be finite")
        joint_index = max(range(len(residuals)), key=residuals.__getitem__)
        error = residuals[joint_index]
        self._streak = self._streak + 1 if error > self.threshold_rad else 0
        if self._streak < self.consecutive_steps:
            return None
        return {
            "max_joint_error_rad": error,
            "threshold_rad": self.threshold_rad,
            "consecutive_steps": self._streak,
            "joint_index": joint_index,
            "commanded_q_rad": commanded,
            "measured_q_rad": actual,
        }
