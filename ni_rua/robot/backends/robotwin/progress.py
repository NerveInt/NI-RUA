"""Observer-only E-SPR subgoal evaluator and GiGPO semantic anchor builder for RoboTwin 2.0.

Thin wrapper delegating all E-SPR outcome decomposition to the standalone
cross-environment ``ni_rua.robot.scoring`` module (strictly observer-only —
NEVER exposed to actor observations).

Pure Python 3.10+ stdlib + NumPy (Gate 0B compliant).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...scoring import OutcomeDecompositionScorer, OutcomeScoreReport
from ...scoring.specs.robotwin import get_robotwin_task_outcome_spec

MAX_OBSERVER_ANCHOR_TIMELINE_LEN = 256
ANCHOR_CELL_M = 0.20


class RoboTwinProgressTracker:
    """Tracks observer-only E-SPR outcome clauses and GiGPO semantic anchors across an episode."""

    def __init__(
        self,
        task_name: str,
        *,
        table_z_m: float = 0.74,
        enable_articulation_progress: bool | None = None,
    ) -> None:
        self.task_name = str(task_name or "")
        self.table_z_m = float(table_z_m)
        self._enable_articulation_progress = enable_articulation_progress
        self._scorer = OutcomeDecompositionScorer(
            get_robotwin_task_outcome_spec(self.task_name),
            enable_articulation_progress=enable_articulation_progress,
        )
        self._last_clause_bits: str = "0"
        self._anchor_timeline: list[dict[str, Any]] = []

    @property
    def scorer(self) -> OutcomeDecompositionScorer:
        return self._scorer

    def on_reset(
        self,
        env: Any,
        *,
        left_tcp_xyz: Any = None,
        right_tcp_xyz: Any = None,
        left_grip: float = 1.0,
        right_grip: float = 1.0,
    ) -> None:
        """Bind dynamic task spec (e.g. ``bottle_num`` / ``bread`` count), freeze reset state, and record anchor 0."""
        spec = get_robotwin_task_outcome_spec(self.task_name, env=env)
        self._scorer = OutcomeDecompositionScorer(
            spec,
            enable_articulation_progress=self._enable_articulation_progress,
        )
        self._scorer.on_reset(env)
        init_mask = list(self._scorer.initial_clause_mask)
        self._last_clause_bits = "".join("1" if b else "0" for b in init_mask)
        self._anchor_timeline = []
        self.record_anchor(
            step=0,
            left_tcp_xyz=left_tcp_xyz,
            right_tcp_xyz=right_tcp_xyz,
            left_grip=left_grip,
            right_grip=right_grip,
            clause_mask=init_mask,
            is_reset=True,
        )

    def _quantize_zone(self, xyz: Any) -> str:
        if xyz is None:
            return "none"
        try:
            arr = np.asarray(xyz, dtype=np.float64).reshape(-1)
            if arr.size < 3 or not np.isfinite(arr[:3]).all():
                return "none"
            ix = int(math.floor(float(arr[0]) / ANCHOR_CELL_M))
            iy = int(math.floor(float(arr[1]) / ANCHOR_CELL_M))
            iz = int(math.floor((float(arr[2]) - self.table_z_m) / ANCHOR_CELL_M))
            return f"z20:{ix},{iy},{iz}"
        except Exception:
            return "none"

    def record_anchor(
        self,
        *,
        step: int,
        left_tcp_xyz: Any = None,
        right_tcp_xyz: Any = None,
        left_grip: float = 1.0,
        right_grip: float = 1.0,
        env: Any = None,
        clause_mask: list[bool] | None = None,
        clause_bits: str | None = None,
        is_reset: bool = False,
        replace_same_step: bool = False,
    ) -> dict[str, Any]:
        """Append (or update in-place on same step) a compact GiGPO semantic anchor."""
        if clause_bits is not None:
            bits = str(clause_bits)
        elif clause_mask is not None:
            bits = "".join("1" if b else "0" for b in clause_mask)
        elif env is not None:
            bits = self._scorer.current_clause_bits(env)
        else:
            bits = self._last_clause_bits
        self._last_clause_bits = bits
        l_zone = self._quantize_zone(left_tcp_xyz)
        r_zone = self._quantize_zone(right_tcp_xyz)
        lg_bin = "closed" if float(left_grip) < 0.35 else "open"
        rg_bin = "closed" if float(right_grip) < 0.35 else "open"
        anchor_key = f"L:{l_zone}:{lg_bin}|R:{r_zone}:{rg_bin}|M:{bits}"
        entry = {
            "step": int(step),
            "is_reset": bool(is_reset),
            "anchor": anchor_key,
            "left_zone": l_zone,
            "right_zone": r_zone,
            "left_gripper_state": lg_bin,
            "right_gripper_state": rg_bin,
            "clause_bits": bits,
        }
        if replace_same_step and self._anchor_timeline and int(self._anchor_timeline[-1]["step"]) == int(step):
            self._anchor_timeline[-1] = entry
        elif len(self._anchor_timeline) < MAX_OBSERVER_ANCHOR_TIMELINE_LEN:
            self._anchor_timeline.append(entry)
        else:
            self._anchor_timeline[-1] = entry
        return entry

    def evaluate(
        self,
        env: Any,
        *,
        task_success: bool,
        valid_episode: bool = True,
        step: int = 0,
        left_tcp_xyz: Any = None,
        right_tcp_xyz: Any = None,
        left_grip: float = 1.0,
        right_grip: float = 1.0,
    ) -> dict[str, Any]:
        """Compute canonical E-SPR ``subgoal_summary``, ``native_process_score``, and GiGPO timeline."""
        report: OutcomeScoreReport = self._scorer.evaluate(
            env,
            task_success=bool(task_success),
            valid_episode=bool(valid_episode),
        )
        self.record_anchor(
            step=step,
            left_tcp_xyz=left_tcp_xyz,
            right_tcp_xyz=right_tcp_xyz,
            left_grip=left_grip,
            right_grip=right_grip,
            clause_bits=report.clause_bits,
            is_reset=(int(step) == 0),
            replace_same_step=True,
        )
        return {
            "subgoal_summary": report.to_subgoal_summary(),
            "native_process_score": float(report.native_process_score),
            "observer_anchor_timeline": list(self._anchor_timeline),
        }


__all__ = [
    "MAX_OBSERVER_ANCHOR_TIMELINE_LEN",
    "RoboTwinProgressTracker",
]
