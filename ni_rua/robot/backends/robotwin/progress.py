"""Observer-only E-SPR subgoal evaluator and GiGPO semantic anchor builder for RoboTwin 2.0.

Strictly observer-only (NEVER exposed to the actor observation). Guarantees:
1. Zero-action episodes ALWAYS yield ``newly_satisfied_count == 0`` and ``native_process_score == 0.0``.
2. Tasks without verified multi-stage milestones safely fall back to
   ``total_clauses=1, initial_unsatisfied_count=1`` (0.0 partial credit on failure).
3. Pure Python 3.10+ + NumPy (Gate 0B compliant).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

MAX_OBSERVER_ANCHOR_TIMELINE_LEN = 256
ANCHOR_CELL_M = 0.20

# Multi-stage tasks whose RoboTwin env attributes expose clean actor lists/targets.
_STACK_BLOCK_TASKS = frozenset({"stack_blocks_two", "stack_blocks_three", "blocks_ranking_rgb", "blocks_ranking_size"})
_STACK_BOWL_TASKS = frozenset({"stack_bowls_two", "stack_bowls_three"})
_DUAL_OBJECT_TASKS = frozenset({"place_dual_shoes", "dual_bottles_pick_easy", "dual_bottles_pick_hard", "put_bottles_dustbin"})


def _actor_pos_xyz(actor: Any) -> np.ndarray | None:
    if actor is None:
        return None
    try:
        pose = actor.get_pose() if callable(getattr(actor, "get_pose", None)) else None
        if pose is None:
            return None
        p = getattr(pose, "p", None)
        if p is None:
            return None
        arr = np.asarray(p, dtype=np.float64).reshape(-1)
        if arr.size >= 3 and np.isfinite(arr[:3]).all():
            return arr[:3].copy()
    except Exception:
        return None
    return None


def _collect_named_actors(env: Any, candidate_names: tuple[str, ...]) -> list[tuple[str, np.ndarray]]:
    found: list[tuple[str, np.ndarray]] = []
    for attr in candidate_names:
        obj = getattr(env, attr, None)
        if obj is None:
            continue
        if isinstance(obj, (list, tuple)):
            for idx, item in enumerate(obj):
                pos = _actor_pos_xyz(item)
                if pos is not None:
                    found.append((f"{attr}_{idx}", pos))
        else:
            pos = _actor_pos_xyz(obj)
            if pos is not None:
                found.append((attr, pos))
    return found


class RoboTwinProgressTracker:
    """Tracks observer-only E-SPR subgoal clauses and GiGPO semantic anchors across an episode."""

    def __init__(self, task_name: str, *, table_z_m: float = 0.74) -> None:
        self.task_name = str(task_name or "")
        self.table_z_m = float(table_z_m)
        self._initial_actor_positions: dict[str, np.ndarray] = {}
        self._initial_clause_mask: list[bool] = [False]
        self._anchor_timeline: list[dict[str, Any]] = []

    def _evaluate_clauses(self, env: Any, *, task_success: bool) -> list[bool]:
        """Compute observer-only boolean milestone clauses for the current simulator state."""
        if env is None:
            return [bool(task_success)]

        # 1. Stacking blocks / bowls: evaluate per-object vertical stacking progress + final task_success
        if self.task_name in _STACK_BLOCK_TASKS:
            blocks = _collect_named_actors(env, ("block1", "block2", "block3", "blocks"))
            if len(blocks) >= 2:
                base_name, base_pos = blocks[0]
                clauses: list[bool] = []
                for name, pos in blocks[1:]:
                    # Elevated and horizontally aligned above first block
                    horiz = float(np.linalg.norm(pos[:2] - base_pos[:2]))
                    elevated = float(pos[2]) > (self.table_z_m + 0.045)
                    clauses.append(bool(elevated and horiz < 0.08))
                clauses.append(bool(task_success))
                return clauses

        if self.task_name in _STACK_BOWL_TASKS:
            bowls = _collect_named_actors(env, ("bowl1", "bowl2", "bowl3", "bowls"))
            if len(bowls) >= 2:
                base_name, base_pos = bowls[0]
                clauses = []
                for name, pos in bowls[1:]:
                    horiz = float(np.linalg.norm(pos[:2] - base_pos[:2]))
                    elevated = float(pos[2]) > (self.table_z_m + 0.03)
                    clauses.append(bool(elevated and horiz < 0.10))
                clauses.append(bool(task_success))
                return clauses

        if self.task_name in _DUAL_OBJECT_TASKS:
            objs = _collect_named_actors(
                env,
                ("shoe1", "shoe2", "bottle1", "bottle2", "bottle3", "bottles", "left_bottle", "right_bottle"),
            )
            if len(objs) >= 2 and self._initial_actor_positions:
                clauses = []
                for name, pos in objs:
                    p0 = self._initial_actor_positions.get(name)
                    if p0 is not None:
                        moved = float(np.linalg.norm(pos - p0)) > 0.05
                        clauses.append(bool(moved))
                if clauses:
                    clauses.append(bool(task_success))
                    return clauses

        # Safe default: single terminal clause -> 0.0 partial credit unless full success.
        return [bool(task_success)]

    def on_reset(self, env: Any, *, left_tcp_xyz: Any = None, right_tcp_xyz: Any = None, left_grip: float = 1.0, right_grip: float = 1.0) -> None:
        """Capture initial object positions and initial clause mask right after episode reset."""
        self._initial_actor_positions = {}
        if env is not None:
            actors = _collect_named_actors(
                env,
                (
                    "block1", "block2", "block3", "blocks",
                    "bowl1", "bowl2", "bowl3", "bowls",
                    "shoe1", "shoe2", "bottle1", "bottle2", "bottle3", "bottles",
                    "left_bottle", "right_bottle", "object",
                ),
            )
            for name, pos in actors:
                self._initial_actor_positions[name] = pos.copy()
        self._initial_clause_mask = self._evaluate_clauses(env, task_success=False)
        self._anchor_timeline = []
        self.record_anchor(
            step=0,
            left_tcp_xyz=left_tcp_xyz,
            right_tcp_xyz=right_tcp_xyz,
            left_grip=left_grip,
            right_grip=right_grip,
            clause_mask=self._initial_clause_mask,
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
        clause_mask: list[bool] | None = None,
        is_reset: bool = False,
    ) -> dict[str, Any]:
        """Append a compact GiGPO semantic anchor to ``observer_anchor_timeline``."""
        mask = clause_mask if clause_mask is not None else self._initial_clause_mask
        bits = "".join("1" if b else "0" for b in mask)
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
        if len(self._anchor_timeline) < MAX_OBSERVER_ANCHOR_TIMELINE_LEN:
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
        final_mask = self._evaluate_clauses(env, task_success=bool(task_success))
        init_mask = (
            list(self._initial_clause_mask)
            if len(self._initial_clause_mask) == len(final_mask)
            else [False] * len(final_mask)
        )

        total_clauses = len(final_mask)
        initial_unsatisfied_count = sum(1 for ok in init_mask if not ok)
        newly_satisfied_count = sum(1 for init_ok, fin_ok in zip(init_mask, final_mask) if (not init_ok) and fin_ok)
        all_initial_maintained = all(fin_ok for init_ok, fin_ok in zip(init_mask, final_mask) if init_ok)
        workspace_bounds_ok = bool(valid_episode)

        # Guarantee safe E-SPR fallback invariant: single-clause tasks always have >=1 initial unsatisfied clause
        if total_clauses == 0:
            total_clauses = 1
            initial_unsatisfied_count = 1
            newly_satisfied_count = 1 if task_success else 0
            all_initial_maintained = True

        if task_success:
            native_process_score = 100.0
        elif (
            initial_unsatisfied_count >= 2
            and newly_satisfied_count > 0
            and all_initial_maintained
            and workspace_bounds_ok
        ):
            native_process_score = round(100.0 * newly_satisfied_count / initial_unsatisfied_count, 4)
        else:
            native_process_score = 0.0

        if not self._anchor_timeline or int(self._anchor_timeline[-1]["step"]) != int(step):
            self.record_anchor(
                step=step,
                left_tcp_xyz=left_tcp_xyz,
                right_tcp_xyz=right_tcp_xyz,
                left_grip=left_grip,
                right_grip=right_grip,
                clause_mask=final_mask,
                is_reset=(int(step) == 0),
            )

        return {
            "subgoal_summary": {
                "total_clauses": int(total_clauses),
                "initial_unsatisfied_count": int(initial_unsatisfied_count),
                "newly_satisfied_count": int(newly_satisfied_count),
                "all_initial_maintained": bool(all_initial_maintained),
                "workspace_bounds_ok": bool(workspace_bounds_ok),
            },
            "native_process_score": float(native_process_score),
            "observer_anchor_timeline": list(self._anchor_timeline),
        }


__all__ = [
    "MAX_OBSERVER_ANCHOR_TIMELINE_LEN",
    "RoboTwinProgressTracker",
]
