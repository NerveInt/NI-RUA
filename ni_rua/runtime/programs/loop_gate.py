"""Harness 侧程序循环硬门禁与审计指标（P2/D1-B，M7）。

本模块由 Harness 持有，对 `program_run` 内的嵌套物理写入施加三条不可绕过的服务端硬门禁：
1. 非 `completed` 即时锁写：单次 `program_run` 内任一已接纳物理动作返回非 `completed`
   （`stopped`/`failed`/`unknown`/`cancelled` 等）后，立即锁定该程序的物理写权限，
   强硬拒绝后续任何物理动作请求（`program_physical_write_locked`），确保后续接纳写入严格为 0。
2. 强制幂等与终态锚点绑定：嵌套物理动作必须携带唯一幂等 `action_id`，且严格绑定到
   Harness 当前最新正式 `terminal_observation_id`（拒绝过期、预测或 5Hz 中间帧锚点）。
3. 确定性数值回传与观察者审计计数：为程序侧 `kind='action'` 响应补齐纯数据字典字段
   （`status`/`observation_id`/`object_table`/`object_state_delta`/`visual_tracks`），
   并在观察者归档中记录 `program_loop_metrics`（严禁进入 Actor 上下文）。
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import threading
from typing import Any

from ...core.observation_policy import reject_privileged
from ...core.tool_output import ToolResponse

NON_COMPLETED_TERMINAL_STATUSES = frozenset({"stopped", "failed", "unknown", "cancelled"})


class ProgramPhysicalWriteLockedError(ValueError):
    """程序内前序物理动作非 `completed` 后触发的 Harness 侧硬锁写错误。"""

    def __init__(
        self,
        *,
        program_id: str,
        trigger: dict[str, Any],
        attempted_tool: str | None = None,
        attempted_action_id: str | None = None,
    ) -> None:
        self.code = "program_physical_write_locked"
        trigger_copy = deepcopy(trigger)
        trigger_status = trigger_copy.get("status")
        trigger_action_id = trigger_copy.get("action_id")
        trigger_reason = trigger_copy.get("reason")
        msg = (
            f"Physical writes for program {program_id} are locked by Harness after non-completed "
            f"action {trigger_action_id} (status={trigger_status}, reason={trigger_reason}). "
            "No further physical actions are permitted in this program_run; return control to the main actor."
        )
        self.payload = {
            "code": self.code,
            "message": msg,
            "program_id": program_id,
            "trigger_action_id": trigger_action_id,
            "trigger_status": trigger_status,
            "trigger_reason": trigger_reason,
            "failed_stage_id": trigger_copy.get("failed_stage_id"),
            "pending_stage_ids": list(trigger_copy.get("pending_stage_ids") or []),
            "attempted_tool": attempted_tool,
            "attempted_action_id": attempted_action_id,
            "incomplete_action": trigger_copy,
        }
        super().__init__(self.code)


class ProgramGateError(ValueError):
    """程序循环门禁校验失败（幂等 `action_id` 或终态观测锚点违规）。"""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        self.code = code
        self.payload = {"code": code, "message": message, **details}
        super().__init__(code)


@dataclass
class _ProgramGateState:
    write_locked: bool = False
    lock_trigger: dict[str, Any] | None = None
    action_ids: dict[str, str | None] = field(default_factory=dict)
    recorded_outcomes: set[tuple[str | None, str | None]] = field(default_factory=set)
    actions_accepted: int = 0
    actions_completed: int = 0
    actions_non_completed: int = 0
    gate_blocks_total: int = 0
    write_lock_blocks: int = 0
    anchor_blocks: int = 0
    idempotency_blocks: int = 0
    accepted_after_non_completed: int = 0


class ProgramLoopGate:
    """Harness 持有的程序循环硬门禁状态机与观察者审计计数器。"""

    def __init__(self, store: Any = None) -> None:
        self._store = store
        self._lock = threading.RLock()
        self._programs: dict[str, _ProgramGateState] = {}
        self._latest_terminal_observation_id: str | None = None
        self._non_terminal_observation_ids: set[str] = set()

    def _state(self, program_id: str) -> _ProgramGateState:
        state = self._programs.get(program_id)
        if state is None:
            state = _ProgramGateState()
            self._programs[program_id] = state
        return state

    def _emit_internal_event(self, event_type: str, payload: dict[str, Any], correlation: dict[str, Any] | None) -> None:
        if self._store is None or not hasattr(self._store, "event"):
            return
        self._store.event(event_type, deepcopy(payload), dict(correlation or {}), world_kind="internal")

    @property
    def latest_terminal_observation_id(self) -> str | None:
        with self._lock:
            return self._latest_terminal_observation_id

    def register_observation(
        self,
        observation_id: str | None,
        *,
        make_current: bool,
        world_kind: str = "observed",
    ) -> None:
        """登记正式终态观测或非终态（5Hz 过程/预测）观测。"""
        if not isinstance(observation_id, str) or not observation_id:
            return
        with self._lock:
            if make_current and world_kind == "observed":
                self._latest_terminal_observation_id = observation_id
                self._non_terminal_observation_ids.discard(observation_id)
            else:
                self._non_terminal_observation_ids.add(observation_id)

    def invalidate_terminal_observation(self) -> None:
        """在缺失终态观测时撤销当前正式终态锚点。"""
        with self._lock:
            self._latest_terminal_observation_id = None

    def reset_episode(self) -> None:
        """环境重置或切局时清空本局观测锚点集合。"""
        with self._lock:
            self._latest_terminal_observation_id = None
            self._non_terminal_observation_ids.clear()

    def is_write_locked(self, program_id: str) -> bool:
        with self._lock:
            state = self._programs.get(program_id)
            return bool(state and state.write_locked)

    def check_write_allowed(
        self,
        program_id: str,
        *,
        tool: str | None = None,
        call_id: str | None = None,
        action_id: str | None = None,
        correlation: dict[str, Any] | None = None,
    ) -> None:
        """门禁 1：若程序已因非 `completed` 终态锁写，立即强硬拒绝一切后续物理写入。"""
        with self._lock:
            state = self._state(program_id)
            if not state.write_locked:
                return
            state.gate_blocks_total += 1
            state.write_lock_blocks += 1
            err = ProgramPhysicalWriteLockedError(
                program_id=program_id,
                trigger=state.lock_trigger or {},
                attempted_tool=tool,
                attempted_action_id=action_id,
            )
        corr = {**(correlation or {}), "program_id": program_id}
        if call_id:
            corr.setdefault("tool_call_id", call_id)
        self._emit_internal_event("program.physical_write_locked", err.payload, corr)
        raise err

    def check_idempotency_and_anchor(
        self,
        program_id: str,
        *,
        action_id: str | None,
        observation_id: str | None,
        tool_call_id: str | None = None,
        expected_terminal_observation_id: str | None = None,
        expected_world_kind: str | None = None,
        require_action_id: bool = True,
        require_observation_id: bool = True,
        allow_idempotent_replay: bool = False,
        correlation: dict[str, Any] | None = None,
    ) -> None:
        """门禁 2：校验嵌套物理动作的唯一幂等 `action_id` 与最新正式 `terminal_observation_id` 锚点。"""
        corr = {**(correlation or {}), "program_id": program_id}
        if tool_call_id:
            corr.setdefault("tool_call_id", tool_call_id)
        with self._lock:
            state = self._state(program_id)
            if require_action_id and (not isinstance(action_id, str) or not action_id.strip()):
                state.gate_blocks_total += 1
                state.idempotency_blocks += 1
                err = ProgramGateError(
                    "program_action_id_required",
                    "Every nested physical action inside program_run requires a non-empty idempotent action_id.",
                    program_id=program_id,
                )
                self._emit_internal_event("program.gate_rejected", err.payload, corr)
                raise err

            if isinstance(action_id, str) and action_id:
                if action_id in state.action_ids:
                    owner_call = state.action_ids[action_id]
                    same_call = (tool_call_id is not None and owner_call == tool_call_id) or (
                        tool_call_id is None and owner_call is None and allow_idempotent_replay
                    )
                    if not same_call:
                        state.gate_blocks_total += 1
                        state.idempotency_blocks += 1
                        err = ProgramGateError(
                            "program_duplicate_action_id",
                            f"action_id {action_id!r} was already bound to an earlier call ({owner_call}) in program {program_id}; "
                            "each distinct physical step in a program loop must supply a unique idempotent action_id.",
                            program_id=program_id,
                            action_id=action_id,
                            previous_tool_call_id=owner_call,
                            tool_call_id=tool_call_id,
                        )
                        self._emit_internal_event("program.gate_rejected", err.payload, corr)
                        raise err

            if observation_id is not None or require_observation_id:
                if not isinstance(observation_id, str) or not observation_id.strip():
                    state.gate_blocks_total += 1
                    state.anchor_blocks += 1
                    err = ProgramGateError(
                        "program_non_terminal_observation_anchor",
                        "Nested physical action requires an official terminal_observation_id anchor.",
                        program_id=program_id,
                        provided_observation_id=observation_id,
                        expected_terminal_observation_id=expected_terminal_observation_id
                        or self._latest_terminal_observation_id,
                    )
                    self._emit_internal_event("program.gate_rejected", err.payload, corr)
                    raise err

                is_non_terminal = observation_id in self._non_terminal_observation_ids
                stored_world_kind = None
                if not is_non_terminal and self._store is not None and hasattr(self._store, "read"):
                    try:
                        stored_obs = self._store.read("observation", observation_id)
                        if isinstance(stored_obs, dict):
                            stored_world_kind = stored_obs.get("world_kind")
                            if stored_world_kind not in (None, "observed"):
                                is_non_terminal = True
                    except KeyError:
                        pass

                official_id = (
                    expected_terminal_observation_id
                    if expected_terminal_observation_id is not None
                    else self._latest_terminal_observation_id
                )
                if expected_world_kind not in (None, "observed"):
                    is_non_terminal = True
                if official_id is not None and official_id in self._non_terminal_observation_ids:
                    is_non_terminal = True

                if is_non_terminal:
                    state.gate_blocks_total += 1
                    state.anchor_blocks += 1
                    err = ProgramGateError(
                        "program_non_terminal_observation_anchor",
                        f"Observation {observation_id!r} is an intermediate/progress or non-observed frame, "
                        "not an official terminal_observation_id anchor.",
                        program_id=program_id,
                        provided_observation_id=observation_id,
                        provided_world_kind=stored_world_kind,
                        expected_terminal_observation_id=self._latest_terminal_observation_id,
                    )
                    self._emit_internal_event("program.gate_rejected", err.payload, corr)
                    raise err

                if official_id is None or observation_id != official_id:
                    state.gate_blocks_total += 1
                    state.anchor_blocks += 1
                    err = ProgramGateError(
                        "stale_observation",
                        f"Observation anchor {observation_id!r} does not match the latest official "
                        f"terminal_observation_id ({official_id!r}).",
                        program_id=program_id,
                        provided_observation_id=observation_id,
                        expected_terminal_observation_id=official_id,
                    )
                    self._emit_internal_event("program.gate_rejected", err.payload, corr)
                    raise err

    def record_action_accepted(
        self,
        program_id: str,
        action_id: str | None,
        *,
        tool_call_id: str | None = None,
    ) -> None:
        """在物理动作正式接纳（`action.accepted`）瞬间登记计数与 `action_id` 绑定。"""
        with self._lock:
            state = self._state(program_id)
            if state.write_locked:
                state.accepted_after_non_completed += 1
                raise ProgramPhysicalWriteLockedError(
                    program_id=program_id,
                    trigger=state.lock_trigger or {},
                    attempted_action_id=action_id,
                )
            state.actions_accepted += 1
            if isinstance(action_id, str) and action_id:
                state.action_ids.setdefault(action_id, tool_call_id)

    def record_action_outcome(
        self,
        program_id: str,
        *,
        action_id: str | None,
        status: str | None,
        reason: str | None = None,
        physics_advanced: bool | None = None,
        checkpoint_reason: str | None = None,
        checkpoint_reason_code: str | None = None,
        failed_stage_id: str | None = None,
        pending_stage_ids: list[str] | None = None,
        tool: str | None = None,
        call_id: str | None = None,
        admitted: bool = True,
        correlation: dict[str, Any] | None = None,
    ) -> bool:
        """记录单次嵌套物理动作终态；凡非 `completed` 立即触发写锁并返回 True。"""
        if not admitted and (physics_advanced is False or status in ("not_executed", "rejected")):
            return False
        if status == "rejected" and not admitted:
            return False
        outcome_status = status if isinstance(status, str) and status else "unknown"
        dedup_key = (action_id, call_id) if action_id is not None or call_id is not None else None
        engaged_now = False
        trigger_payload: dict[str, Any] | None = None
        with self._lock:
            state = self._state(program_id)
            if (dedup_key is not None and dedup_key in state.recorded_outcomes) or (
                action_id is not None and (action_id, None) in state.recorded_outcomes
            ):
                return state.write_locked
            if dedup_key is not None:
                state.recorded_outcomes.add(dedup_key)
                if action_id is not None:
                    state.recorded_outcomes.add((action_id, None))
            if isinstance(action_id, str) and action_id:
                state.action_ids.setdefault(action_id, call_id)
            if outcome_status == "completed":
                state.actions_completed += 1
                return False
            state.actions_non_completed += 1
            if not state.write_locked:
                state.write_locked = True
                state.lock_trigger = {
                    "action_id": action_id,
                    "status": outcome_status,
                    "reason": reason,
                    "checkpoint_reason": checkpoint_reason,
                    "checkpoint_reason_code": checkpoint_reason_code,
                    "failed_stage_id": failed_stage_id,
                    "pending_stage_ids": list(pending_stage_ids or []),
                    "tool": tool,
                    "call_id": call_id,
                }
                engaged_now = True
                trigger_payload = {"program_id": program_id, **deepcopy(state.lock_trigger)}
        if engaged_now and trigger_payload is not None:
            corr = {**(correlation or {}), "program_id": program_id}
            if call_id:
                corr.setdefault("tool_call_id", call_id)
            self._emit_internal_event("program.write_lock_engaged", trigger_payload, corr)
        return True

    def metrics(self, program_id: str) -> dict[str, Any]:
        """返回供 G0 审计的 `program_loop_metrics` 字典快照。"""
        with self._lock:
            state = self._programs.get(program_id)
            if state is None:
                return {
                    "program_id": program_id,
                    "actions_accepted": 0,
                    "actions_completed": 0,
                    "actions_non_completed": 0,
                    "gate_blocks_total": 0,
                    "write_lock_blocks": 0,
                    "anchor_blocks": 0,
                    "idempotency_blocks": 0,
                    "write_locked": False,
                    "lock_trigger_status": None,
                    "lock_trigger_action_id": None,
                    "accepted_after_non_completed": 0,
                }
            trigger = state.lock_trigger or {}
            return {
                "program_id": program_id,
                "actions_accepted": state.actions_accepted,
                "actions_completed": state.actions_completed,
                "actions_non_completed": state.actions_non_completed,
                "gate_blocks_total": state.gate_blocks_total,
                "write_lock_blocks": state.write_lock_blocks,
                "anchor_blocks": state.anchor_blocks,
                "idempotency_blocks": state.idempotency_blocks,
                "write_locked": state.write_locked,
                "lock_trigger_status": trigger.get("status"),
                "lock_trigger_action_id": trigger.get("action_id"),
                "accepted_after_non_completed": state.accepted_after_non_completed,
            }

    def archive_program_metrics(
        self,
        program_id: str,
        correlation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """将 `program_loop_metrics` 持久化至观察者归档（状态表 + internal 事件，严禁进 Actor 上下文）。"""
        snapshot = self.metrics(program_id)
        if self._store is not None:
            if hasattr(self._store, "set_state"):
                self._store.set_state("program_loop_metrics", program_id, deepcopy(snapshot))
            corr = {**(correlation or {}), "program_id": program_id}
            self._emit_internal_event("observer.program_loop_metrics", snapshot, corr)
        return snapshot


def attach_deterministic_action_data(
    store: Any,
    response: Any,
    *,
    observation_profile: str | None = None,
) -> Any:
    """门禁 3：为程序侧 `kind='action'` 响应补齐确定性纯数据字段，严禁解析展示文本。

    直接从结构化回执与 Store 持久化感知状态读取：
    - `status` / `action_id` / `observation_id` / `result_observation_id`
    - `object_table`（最新终态 3D 物体表）
    - `object_state_delta`（动作前后 3D 差分）
    - `visual_tracks`（若 `process_trajectory.visual_tracks` 或顶层存在）
    """
    if not isinstance(response, ToolResponse) or response.kind != "action" or not isinstance(response.data, dict):
        return response

    data = deepcopy(response.data)
    receipt = data.get("receipt") if isinstance(data.get("receipt"), dict) else {}
    request = data.get("request") if isinstance(data.get("request"), dict) else {}

    status = data.get("status")
    if not isinstance(status, str) or not status:
        rcpt_status = receipt.get("status")
        data["status"] = rcpt_status if isinstance(rcpt_status, str) and rcpt_status else "unknown"

    if not data.get("action_id"):
        aid = receipt.get("action_id") or request.get("action_id")
        if aid is not None:
            data["action_id"] = aid

    res_obs = data.get("result_observation_id") or receipt.get("result_observation_id")
    if res_obs is not None and "result_observation_id" not in data:
        data["result_observation_id"] = res_obs

    obs_id = data.get("observation_id") or data.get("current_observation_id") or res_obs
    if obs_id is not None and "observation_id" not in data:
        data["observation_id"] = obs_id

    if "visual_tracks" not in data:
        proc_traj = receipt.get("process_trajectory")
        if not isinstance(proc_traj, dict):
            proc_traj = data.get("process_trajectory")
        if isinstance(proc_traj, dict) and isinstance(proc_traj.get("visual_tracks"), dict):
            data["visual_tracks"] = deepcopy(proc_traj["visual_tracks"])

    if isinstance(obs_id, str) and obs_id and store is not None and hasattr(store, "read_state"):
        perception_rec = store.read_state("perception", obs_id)
        if isinstance(perception_rec, dict) and perception_rec.get("observation_id") in (None, obs_id):
            table = perception_rec.get("table")
            if isinstance(table, dict) and "object_table" not in data:
                if observation_profile:
                    reject_privileged(table, observation_profile)
                data["object_table"] = deepcopy(table)
            delta = perception_rec.get("delta")
            if isinstance(delta, dict) and "object_state_delta" not in data:
                if observation_profile:
                    reject_privileged(delta, observation_profile)
                data["object_state_delta"] = deepcopy(delta)

        if "object_table" not in data:
            snap = store.read_state("perception", "spatial_snapshot")
            if isinstance(snap, dict) and snap.get("observation_id") == obs_id and isinstance(snap.get("object_table"), dict):
                if observation_profile:
                    reject_privileged(snap["object_table"], observation_profile)
                data["object_table"] = deepcopy(snap["object_table"])

    updated = ToolResponse(
        response.content,
        data=data,
        kind=response.kind,
        success=response.success,
        data_projection=response.data_projection,
    )
    updated.contract_error = getattr(response, "contract_error", None)
    if hasattr(response, "captured_live"):
        updated.captured_live = response.captured_live
    return updated
