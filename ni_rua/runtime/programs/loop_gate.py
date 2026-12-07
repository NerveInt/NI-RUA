"""Harness 侧程序循环两级门禁与审计指标（P2/D1-B，M7）。

本模块由 Harness 唯一持有，对 `program_run` 内的嵌套物理写入施加三条服务端门禁：
1. 两级非 `completed` 写门禁（单一真相源复用 `execution_unconfirmed`）：
   - `hard_locked`（危险/未确认态，本 `program_run` 内永久不可解锁）：
     `execution_unconfirmed(receipt)` 为真（`unknown`/`status_unknown`/`execution_uncertain=True`/
     `stop_confirmed=False`/`stop_confirmation.confirmed=False`），或物理已推进但缺正式
     `result_observation_id`，或 `Harness.accepting is False`。`robot_observe` 重拍与
     `allow_after_failure=True` 均严禁解锁，一律拒绝并抛出 `program_physical_write_locked`。
   - `recovery_latched`（已确认停稳的 `stopped`/`failed`/`cancelled` 且已发布正式终态观测）：
     默认拒绝盲续（`program_blind_continuation_blocked`），但允许两种显式可控恢复（均绝不碰
     `hard_locked`）：(a) 经 `observation_grounds_current_world` 锚定当前最新终态的
     `robot_observe` 调用 `acknowledge_grounded_observation` 解锁；(b) 显式携带
     `allow_after_failure=True`（或 `client.acknowledge_failure()`）且通过门禁 2 放行。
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
from ...core.presentation.feedback_delivery import execution_unconfirmed
from ...core.tool_output import ToolResponse

NON_COMPLETED_TERMINAL_STATUSES = frozenset({"stopped", "failed", "unknown", "cancelled"})


class ProgramPhysicalWriteLockedError(ValueError):
    """程序内触发未确认/危险态后由 Harness 永久锁写抛出的错误（不可在程序内解锁）。"""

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
            f"Physical writes for program {program_id} are hard-locked by Harness after unconfirmed/unsafe "
            f"action {trigger_action_id} (status={trigger_status}, reason={trigger_reason}). "
            "Neither robot_observe nor allow_after_failure can unlock this gate; return control to the main actor."
        )
        self.payload = {
            "code": self.code,
            "message": msg,
            "program_id": program_id,
            "lock_level": "hard",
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


class ProgramBlindContinuationBlockedError(ValueError):
    """已确认停稳的非 `completed` 动作后未经重新观测或显式确认即盲续物理动作时抛出的错误。"""

    def __init__(
        self,
        *,
        program_id: str,
        trigger: dict[str, Any],
        attempted_tool: str | None = None,
        attempted_action_id: str | None = None,
    ) -> None:
        self.code = "program_blind_continuation_blocked"
        trigger_copy = deepcopy(trigger)
        trigger_status = trigger_copy.get("status")
        trigger_action_id = trigger_copy.get("action_id")
        trigger_reason = trigger_copy.get("reason")
        msg = (
            f"Previous physical action ({trigger_action_id}) ended incomplete "
            f"(status={trigger_status}, reason={trigger_reason}, "
            f"failed_stage_id={trigger_copy.get('failed_stage_id')}, "
            f"pending_stage_ids={list(trigger_copy.get('pending_stage_ids') or [])}). "
            "Call robot_observe to ground on the current world state or pass allow_after_failure=True."
        )
        self.payload = {
            "code": self.code,
            "message": msg,
            "program_id": program_id,
            "lock_level": "recovery_latched",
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
    on_incomplete_action: str = "block"
    hard_locked: bool = False
    recovery_latched: bool = False
    lock_trigger: dict[str, Any] | None = None
    latched_meta: dict[str, Any] | None = None
    authorized_recovery_calls: dict[str, bool] = field(default_factory=dict)
    action_ids: dict[str, str | None] = field(default_factory=dict)
    recorded_outcomes: set[tuple[str | None, str | None]] = field(default_factory=set)
    actions_accepted: int = 0
    actions_completed: int = 0
    actions_non_completed: int = 0
    gate_blocks_total: int = 0
    write_lock_blocks: int = 0
    hard_lock_blocks: int = 0
    recovery_unlocks_by_observe: int = 0
    recovery_unlocks_by_ack: int = 0
    anchor_blocks: int = 0
    idempotency_blocks: int = 0
    accepted_after_non_completed: int = 0


class ProgramLoopGate:
    """Harness 持有的程序循环两级门禁状态机与观察者审计计数器。"""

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

    def configure_program(self, program_id: str, *, on_incomplete_action: str = "block") -> None:
        """为程序登记启动期策略（仅影响软锁存 `recovery_latched`，绝不影响 `hard_locked`）。"""
        policy = on_incomplete_action if on_incomplete_action in ("block", "allow") else "block"
        with self._lock:
            self._state(program_id).on_incomplete_action = policy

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

    def is_hard_locked(self, program_id: str) -> bool:
        with self._lock:
            state = self._programs.get(program_id)
            return bool(state and state.hard_locked)

    def is_recovery_latched(self, program_id: str) -> bool:
        with self._lock:
            state = self._programs.get(program_id)
            return bool(state and state.recovery_latched)

    def is_write_locked(self, program_id: str) -> bool:
        with self._lock:
            state = self._programs.get(program_id)
            return bool(state and (state.hard_locked or state.recovery_latched))

    def latched_incomplete(self, program_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._programs.get(program_id)
            if state is None or not (state.hard_locked or state.recovery_latched) or not state.lock_trigger:
                return None
            return deepcopy(state.lock_trigger)

    def latched_meta(self, program_id: str) -> dict[str, Any] | None:
        with self._lock:
            state = self._programs.get(program_id)
            if state is None or not (state.hard_locked or state.recovery_latched) or not state.latched_meta:
                return None
            return deepcopy(state.latched_meta)

    def authorize_recovery_call(self, program_id: str, *, call_id: str, via_ack: bool = True) -> None:
        """为已通过前置门禁的显式恢复调用登记单次 `call_id` 放行令牌（绝不放行 `hard_locked`）。"""
        with self._lock:
            state = self._state(program_id)
            if state.hard_locked:
                state.gate_blocks_total += 1
                state.write_lock_blocks += 1
                state.hard_lock_blocks += 1
                raise ProgramPhysicalWriteLockedError(
                    program_id=program_id,
                    trigger=state.lock_trigger or {},
                )
            if state.recovery_latched and call_id:
                state.authorized_recovery_calls[call_id] = bool(via_ack)

    def revoke_recovery_call(self, program_id: str, *, call_id: str | None) -> None:
        """清理未消费的单次恢复放行令牌，防止被拒绝的调用污染后续请求。"""
        if not call_id:
            return
        with self._lock:
            state = self._programs.get(program_id)
            if state is not None:
                state.authorized_recovery_calls.pop(call_id, None)

    def consume_recovery_authorization(
        self,
        program_id: str,
        *,
        call_id: str | None,
        correlation: dict[str, Any] | None = None,
    ) -> bool:
        """消费已登记的显式恢复放行令牌并解除 `recovery_latched`（绝不触碰 `hard_locked`）。"""
        if not call_id:
            return False
        event_payload = None
        with self._lock:
            state = self._programs.get(program_id)
            if state is None or state.hard_locked:
                return False
            via_ack = state.authorized_recovery_calls.pop(call_id, None)
            if via_ack is None or not state.recovery_latched:
                return False
            trigger = deepcopy(state.lock_trigger or {})
            state.recovery_latched = False
            state.lock_trigger = None
            state.latched_meta = None
            if via_ack:
                state.recovery_unlocks_by_ack += 1
            event_payload = {
                "program_id": program_id,
                "via": "allow_after_failure" if via_ack else "on_incomplete_action_allow",
                "call_id": call_id,
                "trigger_action_id": trigger.get("action_id"),
                "trigger_status": trigger.get("status"),
            }
        corr = {**(correlation or {}), "program_id": program_id}
        corr.setdefault("tool_call_id", call_id)
        self._emit_internal_event("program.recovery_unlocked", event_payload, corr)
        return True

    def acknowledge_grounded_observation(
        self,
        program_id: str,
        observation_id: str | None,
        *,
        correlation: dict[str, Any] | None = None,
    ) -> bool:
        """在 `robot_observe` 经 `observation_grounds_current_world` 锚定最新终态后解除 `recovery_latched`。"""
        if not isinstance(observation_id, str) or not observation_id:
            return False
        event_payload = None
        with self._lock:
            state = self._programs.get(program_id)
            if state is None or state.hard_locked or not state.recovery_latched:
                return False
            if observation_id in self._non_terminal_observation_ids:
                return False
            if self._store is not None and hasattr(self._store, "read"):
                try:
                    stored_obs = self._store.read("observation", observation_id)
                    if isinstance(stored_obs, dict) and stored_obs.get("world_kind") not in (None, "observed"):
                        return False
                except KeyError:
                    pass
            if (
                self._latest_terminal_observation_id is not None
                and observation_id != self._latest_terminal_observation_id
            ):
                return False
            trigger = deepcopy(state.lock_trigger or {})
            state.recovery_latched = False
            state.lock_trigger = None
            state.latched_meta = None
            state.authorized_recovery_calls.clear()
            state.recovery_unlocks_by_observe += 1
            event_payload = {
                "program_id": program_id,
                "via": "robot_observe",
                "observation_id": observation_id,
                "trigger_action_id": trigger.get("action_id"),
                "trigger_status": trigger.get("status"),
            }
        corr = {**(correlation or {}), "program_id": program_id}
        self._emit_internal_event("program.recovery_unlocked", event_payload, corr)
        return True

    def check_write_allowed(
        self,
        program_id: str,
        *,
        tool: str | None = None,
        call_id: str | None = None,
        action_id: str | None = None,
        allow_after_failure: bool = False,
        on_incomplete_action: str | None = None,
        correlation: dict[str, Any] | None = None,
    ) -> None:
        """门禁 1：永久拦截 `hard_locked`；对 `recovery_latched` 拦截盲续，放行已授权显式恢复。"""
        err: ProgramPhysicalWriteLockedError | ProgramBlindContinuationBlockedError | None = None
        event_name: str | None = None
        with self._lock:
            state = self._state(program_id)
            if state.hard_locked:
                state.gate_blocks_total += 1
                state.write_lock_blocks += 1
                state.hard_lock_blocks += 1
                err = ProgramPhysicalWriteLockedError(
                    program_id=program_id,
                    trigger=state.lock_trigger or {},
                    attempted_tool=tool,
                    attempted_action_id=action_id,
                )
                event_name = "program.physical_write_locked"
            elif state.recovery_latched:
                policy = on_incomplete_action or state.on_incomplete_action
                authorized = (
                    bool(allow_after_failure)
                    or policy == "allow"
                    or (call_id is not None and call_id in state.authorized_recovery_calls)
                )
                if not authorized:
                    state.gate_blocks_total += 1
                    state.write_lock_blocks += 1
                    err = ProgramBlindContinuationBlockedError(
                        program_id=program_id,
                        trigger=state.lock_trigger or {},
                        attempted_tool=tool,
                        attempted_action_id=action_id,
                    )
                    event_name = "program.blind_continuation_blocked"
        if err is not None and event_name is not None:
            corr = {**(correlation or {}), "program_id": program_id}
            if call_id:
                corr.setdefault("tool_call_id", call_id)
            self._emit_internal_event(event_name, err.payload, corr)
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
        correlation: dict[str, Any] | None = None,
    ) -> None:
        """在物理动作正式接纳（`action.accepted`）瞬间登记计数、消费恢复授权并绑定 `action_id`。"""
        unlocked_payload = None
        with self._lock:
            state = self._state(program_id)
            if state.hard_locked:
                state.accepted_after_non_completed += 1
                raise ProgramPhysicalWriteLockedError(
                    program_id=program_id,
                    trigger=state.lock_trigger or {},
                    attempted_action_id=action_id,
                )
            if state.recovery_latched:
                via_ack = state.authorized_recovery_calls.pop(tool_call_id, None) if tool_call_id else None
                if via_ack is None and state.on_incomplete_action != "allow":
                    state.accepted_after_non_completed += 1
                    raise ProgramBlindContinuationBlockedError(
                        program_id=program_id,
                        trigger=state.lock_trigger or {},
                        attempted_action_id=action_id,
                    )
                trigger = deepcopy(state.lock_trigger or {})
                state.recovery_latched = False
                state.lock_trigger = None
                state.latched_meta = None
                if via_ack:
                    state.recovery_unlocks_by_ack += 1
                unlocked_payload = {
                    "program_id": program_id,
                    "via": "allow_after_failure" if via_ack else "on_incomplete_action_allow",
                    "call_id": tool_call_id,
                    "action_id": action_id,
                    "trigger_action_id": trigger.get("action_id"),
                    "trigger_status": trigger.get("status"),
                }
            state.actions_accepted += 1
            if isinstance(action_id, str) and action_id:
                state.action_ids.setdefault(action_id, tool_call_id)
        if unlocked_payload is not None:
            corr = {**(correlation or {}), "program_id": program_id}
            if tool_call_id:
                corr.setdefault("tool_call_id", tool_call_id)
            self._emit_internal_event("program.recovery_unlocked", unlocked_payload, corr)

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
        receipt: dict[str, Any] | None = None,
        result_observation_id: str | None = None,
        stop_confirmed: bool | None = None,
        execution_uncertain: bool | None = None,
        harness_accepting: bool | None = None,
        require_terminal_observation: bool = False,
        correlation: dict[str, Any] | None = None,
    ) -> bool:
        """记录单次嵌套物理动作终态，按 `execution_unconfirmed` 精确分类 `hard_locked` 与 `recovery_latched`。"""
        if not admitted and (physics_advanced is False or status in ("not_executed", "rejected")):
            return False
        if status == "rejected" and not admitted:
            return False
        outcome_status = status if isinstance(status, str) and status else "unknown"
        receipt_doc = dict(receipt) if isinstance(receipt, dict) else {}
        raw_rcpt_status = receipt_doc.get("status")
        if (
            not isinstance(raw_rcpt_status, str)
            or not raw_rcpt_status.strip()
            or outcome_status in ("unknown", "status_unknown")
        ):
            if raw_rcpt_status not in ("unknown", "status_unknown"):
                receipt_doc["status"] = outcome_status
        if stop_confirmed is not None:
            receipt_doc["stop_confirmed"] = stop_confirmed
        if execution_uncertain is not None:
            receipt_doc["execution_uncertain"] = execution_uncertain
        res_obs = result_observation_id
        if res_obs is None and isinstance(receipt, dict):
            raw_res = receipt.get("result_observation_id")
            if isinstance(raw_res, str) and raw_res:
                res_obs = raw_res
        has_terminal_obs = isinstance(res_obs, str) and bool(res_obs)
        explicitly_missing_obs = (
            isinstance(receipt, dict)
            and (
                ("result_observation_id" in receipt and not has_terminal_obs)
                or bool(receipt.get("observation_unavailable_reason"))
            )
        )
        missing_terminal_obs = (
            physics_advanced is not False
            and not has_terminal_obs
            and (require_terminal_observation or explicitly_missing_obs)
        )
        unconfirmed = execution_unconfirmed(receipt_doc)
        is_hard_lock = unconfirmed or missing_terminal_obs or (harness_accepting is False)

        dedup_key = (action_id, call_id) if action_id is not None or call_id is not None else None
        engaged_event: tuple[str, dict[str, Any]] | None = None
        with self._lock:
            state = self._state(program_id)
            if (dedup_key is not None and dedup_key in state.recorded_outcomes) or (
                action_id is not None and (action_id, None) in state.recorded_outcomes
            ):
                return state.hard_locked or state.recovery_latched
            if dedup_key is not None:
                state.recorded_outcomes.add(dedup_key)
                if action_id is not None:
                    state.recorded_outcomes.add((action_id, None))
            if isinstance(action_id, str) and action_id:
                state.action_ids.setdefault(action_id, call_id)
            if outcome_status == "completed" and not is_hard_lock:
                state.actions_completed += 1
                return state.hard_locked or state.recovery_latched
            state.actions_non_completed += 1
            trigger = {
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
            if is_hard_lock:
                if not state.hard_locked:
                    state.hard_locked = True
                    state.recovery_latched = False
                    state.authorized_recovery_calls.clear()
                    state.lock_trigger = trigger
                    state.latched_meta = {
                        "result_observation_id": res_obs if has_terminal_obs else None,
                        "stop_confirmed": False,
                    }
                    engaged_event = (
                        "program.write_lock_engaged",
                        {"program_id": program_id, "lock_level": "hard", **deepcopy(trigger)},
                    )
            elif not state.hard_locked and state.on_incomplete_action == "block":
                state.recovery_latched = True
                state.lock_trigger = trigger
                state.latched_meta = {
                    "result_observation_id": res_obs if has_terminal_obs else None,
                    "stop_confirmed": True,
                }
                engaged_event = (
                    "program.recovery_latch_engaged",
                    {"program_id": program_id, "lock_level": "recovery_latched", **deepcopy(trigger)},
                )
            locked_now = state.hard_locked or state.recovery_latched
        if engaged_event is not None:
            corr = {**(correlation or {}), "program_id": program_id}
            if call_id:
                corr.setdefault("tool_call_id", call_id)
            self._emit_internal_event(engaged_event[0], engaged_event[1], corr)
        return locked_now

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
                    "hard_lock_blocks": 0,
                    "recovery_unlocks_by_observe": 0,
                    "recovery_unlocks_by_ack": 0,
                    "anchor_blocks": 0,
                    "idempotency_blocks": 0,
                    "write_locked": False,
                    "hard_locked": False,
                    "recovery_latched": False,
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
                "hard_lock_blocks": state.hard_lock_blocks,
                "recovery_unlocks_by_observe": state.recovery_unlocks_by_observe,
                "recovery_unlocks_by_ack": state.recovery_unlocks_by_ack,
                "anchor_blocks": state.anchor_blocks,
                "idempotency_blocks": state.idempotency_blocks,
                "write_locked": state.hard_locked or state.recovery_latched,
                "hard_locked": state.hard_locked,
                "recovery_latched": state.recovery_latched,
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
