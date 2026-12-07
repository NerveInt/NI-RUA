"""Backend-neutral JSONL worker protocol with cancellation and optional operator preemption.

All motion-producing adapter operations run sequentially on the caller thread;
only ``cancel`` and explicitly declared ``preemptive_operator_commands`` run off
the main execution queue so safety holds/status reads never wait behind an
in-flight physical trajectory. Owner stdin EOF is a process-exit boundary, never
an action retry.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
import json
import math
import os
import queue
import re
import sys
import threading
import time
import traceback
from typing import Any
import uuid

from ...core.tool_errors import (
    INFRASTRUCTURE_DOMAIN_CODES,
    INFRASTRUCTURE_TYPE_NAMES,
    INTERNAL_BUG_TYPES,
    ToolInputError,
    extract_domain_code,
)
from ..motion.stage_boundary_gate import StageBoundaryRequest, StageBoundaryResponse

WIRE_PREFIX = "NI_RUA_JSON "
BOUNDARY_GATE_REQUEST_FIELD = "boundary_gate_request"
BOUNDARY_GATE_REPLY_OP = "boundary_gate_reply"
VISUAL_GUARD_SNAPSHOT_OP = "visual_guard_snapshot"
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORKER_INTERNAL_BUG_TYPES: tuple[type[BaseException], ...] = (*INTERNAL_BUG_TYPES, KeyError)


class WorkerVisualSnapshotStore:
    """Worker 侧线程安全只读视觉快照缓存（供 ``visual_guard_source`` 零阻塞读取）。"""

    def __init__(self, *, max_samples_per_target: int = 64) -> None:
        self._lock = threading.Lock()
        self._max_samples = max(1, int(max_samples_per_target))
        self._samples: dict[str, deque[tuple[int, dict[str, Any]]]] = {}
        self._cursors: dict[str, int] = {}
        self._seq: int = 0
        self._effective_hz: float | None = None
        self._active_action_id: str | None = None
        self._closed_action_ids: deque[str] = deque(maxlen=256)
        self._closed_action_set: set[str] = set()

    def _clear_locked(self) -> None:
        self._samples.clear()
        self._cursors.clear()
        self._effective_hz = None

    def _mark_closed_locked(self, action_id: str | None) -> None:
        if not action_id or action_id in self._closed_action_set:
            return
        if len(self._closed_action_ids) == self._closed_action_ids.maxlen:
            evicted = self._closed_action_ids.popleft()
            self._closed_action_set.discard(evicted)
        self._closed_action_ids.append(action_id)
        self._closed_action_set.add(action_id)

    def begin_execute(self, action_id: str | None = None) -> None:
        """进入新一轮动作执行：清理跨动作遗留样本与游标，仅保留已归属当前 ``action_id`` 的预达样本。"""
        aid = action_id.strip() if isinstance(action_id, str) and action_id.strip() else None
        with self._lock:
            if self._active_action_id is not None and self._active_action_id != aid:
                self._mark_closed_locked(self._active_action_id)
            self._active_action_id = aid
            if aid is not None:
                if aid in self._closed_action_set:
                    self._closed_action_set.discard(aid)
                    self._closed_action_ids = deque(
                        (x for x in self._closed_action_ids if x != aid),
                        maxlen=self._closed_action_ids.maxlen,
                    )
                kept: dict[str, deque[tuple[int, dict[str, Any]]]] = {}
                for tid, buf in self._samples.items():
                    matched = [(seq, s) for seq, s in buf if s.get("action_id") == aid]
                    if matched:
                        kept[tid] = deque(matched, maxlen=self._max_samples)
                self._samples = kept
                self._cursors.clear()
                if not kept:
                    self._effective_hz = None

    def end_execute(self) -> None:
        """结束当前动作执行：清空缓冲与游标，并封存已结束的 ``action_id`` 以丢弃在途迟到帧。"""
        with self._lock:
            self._mark_closed_locked(self._active_action_id)
            self._active_action_id = None
            self._clear_locked()

    def reset(self) -> None:
        """环境重置时清空全部视觉快照缓冲与游标，防止跨回合污染。"""
        with self._lock:
            self._mark_closed_locked(self._active_action_id)
            self._active_action_id = None
            self._clear_locked()

    def ingest(self, payload: Mapping[str, Any]) -> None:
        """从 Host 推送的只读快照消息更新本地目标追踪队列（严格按 ``action_id`` 隔离过期与迟到帧）。"""
        if not isinstance(payload, Mapping):
            return
        raw_aid = payload.get("action_id")
        payload_aid = raw_aid.strip() if isinstance(raw_aid, str) and raw_aid.strip() else None
        raw_hz = payload.get("effective_hz")
        hz_val = (
            float(raw_hz)
            if isinstance(raw_hz, (int, float)) and not isinstance(raw_hz, bool) and math.isfinite(float(raw_hz)) and float(raw_hz) >= 0.0
            else None
        )
        items: list[Mapping[str, Any]] = []
        raw_samples = payload.get("samples")
        if isinstance(raw_samples, Sequence) and not isinstance(raw_samples, (str, bytes)):
            items.extend(item for item in raw_samples if isinstance(item, Mapping))
        raw_targets = payload.get("targets")
        if isinstance(raw_targets, Mapping):
            for tid, item in raw_targets.items():
                if isinstance(item, Mapping):
                    items.append({"target_id": str(tid), **dict(item)})
        if not items and (payload.get("target_id") or payload.get("track_id")):
            items.append(payload)

        with self._lock:
            if payload_aid is not None and payload_aid in self._closed_action_set:
                return
            if self._active_action_id is not None and payload_aid != self._active_action_id:
                return
            if hz_val is not None:
                self._effective_hz = hz_val
            for item in items:
                raw_tid = item.get("target_id", item.get("track_id"))
                if not isinstance(raw_tid, str) or not raw_tid.strip():
                    continue
                raw_item_aid = item.get("action_id")
                item_aid = raw_item_aid.strip() if isinstance(raw_item_aid, str) and raw_item_aid.strip() else payload_aid
                if item_aid is not None and item_aid in self._closed_action_set:
                    continue
                if self._active_action_id is not None and item_aid != self._active_action_id:
                    continue
                tid = raw_tid.strip()
                sample = dict(item)
                sample["target_id"] = tid
                if item_aid is not None:
                    sample["action_id"] = item_aid
                item_hz = sample.get("effective_hz")
                if isinstance(item_hz, (int, float)) and not isinstance(item_hz, bool) and math.isfinite(float(item_hz)) and float(item_hz) >= 0.0:
                    self._effective_hz = float(item_hz)
                elif self._effective_hz is not None and "effective_hz" not in sample:
                    sample["effective_hz"] = self._effective_hz
                self._seq += 1
                buf = self._samples.get(tid)
                if buf is None:
                    buf = deque(maxlen=self._max_samples)
                    self._samples[tid] = buf
                buf.append((self._seq, sample))

    def sample_visual_guard(
        self,
        target_id: str,
        *,
        stage_id: str | None = None,
        step_index: int | None = None,
    ) -> list[dict[str, Any]] | None:
        """对齐 ``VisualGuardMeasurementSource`` 协议：增量返回尚未消费的新视觉样本。"""
        tid = str(target_id or "").strip()
        if not tid:
            return None
        with self._lock:
            buf = self._samples.get(tid)
            if not buf:
                return None
            cursor = self._cursors.get(tid, 0)
            fresh = [(seq, dict(sample)) for seq, sample in buf if seq > cursor]
            if not fresh:
                return None
            self._cursors[tid] = fresh[-1][0]
        out: list[dict[str, Any]] = []
        for _, sample in fresh:
            if stage_id is not None and sample.get("stage_id") is None:
                sample["stage_id"] = stage_id
            if step_index is not None and sample.get("step_index") is None:
                sample["step_index"] = step_index
            out.append(sample)
        return out

    def visual_guard_effective_hz(self) -> float | None:
        """返回 Host 最近上报的视觉覆盖率（Hz）。"""
        with self._lock:
            return self._effective_hz

    def latest_snapshot(self, target_id: str | None = None) -> dict[str, Any] | None:
        """只读读取最新视觉快照（不推进 ``sample_visual_guard`` 游标）。"""
        with self._lock:
            if target_id is not None:
                buf = self._samples.get(target_id.strip())
                return dict(buf[-1][1]) if buf else None
            return {
                "targets": {tid: dict(buf[-1][1]) for tid, buf in self._samples.items() if buf},
                "effective_hz": self._effective_hz,
            }


class WorkerIPCStageBoundaryBridge:
    """Worker 侧跨进程阶段边界握手桥接器（通过现有 JSONL 通道同步等待 Host 判定）。"""

    def __init__(self, emit: Callable[[dict[str, Any]], None]) -> None:
        self._emit = emit
        self._lock = threading.Lock()
        self._active_request_id: str | None = None
        self._active_cancel: threading.Event | None = None
        self._pending: dict[str, tuple[threading.Event, dict[str, Any], str | None]] = {}
        self._disconnected = False

    def begin_execute(self, request_id: str, cancellation: threading.Event | None) -> None:
        with self._lock:
            self._active_request_id = request_id
            self._active_cancel = cancellation

    def end_execute(self) -> None:
        with self._lock:
            self._active_request_id = None
            self._active_cancel = None

    def deliver_reply(self, gate_request_id: str, response: Any, *, error: str | None = None) -> bool:
        with self._lock:
            entry = self._pending.get(gate_request_id)
            if entry is None:
                return False
            event, box, _ = entry
            if error is not None:
                box["error"] = error
            else:
                box["response"] = response
            event.set()
            return True

    def cancel_request(self, target_request_id: str | None) -> None:
        if not target_request_id:
            return
        with self._lock:
            for event, box, owner_id in self._pending.values():
                if owner_id == target_request_id and not event.is_set():
                    box["error"] = "boundary_bridge_cancelled"
                    event.set()

    def disconnect(self) -> None:
        with self._lock:
            self._disconnected = True
            for event, box, _ in self._pending.values():
                if not event.is_set():
                    box["error"] = "boundary_bridge_disconnected"
                    event.set()

    def evaluate_stage_boundary(self, request: StageBoundaryRequest) -> StageBoundaryResponse:
        gate_req_id = str(uuid.uuid4())
        event = threading.Event()
        box: dict[str, Any] = {}
        with self._lock:
            if self._disconnected:
                raise ConnectionError("boundary_bridge_disconnected")
            exec_req_id = self._active_request_id
            cancel_ev = self._active_cancel
            self._pending[gate_req_id] = (event, box, exec_req_id)
        try:
            self._emit({
                "id": exec_req_id,
                BOUNDARY_GATE_REQUEST_FIELD: {
                    "gate_request_id": gate_req_id,
                    "payload": request.to_dict(),
                },
            })
            deadline = time.monotonic() + max(0.05, float(request.timeout_s))
            while not event.is_set():
                if cancel_ev is not None and cancel_ev.is_set():
                    raise ConnectionError("boundary_bridge_cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("continue_if_boundary_timeout")
                event.wait(timeout=min(0.05, remaining))
            if "error" in box:
                raise ConnectionError(str(box["error"]))
            return StageBoundaryResponse.from_mapping(box.get("response"))
        finally:
            with self._lock:
                self._pending.pop(gate_req_id, None)


def _camel_to_snake(name: str) -> str:
    cleaned = _CAMEL_RE.sub("_", name or "error").lower()
    cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned).strip("_")
    return cleaned or "infrastructure_error"


def classify_worker_exception(
    error: BaseException,
    *,
    operation: str | None = None,
    bootstrap: bool = False,
) -> dict[str, Any]:
    """Classify a worker exception into a structured ``error_detail`` envelope."""
    err_type = type(error).__name__
    msg = str(error)
    lower = msg.lower()
    if bootstrap:
        category = "infrastructure_error"
        code = (
            "robot_gpu_out_of_memory"
            if ("out of memory" in lower or "cuda error 2" in lower or err_type == "OutOfMemoryError")
            else "robot_worker_bootstrap_failed"
        )
    elif isinstance(error, ToolInputError):
        category = "input_error"
        code = error.code
    elif isinstance(error, TimeoutError):
        category = "unknown_execution" if operation == "execute" else "infrastructure_error"
        code = "execution_status_unknown" if operation == "execute" else (extract_domain_code(msg) or "worker_operation_timeout")
    elif (
        err_type in INFRASTRUCTURE_TYPE_NAMES
        or isinstance(error, OSError)
        or "out of memory" in lower
        or "cuda error 2" in lower
    ):
        category = "infrastructure_error"
        if "out of memory" in lower or "cuda error 2" in lower or err_type == "OutOfMemoryError":
            code = "robot_gpu_out_of_memory"
        else:
            code = extract_domain_code(msg) or _camel_to_snake(err_type)
    elif isinstance(error, _WORKER_INTERNAL_BUG_TYPES):
        category = "internal_runtime_error"
        code = "internal_runtime_error"
    elif isinstance(error, ValueError):
        domain_code = extract_domain_code(msg)
        if domain_code in INFRASTRUCTURE_DOMAIN_CODES:
            category = "infrastructure_error"
            code = domain_code
        elif domain_code is not None:
            category = "input_error"
            code = domain_code
        elif msg == "unsupported operation":
            category = "input_error"
            code = "unsupported_worker_operation"
        elif msg == "seed and layout_id must be nonnegative integers":
            category = "input_error"
            code = "invalid_reset_arguments"
        else:
            category = "internal_runtime_error"
            code = "internal_runtime_error"
    else:
        domain_code = extract_domain_code(msg)
        if domain_code in INFRASTRUCTURE_DOMAIN_CODES:
            category = "infrastructure_error"
            code = domain_code
        else:
            category = "internal_runtime_error"
            code = "internal_runtime_error"

    detail: dict[str, Any] = {
        "type": err_type,
        "module": type(error).__module__,
        "category": category,
        "code": code,
        "message": msg,
        "operation": operation,
        "bootstrap": bootstrap,
    }
    if isinstance(error, ToolInputError):
        detail["field_path"] = error.field_path
        detail["suggestion"] = error.suggestion
        detail["minimal_example"] = error.minimal_example
    return detail


def _error_frame(
    request_id: Any,
    error: BaseException,
    *,
    operation: str | None = None,
    bootstrap: bool = False,
) -> dict[str, Any]:
    err_type = type(error).__name__
    msg = str(error)
    prefix = "bootstrap_failed: " if bootstrap else ""
    return {
        "id": request_id,
        "error": f"{prefix}{err_type}: {msg}",
        "error_detail": classify_worker_exception(error, operation=operation, bootstrap=bootstrap),
    }


def serve_worker(
    adapter_factory: Callable[[Any], Any],
    arguments: Any,
    emit: Callable[[dict[str, Any]], None],
    *,
    preemptive_operator_commands: Collection[str] = (),
    on_eof: Callable[[Any], None] | None = None,
    operations: Mapping[str, Callable[[Any, dict[str, Any], Callable[[dict[str, Any]], None]], Any]] | None = None,
) -> None:
    """Run the single-owner JSONL request loop for a simulator or hardware worker process.

    Parameters:
        adapter_factory: Callable ``(arguments) -> adapter`` invoked once on the main thread.
        arguments: Parsed CLI namespace or config object passed to ``adapter_factory``.
        emit: Thread-safe frame emitter ``emit(message_dict)`` writing ``WIRE_PREFIX + json``.
        preemptive_operator_commands: Collection of ``operator`` command names (e.g., ``"hold"``,
            ``"relax"``) answered immediately off the main queue without waiting on motion.
        on_eof: Optional cleanup hook ``on_eof(adapter)`` invoked when owner stdin closes before
            ``os._exit(0)`` (e.g., engaging a hardware safety ``hold``).
        operations: Optional extra ``{op_name: handler(adapter, request, emit)}`` dispatch entries.
    """
    requests: queue.Queue[dict[str, Any]] = queue.Queue()
    cancellations: dict[str, threading.Event] = {}
    ready = threading.Event()
    lock = threading.Lock()
    holder: dict[str, Any] = {}
    preemptive_set = frozenset(preemptive_operator_commands)
    custom_ops = dict(operations) if operations is not None else {}
    visual_snapshots = WorkerVisualSnapshotStore()
    boundary_bridge = WorkerIPCStageBoundaryBridge(emit)

    def operator_now(request: dict[str, Any]) -> None:
        try:
            if not ready.wait(timeout=0) or "adapter" not in holder:
                raise RuntimeError("worker_not_ready")
            payload = dict(request.get("payload") or {})
            command = payload.pop("command")
            payload.pop("progress", None)
            emit({"id": request["id"], "result": holder["adapter"].operator(command, **payload)})
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit(_error_frame(request["id"], error, operation="operator"))

    def read_input() -> None:
        for line in sys.stdin:
            request: Any = None
            try:
                request = json.loads(line)
                op = request["op"]
                if op == "cancel":
                    target_id = request.get("target")
                    with lock:
                        event = cancellations.get(target_id)
                        if event:
                            event.set()
                    boundary_bridge.cancel_request(target_id)
                    emit({"id": request["id"], "result": {"stop_requested": event is not None, "confirmed": False}})
                elif op == BOUNDARY_GATE_REPLY_OP:
                    boundary_bridge.deliver_reply(
                        str(request.get("gate_request_id") or ""),
                        request.get("response"),
                        error=request.get("error"),
                    )
                elif op == VISUAL_GUARD_SNAPSHOT_OP:
                    visual_snapshots.ingest(request.get("payload") or {})
                elif op == "operator" and (request.get("payload") or {}).get("command") in preemptive_set:
                    threading.Thread(target=operator_now, args=(request,), daemon=True).start()
                else:
                    if op == "execute":
                        with lock:
                            cancellations[request["id"]] = threading.Event()
                    requests.put(request)
            except Exception as error:
                traceback.print_exc(file=sys.stderr)
                if isinstance(request, dict) and "id" in request:
                    req_id = request["id"]
                    op_val = request.get("op") if isinstance(request.get("op"), str) else None
                    with lock:
                        cancellations.pop(req_id, None)
                    try:
                        emit(_error_frame(req_id, error, operation=op_val))
                    except Exception:
                        traceback.print_exc(file=sys.stderr)
        with lock:
            for event in cancellations.values():
                event.set()
        boundary_bridge.disconnect()
        adapter = holder.get("adapter")
        if on_eof is not None and adapter is not None:
            try:
                on_eof(adapter)
            except Exception:
                traceback.print_exc(file=sys.stderr)
        os._exit(0)

    threading.Thread(target=read_input, daemon=True).start()
    try:
        holder["adapter"] = adapter = adapter_factory(arguments)
        # 为使用 serve_worker 的全部后端自动挂载只读视觉快照与阶段边界桥接（不覆盖显式注入）
        if getattr(adapter, "stage_boundary_evaluator", None) is None:
            try:
                adapter.stage_boundary_evaluator = boundary_bridge
            except (AttributeError, TypeError):
                pass
        if getattr(adapter, "visual_guard_source", None) is None:
            try:
                adapter.visual_guard_source = visual_snapshots
            except (AttributeError, TypeError):
                pass
        ready.set()
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        while not requests.empty():
            request = requests.get_nowait()
            emit(_error_frame(request["id"], error, operation=request.get("op"), bootstrap=True))
        sys.stderr.flush()
        os._exit(1)

    while True:
        request = requests.get()
        request_id, operation = request["id"], request["op"]
        payload = request.get("payload")
        try:
            if operation in custom_ops:
                result = custom_ops[operation](adapter, request, emit)
            elif operation == "ready":
                result = adapter.capabilities()
            elif operation == "observe":
                result = adapter.observe()
            elif operation == "preview_motion" and hasattr(adapter, "preview_motion"):
                result = adapter.preview_motion(payload)
            elif operation == "preview_batch" and hasattr(adapter, "preview_batch"):
                result = adapter.preview_batch(payload if payload is not None else {})
            elif operation == "reach_batch" and hasattr(adapter, "reach_batch"):
                result = adapter.reach_batch(payload if payload is not None else {})
            elif operation == "reset" and hasattr(adapter, "reset"):
                visual_snapshots.reset()
                result = adapter.reset(**(payload or {}))
            elif operation == "evaluate" and hasattr(adapter, "evaluate"):
                result = adapter.evaluate(**(payload or {}))
            elif operation == "observer_snapshot" and hasattr(adapter, "observer_snapshot"):
                result = adapter.observer_snapshot()
            elif operation == "record":
                if hasattr(adapter, "record"):
                    result = adapter.record(**(payload or {}))
                elif hasattr(adapter, "motion_video"):
                    result = adapter.motion_video.record(**(payload or {}))
                else:
                    raise ValueError("unsupported operation")
            elif operation == "save_video":
                if hasattr(adapter, "save_video"):
                    result = adapter.save_video()
                elif hasattr(adapter, "motion_video"):
                    result = adapter.motion_video.save()
                else:
                    raise ValueError("unsupported operation")
            elif operation == "prepare_video_job":
                if hasattr(adapter, "prepare_video_job"):
                    result = adapter.prepare_video_job()
                else:
                    raise ValueError("unsupported operation")
            elif operation == "fast_forward_slice" and hasattr(adapter, "fast_forward_slice"):
                result = adapter.fast_forward_slice(payload)
            elif operation == "operator" and hasattr(adapter, "operator"):
                op_payload = dict(payload or {})
                op_payload.pop("progress", None)
                result = adapter.operator(
                    op_payload.pop("command"),
                    progress=lambda update: emit({"id": request_id, "progress": update}),
                    **op_payload,
                )
            elif operation == "execute":
                with lock:
                    cancellation = cancellations.setdefault(request_id, threading.Event())
                exec_action_id = payload.get("action_id") if isinstance(payload, Mapping) else None
                visual_snapshots.begin_execute(exec_action_id)
                boundary_bridge.begin_execute(request_id, cancellation)
                try:
                    result = adapter.execute(
                        payload,
                        lambda update: emit({"id": request_id, "progress": update}),
                        cancellation,
                    )
                finally:
                    visual_snapshots.end_execute()
                    boundary_bridge.end_execute()
                    with lock:
                        cancellations.pop(request_id, None)
            elif operation == "close":
                adapter.close(lambda update: emit({"id": request_id, "progress": update}))
                emit({"id": request_id, "result": {"closed": True}})
                sys.stderr.flush()
                os._exit(0)
            else:
                raise ValueError("unsupported operation")
            emit({"id": request_id, "result": result})
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit(_error_frame(request_id, error, operation=operation))
