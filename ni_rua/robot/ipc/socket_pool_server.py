"""Backend-neutral Unix domain socket pool client and server for warm simulator/hardware workers.

Pure Python 3.10+ stdlib transport (Gate 0B compliant).
"""
from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import queue
import socket
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from typing import Any
import uuid

from .process import _remote_error_from_wire
from .protocol import WIRE_PREFIX, _error_frame


class SocketWorkerClient:
    """Thread-safe JSONL RPC client over a Unix domain socket to a pooled worker daemon."""

    def __init__(self, socket_path: str | Path, *, connect_timeout: float = 30.0) -> None:
        self.socket_path = str(Path(socket_path).expanduser())
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(connect_timeout)
        self._sock.connect(self.socket_path)
        self._sock.settimeout(None)
        self._rfile = self._sock.makefile("r", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._pending: dict[
            str, tuple[threading.Event, dict[str, Any], Callable[[Any], None] | None]
        ] = {}
        self._failure: str | None = None
        self._closed = False
        self._reader = threading.Thread(
            target=self._read_loop,
            daemon=True,
            name="ni-rua-socket-worker-reader",
        )
        self._reader.start()

    def _read_loop(self) -> None:
        try:
            for line in self._rfile:
                if not line.startswith(WIRE_PREFIX):
                    continue
                try:
                    message = json.loads(line[len(WIRE_PREFIX) :])
                except ValueError:
                    continue
                req_id = message.get("id")
                is_progress = "progress" in message
                with self._lock:
                    entry = self._pending.get(req_id)
                    if entry is not None and not is_progress:
                        entry[1].update(message)
                        entry[0].set()
                if entry is not None and is_progress and entry[2] is not None:
                    try:
                        entry[2](message["progress"])
                    except Exception:
                        pass
        except (OSError, ValueError):
            pass
        finally:
            if not self._closed:
                self._fail("robot_worker_disconnected: socket_eof")

    def _fail(self, reason: str) -> None:
        with self._lock:
            self._failure = self._failure or reason
            for event, result, _ in self._pending.values():
                if not event.is_set():
                    result.setdefault("error", self._failure)
                    event.set()

    def _send(self, message: dict[str, Any], deadline: float) -> None:
        raw = (json.dumps(message, allow_nan=False) + "\n").encode("utf-8")
        acquired = self._write_lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
        if not acquired:
            self._fail("robot status unknown: socket request write deadline")
            raise TimeoutError("robot status unknown: socket request write deadline; do not replay action")
        try:
            self._sock.sendall(raw)
        except OSError as error:
            self._fail(f"robot_worker_disconnected: {error}")
            raise
        finally:
            self._write_lock.release()

    def request(
        self,
        operation: str,
        payload: Any = None,
        *,
        timeout: float = 180.0,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Any = None,
    ) -> Any:
        deadline = time.monotonic() + float(timeout)
        request_id = str(uuid.uuid4())
        done = threading.Event()
        result: dict[str, Any] = {}
        with self._lock:
            if self._failure:
                raise _remote_error_from_wire(self._failure, operation=operation)
            if self._closed:
                raise _remote_error_from_wire("robot_worker_not_running", operation=operation)
            self._pending[request_id] = (done, result, progress)
        try:
            self._send({"id": request_id, "op": operation, "payload": payload}, deadline)
            cancellation_sent = False
            while not done.wait(min(0.05, max(0.0, deadline - time.monotonic()))):
                if cancel is not None and cancel.is_set() and not cancellation_sent:
                    try:
                        self._send({"id": str(uuid.uuid4()), "op": "cancel", "target": request_id}, deadline)
                    except OSError:
                        pass
                    cancellation_sent = True
                if time.monotonic() >= deadline:
                    if not cancellation_sent:
                        try:
                            self._send(
                                {"id": str(uuid.uuid4()), "op": "cancel", "target": request_id},
                                deadline + 1.0,
                            )
                        except OSError:
                            pass
                    raise TimeoutError("robot status unknown: worker response deadline; do not replay action")
            if "error" in result:
                detail = result.get("error_detail") if isinstance(result.get("error_detail"), dict) else None
                raise _remote_error_from_wire(str(result["error"]), detail=detail, operation=operation)
            return result.get("result")
        finally:
            with self._lock:
                self._pending.pop(request_id, None)

    def close(self) -> None:
        self._closed = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except (OSError, ValueError):
            pass
        try:
            self._rfile.close()
        except (OSError, ValueError):
            pass
        try:
            self._sock.close()
        except (OSError, ValueError):
            pass
        self._reader.join(timeout=2.0)

    @classmethod
    def hello(cls, socket_path: str | Path, *, timeout: float = 15.0) -> dict[str, Any]:
        client = cls(socket_path, connect_timeout=timeout)
        try:
            return client.request("hello", timeout=timeout)
        finally:
            client.close()

    @classmethod
    def shutdown(cls, socket_path: str | Path, *, timeout: float = 15.0) -> dict[str, Any]:
        client = cls(socket_path, connect_timeout=timeout)
        try:
            return client.request("shutdown", timeout=timeout)
        finally:
            client.close()


def serve_socket_pool(
    socket_path: str | Path,
    adapter_factory: Callable[[Any], Any],
    default_args: Any,
    *,
    backend_name: str = "socket_worker",
    simulation_only: bool = True,
    exit_process_on_shutdown: bool = True,
    hello_capabilities: dict[str, Any] | None = None,
) -> None:
    """Serve pooled episodes over a persistent Unix domain socket for any backend adapter.

    ``hello_capabilities`` are static backend capability flags (e.g. ``{"pristine_reset": True}``) merged into
    every ``hello`` response; backends that do not pass any advertise none.
    """
    hello_extra = dict(hello_capabilities or {})
    resolved_socket = Path(socket_path).expanduser().resolve()
    resolved_socket.parent.mkdir(parents=True, exist_ok=True)
    if resolved_socket.exists():
        resolved_socket.unlink()

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(resolved_socket))
    os.chmod(resolved_socket, 0o600)
    server.listen(16)

    adapter: Any = None
    episode_open = False
    episodes_served = 0
    raw_max_ep = getattr(default_args, "max_episodes", None)
    if raw_max_ep is None:
        try:
            raw_max_ep = int(os.environ.get("EAI_SIM_MAX_EPISODES", "0") or 0)
        except ValueError:
            raw_max_ep = 0
    max_episodes = max(0, int(raw_max_ep))
    shutting_down = threading.Event()
    work_queue: queue.Queue[
        tuple[dict[str, Any], Callable[[dict[str, Any]], None], dict[str, threading.Event], threading.Lock]
    ] = queue.Queue()

    def _handle_client(conn: socket.socket) -> None:
        write_lock = threading.Lock()
        cancellations: dict[str, threading.Event] = {}
        cancel_lock = threading.Lock()

        def emit_conn(msg: dict[str, Any]) -> None:
            raw = (WIRE_PREFIX + json.dumps(msg, allow_nan=False) + "\n").encode("utf-8")
            with write_lock:
                try:
                    conn.sendall(raw)
                except OSError:
                    pass

        try:
            rfile = conn.makefile("r", encoding="utf-8", buffering=1)
            for line in rfile:
                line = line.strip()
                if not line:
                    continue
                req: Any = None
                try:
                    req = json.loads(line)
                    op = req["op"]
                    req_id = req["id"]
                    if op == "cancel":
                        with cancel_lock:
                            ev = cancellations.get(req.get("target"))
                            if ev is not None:
                                ev.set()
                        emit_conn(
                            {"id": req_id, "result": {"stop_requested": ev is not None, "confirmed": False}}
                        )
                    elif op == "hello":
                        emit_conn(
                            {
                                "id": req_id,
                                "result": {
                                    **hello_extra,
                                    "ok": True,
                                    "status": "ok",
                                    "pid": os.getpid(),
                                    "backend": backend_name,
                                    "simulation_only": bool(simulation_only),
                                    "episodes_served": episodes_served,
                                    "max_episodes": max_episodes,
                                    "needs_recycle": bool(max_episodes > 0 and episodes_served >= max_episodes),
                                    "active_episode": episode_open,
                                    "episode_open": episode_open,
                                },
                            }
                        )
                    else:
                        if op == "execute":
                            with cancel_lock:
                                cancellations[req_id] = threading.Event()
                        work_queue.put((req, emit_conn, cancellations, cancel_lock))
                except Exception as err:
                    if isinstance(req, dict) and "id" in req:
                        emit_conn(_error_frame(req["id"], err, operation=req.get("op")))
        except OSError:
            pass
        finally:
            with cancel_lock:
                for ev in cancellations.values():
                    ev.set()

    def _accept_loop() -> None:
        while not shutting_down.is_set():
            try:
                conn, _ = server.accept()
            except OSError:
                break
            threading.Thread(target=_handle_client, args=(conn,), daemon=True).start()

    threading.Thread(target=_accept_loop, daemon=True, name=f"{backend_name}-socket-accept").start()

    base_defaults = vars(default_args).copy() if hasattr(default_args, "__dict__") else dict(default_args or {})
    try:
        while not shutting_down.is_set():
            req, emit_conn, cancellations, cancel_lock = work_queue.get()
            req_id = req["id"]
            op = req["op"]
            payload = req.get("payload")
            try:
                if op == "shutdown":
                    if adapter is not None:
                        adapter.close()
                        adapter = None
                    episode_open = False
                    emit_conn({"id": req_id, "result": {"ok": True, "closed": True, "shutting_down": True}})
                    shutting_down.set()
                    break
                if op == "open_episode":
                    merged = base_defaults.copy()
                    merged.update(payload or {})
                    ns = SimpleNamespace(**merged)
                    if adapter is None:
                        adapter = adapter_factory(ns)
                    else:
                        adapter.open_episode(ns)
                    episodes_served += 1
                    episode_open = True
                    emit_conn({"id": req_id, "result": adapter.capabilities()})
                    continue
                if op in ("close_episode", "close"):
                    res = dict(adapter.close_episode()) if adapter is not None else {"closed": True}
                    episode_open = False
                    res["episodes_served"] = episodes_served
                    res["max_episodes"] = max_episodes
                    res["needs_recycle"] = bool(max_episodes > 0 and episodes_served >= max_episodes)
                    emit_conn({"id": req_id, "result": res})
                    continue

                if adapter is None or not episode_open:
                    raise RuntimeError("robot_worker_not_running: call open_episode first")

                if op == "ready":
                    result = adapter.capabilities()
                elif op == "observe":
                    result = adapter.observe()
                elif op == "scene_manifest" and hasattr(adapter, "scene_manifest_dict"):
                    result = adapter.scene_manifest_dict()
                elif op == "preview_motion" and hasattr(adapter, "preview_motion"):
                    result = adapter.preview_motion(payload or {})
                elif op == "preview_batch":
                    result = adapter.preview_batch(payload or {})
                elif op == "reach_batch":
                    result = adapter.reach_batch(payload or {})
                elif op == "reset":
                    result = adapter.reset(**(payload or {}))
                elif op == "evaluate":
                    result = adapter.evaluate(**(payload or {}))
                elif op == "observer_snapshot":
                    result = adapter.observer_snapshot()
                elif op == "record":
                    result = adapter.record(**(payload or {}))
                elif op == "save_video":
                    result = adapter.save_video()
                elif op == "execute":
                    with cancel_lock:
                        cancel_ev = cancellations.setdefault(req_id, threading.Event())
                    try:
                        result = adapter.execute(
                            payload or {},
                            lambda upd: emit_conn({"id": req_id, "progress": upd}),
                            cancel_ev,
                        )
                    finally:
                        with cancel_lock:
                            cancellations.pop(req_id, None)
                else:
                    raise ValueError("unsupported operation")
                emit_conn({"id": req_id, "result": result})
            except Exception as err:
                traceback.print_exc(file=sys.stderr)
                emit_conn(_error_frame(req_id, err, operation=op, bootstrap=(op == "open_episode")))
    finally:
        try:
            server.close()
        except OSError:
            pass
        if resolved_socket.exists():
            try:
                resolved_socket.unlink()
            except OSError:
                pass
        if exit_process_on_shutdown:
            os._exit(0)


__all__ = ["SocketWorkerClient", "serve_socket_pool"]
