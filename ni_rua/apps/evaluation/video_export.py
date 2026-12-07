"""应用层异步视频导出落盘、队列移交协议与独立有界 CPU 导出池（位于 apps 层避免 robot -> apps 逆向依赖）。"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from ...core.config import DEFAULT_SUBPROCESS_THREAD_ENV
from ...core.contracts import utc_now
from ...core.storage.store import Store
from ...robot.backends.robodojo.video_encode import encode_video_job
from .episode import record_video

#: 队列启动网关时注入此环境变量，指示网关仅落盘移交清单而不直起无界后台编码进程。
VIDEO_EXPORT_QUEUE_HANDOFF_ENV = "NI_RUA_VIDEO_EXPORT_QUEUE_HANDOFF"
#: 可选环境变量：覆盖独立 CPU 视频导出池的最大并发工作进程数。
VIDEO_EXPORT_WORKERS_ENV = "NI_RUA_VIDEO_EXPORT_WORKERS"
#: 网关落盘的视频导出移交描述文件名。
VIDEO_EXPORT_HANDOFF_FILENAME = "video_export_handoff.json"
VIDEO_EXPORT_HANDOFF_SCHEMA = "ni_rua.video_export_handoff.v1"
#: 默认有界 CPU 导出并发数（256 核宿主机默认 8，避免 60 并发退出风暴引发 EAGAIN）。
DEFAULT_VIDEO_EXPORT_MAX_WORKERS = max(1, min(8, (os.cpu_count() or 4) // 8 or 2))


def resolve_video_export_max_workers(max_workers: int | None = None) -> int:
    """解析独立 CPU 视频导出池最大并发数；优先显式入参，其次环境变量，最后宿主机有界默认值。"""
    if max_workers is None:
        raw = os.environ.get(VIDEO_EXPORT_WORKERS_ENV)
        if raw is not None and raw.strip():
            value = int(raw.strip())
            if value < 1:
                raise ValueError("video_export_max_workers must be a positive integer")
            return value
        return DEFAULT_VIDEO_EXPORT_MAX_WORKERS
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("video_export_max_workers must be a positive integer")
    return max_workers


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)


def _update_run_summary(run_dir: Path, *, artifact_complete_at: str | None, video_export: dict[str, Any]) -> None:
    """编码完成后原子回写 summary.json 中的 artifact_complete_at 与 video_export 状态。"""
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        return
    summary = json.loads(summary_path.read_text())
    if not isinstance(summary, dict):
        return
    summary["artifact_complete_at"] = artifact_complete_at
    summary["video_export"] = dict(video_export)
    _atomic_write_json(summary_path, summary)


def record_video_export_terminal(
    run_dir: str | Path,
    job_path: str | Path | None,
    error_text: str,
    *,
    status_name: str = "failed",
) -> dict[str, Any]:
    """原子落盘终态视频导出状态（failed/cancelled）并同步回写 summary.json，避免遗留 queued 状态。"""
    root = Path(run_dir)
    status = {
        "audience": "observer_only",
        "status": status_name,
        "async": True,
        "deferred_to_pool": True,
        "job_path": str(job_path) if job_path is not None else None,
        "artifact_complete_at": None,
        "error": error_text,
        "failed_at" if status_name == "failed" else "cancelled_at": utc_now(),
    }
    try:
        _atomic_write_json(root / "video_export_status.json", status)
        _update_run_summary(root, artifact_complete_at=None, video_export=status)
    except OSError:
        pass
    return status


def _reap_pgrp_zombies(pgid: int) -> None:
    """在 subreaper 宿主下回收已被该进程组过继的僵尸孙进程，绝不触碰其他进程组。"""
    while True:
        try:
            pid, _ = os.waitpid(-pgid, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _pgrp_alive(pgid: int) -> bool:
    _reap_pgrp_zombies(pgid)
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate_video_process(proc: Any) -> None:
    """终止视频导出子进程及其独立进程组（含 ffmpeg/ffprobe 孙进程），mock 进程回退单对象终止。"""
    pgid: int | None = None
    if isinstance(proc, subprocess.Popen) and isinstance(getattr(proc, "pid", None), int) and proc.pid > 0:
        try:
            if os.getpgid(proc.pid) == proc.pid:
                pgid = proc.pid
        except OSError:
            pgid = None

    if pgid is not None:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
        # 若主进程先退但组内孙进程尚未退出或忽略 SIGTERM，短等后补发 SIGKILL 杜绝孤儿进程
        grace_end = time.monotonic() + 0.2
        while _pgrp_alive(pgid) and time.monotonic() < grace_end:
            time.sleep(0.02)
        if _pgrp_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            kill_end = time.monotonic() + 0.5
            while _pgrp_alive(pgid) and time.monotonic() < kill_end:
                time.sleep(0.02)
        return

    try:
        proc.terminate()
        proc.wait(timeout=2.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _build_video_encode_env() -> dict[str, str]:
    """构造纯 CPU 线程限流子进程环境：注入 DEFAULT_SUBPROCESS_THREAD_ENV 并屏蔽 GPU 可见性。"""
    env = os.environ.copy()
    for key, value in DEFAULT_SUBPROCESS_THREAD_ENV.items():
        env[key] = value
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop(VIDEO_EXPORT_QUEUE_HANDOFF_ENV, None)
    project_root = str(Path(__file__).resolve().parents[3])
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (project_root, existing_pythonpath) if p)
    return env


def _build_video_encode_cmd(
    job_file: Path,
    root: Path,
    identity: dict[str, Any],
    *,
    python_executable: str | None = None,
) -> list[str]:
    return [
        python_executable or sys.executable,
        "-u", "-m", "ni_rua.apps.evaluation.video_export",
        "--job", str(job_file),
        "--run-dir", str(root),
        "--identity-json", json.dumps(identity),
    ]


def load_video_export_handoff(run_dir: str | Path) -> dict[str, Any] | None:
    """读取网关落盘的视频导出移交清单；无移交清单时返回 None。"""
    handoff_path = Path(run_dir) / VIDEO_EXPORT_HANDOFF_FILENAME
    if not handoff_path.is_file():
        return None
    payload = json.loads(handoff_path.read_text())
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("job_path"), str)
        or not payload["job_path"].strip()
        or not isinstance(payload.get("run_dir"), str)
        or not payload["run_dir"].strip()
    ):
        raise ValueError(f"invalid_video_export_handoff:{handoff_path}")
    return payload


def finalize_video_job(
    job_path: str | Path,
    run_dir: str | Path,
    identity: dict[str, Any],
    *,
    encode_fn: Callable[[str | Path], dict[str, Any]] = encode_video_job,
) -> dict[str, Any]:
    """在独立进程内执行视频编码，仅在编码成功后落盘 video.json、observer.video_exported 与 artifact_complete_at。"""
    job_file = Path(job_path)
    root = Path(run_dir)
    status_path = root / "video_export_status.json"
    try:
        manifest = encode_fn(job_file)
        store = Store(root, identity)
        try:
            exported = record_video(store, identity, manifest)
        finally:
            store.close()
        _atomic_write_json(root / "video.json", exported)
        artifact_complete_at = utc_now()
        status = {
            "audience": "observer_only",
            "status": "completed",
            "async": True,
            "job_path": str(job_file),
            "artifact_complete_at": artifact_complete_at,
        }
        _atomic_write_json(status_path, status)
        _update_run_summary(root, artifact_complete_at=artifact_complete_at, video_export=status)
        return {**status, "video": exported}
    except Exception as error:
        error_text = f"{type(error).__name__}: {error}"
        failed_at = utc_now()
        status = {
            "audience": "observer_only",
            "status": "failed",
            "async": True,
            "job_path": str(job_file),
            "failed_at": failed_at,
            "artifact_complete_at": None,
            "error": error_text,
        }
        _atomic_write_json(status_path, status)
        _update_run_summary(root, artifact_complete_at=None, video_export=status)
        try:
            store = Store(root, identity)
            try:
                store.event(
                    "observer.video_export_failed",
                    {**identity, "audience": "observer_only", "job_path": str(job_file), "error": error_text},
                    source="private_evaluator",
                )
            finally:
                store.close()
        except Exception:
            pass
        raise


def spawn_async_video_encode(
    job_path: str | Path,
    run_dir: str | Path,
    identity: dict[str, Any],
    *,
    python_executable: str | None = None,
    defer_to_pool: bool | None = None,
) -> dict[str, Any]:
    """派发异步视频编码：队列模式下落盘移交清单交由有界 CPU 池执行，独立运行模式下直接拉起单子进程。"""
    job_file = Path(job_path)
    root = Path(run_dir)
    deferred = (
        os.environ.get(VIDEO_EXPORT_QUEUE_HANDOFF_ENV) == "1"
        if defer_to_pool is None
        else bool(defer_to_pool)
    )
    if deferred:
        queued_at = utc_now()
        handoff_path = root / VIDEO_EXPORT_HANDOFF_FILENAME
        handoff = {
            "schema": VIDEO_EXPORT_HANDOFF_SCHEMA,
            "audience": "observer_only",
            "status": "queued",
            "async": True,
            "deferred_to_pool": True,
            "job_path": str(job_file),
            "run_dir": str(root),
            "identity": dict(identity),
            "queued_at": queued_at,
        }
        _atomic_write_json(handoff_path, handoff)
        status = {
            "audience": "observer_only",
            "status": "queued",
            "async": True,
            "deferred_to_pool": True,
            "job_path": str(job_file),
            "queued_at": queued_at,
            "artifact_complete_at": None,
        }
        _atomic_write_json(root / "video_export_status.json", status)
        _update_run_summary(root, artifact_complete_at=None, video_export=status)
        return {
            "pid": None,
            "deferred_to_pool": True,
            "status": "queued",
            "job_path": str(job_file),
            "handoff_path": str(handoff_path),
        }

    log_path = job_file.parent / "video_encode.log"
    env = _build_video_encode_env()
    cmd = _build_video_encode_cmd(job_file, root, identity, python_executable=python_executable)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=env,
        )
    return {"pid": proc.pid, "job_path": str(job_file), "log_path": str(log_path)}


class BoundedVideoExportPool:
    """独立于 GPU 评测队列的有界纯 CPU 视频导出子进程池。

    设计目标：
    - 仅在原生评分封存、仿真 Worker 退出与 GPU 租约释放后接收导出作业，零 GPU fd 继承；
    - 严格限制最大并发编码进程数并注入 `DEFAULT_SUBPROCESS_THREAD_ENV` + `CUDA_VISIBLE_DEVICES=""`，
      防止 256 核宿主机 60 并发退场时发生线程/PID 风暴（`EAGAIN`）；
    - 非阻塞 `submit()` / `poll()` 保证 GPU 队列主循环立即重填槽位，队列收尾 `drain()` 等待全池完成并如实汇总。
    """

    def __init__(
        self,
        *,
        max_workers: int | None = None,
        python_executable: str | None = None,
        popen_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.max_workers = resolve_video_export_max_workers(max_workers)
        self._python_executable = python_executable or sys.executable
        self._popen_fn = popen_fn
        self._pending: deque[dict[str, Any]] = deque()
        self._running: dict[int, dict[str, Any]] = {}
        self._ready_results: list[dict[str, Any]] = []
        self.submitted = 0
        self.completed = 0
        self.failed = 0
        self.cancelled = 0
        self.peak_running = 0

    def has_work(self) -> bool:
        return bool(self._pending or self._running or self._ready_results)

    def snapshot(self) -> dict[str, int]:
        return {
            "max_workers": self.max_workers,
            "submitted": self.submitted,
            "completed": self.completed,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "pending": len(self._pending),
            "running": len(self._running),
            "peak_running": self.peak_running,
        }

    def submit(
        self,
        case_index: int,
        *,
        job_path: str | Path,
        run_dir: str | Path,
        identity: dict[str, Any],
        auto_start: bool = True,
    ) -> dict[str, Any]:
        """非阻塞提交单局视频导出任务；`auto_start=False` 时仅入队不拉起（供中断收尾统一取消）。"""
        job = {
            "case_index": int(case_index),
            "job_path": Path(job_path),
            "run_dir": Path(run_dir),
            "identity": dict(identity),
            "submitted_at": utc_now(),
        }
        self._pending.append(job)
        self.submitted += 1
        if auto_start:
            self._start_available()
        active = self._running.get(job["case_index"])
        if active is not None:
            return {
                "audience": "observer_only",
                "status": "running",
                "async": True,
                "deferred_to_pool": True,
                "pid": active["process"].pid,
                "job_path": str(job["job_path"]),
                "log_path": str(active["log_path"]),
                "artifact_complete_at": None,
            }
        return {
            "audience": "observer_only",
            "status": "queued",
            "async": True,
            "deferred_to_pool": True,
            "job_path": str(job["job_path"]),
            "artifact_complete_at": None,
        }

    def _record_terminal_failure(self, job: dict[str, Any], error_text: str, *, status_name: str = "failed") -> dict[str, Any]:
        return record_video_export_terminal(
            job["run_dir"],
            job["job_path"],
            error_text,
            status_name=status_name,
        )

    def _start_available(self) -> None:
        popen = subprocess.Popen if self._popen_fn is None else self._popen_fn
        while self._pending and len(self._running) < self.max_workers:
            job = self._pending.popleft()
            job_file: Path = job["job_path"]
            root: Path = job["run_dir"]
            log_path = job_file.parent / "video_encode.log"
            cmd = _build_video_encode_cmd(job_file, root, job["identity"], python_executable=self._python_executable)
            env = _build_video_encode_env()
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("ab") as log:
                    proc = popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        close_fds=True,
                        env=env,
                    )
            except Exception as error:
                error_text = f"{type(error).__name__}: {error}"
                status = self._record_terminal_failure(job, error_text, status_name="failed")
                self.failed += 1
                self._ready_results.append({
                    "case_index": job["case_index"],
                    "run_dir": str(root),
                    "job_path": str(job_file),
                    "status": "failed",
                    "returncode": None,
                    "artifact_complete_at": None,
                    "video_export": status,
                    "elapsed_s": 0.0,
                    "error": error_text,
                })
                continue
            self._running[job["case_index"]] = {
                **job,
                "process": proc,
                "log_path": log_path,
                "started_monotonic": time.monotonic(),
            }
            self.peak_running = max(self.peak_running, len(self._running))

    def _collect_exited(self, case_index: int, item: dict[str, Any], returncode: int) -> dict[str, Any]:
        root: Path = item["run_dir"]
        job_file: Path = item["job_path"]
        elapsed_s = max(0.0, time.monotonic() - item["started_monotonic"])
        status_path = root / "video_export_status.json"
        status_doc = None
        if status_path.is_file():
            try:
                parsed = json.loads(status_path.read_text())
                if isinstance(parsed, dict):
                    status_doc = parsed
            except (OSError, ValueError):
                status_doc = None

        if returncode == 0 and isinstance(status_doc, dict) and status_doc.get("status") == "completed":
            final_status = {**status_doc, "deferred_to_pool": True}
            self.completed += 1
            return {
                "case_index": case_index,
                "run_dir": str(root),
                "job_path": str(job_file),
                "status": "completed",
                "returncode": 0,
                "artifact_complete_at": final_status.get("artifact_complete_at"),
                "video_export": final_status,
                "elapsed_s": elapsed_s,
                "error": None,
            }

        error_text = (
            status_doc.get("error")
            if isinstance(status_doc, dict) and isinstance(status_doc.get("error"), str)
            else f"video_export_process_exited_with_status:{returncode}"
        )
        if not isinstance(status_doc, dict) or status_doc.get("status") != "failed":
            final_status = self._record_terminal_failure(item, error_text, status_name="failed")
        else:
            final_status = {**status_doc, "deferred_to_pool": True, "artifact_complete_at": None}
        self.failed += 1
        return {
            "case_index": case_index,
            "run_dir": str(root),
            "job_path": str(job_file),
            "status": "failed",
            "returncode": returncode,
            "artifact_complete_at": None,
            "video_export": final_status,
            "elapsed_s": elapsed_s,
            "error": error_text,
        }

    def poll(self) -> list[dict[str, Any]]:
        """非阻塞回收已完成子进程并立刻补位下一批排队作业。"""
        results = list(self._ready_results)
        self._ready_results.clear()
        for case_index, item in list(self._running.items()):
            rc = item["process"].poll()
            if rc is not None:
                self._running.pop(case_index)
                results.append(self._collect_exited(case_index, item, rc))
        self._start_available()
        if self._ready_results:
            results.extend(self._ready_results)
            self._ready_results.clear()
        return results

    def drain(
        self,
        *,
        cancel_pending: bool = False,
        running_timeout_s: float | None = None,
        poll_interval_s: float = 0.05,
        stop_event: threading.Event | None = None,
        interrupt_timeout_s: float = 30.0,
    ) -> list[dict[str, Any]]:
        """等待池中全部视频导出完成；中断收尾时先取消排队作业再轮询，杜绝误拉起新编码。"""
        results: list[dict[str, Any]] = []

        def _cancel_pending_jobs() -> None:
            while self._pending:
                job = self._pending.popleft()
                status = self._record_terminal_failure(
                    job,
                    "queue_interrupted_before_video_export_start",
                    status_name="cancelled",
                )
                self.cancelled += 1
                results.append({
                    "case_index": job["case_index"],
                    "run_dir": str(job["run_dir"]),
                    "job_path": str(job["job_path"]),
                    "status": "cancelled",
                    "returncode": None,
                    "artifact_complete_at": None,
                    "video_export": status,
                    "elapsed_s": 0.0,
                    "error": status["error"],
                })

        if cancel_pending or (stop_event is not None and stop_event.is_set()):
            cancel_pending = True
            _cancel_pending_jobs()

        results.extend(self.poll())
        deadline = None if running_timeout_s is None else time.monotonic() + max(0.0, float(running_timeout_s))
        if cancel_pending and deadline is None and stop_event is not None and stop_event.is_set():
            deadline = time.monotonic() + max(0.0, float(interrupt_timeout_s))

        while self._pending or self._running:
            if stop_event is not None and stop_event.is_set():
                cancel_pending = True
                _cancel_pending_jobs()
                if deadline is None:
                    deadline = time.monotonic() + max(0.0, float(interrupt_timeout_s))
            results.extend(self.poll())
            if not self._pending and not self._running:
                break
            if deadline is not None and time.monotonic() >= deadline:
                for case_index, item in list(self._running.items()):
                    proc = item["process"]
                    _terminate_video_process(proc)
                    self._running.pop(case_index, None)
                    status = self._record_terminal_failure(
                        item,
                        "video_export_drain_timeout_terminated",
                        status_name="cancelled" if cancel_pending else "failed",
                    )
                    if cancel_pending:
                        self.cancelled += 1
                    else:
                        self.failed += 1
                    results.append({
                        "case_index": case_index,
                        "run_dir": str(item["run_dir"]),
                        "job_path": str(item["job_path"]),
                        "status": status["status"],
                        "returncode": proc.poll(),
                        "artifact_complete_at": None,
                        "video_export": status,
                        "elapsed_s": max(0.0, time.monotonic() - item["started_monotonic"]),
                        "error": status["error"],
                    })
                break
            if stop_event is not None and not cancel_pending:
                stop_event.wait(poll_interval_s)
            else:
                time.sleep(poll_interval_s)
        return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="独立执行尾期 MP4 视频编码作业并回写归档产物。")
    parser.add_argument("--job", required=True, help="video_job.json 路径")
    parser.add_argument("--run-dir", required=True, help="运行归档目录")
    parser.add_argument("--identity-json", default=None, help="JSON 格式的运行 identity")
    args = parser.parse_args(argv)
    identity = json.loads(args.identity_json) if args.identity_json else {}
    finalize_video_job(args.job, args.run_dir, identity)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
