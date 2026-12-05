"""应用层异步视频导出落盘与后台子进程派发（P0-4，位于 apps 层避免 robot -> apps 逆向依赖）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from ...core.config import DEFAULT_SUBPROCESS_THREAD_ENV
from ...core.contracts import utc_now
from ...core.storage.store import Store
from ...robot.backends.robodojo.video_encode import encode_video_job
from .episode import record_video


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
) -> dict[str, Any]:
    """在独立后台子进程中启动视频编码，注入线程限流并关闭继承 fd 以防占用 GPU 租约。"""
    job_file = Path(job_path)
    root = Path(run_dir)
    log_path = job_file.parent / "video_encode.log"
    env = os.environ.copy()
    for key, value in DEFAULT_SUBPROCESS_THREAD_ENV.items():
        env[key] = value
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    project_root = str(Path(__file__).resolve().parents[3])
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (project_root, existing_pythonpath) if p)
    cmd = [
        python_executable or sys.executable,
        "-u", "-m", "ni_rua.apps.evaluation.video_export",
        "--job", str(job_file),
        "--run-dir", str(root),
        "--identity-json", json.dumps(identity),
    ]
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
