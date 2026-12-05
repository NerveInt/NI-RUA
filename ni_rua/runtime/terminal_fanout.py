"""动作终态并发扇出（P0-1 T0 流水线）。

在正式 `terminal_raw` 通过 `publish_observation` 确认发布后，立即并发启动：
1. 后台 `obs3d` 预取（`prefetch_action_attachments`），与后续 `rollout_tracker.finalize`、
   `action_trajectory_feedback` 及 `observation_content` 并发执行，消除串行阻塞；
2. `_action_response` 中的 `action_trajectory_feedback` 与 `observation_content` 并发执行。

严格遵守事实与展示分离：
- 仅在正式确认的 `terminal` 观测发布后启动，严禁对未确认或中间帧扇出；
- 任何渲染或感知异常仅回报不可用/投递错误，绝不触发物理动作重放；
- 每次工具调用结束或运行关闭时必须回收后台线程，避免测试清理期与 `Store.close()` 竞态。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Iterator

from ..core.episode_state import StateSlot, slot_peek, slot_reset, slot_set
from ..core.presentation import feedback_delivery as _feedback_delivery
from ..core.presentation.feedback_delivery import (
    execution_unconfirmed,
    is_clean_completed_receipt,
    resolve_action_image_policy,
)

PENDING_TERMINAL_OBS3D_FANOUT_SLOT: StateSlot = StateSlot(
    "pending_terminal_obs3d_fanout",
    lambda: None,
    scope="episode",
)


@dataclass
class TerminalObs3dFanout:
    """单次动作终态观测的后台 `obs3d` 并发扇出句柄。"""

    observation_id: str
    before_observation_id: str | None
    is_program: bool
    tool_call_id: str | None
    suppress_overlay: bool
    started_at: float
    done: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None
    healthy: bool = False
    error: BaseException | None = None
    completed_at: float | None = None

    def wait(self, timeout_s: float | None = None) -> bool:
        """等待后台 `obs3d` 预取结束，返回是否已完成。"""
        finished = self.done.wait(timeout=timeout_s)
        if finished and self.thread is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=0.5)
        return finished


def _supports_action_obs3d(action: Any) -> bool:
    return isinstance(action, dict) and (
        action.get("type") == "BatchAction" or "hold_native_steps" in action
    )


def _fanout_wait_timeout_s(runtime: Any) -> float:
    from ..perception.external.obs3d import _obs3d_http_slack_s

    features = getattr(getattr(runtime, "config", runtime), "features", runtime)
    timeout_s = float(getattr(features, "obs3d_timeout_s", 10.0))
    return max(0.2, timeout_s + _obs3d_http_slack_s(runtime, timeout_s) + 2.0)


def should_fanout_terminal_obs3d(
    runtime: Any,
    terminal: Any,
    action: Any,
    receipt: Any,
    correlation: dict[str, Any] | None = None,
) -> tuple[bool, bool]:
    """判定已发布终态观测是否适合并发扇出 `obs3d`，并返回 `(eligible, suppress_overlay)`。"""
    if not isinstance(terminal, dict) or not terminal.get("observation_id"):
        return False, False
    if execution_unconfirmed(receipt):
        return False, False
    if not _supports_action_obs3d(action):
        return False, False
    from ..perception.external.obs3d import flags as obs3d_flags

    if not any(obs3d_flags(runtime)):
        return False, False
    corr = correlation or {}
    is_program = bool(corr.get("program_id"))
    if is_program:
        return True, True
    policy = resolve_action_image_policy(runtime, action)
    if policy == "none":
        return True, True
    if policy == "on_anomaly" and is_clean_completed_receipt(receipt):
        return True, True
    return True, False


def start_terminal_obs3d_fanout(
    runtime: Any,
    terminal: dict[str, Any],
    action: dict[str, Any],
    receipt: dict[str, Any],
    correlation: dict[str, Any] | None = None,
) -> TerminalObs3dFanout | None:
    """在正式 `terminal` 发布瞬间立即启动后台 `obs3d` 并发扇出。"""
    drain_terminal_obs3d_fanout(runtime, timeout_s=0.5)
    eligible, suppress_overlay = should_fanout_terminal_obs3d(
        runtime, terminal, action, receipt, correlation
    )
    if not eligible:
        return None
    corr = dict(correlation or {})
    obs_id = str(terminal["observation_id"])
    before_obs_id = action.get("based_on_observation_id")
    ep_state = getattr(runtime, "episode_state", None)
    if before_obs_id and ep_state is not None and not ep_state.is_basis(before_obs_id):
        before_obs_id = None
    fanout = TerminalObs3dFanout(
        observation_id=obs_id,
        before_observation_id=before_obs_id,
        is_program=bool(corr.get("program_id")),
        tool_call_id=corr.get("tool_call_id"),
        suppress_overlay=bool(suppress_overlay),
        started_at=time.monotonic(),
    )

    def _run() -> None:
        from ..perception.external.obs3d import prefetch_action_attachments

        try:
            fanout.healthy = bool(
                prefetch_action_attachments(
                    runtime,
                    terminal,
                    corr,
                    before_observation_id=before_obs_id,
                    suppress_overlay=suppress_overlay,
                )
            )
        except BaseException as error:
            fanout.error = error
            fanout.healthy = False
        finally:
            fanout.completed_at = time.monotonic()
            fanout.done.set()

    thread = threading.Thread(
        target=_run,
        name=f"ni-rua-terminal-obs3d-{obs_id[:8]}",
        daemon=True,
    )
    fanout.thread = thread
    slot_set(runtime, PENDING_TERMINAL_OBS3D_FANOUT_SLOT, fanout)
    thread.start()
    return fanout


def consume_terminal_obs3d_fanout(
    runtime: Any,
    bundle: dict[str, Any],
    correlation: dict[str, Any] | None = None,
    *,
    before_observation_id: str | None = None,
    suppress_overlay: bool | None = None,
) -> tuple[bool, bool]:
    """认领并等待与当前终态观测精确匹配的并发 `obs3d` 扇出任务，返回 `(matched, healthy)`。"""
    fanout = slot_peek(runtime, PENDING_TERMINAL_OBS3D_FANOUT_SLOT, None)
    if not isinstance(fanout, TerminalObs3dFanout):
        return False, False
    corr = correlation or {}
    obs_id = bundle.get("observation_id") if isinstance(bundle, dict) else None
    matched = (
        fanout.observation_id == obs_id
        and fanout.is_program == bool(corr.get("program_id"))
        and fanout.tool_call_id == corr.get("tool_call_id")
        and fanout.before_observation_id == before_observation_id
        and (suppress_overlay is None or fanout.suppress_overlay == bool(suppress_overlay))
    )
    slot_reset(runtime, PENDING_TERMINAL_OBS3D_FANOUT_SLOT)
    finished = fanout.wait(timeout_s=_fanout_wait_timeout_s(runtime))
    if not matched or not finished or fanout.error is not None:
        return False, False
    return True, bool(fanout.healthy)


def drain_terminal_obs3d_fanout(runtime: Any, *, timeout_s: float = 5.0) -> None:
    """回收未消费的终态 `obs3d` 扇出线程，防止跨调用残留或与 `Store.close()` 竞态。"""
    fanout = slot_peek(runtime, PENDING_TERMINAL_OBS3D_FANOUT_SLOT, None)
    slot_reset(runtime, PENDING_TERMINAL_OBS3D_FANOUT_SLOT)
    if isinstance(fanout, TerminalObs3dFanout):
        fanout.wait(timeout_s=timeout_s)


@contextmanager
def enable_terminal_fanout(runtime: Any) -> Iterator[None]:
    """在动作执行与响应构建作用域内开启终态 `obs3d` 并发扇出，退出时强制回收后台线程。"""
    depth = int(getattr(runtime, "_terminal_fanout_depth", 0) or 0)
    try:
        runtime._terminal_fanout_depth = depth + 1
        managed = True
    except Exception:
        managed = False
    try:
        yield
    finally:
        if managed:
            cur = int(getattr(runtime, "_terminal_fanout_depth", 1) or 1)
            runtime._terminal_fanout_depth = max(0, cur - 1)
            if runtime._terminal_fanout_depth == 0:
                drain_terminal_obs3d_fanout(runtime)


def run_action_feedback_concurrently(
    harness: Any,
    action: dict[str, Any],
    receipt: dict[str, Any],
    bundle: dict[str, Any] | None,
    correlation: dict[str, Any],
) -> tuple[Any, list[Any], list[Any] | None, dict[str, float]]:
    """并发构建 `action_trajectory_feedback` 与 `observation_content`。

    仅当终态观测 `bundle` 存在且 `observation_content` 不依赖 `trajectory_feedback`
    补写 `process_trajectory`（即 `receipt` 已有 `process_trajectory` 或策略非 `on_anomaly`）时并发；
    否则保持严格串行语义。任何展示/渲染异常绝不重放物理动作。
    """
    timings: dict[str, float] = {}
    can_overlap = (
        bundle is not None
        and not correlation.get("program_id")
        and bool(getattr(getattr(harness, "config", None), "features", None)
                 and harness.config.features.trajectory_preview)
        and (
            "process_trajectory" in receipt
            or resolve_action_image_policy(harness, action) != "on_anomaly"
        )
    )
    if not can_overlap:
        t0 = time.monotonic()
        trajectory, trajectory_images = _feedback_delivery.action_trajectory_feedback(
            harness, action, receipt, correlation
        )
        timings["trajectory_feedback_s"] = round(time.monotonic() - t0, 4)
        return trajectory, trajectory_images, None, timings

    t_all = time.monotonic()

    def _run_trajectory() -> tuple[Any, list[Any], float]:
        t0 = time.monotonic()
        traj, imgs = _feedback_delivery.action_trajectory_feedback(harness, action, receipt, correlation)
        return traj, imgs, time.monotonic() - t0

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ni-rua-traj-fb") as pool:
        traj_future = pool.submit(_run_trajectory)
        t_obs = time.monotonic()
        try:
            obs_parts = harness.observation_content(
                bundle,
                correlation,
                feedback_action=action,
                feedback_receipt=receipt,
                structured=True,
            )
            timings["observation_content_s"] = round(time.monotonic() - t_obs, 4)
        except Exception:
            # 退出前确保轨迹反馈线程收敛，绝不泄漏后台线程，异常交由上层保持无重放回执契约
            traj_future.result()
            raise
        trajectory, trajectory_images, traj_elapsed = traj_future.result()
    timings["trajectory_feedback_s"] = round(traj_elapsed, 4)
    timings["concurrent_feedback_wall_s"] = round(time.monotonic() - t_all, 4)
    return trajectory, trajectory_images, obs_parts, timings
