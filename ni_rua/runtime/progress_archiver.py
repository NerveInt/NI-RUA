"""5 Hz 过程帧非阻塞后台归档队列（P0-3 Harness 侧）。

将 `Harness.execute` 的 `progress` 回调从 IPC 读线程（`WorkerProcess._read`）解耦：
- 读线程只执行 O(1) 内存入队，绝不执行图像编码、SHA256、SQLite 或 `SceneStore` 落盘；
- 必达帧（起止帧、`executed_steps == 1`、`hold_native_steps` 采样帧、非执行态事件与显式关键帧）
  进入 FIFO 队列保证完整归档；
- 高负载中间 5 Hz 过程帧采用 Latest-Frame-Wins 单槽覆盖，丢旧保新；
- 物理动作返回后立即停止未启动中间帧并等待在途及必达帧收敛，确保零线程泄漏与测试 LIFO 清理安全。
"""
from __future__ import annotations

from collections import deque
import threading
from typing import Any, Callable


class AsyncProgressArchiver:
    """动作执行期 5 Hz 过程观测的非阻塞后台归档器。"""

    def __init__(self, handler: Callable[[dict[str, Any], dict[str, Any] | None], None]) -> None:
        self._handler = handler
        self._cond = threading.Condition()
        self._mandatory: deque[tuple[dict[str, Any], dict[str, Any] | None]] = deque()
        self._latest_intermediate: tuple[dict[str, Any], dict[str, Any] | None] | None = None
        self._drop_pending_intermediate = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self.submitted_total = 0
        self.mandatory_total = 0
        self.archived_total = 0
        self.dropped_intermediate = 0
        self.errors_total = 0

    def _ensure_started_locked(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run,
                name="ni-rua-progress-archiver",
                daemon=True,
            )
            self._thread.start()

    def submit(
        self,
        value: dict[str, Any],
        *,
        raw_observation: dict[str, Any] | None = None,
        mandatory: bool = False,
    ) -> None:
        """非阻塞提交一条过程更新；中间帧采用 Latest-Frame-Wins 覆盖未消费旧帧。"""
        with self._cond:
            if self._closed:
                return
            self._ensure_started_locked()
            self.submitted_total += 1
            if mandatory:
                self.mandatory_total += 1
                self._mandatory.append((value, raw_observation))
            elif self._drop_pending_intermediate:
                self.dropped_intermediate += 1
                return
            else:
                if self._latest_intermediate is not None:
                    self.dropped_intermediate += 1
                self._latest_intermediate = (value, raw_observation)
            self._cond.notify()

    def stop_intermediate(self) -> None:
        """丢弃尚未开始归档的中间过程帧（动作终态帧已到达时调用）。"""
        with self._cond:
            self._drop_pending_intermediate = True
            if self._latest_intermediate is not None:
                self._latest_intermediate = None
                self.dropped_intermediate += 1

    def finish(self, *, timeout_s: float = 15.0, drop_pending_intermediate: bool = True) -> dict[str, int]:
        """关闭队列并等待所有必达帧与当前在途帧归档完成，返回内部统计指标。"""
        with self._cond:
            if drop_pending_intermediate:
                self._drop_pending_intermediate = True
                if self._latest_intermediate is not None:
                    self._latest_intermediate = None
                    self.dropped_intermediate += 1
            self._closed = True
            self._cond.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout_s)
        return self.stats()

    def stats(self) -> dict[str, int]:
        with self._cond:
            return dict(
                submitted_total=self.submitted_total,
                mandatory_total=self.mandatory_total,
                archived_total=self.archived_total,
                dropped_intermediate=self.dropped_intermediate,
                errors_total=self.errors_total,
            )

    def _next_item_locked(self) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
        if self._mandatory:
            return self._mandatory.popleft()
        if not self._drop_pending_intermediate and self._latest_intermediate is not None:
            item = self._latest_intermediate
            self._latest_intermediate = None
            return item
        return None

    def _run(self) -> None:
        while True:
            with self._cond:
                item = self._next_item_locked()
                while item is None and not self._closed:
                    self._cond.wait()
                    item = self._next_item_locked()
                if item is None and self._closed:
                    return
            value, raw_observation = item
            try:
                self._handler(value, raw_observation)
                with self._cond:
                    self.archived_total += 1
            except Exception:
                with self._cond:
                    self.errors_total += 1
