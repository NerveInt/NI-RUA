"""RoboDojo Worker 5 Hz 过程帧非阻塞后台落盘与发包器（P0-3 Worker 侧）。

将 5 Hz 过程观测的图像编码、磁盘落盘与 stdout IPC 发包移出 Isaac 物理步进主线程：
- 物理主线程仅做内存态像素/状态快照（复用已缓存步时零拷贝）并 O(1) 入队；
- 必达帧（起止帧、`executed_steps == 1`、`hold_native_steps` 采样帧、终态边界帧）按 FIFO 必达；
- 高负载中间 5 Hz 过程帧采用 Latest-Frame-Wins 丢旧保新，绝不阻塞物理步进；
- 动作退出捕获终态观测前调用 `finish()` 同步收敛，避免乱序或线程泄漏。
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Any, Callable
import uuid


class AsyncWorkerProgressEmitter:
    """Worker 侧非阻塞 5 Hz 过程帧编码与进度推送线程。"""

    def __init__(self, progress_fn: Callable[[dict[str, Any]], None]) -> None:
        self._progress_fn = progress_fn
        self._cond = threading.Condition()
        self._mandatory: deque[Callable[[], dict[str, Any] | None]] = deque()
        self._latest_intermediate: Callable[[], dict[str, Any] | None] | None = None
        self._drop_pending_intermediate = False
        self._closed = False
        self._thread: threading.Thread | None = None
        self.submitted_total = 0
        self.emitted_total = 0
        self.dropped_intermediate = 0
        self.errors_total = 0

    def _ensure_started_locked(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run,
                name="robodojo-progress-emitter",
                daemon=True,
            )
            self._thread.start()

    def submit(self, builder: Callable[[], dict[str, Any] | None], *, mandatory: bool = False) -> None:
        """非阻塞提交一个过程帧构建与发送任务。"""
        with self._cond:
            if self._closed:
                return
            self._ensure_started_locked()
            self.submitted_total += 1
            if mandatory:
                self._mandatory.append(builder)
            elif self._drop_pending_intermediate:
                self.dropped_intermediate += 1
                return
            else:
                if self._latest_intermediate is not None:
                    self.dropped_intermediate += 1
                self._latest_intermediate = builder
            self._cond.notify()

    def finish(self, *, timeout_s: float = 15.0, drop_pending_intermediate: bool = True) -> dict[str, int]:
        """丢弃未启动的中间帧，等待必达帧与当前在途帧发包完成后退出线程。"""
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
                emitted_total=self.emitted_total,
                dropped_intermediate=self.dropped_intermediate,
                errors_total=self.errors_total,
            )

    def _next_locked(self) -> Callable[[], dict[str, Any] | None] | None:
        if self._mandatory:
            return self._mandatory.popleft()
        if not self._drop_pending_intermediate and self._latest_intermediate is not None:
            fn = self._latest_intermediate
            self._latest_intermediate = None
            return fn
        return None

    def _run(self) -> None:
        while True:
            with self._cond:
                builder = self._next_locked()
                while builder is None and not self._closed:
                    self._cond.wait()
                    builder = self._next_locked()
                if builder is None and self._closed:
                    return
            try:
                payload = builder()
                if payload is not None:
                    self._progress_fn(payload)
                    with self._cond:
                        self.emitted_total += 1
            except Exception:
                with self._cond:
                    self.errors_total += 1


def capture_progress_snapshot(worker: Any) -> dict[str, Any]:
    """在 Isaac 物理主线程上采集 5 Hz 过程帧的纯内存快照（不执行 JPEG 编码与落盘）。"""
    from ni_rua.core.observation_policy import actor_robot_state, allows_depth

    legacy_png = bool(getattr(worker, "legacy_png_ipc", False))
    cached = worker._reusable_step_capture(legacy_png)
    if cached is not None:
        cached_cameras = [dict(item) for item in cached["cameras"]]
        raw_instruction = cached["raw"].get("instruction") if isinstance(cached.get("raw"), dict) else None
        raw_vision = None
    else:
        worker.obs.render_for_capture()
        raw = worker.obs.get_obs([0])[0]
        cached_cameras = None
        raw_instruction = raw.get("instruction")
        need_depth = allows_depth(worker.observation_profile)
        raw_vision = {}
        for camera_id, values in raw["vision"].items():
            entry: dict[str, Any] = {
                "color": worker.np.asarray(values["color"], dtype=worker.np.uint8).copy(),
            }
            if need_depth:
                if "depth" not in values:
                    raise ValueError(
                        "rgbd_profile_requires_native_depth:" + camera_id + ":fields=" + ",".join(sorted(values))
                    )
                manager = worker.env.camera_manager
                camera = manager.cameras[0][manager.camera_names[0].index(camera_id)]
                entry["depth"] = worker.np.asarray(values["depth"], dtype=worker.np.float32).copy()
                entry["clip_m"] = tuple(float(v) for v in camera.get_clipping_range())
            raw_vision[camera_id] = entry

    raw_state = worker.state()
    camera_poses = None
    if worker.camera_calibration is not None:
        cam_ids = (
            [item["camera_id"] for item in cached_cameras]
            if cached_cameras is not None
            else list((raw_vision or {}).keys())
        )
        camera_poses = {
            cid: {
                key: value
                for key, value in worker._camera_pose(cid).items()
                if key != "native_usd_pose_diagnostic"
            }
            for cid in cam_ids
        }
    return {
        "legacy_png": legacy_png,
        "cached_cameras": cached_cameras,
        "raw_vision": raw_vision,
        "raw_instruction": raw_instruction,
        "robot_state": (
            actor_robot_state(raw_state, "rgb_proprio_v1")
            if worker.observation_profile == "rgb_proprio_v1"
            else raw_state
        ),
        "sim_step": worker.control_step,
        "control_dt_s": float(worker.env.dt),
        "sim_time_s": float(worker.env.sim.sim.current_time),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "camera_poses": camera_poses,
    }


def materialize_progress_observation(worker: Any, snapshot: dict[str, Any]) -> dict[str, Any]:
    """在后台线程上将内存快照编码/硬链接落盘，构建与 `observe()` 等价的过程观测载荷。"""
    from PIL import Image
    from ni_rua.core.observation_policy import allows_depth
    from ni_rua.core.storage.images import camera_path, encode_image
    from ni_rua.robot.backends.robodojo.robot_worker import save_depth_capture

    observation_id = "raw-" + str(uuid.uuid4())
    directory = Path(worker.directory) / "observations" / observation_id
    directory.mkdir(parents=True)
    legacy_png = bool(snapshot["legacy_png"])
    cameras: list[dict[str, Any]] = []

    if snapshot["cached_cameras"] is not None:
        for source_cam in snapshot["cached_cameras"]:
            camera_id = source_cam["camera_id"]
            width, height = int(source_cam["width"]), int(source_cam["height"])
            if legacy_png:
                path = directory / f"{camera_id}.png"
                worker._link_capture_file(camera_path(source_cam), path)
                image_fields: dict[str, Any] = {"png_path": str(path)}
            else:
                path = directory / f"{camera_id}.jpg"
                worker._link_capture_file(camera_path(source_cam), path)
                image_fields = {"rgb_path": str(path), "image_encoding": dict(source_cam["image_encoding"])}
            cameras.append(
                {
                    "camera_id": camera_id,
                    "frame_id": f"{observation_id}-{camera_id}",
                    **image_fields,
                    "width": width,
                    "height": height,
                    "pixel_transform": "identity",
                    "capture_alignment": "physics paused; native zero-delay camera delivery fence",
                    "delivered_to_actor": False,
                }
            )
    else:
        need_depth = allows_depth(worker.observation_profile)
        for camera_id, values in (snapshot["raw_vision"] or {}).items():
            image = values["color"]
            height, width = int(image.shape[0]), int(image.shape[1])
            if legacy_png:
                path = directory / f"{camera_id}.png"
                Image.fromarray(image).save(path)
                image_fields = {"png_path": str(path)}
            else:
                path = directory / f"{camera_id}.jpg"
                data, encoding = encode_image(Image.fromarray(image), worker.image_settings, storage=True)
                path.write_bytes(data)
                image_fields = {"rgb_path": str(path), "image_encoding": encoding}
            cam_entry: dict[str, Any] = {
                "camera_id": camera_id,
                "frame_id": f"{observation_id}-{camera_id}",
                **image_fields,
                "width": width,
                "height": height,
                "pixel_transform": "identity",
                "capture_alignment": "physics paused; native zero-delay camera delivery fence",
                "delivered_to_actor": False,
            }
            if need_depth:
                cam_entry.update(
                    save_depth_capture(
                        directory / f"{camera_id}.depth.npz",
                        values["depth"],
                        (height, width),
                        values["clip_m"],
                    )
                )
            cameras.append(cam_entry)

    observation: dict[str, Any] = {
        "raw_observation_id": observation_id,
        "data_origin": "robodojo_runtime",
        "world_kind": "observed",
        "observation_profile": worker.observation_profile,
        "robot_model_id": worker.robot_description.robot_model_id,
        "cameras": cameras,
        "robot_state": snapshot["robot_state"],
        "sim_step": snapshot["sim_step"],
        "step_domain": "adapter_control_step",
        "control_dt_s": snapshot["control_dt_s"],
        "sim_time_s": snapshot["sim_time_s"],
        "captured_at": snapshot["captured_at"],
        "instruction": snapshot["raw_instruction"],
        "versions": worker.versions,
    }
    if worker.camera_calibration is not None and snapshot["camera_poses"] is not None:
        observation.update(
            camera_calibration=worker.camera_calibration,
            robot_model=worker.robot_model,
            camera_pose_sample={
                "reference_frame_id": worker.robot_description.frame_id,
                "sim_step": snapshot["sim_step"],
                "step_domain": "adapter_control_step",
                "cameras": {
                    item["camera_id"]: {
                        **snapshot["camera_poses"][item["camera_id"]],
                        "frame_id": item["frame_id"],
                    }
                    for item in cameras
                },
            },
        )
    return observation
