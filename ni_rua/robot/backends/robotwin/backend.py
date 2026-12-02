"""Parent-process ``robotwin`` backend for RoboTwin 2.0 (SAPIEN 3 / ALOHA-AgileX).

Supports three uniform transport topologies over the exact same JSONL protocol:
1. Injected ``rpc_client`` (e.g. ``SimClient`` / ``SocketWorkerClient`` leased from a warm pool).
2. ``socket_path`` / ``transport_uri="unix://<path>"``: connects via ``SocketWorkerClient`` to a
   persistent ``ni_rua.robot.ipc.unified_worker --driver robotwin --socket <path>`` daemon.
3. Standalone subprocess mode (default when neither ``rpc_client`` nor socket is given): spawns
   ``ni_rua.robot.ipc.unified_worker --driver robotwin --stdio`` inside ``config.backend.python``.
"""
from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
from typing import Any

from ....core.observation_policy import ACTOR_PROFILES
from ....core.specs.controller_spec import ControllerCapabilities
from ....core.specs.embodiment_spec import EmbodimentSpec
from ....core.specs.run_contract import BackendExecutionSpec
from ....core.specs.scene_spec import SceneArenaManifest, SupportSurface3D
from ...embodiments.robotwin_aloha_agilex.profile import (
    ROBOTWIN_ALOHA_AGILEX,
    joint_limits_rad as robotwin_joint_limits_rad,
    robotwin_aloha_agilex_profile,
    robotwin_aloha_agilex_spec,
)
from ...ipc import SocketWorkerClient, WorkerProcess
from ...ipc.process import _remote_error_from_wire
from ...motion.batch_contract import validate_batch_action
from ...motion.batch_scheduler import ArmLayout
from . import contract
from .contract import robotwin_controller_capabilities, robotwin_execution_spec
from .driver import (
    DEFAULT_CAMERA_HEIGHT,
    DEFAULT_CAMERA_WIDTH,
    DEFAULT_CONTROL_HZ,
    DEFAULT_TABLE_Z_M,
    DEFAULT_WORKSPACE_MAX_M,
    DEFAULT_WORKSPACE_MIN_M,
    ENVIRONMENT,
    STEP_DOMAIN,
    SUPPORTED_PLANNERS,
    SUPPORTED_RENDER_PROFILES,
)

DEFAULT_MAX_EPISODE_STEPS = 400
DEFAULT_SUITE = "demo_clean"
DEFAULT_TASK = "beat_block_hammer"

RoboTwinWorkerClient = SocketWorkerClient


def _parse_socket_path(socket_path: str | Path | None, transport_uri: str | None) -> str | None:
    if socket_path:
        return str(Path(str(socket_path)).expanduser())
    if transport_uri:
        uri = str(transport_uri).strip()
        if uri.startswith("unix://"):
            return str(Path(uri[len("unix://") :]).expanduser())
        if uri.startswith("/"):
            return str(Path(uri).expanduser())
    return None


class RoboTwinBackend(WorkerProcess):
    """Parent-process RoboTwin 2.0 backend implementing NI-RUA's ``RobotBackend`` interface."""

    robot_description = ROBOTWIN_ALOHA_AGILEX
    compile_action = staticmethod(contract.compile_action)

    def __init__(
        self,
        *,
        config: Any = None,
        python: str | Path | None = None,
        gpu_id: int | str | None = None,
        socket_path: str | Path | None = None,
        transport_uri: str | None = None,
        rpc_client: Any = None,
        suite: str | None = None,
        suite_name: str | None = None,
        task: str | None = None,
        task_name: str | None = None,
        seed: int | None = None,
        eval_seed: int | None = None,
        layout_id: int | None = None,
        render_profile: str = "rt",
        planner: str = "cpu_mplib",
        asset_root: str | Path | None = None,
        robotwin_root: str | Path | None = None,
        seed_cache_path: str | Path | None = None,
        seed_cache_root: str | Path | None = None,
        language_override: str | None = None,
        max_episode_steps: int | None = None,
        stop_on_success: bool | None = None,
        observation_profile: str | None = None,
        tracking_guard: bool | None = None,
        joint_replan: bool | None = None,
        motion_safety_guard: bool | None = None,
        run_dir: str | Path = "runs/robot",
        **_ignored: Any,
    ) -> None:
        from ....core.config import Config

        try:
            from ....core.storage.images import image_settings
        except ModuleNotFoundError:
            image_settings = lambda cfg: dict(cfg)  # noqa: E731

        if config is None:
            config = Config.from_dict(
                {
                    "backend": {
                        "environment": ENVIRONMENT,
                        "robot_model_id": ROBOTWIN_ALOHA_AGILEX.robot_model_id,
                    }
                }
            )
        if config.backend.environment != ENVIRONMENT:
            raise ValueError(f"unsupported_robotwin_environment: {config.backend.environment}")
        if config.backend.robot_model_id != ROBOTWIN_ALOHA_AGILEX.robot_model_id:
            raise ValueError(f"unsupported_robotwin_robot: {config.backend.robot_model_id!r}")

        if render_profile not in SUPPORTED_RENDER_PROFILES:
            raise ValueError(f"unsupported_render_profile:{render_profile!r}")
        if planner not in SUPPORTED_PLANNERS:
            raise ValueError(f"unsupported_planner:{planner!r}")

        self._injected_client = rpc_client
        self.socket_path = _parse_socket_path(socket_path, transport_uri)
        raw_python = python or config.backend.python
        self.python = str(Path(raw_python).expanduser()) if raw_python else ""
        if self._injected_client is None and not self.socket_path and not self.python:
            raise ValueError("robotwin_python_or_socket_required: set backend.python, socket_path, or rpc_client")

        self.gpu_id = config.run.gpu if gpu_id is None else gpu_id
        self.suite = str(suite or suite_name or DEFAULT_SUITE)
        raw_task_val = str(task_name or task or config.run.task or DEFAULT_TASK).strip()
        for sep in ("/", ":"):
            if sep in raw_task_val:
                prefix, remainder = raw_task_val.split(sep, 1)
                if prefix in ("demo_clean", "demo_randomized"):
                    if not (suite or suite_name):
                        self.suite = prefix
                    raw_task_val = remainder.strip()
                    break
        self.task = raw_task_val
        chosen_seed = seed if seed is not None else (eval_seed if eval_seed is not None else config.run.seed)
        self.seed = int(chosen_seed)
        self.layout_id = int(config.run.layout_id if layout_id is None else layout_id)
        self.render_profile = str(render_profile)
        self.planner = str(planner)
        self.asset_root = str(Path(asset_root).expanduser()) if asset_root else None
        self.robotwin_root = str(Path(robotwin_root).expanduser()) if robotwin_root else None
        self.seed_cache_path = str(Path(seed_cache_path).expanduser()) if seed_cache_path else None
        self.seed_cache_root = str(Path(seed_cache_root).expanduser()) if seed_cache_root else None
        self.language_override = str(language_override) if language_override is not None else None

        steps = DEFAULT_MAX_EPISODE_STEPS if max_episode_steps is None else int(max_episode_steps)
        if steps < 1:
            raise ValueError("invalid_max_episode_steps: must be a positive integer")
        self.max_episode_steps = steps
        self.stop_on_success = bool(False if stop_on_success is None else stop_on_success)

        profile = (
            config.features.observation_profile
            if observation_profile in (None, "", "default")
            else observation_profile
        )
        if profile not in ACTOR_PROFILES:
            raise ValueError(f"robotwin_unsupported_observation_profile: {profile}")
        self.observation_profile = profile

        self.image_settings = image_settings(config.images.to_dict())
        self.motion_thresholds = config.embodiment.thresholds.overrides
        eff_tracking_guard = (
            bool(getattr(config.features, "tracking_guard", False))
            if tracking_guard is None
            else tracking_guard
        )
        eff_joint_replan = (
            bool(getattr(config.features, "joint_replan", False))
            if joint_replan is None
            else joint_replan
        )
        eff_motion_safety_guard = (
            bool(getattr(config.features, "motion_safety_guard", True))
            if motion_safety_guard is None
            else motion_safety_guard
        )
        if type(eff_tracking_guard) is not bool:
            raise ValueError("invalid_tracking_guard")
        if type(eff_joint_replan) is not bool:
            raise ValueError("invalid_joint_replan")
        if type(eff_motion_safety_guard) is not bool:
            raise ValueError("invalid_motion_safety_guard")
        self.tracking_guard = eff_tracking_guard
        self.joint_replan = eff_joint_replan
        self.motion_safety_guard = eff_motion_safety_guard
        self._socket_client: SocketWorkerClient | None = None
        super().__init__(run_dir)

    # ---------------------------------------------------- pure hooks ---
    def embodiment_profile(self):
        return robotwin_aloha_agilex_profile(thresholds=self.motion_thresholds)

    def embodiment_spec(self) -> EmbodimentSpec:
        from ..driver_protocol import overlay_profile_onto_spec

        return overlay_profile_onto_spec(robotwin_aloha_agilex_spec(), self.embodiment_profile())

    def controller_capabilities(self) -> ControllerCapabilities:
        return robotwin_controller_capabilities()

    def backend_execution_spec(self) -> BackendExecutionSpec:
        return robotwin_execution_spec()

    def scene_manifest(self) -> SceneArenaManifest:
        caps = self.capabilities if isinstance(self.capabilities, dict) else {}
        raw_manifest = caps.get("scene_manifest")
        if isinstance(raw_manifest, dict):
            surfaces = tuple(
                SupportSurface3D(
                    surface_id=str(s["surface_id"]),
                    kind=s["kind"],
                    origin_m=tuple(float(v) for v in s["origin_m"]),
                    normal_world=tuple(float(v) for v in s["normal_world"]),
                    axis_u_world=tuple(float(v) for v in s["axis_u_world"]),
                    axis_v_world=tuple(float(v) for v in s["axis_v_world"]),
                    polygon_uv_m=(
                        None
                        if s.get("polygon_uv_m") is None
                        else tuple((float(p[0]), float(p[1])) for p in s["polygon_uv_m"])
                    ),
                    fit_rms_m=float(s.get("fit_rms_m", 0.0)),
                    parent_entity_id=s.get("parent_entity_id"),
                )
                for s in raw_manifest.get("prior_support_surfaces", ())
            )
            return SceneArenaManifest(
                environment_id=str(raw_manifest.get("environment_id", ENVIRONMENT)),
                display_name=str(raw_manifest.get("display_name", f"RoboTwin 2.0 ({self.suite})")),
                planning_frame_id=str(raw_manifest.get("planning_frame_id", ROBOTWIN_ALOHA_AGILEX.frame_id)),
                workspace_min_m=tuple(float(v) for v in raw_manifest.get("workspace_min_m", DEFAULT_WORKSPACE_MIN_M)),
                workspace_max_m=tuple(float(v) for v in raw_manifest.get("workspace_max_m", DEFAULT_WORKSPACE_MAX_M)),
                prior_support_surfaces=surfaces,
                cameras=dict(raw_manifest.get("cameras") or {}),
                clock="simulated_steps",
                control_hz=float(raw_manifest.get("control_hz", DEFAULT_CONTROL_HZ)),
                step_domain=str(raw_manifest.get("step_domain", STEP_DOMAIN)),
                per_request_step_limit=raw_manifest.get("per_request_step_limit", 250),
                episode_horizon_steps=raw_manifest.get("episode_horizon_steps", self.max_episode_steps),
            )
        return SceneArenaManifest(
            environment_id=ENVIRONMENT,
            display_name=f"RoboTwin 2.0 ({self.suite})",
            planning_frame_id=ROBOTWIN_ALOHA_AGILEX.frame_id,
            workspace_min_m=DEFAULT_WORKSPACE_MIN_M,
            workspace_max_m=DEFAULT_WORKSPACE_MAX_M,
            prior_support_surfaces=(
                SupportSurface3D(
                    surface_id="table_top",
                    kind="horizontal",
                    origin_m=(0.0, 0.0, DEFAULT_TABLE_Z_M),
                    normal_world=(0.0, 0.0, 1.0),
                    axis_u_world=(1.0, 0.0, 0.0),
                    axis_v_world=(0.0, 1.0, 0.0),
                    polygon_uv_m=((-0.60, -0.40), (0.60, -0.40), (0.60, 0.40), (-0.60, 0.40)),
                    fit_rms_m=0.0,
                    parent_entity_id="table",
                ),
            ),
            cameras={
                "head_camera": {"camera_id": "head_camera", "mount": "fixed", "width": DEFAULT_CAMERA_WIDTH, "height": DEFAULT_CAMERA_HEIGHT},
                "left_camera": {"camera_id": "left_camera", "mount": "eye_in_hand", "arm": "left", "width": DEFAULT_CAMERA_WIDTH, "height": DEFAULT_CAMERA_HEIGHT},
                "right_camera": {"camera_id": "right_camera", "mount": "eye_in_hand", "arm": "right", "width": DEFAULT_CAMERA_WIDTH, "height": DEFAULT_CAMERA_HEIGHT},
            },
            clock="simulated_steps",
            control_hz=DEFAULT_CONTROL_HZ,
            step_domain=STEP_DOMAIN,
            per_request_step_limit=250,
            episode_horizon_steps=self.max_episode_steps,
        )

    @property
    def arm_layout(self) -> ArmLayout:
        return ArmLayout.from_profile(self.embodiment_profile())

    def validate_action(self, action: dict[str, Any]):
        return contract.validate_action(action, self.embodiment_profile())

    def actor_motion_instructions(self) -> str:
        table_z = None
        if isinstance(self.capabilities, dict):
            table_z = (self.capabilities.get("scene_calibration") or {}).get("table_z_m")
        return contract.actor_motion_instructions(self.embodiment_profile(), table_z_m=table_z)

    def joint_limits_rad(self) -> dict[str, list[float]]:
        return {name: list(bounds) for name, bounds in robotwin_joint_limits_rad().items()}

    @property
    def language_instruction(self) -> str | None:
        if isinstance(self.capabilities, dict):
            return (self.capabilities.get("task_metadata") or {}).get("language_instruction")
        return None

    # ----------------------------------------------------- transport ---
    def _episode_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_dir": str(self.run_dir),
            "driver": ENVIRONMENT,
            "suite": self.suite,
            "task": self.task,
            "seed": self.seed,
            "layout_id": self.layout_id,
            "render_profile": self.render_profile,
            "planner": self.planner,
            "observation_profile": self.observation_profile,
            "max_episode_steps": self.max_episode_steps,
            "stop_on_success": self.stop_on_success,
            "image_settings": self.image_settings,
            "motion_thresholds": self.motion_thresholds,
            "tracking_guard": self.tracking_guard,
            "joint_replan": self.joint_replan,
            "motion_safety_guard": self.motion_safety_guard,
        }
        if self.asset_root is not None:
            payload["asset_root"] = self.asset_root
        if self.robotwin_root is not None:
            payload["robotwin_root"] = self.robotwin_root
        if self.seed_cache_path is not None:
            payload["seed_cache_path"] = self.seed_cache_path
        if self.seed_cache_root is not None:
            payload["seed_cache_root"] = self.seed_cache_root
        if self.language_override is not None:
            payload["language_override"] = self.language_override
        return payload

    def _active_client(self) -> Any:
        if self._injected_client is not None:
            return self._injected_client
        return self._socket_client

    def _rpc(
        self,
        operation: str,
        payload: Any = None,
        *,
        timeout: float = 180.0,
        progress: Callable[[dict[str, Any]], None] | None = None,
        cancel: Any = None,
    ) -> Any:
        client = self._active_client()
        if self._injected_client is not None or self.socket_path is not None:
            if client is None:
                raise _remote_error_from_wire("robot_worker_not_running", operation=operation)
            return client.request(operation, payload, timeout=timeout, progress=progress, cancel=cancel)
        return self._request(operation, payload, timeout=timeout, progress=progress, cancel=cancel)

    # ----------------------------------------------------- lifecycle ---
    def start(self) -> dict[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self._injected_client is not None:
            if self.capabilities is not None:
                return self.capabilities
            caps = self._injected_client.request("open_episode", self._episode_payload(), timeout=300.0)
            self.capabilities = caps
            return caps

        if self.socket_path is not None:
            if self._socket_client is not None and self.capabilities is not None:
                return self.capabilities
            client = SocketWorkerClient(self.socket_path)
            try:
                caps = client.request("open_episode", self._episode_payload(), timeout=300.0)
            except BaseException:
                client.close()
                raise
            self._socket_client = client
            self.capabilities = caps
            return caps

        if self.process is not None and self.capabilities is not None and self.process.poll() is None:
            return self.capabilities

        from ....core.config import DEFAULT_SUBPROCESS_THREAD_ENV

        project = str(Path(__file__).resolve().parents[4])
        environment = os.environ.copy()
        for key, value in DEFAULT_SUBPROCESS_THREAD_ENV.items():
            environment.setdefault(key, value)
        environment.setdefault("TBB_NUM_THREADS", "1")
        environment.setdefault("OIDN_NUM_THREADS", "1")
        if self.gpu_id is not None:
            environment["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        py_prefix = Path(self.python).resolve().parent.parent if self.python else None
        extra_pythonpaths: list[str] = [project]
        if self.robotwin_root and (Path(self.robotwin_root) / "envs").is_dir():
            extra_pythonpaths.append(str(Path(self.robotwin_root).resolve()))
        if py_prefix is not None:
            bundled_rw = py_prefix / "RoboTwin"
            if (bundled_rw / "envs").is_dir():
                bundled_str = str(bundled_rw)
                if bundled_str not in extra_pythonpaths:
                    extra_pythonpaths.append(bundled_str)
            nvgfx_shim = py_prefix / "nvgfx_shim"
            if nvgfx_shim.is_dir():
                vk_icd = nvgfx_shim / "icd" / "nvidia_icd.json"
                if vk_icd.is_file():
                    environment.setdefault("VK_ICD_FILENAMES", str(vk_icd))
                egl_vendor = nvgfx_shim / "egl" / "10_nvidia.json"
                if egl_vendor.is_file():
                    environment.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", str(egl_vendor))
                shim_lib = nvgfx_shim / "lib"
                if shim_lib.is_dir():
                    cur_ld = environment.get("LD_LIBRARY_PATH", "")
                    ld_parts = [p for p in cur_ld.split(os.pathsep) if p]
                    shim_lib_str = str(shim_lib)
                    if shim_lib_str not in ld_parts:
                        environment["LD_LIBRARY_PATH"] = os.pathsep.join([shim_lib_str, *ld_parts])

        existing_pp = environment.get("PYTHONPATH", "")
        if existing_pp:
            extra_pythonpaths.append(existing_pp)
        environment.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join(item for item in extra_pythonpaths if item),
        )
        command = [
            self.python,
            "-u",
            "-m",
            "ni_rua.robot.ipc.unified_worker",
            "--driver",
            ENVIRONMENT,
            "--stdio",
            "--render-profile",
            self.render_profile,
            "--planner",
            self.planner,
            "--run-dir",
            str(self.run_dir),
            "--suite",
            self.suite,
            "--task",
            self.task,
            "--seed",
            str(self.seed),
            "--layout-id",
            str(self.layout_id),
            "--observation-profile",
            self.observation_profile,
            "--max-episode-steps",
            str(self.max_episode_steps),
        ]
        if self.asset_root is not None:
            command += ["--asset-root", self.asset_root]
        if self.stop_on_success:
            command.append("--stop-on-success")
        extra_ep = {
            k: v
            for k, v in (
                ("robotwin_root", self.robotwin_root),
                ("seed_cache_path", self.seed_cache_path),
                ("seed_cache_root", self.seed_cache_root),
                ("language_override", self.language_override),
                ("tracking_guard", self.tracking_guard),
                ("joint_replan", self.joint_replan),
                ("motion_safety_guard", self.motion_safety_guard),
            )
            if v is not None
        }
        if extra_ep:
            command += ["--episode-json", json.dumps(extra_ep)]
        return self.start_process(command, cwd=project, environment=environment)

    def observe(self) -> dict[str, Any]:
        with self.operation_lock:
            return self._rpc("observe")

    def preview_motion(self, action: dict[str, Any]) -> dict[str, Any]:
        """Plan a single-arm segment without advancing physics; the cached plan can be executed once."""
        contract.validate_preview_action(action, self.embodiment_profile())
        with self.operation_lock:
            return self._rpc("preview_motion", action, timeout=float(action.get("timeout_s", 60.0)) + 60.0)

    def preview_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        if isinstance(action, dict) and action.get("type") == "BatchAction":
            validate_batch_action(action, self.capabilities, profile=self.embodiment_profile())
            self.validate_action(action)
        with self.operation_lock:
            return self._rpc("preview_batch", action, timeout=float(action.get("timeout_s", 120.0)) + 60.0)

    def reach_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        if isinstance(action, dict) and action.get("type") == "BatchAction":
            validate_batch_action(action, self.capabilities, profile=self.embodiment_profile())
            self.validate_action(action)
        with self.operation_lock:
            return self._rpc("reach_batch", action, timeout=float(action.get("timeout_s", 60.0)) + 30.0)

    def execute_joint_prefix(
        self,
        action: dict[str, Any],
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_flag: Any = None,
    ) -> dict[str, Any]:
        contract.validate_joint_prefix(action, self.embodiment_profile())
        return self.execute(action, progress_callback=progress_callback, cancel_flag=cancel_flag)

    def execute(
        self,
        action: dict[str, Any],
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_flag: Any = None,
    ) -> dict[str, Any]:
        if isinstance(action, dict):
            if action.get("type") == "BatchAction":
                validate_batch_action(action, self.capabilities, profile=self.embodiment_profile())
            self.validate_action(action)
        with self.operation_lock:
            return self._rpc(
                "execute",
                action,
                timeout=float(action.get("timeout_s", 60.0)) + 60.0,
                progress=progress_callback,
                cancel=cancel_flag,
            )

    def validate_reset(self, seed: int = 0, layout_id: int = 0) -> None:
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (seed, layout_id)):
            raise ValueError("seed and layout_id must be nonnegative integers")

    def reset(
        self,
        seed: int = 0,
        layout_id: int = 0,
        *,
        task: str | None = None,
        suite: str | None = None,
        language_override: str | None = None,
    ) -> dict[str, Any]:
        self.validate_reset(seed, layout_id)
        with self.operation_lock:
            self.seed, self.layout_id = int(seed), int(layout_id)
            if task is not None:
                self.task = str(task)
            if suite is not None:
                self.suite = str(suite)
            if language_override is not None:
                self.language_override = str(language_override)
            payload = self._episode_payload()
            res = self._rpc("reset", payload, timeout=180.0)
            if isinstance(res, dict) and isinstance(res.get("capabilities"), dict):
                self.capabilities = res["capabilities"]
            return res

    def evaluate(self, final_check: bool = True, *, settle_steps: int = 10) -> dict[str, Any]:
        with self.operation_lock:
            return self._rpc(
                "evaluate",
                {"final_check": bool(final_check), "settle_steps": int(settle_steps)},
                timeout=120.0,
            )

    def observer_snapshot(self) -> dict[str, Any]:
        with self.operation_lock:
            return self._rpc("observer_snapshot", timeout=60.0)

    def record(self, enabled: bool = True) -> dict[str, Any]:
        with self.operation_lock:
            return self._rpc("record", {"enabled": bool(enabled)}, timeout=30.0)

    def save_video(self) -> dict[str, Any]:
        with self.operation_lock:
            return self._rpc("save_video", timeout=120.0)

    def close(self) -> dict[str, Any]:
        if self._injected_client is not None or self.socket_path is not None:
            client = self._active_client()
            owns_socket = self._injected_client is None
            self._socket_client = None
            self.capabilities = None
            if client is None:
                return {
                    "closed": False,
                    "native_close_acknowledged": False,
                    "pooled_worker_retained": True,
                    "not_started": True,
                    "errors": [],
                }
            errors: list[str] = []
            ack = False
            res: dict[str, Any] = {}
            try:
                raw_res = client.request("close_episode", timeout=30.0)
                if isinstance(raw_res, dict):
                    res = raw_res
                ack = res.get("closed") is True
            except Exception as error:
                errors.append(f"{type(error).__name__}: {error}")
            finally:
                if owns_socket:
                    client.close()
            return {
                "closed": ack,
                "pooled_socket": True,
                "episodes_served": int(res.get("episodes_served", 0)),
                "max_episodes": int(res.get("max_episodes", 0)),
                "needs_recycle": bool(res.get("needs_recycle", False)),
                "native_close_acknowledged": ack,
                "pooled_worker_retained": True,
                "errors": errors,
            }
        return super().close()


RobotBackend = RoboTwinBackend

__all__ = [
    "DEFAULT_MAX_EPISODE_STEPS",
    "DEFAULT_SUITE",
    "DEFAULT_TASK",
    "ENVIRONMENT",
    "RoboTwinBackend",
    "RoboTwinWorkerClient",
    "RobotBackend",
    "robotwin_execution_spec",
]
