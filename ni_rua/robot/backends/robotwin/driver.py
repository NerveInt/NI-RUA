"""RoboTwin 2.0 SAPIEN 3 ``EnvironmentBackendDriver`` with all production runtime fixes.

Pure Python 3.10+ + NumPy at import time (Gate 0B compliant: zero SAPIEN, mplib,
cuRobo, PyTorch, or RoboTwin imports at module load time).

Production fixes integrated:
1. Shared process-global SAPIEN ``Engine`` + ``SapienRenderer`` (``render_profile`` in
   ``{"rt", "default"}``), lean 3-camera rendering (``head_camera``, ``left_camera``,
   ``right_camera`` at ``Large_D435`` 640x480), acyclic ``check_arm_function``, and
   explicit ``env.scene = None; del env; gc.collect()`` + ``sapien_clear_cache()`` every 3 eps.
2. Default 0-cuRobo ``cpu_mplib`` planner (``GripperOnlyPlanner`` + CPU ``MplibPlanner``
   with dynamic ``0.74 + table_z_bias`` table box) + optional ``shared_curobo`` planner.
3. Strictly measured proprioception (``get_{left,right}_arm_real_jointState()`` +
   ``entity.get_qvel()``), ``ACTION_REMAP``, OpenCV RDF extrinsics
   (``cam2world_gl @ diag(1, -1, -1, 1)``), and raw metric depth in metres
   (``-camera.get_picture("Position")[..., 2]``).
4. ``seed-cache-v2`` expert-state restoration, deterministic instruction selection,
   synchronized dual-arm TOPP (no zero-delta drop), ``UnStableError -> valid_episode=False``,
   observer-only E-SPR ``subgoal_summary``, and GiGPO ``observer_anchor_timeline``.
"""
from __future__ import annotations

from collections.abc import Callable
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import threading
import weakref
from typing import Any

import numpy as np

from ....core.specs.controller_spec import ControllerCapabilities
from ....core.specs.embodiment_spec import EmbodimentSpec
from ....core.specs.scene_spec import SceneArenaManifest, SupportSurface3D
from ...embodiments.robotwin_aloha_agilex.profile import (
    ARMS,
    LEFT_BASE_LINK,
    LEFT_TCP_LINK,
    RIGHT_BASE_LINK,
    RIGHT_TCP_LINK,
    ROBOTWIN_ALOHA_AGILEX,
    fk as robotwin_fk,
    ik as robotwin_ik,
    robotwin_aloha_agilex_default_mounts,
    robotwin_aloha_agilex_profile,
    robotwin_aloha_agilex_spec,
)
from ..driver_protocol import CameraFrame, LowLevelCommand, RawRobotSnapshot
from .control_sync import (
    ACTION_REMAP,
    GRIPPER_MAX_APERTURE_M,
    aperture_m_from_finger_joints,
    build_synchronized_dual_arm_trajectory,
    convert_gl_cam2world_to_cv,
    extract_measured_arm_state,
    joint_m_to_normalized_gripper,
    normalized_gripper_to_joint_m,
    remap_policy_qpos_to_robotwin,
    sapien_depth_m_from_position,
)
from .progress import RoboTwinProgressTracker

ENVIRONMENT = "robotwin"
STEP_DOMAIN = "robotwin_control_step"
DEFAULT_CONTROL_HZ = 25.0
DEFAULT_PHYSICS_DT_S = 1.0 / 250.0
DEFAULT_SUBSTEPS_PER_CONTROL = 10
DEFAULT_CAMERA_IDS: tuple[str, ...] = ("head_camera", "left_camera", "right_camera")
DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
DEFAULT_TABLE_Z_M = 0.74
DEFAULT_WORKSPACE_MIN_M: tuple[float, float, float] = (-0.65, -0.50, 0.65)
DEFAULT_WORKSPACE_MAX_M: tuple[float, float, float] = (0.65, 0.50, 1.40)
CACHE_CLEAR_EVERY_N_EPISODES = 3
SUPPORTED_RENDER_PROFILES = ("rt", "default")
SUPPORTED_PLANNERS = ("cpu_mplib", "shared_curobo")


class _SharedSapien:
    """Process-global SAPIEN Engine and SapienRenderer reused across episodes."""

    engine: Any = None
    renderer: Any = None
    render_profile: str | None = None
    engine_patched: bool = False
    lean_cameras_patched: bool = False
    planner_mode_patched: str | None = None
    shared_curobo_cache: dict[str, Any] = {}


class _UnusedCameraStub:
    """Drop-in no-op stand-in for unused RoboTwin cameras."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.entity = self

    def set_pose(self, _pose: Any) -> None:
        return None

    def set_local_pose(self, _pose: Any) -> None:
        return None

    def update_picture(self) -> None:
        return None

    def take_picture(self) -> None:
        return None


class _LeanCameraScene:
    """Scene wrapper that skips observer/world/front cameras, keeping only 3 active cameras."""

    UNUSED_CAMERAS = frozenset({"observer_camera", "world_camera1", "world_camera2", "front_camera"})

    def __init__(self, scene: Any) -> None:
        self._scene = scene

    def add_camera(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name in self.UNUSED_CAMERAS:
            return _UnusedCameraStub(name)
        return self._scene.add_camera(name, *args, **kwargs)

    def add_mounted_camera(self, name: str, *args: Any, **kwargs: Any) -> Any:
        if name in self.UNUSED_CAMERAS:
            return _UnusedCameraStub(name)
        return self._scene.add_mounted_camera(name, *args, **kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._scene, attr)


class _GripperOnlyPlanner:
    """Zero-cuRobo gripper interpolator matching RoboTwin's CuroboPlanner.plan_grippers."""

    def __init__(self, robot_origin_pose: Any, active_joints_name: Any, all_joints: Any, yml_path: Any = None) -> None:
        self.robot_origion_pose = robot_origin_pose
        self.active_joints_name = active_joints_name
        self.all_joints = all_joints
        self.yml_path = yml_path

    def plan_grippers(self, now_val: float, target_val: float) -> dict[str, Any]:
        num_step = 200
        vals = np.linspace(float(now_val), float(target_val), num_step)
        return {
            "num_step": num_step,
            "per_step": (float(target_val) - float(now_val)) / num_step,
            "result": vals,
        }

    def plan_path(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "DisabledInCpuMplibMode"}

    def plan_batch(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "DisabledInCpuMplibMode"}

    def update_point_cloud(self, *args: Any, **kwargs: Any) -> None:
        return None


def _is_unstable_error(exc: BaseException) -> bool:
    """Detect RoboTwin ``UnStableError`` without hard-importing RoboTwin modules."""
    for cls in type(exc).__mro__:
        if cls.__name__ == "UnStableError":
            return True
    return "unstableerror" in type(exc).__name__.lower()


def _deterministic_instruction(task_name: str, suite: str, seed: int, candidates: list[str] | None) -> str:
    """Deterministically pick an instruction without touching Python's global RNG."""
    cleaned = [str(c).strip() for c in (candidates or []) if isinstance(c, str) and str(c).strip()]
    if not cleaned:
        pretty = str(task_name or "robotwin_task").replace("_", " ").strip()
        return f"Complete the manipulation task: {pretty}."
    digest_bytes = hashlib.sha256(f"{task_name}|{suite}|{int(seed)}".encode("utf-8")).digest()
    idx = int.from_bytes(digest_bytes[:8], "big") % len(cleaned)
    return cleaned[idx]


def _restore_seed_cache_expert_state(task_env: Any, task_name: str, episode_info: dict[str, Any] | None = None) -> None:
    """Restore task-specific expert attributes needed by ``check_success()`` when skipping ``play_once``."""
    if isinstance(episode_info, dict) and hasattr(task_env, "info") and isinstance(task_env.info, dict):
        task_env.info.setdefault("info", {}).update(episode_info)

    if task_name == "open_laptop":
        try:
            from envs.utils import ArmTag, get_face_prod

            face_product = get_face_prod(task_env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
            task_env.arm_tag = ArmTag("left" if face_product > 0 else "right")
        except Exception:
            pass
    elif task_name == "place_object_scale":
        try:
            from envs.utils import ArmTag

            task_env.arm_tag = ArmTag("right" if task_env.object.get_pose().p[0] > 0 else "left")
        except Exception:
            pass
    elif task_name == "put_object_cabinet":
        try:
            from envs.utils import ArmTag

            task_env.arm_tag = ArmTag("right" if task_env.object.get_pose().p[0] > 0 else "left")
            task_env.origin_z = float(task_env.object.get_pose().p[2])
        except Exception:
            pass


def _break_check_arm_cycles(task_env: Any) -> None:
    """Replace cyclic bound-method ``check_arm_function`` references with a weakref wrapper."""
    if task_env is None or not hasattr(task_env, "check_arm_function"):
        return
    fn = getattr(task_env, "check_arm_function", None)
    if fn is None or getattr(fn, "__self__", None) is not task_env:
        return
    func = fn.__func__
    env_ref = weakref.ref(task_env)

    def _acyclic_check_arm(*args: Any, **kwargs: Any) -> Any:
        ref = env_ref()
        if ref is None:
            return None
        return func(ref, *args, **kwargs)

    task_env.check_arm_function = _acyclic_check_arm


def _resolve_robotwin_root(explicit_root: str | Path | None = None) -> Path | None:
    candidates = [
        explicit_root,
        os.environ.get("EAI_ROBOTWIN_ROOT"),
        os.environ.get("ROBOTWIN_ROOT"),
        "/kairos_vepfs_volc/action/liwenhao/projects/FastWAM/third_party/RoboTwin",
    ]
    for item in candidates:
        if not item:
            continue
        path = Path(str(item)).expanduser()
        if (path / "envs").is_dir():
            return path
    return None


def _ensure_robotwin_sys_path(robotwin_root: Path | None) -> None:
    if robotwin_root is None:
        return
    root_str = str(robotwin_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _install_shared_sapien(render_profile: str) -> None:
    """Patch ``Base_Task.setup_scene`` to reuse one process-global SAPIEN Engine/Renderer."""
    import sapien.core as sapien
    from envs._base_task import Base_Task

    if render_profile not in SUPPORTED_RENDER_PROFILES:
        raise ValueError(f"unsupported_render_profile:{render_profile!r}")

    if _SharedSapien.engine is None:
        if render_profile == "rt":
            sapien.render.set_camera_shader_dir("rt")
            sapien.render.set_ray_tracing_samples_per_pixel(32)
            sapien.render.set_ray_tracing_path_depth(8)
            sapien.render.set_ray_tracing_denoiser("oidn")
        else:
            sapien.render.set_camera_shader_dir("default")
        _SharedSapien.engine = sapien.Engine()
        _SharedSapien.renderer = sapien.SapienRenderer()
        _SharedSapien.engine.set_renderer(_SharedSapien.renderer)
        _SharedSapien.render_profile = render_profile

    if _SharedSapien.engine_patched:
        return

    def setup_scene_shared(self: Any, **kwargs: Any) -> None:
        self.engine = _SharedSapien.engine
        self.renderer = _SharedSapien.renderer
        scene_config = sapien.SceneConfig()
        self.scene = self.engine.create_scene(scene_config)
        self.scene.set_timestep(kwargs.get("timestep", DEFAULT_PHYSICS_DT_S))
        self.scene.add_ground(kwargs.get("ground_height", 0))
        self.scene.default_physical_material = self.scene.create_physical_material(
            kwargs.get("static_friction", 0.5),
            kwargs.get("dynamic_friction", 0.5),
            kwargs.get("restitution", 0),
        )
        self.scene.set_ambient_light(kwargs.get("ambient_light", [0.5, 0.5, 0.5]))
        shadow = kwargs.get("shadow", True)
        direction_lights = kwargs.get("direction_lights", [[[0, 0.5, -1], [0.5, 0.5, 0.5]]])
        self.direction_light_lst = []
        for direction_light in direction_lights:
            color = direction_light[1]
            if getattr(self, "random_light", False):
                color = [float(np.random.rand()), float(np.random.rand()), float(np.random.rand())]
            self.direction_light_lst.append(
                self.scene.add_directional_light(direction_light[0], color, shadow=shadow)
            )
        point_lights = kwargs.get("point_lights", [[[1, 0, 1.8], [1, 1, 1]], [[-1, 0, 1.8], [1, 1, 1]]])
        self.point_light_lst = []
        for point_light in point_lights:
            color = point_light[1]
            if getattr(self, "random_light", False):
                color = [float(np.random.rand()), float(np.random.rand()), float(np.random.rand())]
            self.point_light_lst.append(
                self.scene.add_point_light(point_light[0], color, shadow=shadow)
            )

    Base_Task.setup_scene = setup_scene_shared
    _SharedSapien.engine_patched = True


def _install_lean_cameras() -> None:
    """Patch ``Base_Task.load_camera`` so unused observer/world/front cameras are never created."""
    if _SharedSapien.lean_cameras_patched:
        return
    from envs._base_task import Base_Task

    orig_load_camera = Base_Task.load_camera

    def load_camera_lean(self: Any, **kwargs: Any) -> Any:
        scene = self.scene
        self.scene = _LeanCameraScene(scene)
        try:
            return orig_load_camera(self, **kwargs)
        finally:
            self.scene = scene

    Base_Task.load_camera = load_camera_lean
    _SharedSapien.lean_cameras_patched = True


def _install_planner_mode(planner_mode: str) -> None:
    """Patch ``Robot.set_planner`` to use 0-cuRobo ``cpu_mplib`` (default) or ``shared_curobo``."""
    if planner_mode not in SUPPORTED_PLANNERS:
        raise ValueError(f"unsupported_planner_mode:{planner_mode!r}")
    if _SharedSapien.planner_mode_patched == planner_mode:
        return

    from envs.robot.planner import MplibPlanner
    from envs.robot.robot import Robot

    if planner_mode == "cpu_mplib":
        def patched_set_planner_cpu(self: Any, scene: Any = None) -> None:
            self.communication_flag = False
            self.left_planner = _GripperOnlyPlanner(
                self.left_entity_origion_pose,
                self.left_arm_joints_name,
                [j.get_name() for j in self.left_entity.get_active_joints()],
                yml_path=None,
            )
            self.right_planner = _GripperOnlyPlanner(
                self.right_entity_origion_pose,
                self.right_arm_joints_name,
                [j.get_name() for j in self.right_entity.get_active_joints()],
                yml_path=None,
            )
            if getattr(self, "need_topp", True):
                self.left_mplib_planner = MplibPlanner(
                    self.left_urdf_path,
                    self.left_srdf_path,
                    self.left_move_group,
                    self.left_entity_origion_pose,
                    self.left_entity,
                    self.left_planner_type,
                    scene,
                )
                self.right_mplib_planner = MplibPlanner(
                    self.right_urdf_path,
                    self.right_srdf_path,
                    self.right_move_group,
                    self.right_entity_origion_pose,
                    self.right_entity,
                    self.right_planner_type,
                    scene,
                )

        Robot.set_planner = patched_set_planner_cpu
        _SharedSapien.planner_mode_patched = planner_mode
        return

    # Optional shared_curobo mode: skip batch MotionGen warmup and cache planners per process
    from envs.robot import planner as planner_module
    import envs._GLOBAL_CONFIGS as CONFIGS

    if hasattr(planner_module, "MotionGen"):
        real_motion_gen = planner_module.MotionGen

        def _eval_motion_gen(config: Any) -> Any:
            impl = real_motion_gen(config)
            real_warmup = impl.warmup

            def _warmup(*args: Any, **kwargs: Any) -> Any:
                if (args and args[0]) or kwargs.get("batch"):
                    return None
                return real_warmup(*args, **kwargs)

            impl.warmup = _warmup
            return impl

        planner_module.MotionGen = _eval_motion_gen

    orig_set_planner = Robot.set_planner
    cache = _SharedSapien.shared_curobo_cache

    def patched_set_planner_curobo(self: Any, scene: Any = None) -> None:
        left_yml = os.path.join(CONFIGS.ROOT_PATH, self.left_curobo_yml_path)
        right_yml = os.path.join(CONFIGS.ROOT_PATH, self.right_curobo_yml_path)
        comm_flag = left_yml != right_yml
        if getattr(self, "is_dual_arm", True):
            left_yml = left_yml.replace("curobo.yml", "curobo_left.yml")
            right_yml = right_yml.replace("curobo.yml", "curobo_right.yml")
        origins = (
            np.asarray(self.left_entity_origion_pose.p, dtype=np.float64),
            np.asarray(self.left_entity_origion_pose.q, dtype=np.float64),
            np.asarray(self.right_entity_origion_pose.p, dtype=np.float64),
            np.asarray(self.right_entity_origion_pose.q, dtype=np.float64),
        )
        cached = cache.get("planners")
        cached_origins = cache.get("origins")
        reuse = (
            cached is not None
            and not comm_flag
            and (cached[0].yml_path, cached[1].yml_path) == (left_yml, right_yml)
            and cached_origins is not None
            and all(np.array_equal(a, b) for a, b in zip(cached_origins, origins))
        )
        if reuse:
            self.communication_flag = False
            self.left_planner, self.right_planner = cached
        else:
            orig_set_planner(self, scene=scene)
            if not comm_flag:
                cache["planners"] = (self.left_planner, self.right_planner)
                cache["origins"] = origins
            return
        if getattr(self, "need_topp", True):
            self.left_mplib_planner = MplibPlanner(
                self.left_urdf_path,
                self.left_srdf_path,
                self.left_move_group,
                self.left_entity_origion_pose,
                self.left_entity,
                self.left_planner_type,
                scene,
            )
            self.right_mplib_planner = MplibPlanner(
                self.right_urdf_path,
                self.right_srdf_path,
                self.right_move_group,
                self.right_entity_origion_pose,
                self.right_entity,
                self.right_planner_type,
                scene,
            )

    Robot.set_planner = patched_set_planner_curobo
    _SharedSapien.planner_mode_patched = planner_mode


def _sync_mplib_table_box(env: Any, table_z_m: float) -> None:
    """Update CPU MplibPlanner table collision box to match dynamic ``0.74 + table_z_bias``."""
    robot = getattr(env, "robot", None)
    if robot is None:
        return
    for attr in ("left_mplib_planner", "right_mplib_planner"):
        mpl = getattr(robot, attr, None)
        if mpl is None:
            continue
        try:
            if hasattr(mpl, "add_box_obstacle"):
                mpl.add_box_obstacle(
                    extents=[1.2, 0.8, 0.04],
                    pose=[0.0, 0.0, float(table_z_m) - 0.02, 1.0, 0.0, 0.0, 0.0],
                    name="robotwin_dynamic_table",
                )
        except Exception:
            pass


def _sapien_clear_cache() -> None:
    try:
        from sapien.render import clear_cache

        clear_cache()
    except Exception:
        pass


def robotwin_controller_capabilities() -> ControllerCapabilities:
    return ControllerCapabilities(
        control_mode="joint_position",
        execution_semantics="cached_trajectory_replay",
        supports_variable_stiffness=False,
        nominal_translational_kp_n_per_m=None,
        max_step_pos_delta_m=0.05,
        max_step_ori_delta_rad=0.35,
        has_gravity_sag=False,
        native_action_hz=DEFAULT_CONTROL_HZ,
    )


class RoboTwinDriver:
    """Thin ``EnvironmentBackendDriver`` for RoboTwin 2.0 (SAPIEN 3 / PhysX)."""

    def __init__(
        self,
        *,
        render_profile: str = "rt",
        planner: str = "cpu_mplib",
        asset_root: str | Path | None = None,
        robotwin_root: str | Path | None = None,
        seed_cache_root: str | Path | None = None,
        max_episodes_before_recycle: int = 30,
    ) -> None:
        if render_profile not in SUPPORTED_RENDER_PROFILES:
            raise ValueError(f"unsupported_render_profile:{render_profile!r}")
        if planner not in SUPPORTED_PLANNERS:
            raise ValueError(f"unsupported_planner:{planner!r}")

        self.render_profile = str(render_profile)
        self.planner = str(planner)
        self.asset_root = Path(str(asset_root)).expanduser() if asset_root else None
        self.robotwin_root = _resolve_robotwin_root(robotwin_root)
        self.seed_cache_root = Path(str(seed_cache_root)).expanduser() if seed_cache_root else None
        self.max_episodes_before_recycle = max(0, int(max_episodes_before_recycle))

        self.embodiment_spec: EmbodimentSpec = robotwin_aloha_agilex_spec()
        self.controller_capabilities: ControllerCapabilities = robotwin_controller_capabilities()

        self._env: Any = None
        self._task_name: str = ""
        self._suite: str = "demo_clean"
        self._seed: int = 0
        self._layout_id: int = 0
        self._max_episode_steps: int = 400
        self._stop_on_success: bool = False
        self._instruction: str = ""
        self._table_z_m: float = DEFAULT_TABLE_Z_M
        self._control_step: int = 0
        self._episodes_opened: int = 0
        self._valid_episode: bool = True
        self._unstable_reason: str | None = None
        self._episode_succeeded: bool = False
        self._manifest: SceneArenaManifest | None = None
        self._progress: RoboTwinProgressTracker = RoboTwinProgressTracker("")
        self._last_grip_cmd: dict[str, float] = {"left": 1.0, "right": 1.0}
        self._orig_cwd: str | None = None

    @property
    def valid_episode(self) -> bool:
        return bool(self._valid_episode)

    def _build_manifest(self) -> SceneArenaManifest:
        table_surface = SupportSurface3D(
            surface_id="table_top",
            kind="horizontal",
            origin_m=(0.0, 0.0, float(self._table_z_m)),
            normal_world=(0.0, 0.0, 1.0),
            axis_u_world=(1.0, 0.0, 0.0),
            axis_v_world=(0.0, 1.0, 0.0),
            polygon_uv_m=((-0.60, -0.40), (0.60, -0.40), (0.60, 0.40), (-0.60, 0.40)),
            fit_rms_m=0.0,
            parent_entity_id="table",
        )
        return SceneArenaManifest(
            environment_id=ENVIRONMENT,
            display_name=f"RoboTwin 2.0 ({self._suite})",
            planning_frame_id=ROBOTWIN_ALOHA_AGILEX.frame_id,
            workspace_min_m=DEFAULT_WORKSPACE_MIN_M,
            workspace_max_m=DEFAULT_WORKSPACE_MAX_M,
            prior_support_surfaces=(table_surface,),
            cameras={
                "head_camera": {
                    "camera_id": "head_camera",
                    "mount": "fixed",
                    "width": DEFAULT_CAMERA_WIDTH,
                    "height": DEFAULT_CAMERA_HEIGHT,
                    "camera_type": "Large_D435",
                },
                "left_camera": {
                    "camera_id": "left_camera",
                    "mount": "eye_in_hand",
                    "arm": "left",
                    "width": DEFAULT_CAMERA_WIDTH,
                    "height": DEFAULT_CAMERA_HEIGHT,
                    "camera_type": "Large_D435",
                },
                "right_camera": {
                    "camera_id": "right_camera",
                    "mount": "eye_in_hand",
                    "arm": "right",
                    "width": DEFAULT_CAMERA_WIDTH,
                    "height": DEFAULT_CAMERA_HEIGHT,
                    "camera_type": "Large_D435",
                },
            },
            clock="simulated_steps",
            control_hz=DEFAULT_CONTROL_HZ,
            step_domain=STEP_DOMAIN,
            per_request_step_limit=250,
            episode_horizon_steps=self._max_episode_steps,
        )

    def scene_manifest(self) -> SceneArenaManifest:
        if self._manifest is None:
            self._manifest = self._build_manifest()
        return self._manifest

    def capabilities(self) -> dict[str, Any]:
        prof = robotwin_aloha_agilex_profile()
        return {
            "backend": "robotwin_sapien",
            "data_origin": "robotwin_sapien_simulation",
            "simulation_only": True,
            "simulator": "RoboTwin 2.0 (SAPIEN 3 / PhysX)",
            "world_kind": "observed",
            "robot_model_id": prof.robot_model_id,
            "frame_id": prof.frame_id,
            "tcp_config_id": prof.tcp_config_id,
            "arms": list(prof.arms),
            "dual_arm": True,
            "max_simultaneous_arms": 2,
            "standalone_gripper": True,
            "cameras": list(DEFAULT_CAMERA_IDS),
            "camera_resolution": [DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT],
            "render_profile": self.render_profile,
            "planner": self.planner,
            "arm_joint_names": {arm: list(names) for arm, names in prof.arm_joint_names.items()},
            "native_control_hz": DEFAULT_CONTROL_HZ,
            "physics_dt_s": DEFAULT_PHYSICS_DT_S,
            "native_physics_steps_per_action": DEFAULT_SUBSTEPS_PER_CONTROL,
            "scene_calibration": {"table_z_m": float(self._table_z_m)},
            "task_metadata": {
                "task": self._task_name,
                "suite": self._suite,
                "seed": self._seed,
                "layout_id": self._layout_id,
                "language_instruction": self._instruction,
            },
            "valid_episode": bool(self._valid_episode),
            "unstable_reason": self._unstable_reason,
        }

    def _load_seed_cache_entry(self, task_name: str, suite: str, seed: int, payload: dict[str, Any]) -> dict[str, Any] | None:
        cache_path = payload.get("seed_cache_path")
        if cache_path:
            p = Path(str(cache_path)).expanduser()
        elif self.seed_cache_root is not None:
            p = self.seed_cache_root / suite / f"{task_name}.json"
        elif self.asset_root is not None:
            p = self.asset_root / "seed_cache_v2" / suite / f"{task_name}.json"
        else:
            return None
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        entries = data.get("episodes") if isinstance(data, dict) else data
        if isinstance(entries, dict):
            return entries.get(str(seed)) or entries.get(seed)
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and int(entry.get("seed", -1)) == int(seed):
                    return entry
        return None

    def _load_task_config(self, task_name: str, suite: str) -> dict[str, Any]:
        import yaml

        if self.robotwin_root is None:
            raise RuntimeError("robotwin_root_not_found: set EAI_ROBOTWIN_ROOT or --asset-root")
        cfg_path = self.robotwin_root / "task_config" / f"{suite}.yml"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"robotwin_suite_config_not_found:{cfg_path}")
        args = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        args["task_name"] = task_name
        args["task_config"] = suite
        args["embodiment"] = ["aloha-agilex"]
        args["camera"] = {
            "head_camera_type": "Large_D435",
            "wrist_camera_type": "Large_D435",
            "collect_head_camera": True,
            "collect_wrist_camera": True,
        }
        args["data_type"] = {
            "rgb": True,
            "depth": True,
            "pointcloud": False,
            "endpose": True,
            "qpos": True,
            "mesh_segmentation": False,
            "actor_segmentation": False,
            "third_view": False,
            "observer": False,
        }
        args["render_freq"] = 0
        args["eval_mode"] = True
        args["save_data"] = False
        args["need_plan"] = False
        args["dual_arm_embodied"] = True

        # Load embodiment config yaml (matches RoboTwin eval_policy.py)
        emb_yml = self.robotwin_root / "task_config" / "_embodiment_config.yml"
        if emb_yml.is_file():
            emb_cfg = yaml.safe_load(emb_yml.read_text(encoding="utf-8")) or {}
            aloha_info = emb_cfg.get("aloha-agilex", {})
            emb_path = aloha_info.get("file_path")
            if emb_path:
                emb_dir = self.robotwin_root / emb_path
                robot_yml = emb_dir / "config.yml"
                if robot_yml.is_file():
                    robot_cfg = yaml.safe_load(robot_yml.read_text(encoding="utf-8")) or {}
                    args["left_robot_file"] = str(emb_dir)
                    args["right_robot_file"] = str(emb_dir)
                    args["left_embodiment_config"] = robot_cfg
                    args["right_embodiment_config"] = robot_cfg
                    args["dual_arm_embodied"] = True

        # Load camera config yaml
        cam_yml = self.robotwin_root / "task_config" / "_camera_config.yml"
        if cam_yml.is_file():
            cam_cfg = yaml.safe_load(cam_yml.read_text(encoding="utf-8")) or {}
            args["head_camera_h"] = int(cam_cfg.get("Large_D435", {}).get("h", DEFAULT_CAMERA_HEIGHT))
            args["head_camera_w"] = int(cam_cfg.get("Large_D435", {}).get("w", DEFAULT_CAMERA_WIDTH))

        # Load task step limit if not overridden
        limit_yml = self.robotwin_root / "task_config" / "_eval_step_limit.yml"
        if limit_yml.is_file():
            limits = yaml.safe_load(limit_yml.read_text(encoding="utf-8")) or {}
            if task_name in limits:
                args["step_lim"] = int(limits[task_name])
        return args

    def _close_current_env(self, *, clear_cache: bool = False) -> None:
        env = self._env
        self._env = None
        if env is None:
            return
        try:
            _break_check_arm_cycles(env)
            if hasattr(env, "close_env") and callable(env.close_env):
                try:
                    env.close_env(clear_cache=bool(clear_cache))
                except TypeError:
                    env.close_env()
        except Exception:
            pass
        try:
            env.scene = None
        except Exception:
            pass
        del env
        gc.collect()
        if clear_cache:
            _sapien_clear_cache()

    def open_or_reset_episode(
        self,
        episode_payload: dict[str, Any],
    ) -> tuple[SceneArenaManifest, RawRobotSnapshot]:
        payload = dict(episode_payload or {})
        self._episodes_opened += 1
        should_clear = self._episodes_opened > 1 and ((self._episodes_opened - 1) % CACHE_CLEAR_EVERY_N_EPISODES == 0)
        self._close_current_env(clear_cache=should_clear)

        raw_task = payload.get("task_name") or payload.get("task") or "beat_block_hammer"
        raw_task_str = str(raw_task).strip()
        suite_from_task: str | None = None
        for sep in ("/", ":"):
            if sep in raw_task_str:
                prefix, remainder = raw_task_str.split(sep, 1)
                if prefix in ("demo_clean", "demo_randomized"):
                    suite_from_task = prefix
                    raw_task_str = remainder.strip()
                    break
        self._task_name = raw_task_str
        self._suite = str(payload.get("suite") or payload.get("suite_name") or suite_from_task or "demo_clean")

        self._seed = int(payload.get("seed") if payload.get("seed") is not None else payload.get("eval_seed", 0))
        self._layout_id = int(payload.get("layout_id", 0) or 0)
        self._stop_on_success = bool(payload.get("stop_on_success", False))
        self._control_step = 0
        self._valid_episode = True
        self._unstable_reason = None
        self._episode_succeeded = False
        self._table_z_m = DEFAULT_TABLE_Z_M
        self._last_grip_cmd = {"left": 1.0, "right": 1.0}

        if payload.get("robotwin_root"):
            self.robotwin_root = _resolve_robotwin_root(payload["robotwin_root"])
        if payload.get("asset_root"):
            self.asset_root = Path(str(payload["asset_root"])).expanduser()

        _ensure_robotwin_sys_path(self.robotwin_root)
        if self.robotwin_root is not None:
            if self._orig_cwd is None:
                self._orig_cwd = os.getcwd()
            os.chdir(str(self.robotwin_root))

        _install_shared_sapien(self.render_profile)
        _install_lean_cameras()
        _install_planner_mode(self.planner)

        task_args = self._load_task_config(self._task_name, self._suite)
        self._max_episode_steps = int(
            payload.get("max_episode_steps") or task_args.get("step_lim") or 400
        )

        # Dynamically import RoboTwin task class envs.<task_name>.<task_name>
        env_mod = importlib.import_module(f"envs.{self._task_name}")
        env_cls = getattr(env_mod, self._task_name)
        env = env_cls()

        cache_entry = self._load_seed_cache_entry(self._task_name, self._suite, self._seed, payload)
        try:
            env.setup_demo(now_ep_num=self._episodes_opened - 1, seed=self._seed, is_test=True, **task_args)
            _break_check_arm_cycles(env)
            ep_info = cache_entry.get("episode_info") if isinstance(cache_entry, dict) else None
            _restore_seed_cache_expert_state(env, self._task_name, episode_info=ep_info)
            self._table_z_m = DEFAULT_TABLE_Z_M + float(getattr(env, "table_z_bias", 0.0) or 0.0)
            _sync_mplib_table_box(env, self._table_z_m)
            self._env = env
        except Exception as exc:
            if _is_unstable_error(exc):
                self._valid_episode = False
                self._unstable_reason = f"{type(exc).__name__}: {exc}"
                try:
                    env.scene = None
                except Exception:
                    pass
                del env
                gc.collect()
                self._env = None
            else:
                raise

        # Deterministic instruction selection
        candidates: list[str] = []
        if payload.get("language_override"):
            candidates = [str(payload["language_override"])]
        elif isinstance(cache_entry, dict) and cache_entry.get("instruction"):
            candidates = [str(cache_entry["instruction"])]
        elif isinstance(cache_entry, dict) and isinstance(cache_entry.get("instructions"), list):
            candidates = [str(x) for x in cache_entry["instructions"]]
        elif self._env is not None and callable(getattr(self._env, "get_instruction", None)):
            try:
                inst = self._env.get_instruction()
                if inst:
                    candidates = [str(inst)]
            except Exception:
                pass
        self._instruction = _deterministic_instruction(self._task_name, self._suite, self._seed, candidates)
        if self._env is not None and hasattr(self._env, "set_instruction"):
            try:
                self._env.set_instruction(self._instruction)
            except Exception:
                pass

        self._manifest = self._build_manifest()
        snap = self.read_snapshot()
        self._progress = RoboTwinProgressTracker(self._task_name, table_z_m=self._table_z_m)
        l_tcp = robotwin_fk(snap.chain_q_rad["left"], arm="left")[:3, 3]
        r_tcp = robotwin_fk(snap.chain_q_rad["right"], arm="right")[:3, 3]
        self._progress.on_reset(
            self._env,
            left_tcp_xyz=l_tcp,
            right_tcp_xyz=r_tcp,
            left_grip=self._last_grip_cmd["left"],
            right_grip=self._last_grip_cmd["right"],
        )
        return self._manifest, snap

    def _live_base_transforms(self) -> dict[str, np.ndarray]:
        mounts = {arm: np.asarray(mat, dtype=np.float64).copy() for arm, mat in robotwin_aloha_agilex_default_mounts().items()}
        if self._env is None or getattr(self._env, "robot", None) is None:
            return mounts
        robot = self._env.robot
        for arm, link_name in (("left", LEFT_BASE_LINK), ("right", RIGHT_BASE_LINK)):
            entity = getattr(robot, f"{arm}_entity", None)
            if entity is None or not callable(getattr(entity, "get_links", None)):
                continue
            try:
                for link in entity.get_links():
                    if link.get_name() == link_name:
                        pose = link.get_pose()
                        mat = np.asarray(pose.to_transformation_matrix(), dtype=np.float64)
                        if mat.shape == (4, 4) and np.isfinite(mat).all():
                            mounts[arm] = mat
                        break
            except Exception:
                continue
        return mounts

    def read_snapshot(self) -> RawRobotSnapshot:
        bases = self._live_base_transforms()
        if self._env is None or getattr(self._env, "robot", None) is None:
            zeros6 = np.zeros(6, dtype=np.float64)
            zeros2 = np.zeros(2, dtype=np.float64)
            return RawRobotSnapshot(
                native_step=self._control_step,
                timestamp_s=round(self._control_step / DEFAULT_CONTROL_HZ, 6),
                T_world_bases=bases,
                chain_q_rad={"left": zeros6.copy(), "right": zeros6.copy()},
                chain_dq_rad_s={"left": zeros6.copy(), "right": zeros6.copy()},
                ee_raw_joint_pos={"left": zeros2.copy(), "right": zeros2.copy()},
                dynamic_task_instruction=self._instruction,
            )

        robot = self._env.robot
        l_q, l_dq, l_ee = extract_measured_arm_state(robot, "left")
        r_q, r_dq, r_ee = extract_measured_arm_state(robot, "right")
        return RawRobotSnapshot(
            native_step=self._control_step,
            timestamp_s=round(self._control_step / DEFAULT_CONTROL_HZ, 6),
            T_world_bases=bases,
            chain_q_rad={"left": l_q, "right": r_q},
            chain_dq_rad_s={"left": l_dq, "right": r_dq},
            ee_raw_joint_pos={"left": l_ee, "right": r_ee},
            ee_contact_or_vacuum={
                "left": {"measured_aperture_m": aperture_m_from_finger_joints(l_ee)},
                "right": {"measured_aperture_m": aperture_m_from_finger_joints(r_ee)},
            },
            dynamic_task_instruction=self._instruction,
        )

    def format_robot_state(self, snapshot: RawRobotSnapshot) -> dict[str, Any]:
        arms: dict[str, Any] = {}
        for arm in ARMS:
            q = np.asarray(snapshot.chain_q_rad[arm], dtype=np.float64)
            dq = np.asarray(snapshot.chain_dq_rad_s[arm], dtype=np.float64) if snapshot.chain_dq_rad_s else np.zeros(6)
            ee = np.asarray(snapshot.ee_raw_joint_pos[arm], dtype=np.float64)
            T_base = snapshot.base_transform(arm)
            T_tcp = robotwin_fk(q, arm=arm, base_transform=T_base)
            aperture_m = aperture_m_from_finger_joints(ee)
            arms[arm] = {
                "joint_positions_rad": q.tolist(),
                "joint_velocities_rad_s": dq.tolist(),
                "ee_raw_joint_pos_m": ee.tolist(),
                "measured_aperture_m": round(aperture_m, 6),
                "gripper_normalized": round(aperture_m / GRIPPER_MAX_APERTURE_M, 6),
                "tcp_position_m": T_tcp[:3, 3].tolist(),
                "tcp_transform": T_tcp.tolist(),
                "T_world_base": T_base.tolist(),
            }
        return {
            "native_step": int(snapshot.native_step),
            "timestamp_s": float(snapshot.timestamp_s),
            "frame_id": ROBOTWIN_ALOHA_AGILEX.frame_id,
            "arms": arms,
        }

    def _get_sapien_camera(self, cam_id: str) -> Any:
        if self._env is None:
            return None
        cameras_obj = getattr(self._env, "cameras", None)
        if cameras_obj is None:
            return None
        # RoboTwin Camera stores cameras on self.cameras.all_camera or as attributes
        for attr in (cam_id,):
            cam = getattr(cameras_obj, attr, None)
            if cam is not None and not isinstance(cam, _UnusedCameraStub):
                return cam
        all_cams = getattr(cameras_obj, "all_camera", None)
        if isinstance(all_cams, dict) and cam_id in all_cams:
            cam = all_cams[cam_id]
            return None if isinstance(cam, _UnusedCameraStub) else cam
        return None

    def capture_cameras(
        self,
        camera_ids: tuple[str, ...],
        include_depth: bool = False,
    ) -> dict[str, CameraFrame]:
        req_ids = camera_ids if camera_ids else DEFAULT_CAMERA_IDS
        out: dict[str, CameraFrame] = {}

        if self._env is None or not self._valid_episode:
            blank_rgb = np.zeros((DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, 3), dtype=np.uint8)
            blank_depth = np.zeros((DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH), dtype=np.float32) if include_depth else None
            for cam_id in req_ids:
                out[cam_id] = CameraFrame(
                    camera_id=cam_id,
                    rgb=blank_rgb.copy(),
                    depth_m=blank_depth.copy() if blank_depth is not None else None,
                    frame_id=f"step{self._control_step}-{cam_id}",
                    sim_step=self._control_step,
                )
            return out

        self._env.scene.update_render()
        for cam_id in req_ids:
            cam = self._get_sapien_camera(cam_id)
            if cam is None:
                continue
            cam.take_picture()
            rgba = cam.get_picture("Color")
            rgb = np.clip(np.asarray(rgba, dtype=np.float32)[..., :3] * 255.0, 0.0, 255.0).astype(np.uint8)
            depth_m = None
            if include_depth:
                pos_buf = cam.get_picture("Position")
                depth_m = sapien_depth_m_from_position(pos_buf)
            K = np.asarray(cam.get_intrinsic_matrix(), dtype=np.float64)
            cam2world_gl = np.asarray(cam.get_model_matrix(), dtype=np.float64)
            T_world_cam_cv = convert_gl_cam2world_to_cv(cam2world_gl)
            out[cam_id] = CameraFrame(
                camera_id=cam_id,
                rgb=rgb,
                depth_m=depth_m,
                intrinsics_K=K,
                T_world_camera=T_world_cam_cv,
                frame_id=f"step{self._control_step}-{cam_id}",
                sim_step=self._control_step,
            )
        return out

    def _apply_substep_drive(
        self,
        left_q: np.ndarray,
        left_dq: np.ndarray,
        left_grip_norm: float,
        right_q: np.ndarray,
        right_dq: np.ndarray,
        right_grip_norm: float,
    ) -> None:
        robot = self._env.robot
        robot.set_arm_joints(left_q.tolist(), left_dq.tolist(), "left")
        robot.set_arm_joints(right_q.tolist(), right_dq.tolist(), "right")

        left_target_m = normalized_gripper_to_joint_m(left_grip_norm)
        right_target_m = normalized_gripper_to_joint_m(right_grip_norm)
        for arm, target_m in (("left", left_target_m), ("right", right_target_m)):
            entity = getattr(robot, f"{arm}_entity", None)
            gripper_joints = getattr(robot, f"{arm}_gripper", None)
            if gripper_joints is not None:
                for item in gripper_joints:
                    joint = item[0] if isinstance(item, (tuple, list)) else item
                    try:
                        joint.set_drive_target(target_m)
                        joint.set_drive_velocity_target(0.05)
                    except Exception:
                        pass
            if entity is not None and callable(getattr(entity, "compute_passive_force", None)):
                qf = entity.compute_passive_force(gravity=True, coriolis_and_centrifugal=True)
                entity.set_qf(qf)

        self._env.scene.step()

    def _get_topp_fn(self, arm: str) -> Callable[[np.ndarray], dict[str, Any]] | None:
        if self._env is None or getattr(self._env, "robot", None) is None:
            return None
        mpl = getattr(self._env.robot, f"{arm}_mplib_planner", None)
        if mpl is None or not callable(getattr(mpl, "TOPP", None)):
            return None
        return lambda path: mpl.TOPP(path, step=DEFAULT_PHYSICS_DT_S)

    def step_control(self, cmd: LowLevelCommand) -> RawRobotSnapshot:
        if self._env is None or not self._valid_episode:
            if cmd.count_actor_step:
                self._control_step += 1
            return self.read_snapshot()

        snap = self.read_snapshot()
        l_q0 = snap.chain_q_rad["left"]
        r_q0 = snap.chain_q_rad["right"]
        l_g0 = self._last_grip_cmd["left"]
        r_g0 = self._last_grip_cmd["right"]

        l_q1 = l_q0.copy()
        r_q1 = r_q0.copy()

        if cmd.chain_q_targets_rad:
            if "left" in cmd.chain_q_targets_rad and cmd.chain_q_targets_rad["left"] is not None:
                l_q1 = np.asarray(cmd.chain_q_targets_rad["left"], dtype=np.float64).reshape(6)
            if "right" in cmd.chain_q_targets_rad and cmd.chain_q_targets_rad["right"] is not None:
                r_q1 = np.asarray(cmd.chain_q_targets_rad["right"], dtype=np.float64).reshape(6)
        elif cmd.chain_T_targets_world:
            if "left" in cmd.chain_T_targets_world and cmd.chain_T_targets_world["left"] is not None:
                sol = robotwin_ik(cmd.chain_T_targets_world["left"], l_q0, arm="left", base_transform=snap.base_transform("left"))
                l_q1 = np.asarray(sol["q_rad"], dtype=np.float64).reshape(6)
            if "right" in cmd.chain_T_targets_world and cmd.chain_T_targets_world["right"] is not None:
                sol = robotwin_ik(cmd.chain_T_targets_world["right"], r_q0, arm="right", base_transform=snap.base_transform("right"))
                r_q1 = np.asarray(sol["q_rad"], dtype=np.float64).reshape(6)

        l_g1 = float(cmd.ee_normalized_goals.get("left", l_g0))
        r_g1 = float(cmd.ee_normalized_goals.get("right", r_g0))

        traj = build_synchronized_dual_arm_trajectory(
            left_q_start=l_q0,
            left_q_goal=l_q1,
            left_grip_start=l_g0,
            left_grip_goal=l_g1,
            right_q_start=r_q0,
            right_q_goal=r_q1,
            right_grip_start=r_g0,
            right_grip_goal=r_g1,
            dt_s=DEFAULT_PHYSICS_DT_S,
            speed_scale=float(cmd.speed_scale),
            min_steps=DEFAULT_SUBSTEPS_PER_CONTROL,
            left_topp_fn=self._get_topp_fn("left"),
            right_topp_fn=self._get_topp_fn("right"),
        )
        n_steps = int(traj["n_steps"])
        for i in range(n_steps):
            self._apply_substep_drive(
                traj["left_position"][i],
                traj["left_velocity"][i],
                float(traj["left_gripper"][i]),
                traj["right_position"][i],
                traj["right_velocity"][i],
                float(traj["right_gripper"][i]),
            )
            if self._stop_on_success and callable(getattr(self._env, "check_success", None)):
                try:
                    if bool(self._env.check_success()):
                        self._episode_succeeded = True
                        break
                except Exception:
                    pass

        self._last_grip_cmd["left"] = max(0.0, min(1.0, l_g1))
        self._last_grip_cmd["right"] = max(0.0, min(1.0, r_g1))
        if cmd.count_actor_step:
            self._control_step += 1

        new_snap = self.read_snapshot()
        if cmd.count_actor_step:
            l_tcp = robotwin_fk(new_snap.chain_q_rad["left"], arm="left", base_transform=new_snap.base_transform("left"))[:3, 3]
            r_tcp = robotwin_fk(new_snap.chain_q_rad["right"], arm="right", base_transform=new_snap.base_transform("right"))[:3, 3]
            self._progress.record_anchor(
                step=self._control_step,
                left_tcp_xyz=l_tcp,
                right_tcp_xyz=r_tcp,
                left_grip=self._last_grip_cmd["left"],
                right_grip=self._last_grip_cmd["right"],
            )
        return new_snap

    def step_raw_policy_chunk(
        self,
        chunk: np.ndarray,
        representation: str = "joint_position",
    ) -> list[RawRobotSnapshot]:
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != 14:
            raise ValueError(f"robotwin_policy_chunk_must_be_Nx14: shape={arr.shape}")

        snaps: list[RawRobotSnapshot] = []
        for row in arr:
            if representation == "robotwin_qpos_14":
                native = row
            else:
                native = remap_policy_qpos_to_robotwin(row)
            cmd = LowLevelCommand(
                kind="joint_position",
                chain_q_targets_rad={"left": native[0:6], "right": native[7:13]},
                ee_normalized_goals={"left": float(native[6]), "right": float(native[13])},
                speed_scale=1.0,
                count_actor_step=True,
            )
            snaps.append(self.step_control(cmd))
            if self._stop_on_success and self._episode_succeeded:
                break
        return snaps

    def _stage_to_target_transform(self, stage: dict[str, Any]) -> np.ndarray | None:
        from ...model.kinematics import quat_xyzw_to_matrix

        pos = stage.get("position_m") or stage.get("grasp_position_m")
        if pos is None:
            return None
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [float(v) for v in pos[:3]]
        quat = stage.get("quaternion_xyzw")
        if quat is not None:
            T[:3, :3] = quat_xyzw_to_matrix(quat)
        elif stage.get("angles_deg") is not None:
            from ....core.pose_math import angles_deg_to_quat_wxyz
            from ...model.kinematics import quat_wxyz_to_matrix

            ang = stage["angles_deg"]
            qwxyz = angles_deg_to_quat_wxyz(float(ang[0]), float(ang[1]), float(ang[2]))
            T[:3, :3] = quat_wxyz_to_matrix(qwxyz)
        return T

    def execute_action(
        self,
        action: dict[str, Any],
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_flag: threading.Event | None = None,
    ) -> dict[str, Any]:
        action = dict(action or {})
        action_type = str(action.get("type") or "")

        if action_type == "JointPrefixAction" or "chunk" in action:
            chunk = action.get("chunk", action.get("trajectory"))
            rep = str(action.get("representation", "joint_position"))
            snaps = self.step_raw_policy_chunk(chunk, rep)
            return {
                "ok": True,
                "status": "completed",
                "executed_steps": len(snaps),
                "sim_step": self._control_step,
                "valid_episode": self._valid_episode,
            }

        if action_type == "WaitAction":
            wait_steps = max(1, int(action.get("steps", 1)))
            for _ in range(wait_steps):
                if cancel_flag is not None and cancel_flag.is_set():
                    break
                self.step_control(LowLevelCommand(kind="joint_position", count_actor_step=True))
            return {
                "ok": True,
                "status": "cancelled" if (cancel_flag is not None and cancel_flag.is_set()) else "completed",
                "sim_step": self._control_step,
                "valid_episode": self._valid_episode,
            }

        stages = action.get("stages") if isinstance(action.get("stages"), list) else [action]
        stage_results: list[dict[str, Any]] = []
        for idx, raw_stage in enumerate(stages):
            if cancel_flag is not None and cancel_flag.is_set():
                stage_results.append({"id": f"stage_{idx}", "status": "cancelled"})
                break
            st = dict(raw_stage) if isinstance(raw_stage, dict) else {}
            kind = str(st.get("kind") or action_type or "move")
            arm = str(st.get("arm") or "left")
            speed_scale = float(st.get("speed_scale", action.get("speed_scale", 1.0)) or 1.0)
            q_targets: dict[str, np.ndarray] | None = None
            T_targets: dict[str, np.ndarray] | None = None
            ee_goals: dict[str, float] = {}

            if kind in ("move", "MoveAction"):
                if st.get("joint_positions_rad") is not None:
                    q_targets = {arm: np.asarray(st["joint_positions_rad"], dtype=np.float64).reshape(6)}
                else:
                    T_tgt = self._stage_to_target_transform(st)
                    if T_tgt is not None:
                        T_targets = {arm: T_tgt}
                if st.get("gripper_goal") is not None:
                    ee_goals[arm] = float(st["gripper_goal"])
            elif kind in ("gripper", "GripperAction"):
                goal_val = st.get("goal", st.get("gripper_goal", 1.0))
                ee_goals[arm] = float(goal_val)
            elif kind in ("dual_move", "dual_arm"):
                if st.get("left_joint_positions_rad") is not None or st.get("right_joint_positions_rad") is not None:
                    q_targets = {}
                    if st.get("left_joint_positions_rad") is not None:
                        q_targets["left"] = np.asarray(st["left_joint_positions_rad"], dtype=np.float64).reshape(6)
                    if st.get("right_joint_positions_rad") is not None:
                        q_targets["right"] = np.asarray(st["right_joint_positions_rad"], dtype=np.float64).reshape(6)
                if st.get("left_gripper_goal") is not None:
                    ee_goals["left"] = float(st["left_gripper_goal"])
                if st.get("right_gripper_goal") is not None:
                    ee_goals["right"] = float(st["right_gripper_goal"])

            snap = self.step_control(
                LowLevelCommand(
                    kind="joint_position",
                    chain_q_targets_rad=q_targets,
                    chain_T_targets_world=T_targets,
                    ee_normalized_goals=ee_goals,
                    speed_scale=speed_scale,
                    count_actor_step=True,
                )
            )
            stage_results.append(
                {
                    "id": str(st.get("id", f"stage_{idx}")),
                    "kind": kind,
                    "arm": arm,
                    "status": "completed",
                    "native_step": int(snap.native_step),
                }
            )
            if progress_callback is not None:
                try:
                    progress_callback({"stage_index": idx, "stage_count": len(stages), "native_step": int(snap.native_step)})
                except Exception:
                    pass
            if self._stop_on_success and self._episode_succeeded:
                break

        return {
            "ok": True,
            "status": "cancelled" if (cancel_flag is not None and cancel_flag.is_set()) else "completed",
            "stage_results": stage_results,
            "sim_step": self._control_step,
            "valid_episode": self._valid_episode,
        }

    def evaluate_episode(self, *, final_check: bool = True, settle_steps: int = 10) -> dict[str, Any]:
        if final_check and self._env is not None and self._valid_episode and not self._episode_succeeded and int(settle_steps) > 0:
            for _ in range(int(settle_steps)):
                self.step_control(LowLevelCommand(kind="joint_position", count_actor_step=False))

        task_success = False
        if self._valid_episode:
            if self._episode_succeeded:
                task_success = True
            elif self._env is not None and callable(getattr(self._env, "check_success", None)):
                try:
                    task_success = bool(self._env.check_success())
                except Exception:
                    task_success = False

        snap = self.read_snapshot()
        l_tcp = robotwin_fk(snap.chain_q_rad["left"], arm="left", base_transform=snap.base_transform("left"))[:3, 3]
        r_tcp = robotwin_fk(snap.chain_q_rad["right"], arm="right", base_transform=snap.base_transform("right"))[:3, 3]
        prog = self._progress.evaluate(
            self._env if self._valid_episode else None,
            task_success=task_success,
            valid_episode=self._valid_episode,
            step=self._control_step,
            left_tcp_xyz=l_tcp,
            right_tcp_xyz=r_tcp,
            left_grip=self._last_grip_cmd["left"],
            right_grip=self._last_grip_cmd["right"],
        )
        return {
            "schema_version": "0.1",
            "simulation_only": True,
            "environment": ENVIRONMENT,
            "task": self._task_name,
            "suite": self._suite,
            "seed": self._seed,
            "layout_id": self._layout_id,
            "language_instruction": self._instruction,
            "steps": self._control_step,
            "task_success": bool(task_success),
            "success": bool(task_success),
            "reward": 1.0 if task_success else 0.0,
            "valid_episode": bool(self._valid_episode),
            "unstable_reason": self._unstable_reason,
            **prog,
        }

    def observer_snapshot(self) -> dict[str, Any]:
        snap = self.read_snapshot()
        return {
            "task": self._task_name,
            "suite": self._suite,
            "seed": self._seed,
            "valid_episode": self._valid_episode,
            "table_z_m": self._table_z_m,
            "robot_state": self.format_robot_state(snap),
        }

    def close_episode(self) -> dict[str, Any]:
        should_clear = self._episodes_opened > 0 and (self._episodes_opened % CACHE_CLEAR_EVERY_N_EPISODES == 0)
        self._close_current_env(clear_cache=should_clear)
        return {
            "closed": True,
            "episodes_opened": self._episodes_opened,
            "cache_cleared": should_clear,
        }

    def close(self) -> None:
        self._close_current_env(clear_cache=True)
        if self._orig_cwd is not None:
            try:
                os.chdir(self._orig_cwd)
            except OSError:
                pass


def create_driver(config: dict[str, Any] | None = None) -> RoboTwinDriver:
    """Factory entry point registered under ``'robotwin'`` in ``ni_rua.robot.ipc.unified_worker``."""
    cfg = dict(config or {})
    return RoboTwinDriver(
        render_profile=str(cfg.get("render_profile") or "rt"),
        planner=str(cfg.get("planner") or "cpu_mplib"),
        asset_root=cfg.get("asset_root"),
        robotwin_root=cfg.get("robotwin_root"),
        seed_cache_root=cfg.get("seed_cache_root"),
        max_episodes_before_recycle=int(cfg.get("max_episodes_before_recycle", 30) or 0),
    )


__all__ = [
    "DEFAULT_CAMERA_HEIGHT",
    "DEFAULT_CAMERA_IDS",
    "DEFAULT_CAMERA_WIDTH",
    "DEFAULT_CONTROL_HZ",
    "DEFAULT_PHYSICS_DT_S",
    "DEFAULT_SUBSTEPS_PER_CONTROL",
    "DEFAULT_TABLE_Z_M",
    "ENVIRONMENT",
    "RoboTwinDriver",
    "STEP_DOMAIN",
    "SUPPORTED_PLANNERS",
    "SUPPORTED_RENDER_PROFILES",
    "create_driver",
    "robotwin_controller_capabilities",
]
