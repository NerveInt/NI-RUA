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
from copy import deepcopy
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import threading
import time
import uuid
import weakref
from typing import Any

import numpy as np

from ....core.contracts import digest
from ....core.specs.controller_spec import ControllerCapabilities
from ....core.specs.embodiment_spec import EmbodimentSpec
from ....core.specs.scene_spec import SceneArenaManifest, SupportSurface3D
from ...embodiments.robotwin_aloha_agilex import grasp_contact, pose_convention
from ...embodiments.robotwin_aloha_agilex.profile import (
    ARM_JOINTS_BY_ARM,
    ARMS,
    BASE_LINKS_BY_ARM,
    GRIPPER_JOINTS_BY_ARM,
    LEFT_BASE_LINK,
    LEFT_TCP_LINK,
    RIGHT_BASE_LINK,
    RIGHT_TCP_LINK,
    ROBOTWIN_ALOHA_AGILEX,
    TCP_LINKS_BY_ARM,
    fk as robotwin_fk,
    ik as robotwin_ik,
    joint_limits_rad as robotwin_joint_limits_rad,
    load_model as robotwin_load_model,
    robotwin_aloha_agilex_default_mounts,
    robotwin_aloha_agilex_profile,
    robotwin_aloha_agilex_spec,
)
from ...motion.batch_scheduler import order_stages, summarize_batch
from ..driver_protocol import CameraFrame, LowLevelCommand, RawRobotSnapshot
from . import contract
from .contract import robotwin_controller_capabilities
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
        inner = episode_info.get("info") if isinstance(episode_info.get("info"), dict) else episode_info
        task_env.info.setdefault("info", {}).update(inner)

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
    prefix_robotwin = Path(sys.executable).resolve().parent.parent / "RoboTwin"
    candidates = [
        explicit_root,
        os.environ.get("EAI_ROBOTWIN_ROOT"),
        os.environ.get("ROBOTWIN_ROOT"),
        prefix_robotwin,
        "/kairos_vepfs_volc/action/liwenhao/projects/FastWAM/third_party/RoboTwin",
    ]
    for item in candidates:
        if not item:
            continue
        path = Path(str(item)).expanduser()
        if (path / "envs").is_dir():
            return path
    return None


def _prepare_robotwin_workdir(robotwin_root: Path, asset_root: Path | None) -> Path:
    """Ensure ``<workdir>/assets`` resolves to ``asset_root`` (symlink in-place or ``/dev/shm`` farm if RO)."""
    if asset_root is None or not asset_root.is_dir():
        return robotwin_root
    target_assets = asset_root.resolve()
    assets_link = robotwin_root / "assets"
    if assets_link.exists() or assets_link.is_symlink():
        return robotwin_root
    try:
        assets_link.symlink_to(target_assets)
        return robotwin_root
    except FileExistsError:
        return robotwin_root
    except OSError:
        farm_base = Path(os.environ.get("TMPDIR") or "/dev/shm")
        farm = farm_base / f"ni_rua_robotwin_workdir_{os.getpid()}"
        farm.mkdir(parents=True, exist_ok=True)
        for child in robotwin_root.iterdir():
            if child.name == "assets":
                continue
            dst = farm / child.name
            if not dst.exists() and not dst.is_symlink():
                try:
                    dst.symlink_to(child.resolve())
                except FileExistsError:
                    pass
        farm_assets = farm / "assets"
        if not farm_assets.exists() and not farm_assets.is_symlink():
            try:
                farm_assets.symlink_to(target_assets)
            except FileExistsError:
                pass
        return farm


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


def _matrix_to_quaternion_xyzw(R: np.ndarray) -> list[float]:
    """Pure-NumPy SciPy-version-independent rotation matrix -> canonical unit quaternion ``[x, y, z, w]``."""
    M = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(M[0, 0] + M[1, 1] + M[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (M[2, 1] - M[1, 2]) / s
        y = (M[0, 2] - M[2, 0]) / s
        z = (M[1, 0] - M[0, 1]) / s
    elif M[0, 0] > M[1, 1] and M[0, 0] > M[2, 2]:
        s = math.sqrt(1.0 + M[0, 0] - M[1, 1] - M[2, 2]) * 2.0
        w = (M[2, 1] - M[1, 2]) / s
        x = 0.25 * s
        y = (M[0, 1] + M[1, 0]) / s
        z = (M[0, 2] + M[2, 0]) / s
    elif M[1, 1] > M[2, 2]:
        s = math.sqrt(1.0 + M[1, 1] - M[0, 0] - M[2, 2]) * 2.0
        w = (M[0, 2] - M[2, 0]) / s
        x = (M[0, 1] + M[1, 0]) / s
        y = 0.25 * s
        z = (M[1, 2] + M[2, 1]) / s
    else:
        s = math.sqrt(1.0 + M[2, 2] - M[0, 0] - M[1, 1]) * 2.0
        w = (M[1, 0] - M[0, 1]) / s
        x = (M[0, 2] + M[2, 0]) / s
        y = (M[1, 2] + M[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n > 1e-12:
        q /= n
    if q[3] < 0.0:
        q = -q
    return [float(v) for v in q]


def _pose_to_matrix(pose: dict[str, Any]) -> np.ndarray:
    from ...model.kinematics import quat_xyzw_to_matrix

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_matrix(pose["quaternion_xyzw"])
    T[:3, 3] = [float(v) for v in pose["position_m"][:3]]
    return T


def _default_camera_intrinsics(width: int = DEFAULT_CAMERA_WIDTH, height: int = DEFAULT_CAMERA_HEIGHT) -> np.ndarray:
    fx = float(width) * 0.9375
    return np.array(
        [
            [fx, 0.0, float(width) * 0.5],
            [0.0, fx, float(height) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def _default_head_camera_pose() -> np.ndarray:
    """Nominal OpenCV RDF pose for fixed ``head_camera`` looking down at tabletop ``(0, 0, 0.74)``."""
    eye = np.array([0.0, -0.32, 1.38], dtype=np.float64)
    target = np.array([0.0, 0.0, DEFAULT_TABLE_Z_M], dtype=np.float64)
    z_axis = target - eye
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = x_axis
    T[:3, 1] = y_axis
    T[:3, 2] = z_axis
    T[:3, 3] = eye
    return T


def _default_wrist_T_link_camera(robot_model: dict[str, Any], arm: str) -> np.ndarray:
    """Nominal OpenCV RDF ``T_link6_camera`` derived from URDF camera mount joint."""
    joint_name = "left_camera_joint" if arm == "left" else "right_camera_joint"
    T_link_cam_urdf = np.eye(4, dtype=np.float64)
    for j in robot_model.get("joints", ()):
        if j.get("name") == joint_name:
            T_link_cam_urdf = np.asarray(j["T_parent_joint"], dtype=np.float64).reshape(4, 4)
            break
    # Convert URDF +X forward / +Y left / +Z up link frame to OpenCV +X right / +Y down / +Z forward
    R_urdf_to_cv = np.array(
        [
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T = T_link_cam_urdf.copy()
    T[:3, :3] = T_link_cam_urdf[:3, :3] @ R_urdf_to_cv
    return T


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
        self._robot_model: dict[str, Any] = robotwin_load_model()
        self._footprint_from_arm_base: dict[str, np.ndarray] = {}
        for arm_id, jname in (("left", "fl_base_joint"), ("right", "fr_base_joint")):
            T_fp_base = np.eye(4, dtype=np.float64)
            for j in self._robot_model.get("joints", ()):
                if j.get("name") == jname:
                    T_fp_base = np.asarray(j["T_parent_joint"], dtype=np.float64).reshape(4, 4)
                    break
            self._footprint_from_arm_base[arm_id] = np.linalg.inv(T_fp_base)

        self._env: Any = None
        self._task_name: str = ""
        self._suite: str = "demo_clean"
        self._seed: int = 0
        self._layout_id: int = 0
        self._observation_profile: str = "rgbd_proprio_calibrated_v1"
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
        self._sim_q: dict[str, np.ndarray] = {
            "left": np.zeros(6, dtype=np.float64),
            "right": np.zeros(6, dtype=np.float64),
        }
        self._sim_ee: dict[str, np.ndarray] = {
            "left": np.array([0.04765, 0.04765], dtype=np.float64),
            "right": np.array([0.04765, 0.04765], dtype=np.float64),
        }
        self._plans: dict[str, dict[str, Any]] = {}
        self._motion_previews: dict[str, dict[str, Any]] = {}
        self._tracking_guard: bool = False
        self._joint_replan: bool = False
        self._motion_safety_guard: bool = True
        self._cached_wrist_T_link_cam: dict[str, np.ndarray] = {}
        self._cached_head_T_world_cam: np.ndarray | None = None
        self._cached_camera_K: dict[str, np.ndarray] = {}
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
        scale_dict = lambda s: {"min": s.min, "max": s.max, "default": s.default}  # noqa: E731
        calibrated = "calibrated" in str(self._observation_profile)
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
            "observation_profile": self._observation_profile,
            "observation_profiles": [self._observation_profile],
            "camera_ids": list(DEFAULT_CAMERA_IDS),
            "camera_resolution": [DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT],
            "modes": ["absolute"],
            "path_kinds": ["backend_free", "hold"],
            "max_waypoints": contract.MAX_WAYPOINTS,
            "max_timeout_s": prof.max_timeout_s,
            "default_timeout_s": prof.default_action_timeout_s,
            "limits_profile": prof.limits_profiles[0],
            "motion_execution_mode": "resampled",
            "gripper_after_motion": True,
            "gripper_phases": ["after_motion", "during_motion"],
            "orientation_modes": ["backend_free"],
            "render_profile": self.render_profile,
            "planner": self.planner,
            "arm_joint_names": {arm: list(names) for arm, names in prof.arm_joint_names.items()},
            "arm_joint_limits_rad": {
                arm: {k: list(v) for k, v in robotwin_joint_limits_rad(arm).items()}
                for arm in ARMS
            },
            "motion_tolerance_defaults": {
                "position_tolerance_m": prof.default_tolerance.position_m,
                "orientation_tolerance_rad": prof.default_tolerance.orientation_rad,
            },
            "native_control_hz": DEFAULT_CONTROL_HZ,
            "physics_dt_s": DEFAULT_PHYSICS_DT_S,
            "native_physics_steps_per_action": DEFAULT_SUBSTEPS_PER_CONTROL,
            "bounded_wait": {
                "max_native_steps": contract.MAX_WAIT_STEPS,
                "native_control_hz": DEFAULT_CONTROL_HZ,
                "default_timeout_s": prof.default_wait_timeout_s,
                "semantics": "simulated hold of both ALOHA-AgileX arms and grippers; each step consumes 1 native control step (40 ms sim time)",
            },
            "action_speed": {
                "available": True,
                "speed_scale": scale_dict(prof.speed_scale),
                "gripper_speed_scale": scale_dict(prof.gripper_speed_scale),
                "waypoint_speed_scales": {"available": False},
                "semantics": "scales dual-arm synchronized trajectory duration in SAPIEN 3",
            },
            "tool_geometry": {
                "simulation_only": True,
                "source": "simulated RoboTwin 2.0 ALOHA-AgileX URDF (fl_link6 / fr_link6)",
                "tcp_link": LEFT_TCP_LINK,
                "tcp_links_by_arm": {"left": LEFT_TCP_LINK, "right": RIGHT_TCP_LINK},
                "flange_to_pad_center_local_m": [pose_convention.GRASP_POINT_OFFSET_M, 0.0, 0.0],
                "grasp_center_reference": "pad_center_at_0.12m_along_flange_+x",
                "contact_selection": grasp_contact.contact_capabilities(),
                "approach_axis_local": [1, 0, 0],
                "jaw_opening_axis_local": [0, 1, 0],
            },
            "gripper_semantics": {
                "goal_normalized": "0=closed (0.000 m), 1=open (0.0953 m total symmetric finger travel)",
                "contact_feedback": "unavailable",
                "during_motion": "linear ramp of continuous jaw target over start_fraction..end_fraction of the move stage",
            },
            "grip_guard": contract.grip_guard_capability(prof),
            **(
                {
                    "scene_calibration": {"table_z_m": float(self._table_z_m)},
                }
                if calibrated
                else {}
            ),
            "task_metadata": {
                "task": self._task_name,
                "suite": self._suite,
                "seed": self._seed,
                "layout_id": self._layout_id,
                "language_instruction": self._instruction,
            },
            "clock_policy": "physics advances only during worker action execution; paused completely during agent reasoning",
            "cancellation": "checked before every control step; stop holds current measured pose",
            "collision_scope": "URDF joint limits and kinematic IK feasibility; no task-object or other-arm collision proof",
            "motion_safety_guard": {
                "enabled": bool(self._motion_safety_guard),
                "policy": "joint-travel-admission-v1",
                "scope": "planned segments before dispatch",
            },
            "joint_prefix": {
                "max_actions": 50,
                "dimension": 14,
                "timing": "one official native control step per row",
            },
            "motion_preview": {
                "available": calibrated,
                "max_waypoints": 1,
                "execution_reference": "preview_plan_id",
                "semantics": "read-only IK planning without advancing SAPIEN physics; cached single-use plan rejected after state changes",
            },
            "unified_action": {
                "available": True,
                "requires_camera_calibration": False,
                "modes": ["preview", "preflight", "execute", "execute_if_clean", "direct"],
                "max_stages": prof.max_stages,
                "max_stages_per_arm": prof.stages_per_arm,
                "planning": "6-DoF URDF IK & synchronized dual-arm trajectory check per move stage without advancing SAPIEN physics",
                "execution": "25 Hz synchronized dual-arm joint-position control via SAPIEN 3 / PhysX",
            },
            "reset": True,
            "native_evaluator": "privileged IPC only; never actor observation",
            "observer_video": True,
            "action_budget": {
                "native_step_limit": self._max_episode_steps,
                "source": "robotwin_episode_horizon",
            },
            "valid_episode": bool(self._valid_episode),
            "unstable_reason": self._unstable_reason,
        }

    def _load_seed_cache_entry(
        self,
        task_name: str,
        suite: str,
        seed: int,
        payload: dict[str, Any],
        *,
        layout_id: int = 0,
    ) -> tuple[dict[str, Any] | None, int, int]:
        """Resolve ``(cache_entry, effective_sapien_seed, ep_num)`` from ``.pkl`` or ``.json`` seed cache."""
        candidate_paths: list[Path] = []
        cache_path = payload.get("seed_cache_path")
        if cache_path:
            candidate_paths.append(Path(str(cache_path)).expanduser())
        if self.seed_cache_root is not None:
            candidate_paths.extend(
                [
                    self.seed_cache_root / suite / f"{task_name}.pkl",
                    self.seed_cache_root / suite / f"{task_name}.json",
                ]
            )
        if self.asset_root is not None:
            candidate_paths.extend(
                [
                    self.asset_root / "seed-cache" / suite / f"{task_name}.pkl",
                    self.asset_root / "seed-cache" / suite / f"{task_name}.json",
                    self.asset_root / "seed_cache_v2" / suite / f"{task_name}.pkl",
                    self.asset_root / "seed_cache_v2" / suite / f"{task_name}.json",
                ]
            )
        if self.robotwin_root is not None:
            candidate_paths.extend(
                [
                    self.robotwin_root / "assets" / "seed-cache" / suite / f"{task_name}.pkl",
                    self.robotwin_root / "assets" / "seed-cache" / suite / f"{task_name}.json",
                ]
            )

        p = next((cand for cand in candidate_paths if cand.is_file()), None)
        default_ep_num = max(0, self._episodes_opened - 1)
        if p is None:
            return None, int(seed), default_ep_num

        try:
            if p.suffix.lower() == ".pkl":
                data = pickle.loads(p.read_bytes())
            else:
                data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None, int(seed), default_ep_num

        entries = data.get("episodes") if isinstance(data, dict) else data
        if isinstance(entries, list) and entries:
            n_entries = len(entries)
            idx: int | None = None
            if 0 <= int(seed) < n_entries and (int(seed) != 0 or int(layout_id) == 0 or not (0 <= int(layout_id) < n_entries)):
                idx = int(seed)
            elif int(seed) == 0 and 0 <= int(layout_id) < n_entries:
                idx = int(layout_id)
            if idx is not None:
                entry = entries[idx]
                if isinstance(entry, dict):
                    eff_seed = int(entry.get("seed", seed))
                    return entry, eff_seed, idx
            for pos, entry in enumerate(entries):
                if isinstance(entry, dict) and int(entry.get("seed", -1)) == int(seed):
                    return entry, int(entry["seed"]), pos
            return None, int(seed), default_ep_num

        if isinstance(entries, dict):
            entry = entries.get(str(seed)) or entries.get(seed)
            if entry is None and int(seed) == 0 and int(layout_id) > 0:
                entry = entries.get(str(layout_id)) or entries.get(layout_id)
            if isinstance(entry, dict):
                eff_seed = int(entry.get("seed", seed))
                ep_num = int(seed) if 0 <= int(seed) < 100 else default_ep_num
                return entry, eff_seed, ep_num
        return None, int(seed), default_ep_num

    def _generate_official_instructions(
        self,
        task_name: str,
        suite: str,
        seed: int,
        info_dict: dict[str, Any] | None,
    ) -> list[str]:
        """Generate official RoboTwin task instructions from ``generate_episode_descriptions`` deterministically."""
        if self.robotwin_root is None or not isinstance(info_dict, dict):
            return []
        desc_utils = (self.robotwin_root / "description" / "utils").resolve()
        if not desc_utils.is_dir():
            return []
        utils_str = str(desc_utils)
        if utils_str not in sys.path:
            sys.path.append(utils_str)
        saved_state = random.getstate()
        try:
            digest_bytes = hashlib.sha256(f"{task_name}|{suite}|{int(seed)}".encode("utf-8")).digest()
            random.seed(int.from_bytes(digest_bytes[:8], "big"))
            from generate_episode_instructions import generate_episode_descriptions

            descs = generate_episode_descriptions(task_name, [info_dict], 100)
            if isinstance(descs, list) and descs and isinstance(descs[0], dict):
                seen = descs[0].get("seen") or descs[0].get("unseen") or []
                return [str(s).strip() for s in seen if isinstance(s, str) and str(s).strip()]
        except (Exception, SystemExit):
            return []
        finally:
            random.setstate(saved_state)
        return []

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
        self._observation_profile = str(payload.get("observation_profile") or self._observation_profile)
        self._stop_on_success = bool(payload.get("stop_on_success", False))
        self._tracking_guard = bool(payload.get("tracking_guard", False))
        self._joint_replan = bool(payload.get("joint_replan", False))
        self._motion_safety_guard = bool(payload.get("motion_safety_guard", True))
        self._control_step = 0
        self._valid_episode = True
        self._unstable_reason = None
        self._episode_succeeded = False
        self._table_z_m = DEFAULT_TABLE_Z_M
        self._last_grip_cmd = {"left": 1.0, "right": 1.0}
        self._sim_q = {"left": np.zeros(6, dtype=np.float64), "right": np.zeros(6, dtype=np.float64)}
        self._sim_ee = {
            "left": np.array([0.04765, 0.04765], dtype=np.float64),
            "right": np.array([0.04765, 0.04765], dtype=np.float64),
        }
        self._plans.clear()
        self._motion_previews.clear()
        self._cached_wrist_T_link_cam.clear()
        self._cached_head_T_world_cam = None
        self._cached_camera_K.clear()

        if payload.get("robotwin_root"):
            self.robotwin_root = _resolve_robotwin_root(payload["robotwin_root"])
        if payload.get("asset_root"):
            self.asset_root = Path(str(payload["asset_root"])).expanduser()

        _ensure_robotwin_sys_path(self.robotwin_root)
        if self.robotwin_root is not None:
            work_root = _prepare_robotwin_workdir(self.robotwin_root, self.asset_root)
            if self._orig_cwd is None:
                self._orig_cwd = os.getcwd()
            os.chdir(str(work_root))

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

        cache_entry, effective_seed, ep_num = self._load_seed_cache_entry(
            self._task_name,
            self._suite,
            self._seed,
            payload,
            layout_id=self._layout_id,
        )
        ep_info = cache_entry.get("episode_info") if isinstance(cache_entry, dict) else None
        try:
            env.setup_demo(now_ep_num=ep_num, seed=effective_seed, is_test=True, **task_args)
            _break_check_arm_cycles(env)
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

        # Deterministic official RoboTwin instruction selection
        candidates: list[str] = []
        if payload.get("language_override"):
            candidates = [str(payload["language_override"])]
        elif isinstance(cache_entry, dict) and cache_entry.get("instruction"):
            candidates = [str(cache_entry["instruction"])]
        elif isinstance(cache_entry, dict) and isinstance(cache_entry.get("instructions"), list):
            candidates = [str(x) for x in cache_entry["instructions"]]
        else:
            info_dict: dict[str, Any] | None = None
            if isinstance(ep_info, dict):
                info_dict = ep_info.get("info") if isinstance(ep_info.get("info"), dict) else ep_info
            if not info_dict and self._env is not None:
                env_info = getattr(self._env, "info", None)
                if isinstance(env_info, dict) and isinstance(env_info.get("info"), dict):
                    info_dict = env_info["info"]
            candidates = self._generate_official_instructions(
                self._task_name, self._suite, effective_seed, info_dict
            )
            if not candidates and self._env is not None and callable(getattr(self._env, "get_instruction", None)):
                try:
                    inst = self._env.get_instruction()
                    if inst:
                        candidates = [str(inst)]
                except Exception:
                    pass
        self._instruction = _deterministic_instruction(self._task_name, self._suite, effective_seed, candidates)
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
            l_q = self._sim_q["left"].copy()
            r_q = self._sim_q["right"].copy()
            l_ee = self._sim_ee["left"].copy()
            r_ee = self._sim_ee["right"].copy()
            return RawRobotSnapshot(
                native_step=self._control_step,
                timestamp_s=round(self._control_step / DEFAULT_CONTROL_HZ, 6),
                T_world_bases=bases,
                chain_q_rad={"left": l_q, "right": r_q},
                chain_dq_rad_s={"left": zeros6.copy(), "right": zeros6.copy()},
                ee_raw_joint_pos={"left": l_ee, "right": r_ee},
                ee_contact_or_vacuum={
                    "left": {"measured_aperture_m": aperture_m_from_finger_joints(l_ee)},
                    "right": {"measured_aperture_m": aperture_m_from_finger_joints(r_ee)},
                },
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
            arms[arm] = {
                "joint_names": list(ARM_JOINTS_BY_ARM[arm]),
                "q_rad": [float(v) for v in q],
                "qdot_rad_s": [float(v) for v in dq],
                "source_kind": "measurement",
                "ee_pose": {
                    "position_m": [float(v) for v in T_tcp[:3, 3]],
                    "quaternion_xyzw": _matrix_to_quaternion_xyzw(T_tcp[:3, :3]),
                    "frame_id": ROBOTWIN_ALOHA_AGILEX.frame_id,
                    "tcp_config_id": ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
                    "source_kind": "measurement",
                },
                "gripper": {
                    "goal_normalized": round(float(self._last_grip_cmd[arm]), 6),
                    "goal_source_kind": "command",
                    "command_normalized": round(float(self._last_grip_cmd[arm]), 6),
                    "command_source_kind": "command",
                    "joint_names": list(GRIPPER_JOINTS_BY_ARM[arm]),
                    "position_m": [float(v) for v in ee],
                    "position_source_kind": "measurement",
                    "contact_feedback": None,
                    "contact_feedback_reason": "unavailable",
                },
            }
        return {
            "arms": arms,
            "frame_id": ROBOTWIN_ALOHA_AGILEX.frame_id,
            "tcp_config_id": ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
            "sim_step": int(snapshot.native_step),
            "step_domain": STEP_DOMAIN,
        }

    def _footprint_base_transform(self, snapshot: RawRobotSnapshot, arm: str) -> np.ndarray:
        return snapshot.base_transform(arm) @ self._footprint_from_arm_base[arm]

    def calibration_observation_fields(
        self,
        snapshot: RawRobotSnapshot,
        frames: dict[str, CameraFrame],
        cameras_out: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Build top-level ``robot_model``, ``camera_calibration``, ``camera_pose_sample``, ``scene_manifest``."""
        step = int(snapshot.native_step)
        wrist_map = {"left_camera": "left", "right_camera": "right"}
        cam_cal_map: dict[str, dict[str, Any]] = {}
        cam_pose_map: dict[str, dict[str, Any]] = {}

        cam_meta = {entry["camera_id"]: entry for entry in cameras_out}
        for cam_id, entry in cam_meta.items():
            frame = frames.get(cam_id)
            width = int(entry["width"])
            height = int(entry["height"])
            frame_id = str(entry["frame_id"])

            K_raw = getattr(frame, "intrinsics_K", None) if frame is not None else None
            if K_raw is not None:
                K = np.asarray(K_raw, dtype=np.float64).reshape(3, 3)
                self._cached_camera_K[cam_id] = K
            else:
                K = self._cached_camera_K.get(cam_id, _default_camera_intrinsics(width, height))

            cal_entry: dict[str, Any] = {
                "K": K.tolist(),
                "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                "distortion_model": "pinhole_no_distortion",
                "image_size": [width, height],
                "optical_axes": "+x right,+y down,+z forward",
                "calibration_source": "RoboTwin 2.0 SAPIEN 3 simulator camera parameters (simulation-only)",
            }

            if cam_id in wrist_map:
                arm = wrist_map[cam_id]
                link_name = TCP_LINKS_BY_ARM[arm]
                T_arm_base = snapshot.base_transform(arm)
                T_world_fp = self._footprint_base_transform(snapshot, arm)
                T_world_link = robotwin_fk(snapshot.chain_q_rad[arm], arm=arm, base_transform=T_arm_base)
                T_wc_raw = getattr(frame, "T_world_camera", None) if frame is not None else None
                if cam_id not in self._cached_wrist_T_link_cam:
                    if T_wc_raw is not None:
                        T_wc_mat = np.asarray(T_wc_raw, dtype=np.float64).reshape(4, 4)
                        self._cached_wrist_T_link_cam[cam_id] = np.linalg.inv(T_world_link) @ T_wc_mat
                    else:
                        self._cached_wrist_T_link_cam[cam_id] = _default_wrist_T_link_camera(self._robot_model, arm)
                T_link_cam = self._cached_wrist_T_link_cam[cam_id]
                T_world_cam = (
                    np.asarray(T_wc_raw, dtype=np.float64).reshape(4, 4)
                    if T_wc_raw is not None
                    else (T_world_link @ T_link_cam)
                )
                cal_entry.update(
                    arm=arm,
                    link_name=link_name,
                    T_world_base=T_world_fp.tolist(),
                    T_link_camera=T_link_cam.tolist(),
                )
                cam_pose_map[cam_id] = {
                    "T_world_camera": T_world_cam.tolist(),
                    "T_world_link": T_world_link.tolist(),
                    "T_world_base": T_world_fp.tolist(),
                    "arm": arm,
                    "link_name": link_name,
                    "frame_id": frame_id,
                    "source_kind": "robot_kinematics",
                }
            else:
                T_wc_raw = getattr(frame, "T_world_camera", None) if frame is not None else None
                if T_wc_raw is not None:
                    T_world_cam = np.asarray(T_wc_raw, dtype=np.float64).reshape(4, 4)
                    if self._cached_head_T_world_cam is None:
                        self._cached_head_T_world_cam = T_world_cam.copy()
                else:
                    if self._cached_head_T_world_cam is None:
                        self._cached_head_T_world_cam = _default_head_camera_pose()
                    T_world_cam = self._cached_head_T_world_cam
                cal_entry["T_world_camera"] = T_world_cam.tolist()
                cam_pose_map[cam_id] = {
                    "T_world_camera": T_world_cam.tolist(),
                    "frame_id": frame_id,
                    "source_kind": "fixed_calibration",
                }
            cam_cal_map[cam_id] = cal_entry

        manifest = self.scene_manifest()
        return {
            "robot_model": deepcopy(self._robot_model),
            "camera_calibration": {
                "profile_id": "robotwin-aloha-agilex-pinhole-v1",
                "source_kind": "simulator_configuration",
                "simulation_only": True,
                "reference_frame_id": ROBOTWIN_ALOHA_AGILEX.frame_id,
                "joint_calibration": {
                    "table_z_m": float(self._table_z_m),
                    "source": "RoboTwin 2.0 tabletop elevation (0.74 + table_z_bias)",
                },
                "cameras": cam_cal_map,
            },
            "camera_pose_sample": {
                "reference_frame_id": ROBOTWIN_ALOHA_AGILEX.frame_id,
                "sim_step": step,
                "step_domain": STEP_DOMAIN,
                "cameras": cam_pose_map,
            },
            "scene_manifest": {
                "environment_id": manifest.environment_id,
                "display_name": manifest.display_name,
                "planning_frame_id": manifest.planning_frame_id,
                "workspace_min_m": list(manifest.workspace_min_m),
                "workspace_max_m": list(manifest.workspace_max_m),
                "cameras": dict(manifest.cameras),
                "clock": manifest.clock,
                "control_hz": manifest.control_hz,
                "step_domain": manifest.step_domain,
                "per_request_step_limit": manifest.per_request_step_limit,
                "episode_horizon_steps": manifest.episode_horizon_steps,
            },
        }

    def _get_sapien_camera(self, cam_id: str) -> Any:
        if self._env is None:
            return None
        cameras_obj = getattr(self._env, "cameras", None)
        if cameras_obj is None:
            return None
        # Direct attributes (e.g. left_camera, right_camera)
        cam = getattr(cameras_obj, cam_id, None)
        if cam is not None and not isinstance(cam, _UnusedCameraStub):
            return cam
        # Static cameras (head_camera) live in static_camera_list / static_camera_name
        static_list = getattr(cameras_obj, "static_camera_list", None) or ()
        static_names = getattr(cameras_obj, "static_camera_name", None) or ()
        for static_cam, name in zip(static_list, static_names):
            if name == cam_id and static_cam is not None and not isinstance(static_cam, _UnusedCameraStub):
                return static_cam
        # Fallback dict lookup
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
            snap = self.read_snapshot()
            blank_rgb = np.full((DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH, 3), 120, dtype=np.uint8)
            blank_depth = np.full((DEFAULT_CAMERA_HEIGHT, DEFAULT_CAMERA_WIDTH), 0.85, dtype=np.float32) if include_depth else None
            K_nom = _default_camera_intrinsics(DEFAULT_CAMERA_WIDTH, DEFAULT_CAMERA_HEIGHT)
            wrist_map = {"left_camera": "left", "right_camera": "right"}
            for cam_id in req_ids:
                if cam_id in wrist_map:
                    arm = wrist_map[cam_id]
                    T_link = robotwin_fk(snap.chain_q_rad[arm], arm=arm, base_transform=snap.base_transform(arm))
                    T_lc = self._cached_wrist_T_link_cam.setdefault(
                        cam_id, _default_wrist_T_link_camera(self._robot_model, arm)
                    )
                    T_wc = T_link @ T_lc
                else:
                    if self._cached_head_T_world_cam is None:
                        self._cached_head_T_world_cam = _default_head_camera_pose()
                    T_wc = self._cached_head_T_world_cam.copy()
                out[cam_id] = CameraFrame(
                    camera_id=cam_id,
                    rgb=blank_rgb.copy(),
                    depth_m=blank_depth.copy() if blank_depth is not None else None,
                    intrinsics_K=K_nom.copy(),
                    T_world_camera=T_wc,
                    frame_id=f"step{self._control_step}-{cam_id}",
                    sim_step=self._control_step,
                )
            return out

        cameras_obj = getattr(self._env, "cameras", None)
        robot_obj = getattr(self._env, "robot", None)
        if (
            cameras_obj is not None
            and robot_obj is not None
            and callable(getattr(cameras_obj, "update_wrist_camera", None))
            and getattr(robot_obj, "left_camera", None) is not None
            and getattr(robot_obj, "right_camera", None) is not None
        ):
            cameras_obj.update_wrist_camera(
                robot_obj.left_camera.get_pose(),
                robot_obj.right_camera.get_pose(),
            )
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
                if not sol.get("converged", sol.get("ok", False)):
                    raise ValueError(f"ik_failed:left:pos_err={sol.get('position_error_m')}")
                l_q1 = np.asarray(sol["q_rad"], dtype=np.float64).reshape(6)
            if "right" in cmd.chain_T_targets_world and cmd.chain_T_targets_world["right"] is not None:
                sol = robotwin_ik(cmd.chain_T_targets_world["right"], r_q0, arm="right", base_transform=snap.base_transform("right"))
                if not sol.get("converged", sol.get("ok", False)):
                    raise ValueError(f"ik_failed:right:pos_err={sol.get('position_error_m')}")
                r_q1 = np.asarray(sol["q_rad"], dtype=np.float64).reshape(6)

        l_g1 = max(0.0, min(1.0, float(cmd.ee_normalized_goals.get("left", l_g0))))
        r_g1 = max(0.0, min(1.0, float(cmd.ee_normalized_goals.get("right", r_g0))))

        if self._env is None or not self._valid_episode:
            self._sim_q["left"] = l_q1.copy()
            self._sim_q["right"] = r_q1.copy()
            l_jm = normalized_gripper_to_joint_m(l_g1)
            r_jm = normalized_gripper_to_joint_m(r_g1)
            self._sim_ee["left"] = np.array([l_jm, l_jm], dtype=np.float64)
            self._sim_ee["right"] = np.array([r_jm, r_jm], dtype=np.float64)
            self._last_grip_cmd["left"] = l_g1
            self._last_grip_cmd["right"] = r_g1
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
                    env=self._env if self._valid_episode else None,
                )
            return new_snap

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

        self._last_grip_cmd["left"] = l_g1
        self._last_grip_cmd["right"] = r_g1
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
                env=self._env if self._valid_episode else None,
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

    # ---------------------------------------- IK, preview_batch & execute ---
    def _episode_terminal(self) -> dict[str, Any]:
        ended = bool(
            self._control_step >= self._max_episode_steps
            or (self._stop_on_success and self._episode_succeeded)
        )
        reason = None
        if self._stop_on_success and self._episode_succeeded:
            reason = "native_success"
        elif self._control_step >= self._max_episode_steps:
            reason = "native_step_limit"
        return {
            "ended": ended,
            "native_action_count": int(self._control_step),
            "native_step_limit": int(self._max_episode_steps),
            "reason": reason,
        }

    def _effective_tolerances(self, path: dict[str, Any]) -> dict[str, Any]:
        prof = robotwin_aloha_agilex_profile()
        preset = path.get("tolerance_preset")
        base_tol = prof.tolerance_presets.get(preset, prof.default_tolerance) if preset else prof.default_tolerance
        pos_tol = float(path.get("position_tolerance_m", base_tol.position_m))
        ori_tol = float(path.get("orientation_tolerance_rad", base_tol.orientation_rad))
        stall_preset = path.get("stall_guard_preset") or "off"
        upward = path.get("max_upward_dz_m")
        if upward is None:
            upward = max(pos_tol, 0.040) if stall_preset == "contact_stop" else float(base_tol.max_upward_dz_m or 0.0)
        downward = float(path.get("max_downward_dz_m") or 0.0)
        div = path.get("max_tracking_divergence_m")
        if div is None:
            div = prof.stall_guard_presets_m.get(stall_preset)
        return {
            "tolerance_preset": preset or prof.default_tolerance_preset,
            "position_tolerance_m": round(pos_tol, 6),
            "orientation_tolerance_rad": round(ori_tol, 6),
            "max_upward_dz_m": round(float(upward), 6),
            "max_downward_dz_m": round(float(downward), 6),
            "stall_guard_preset": stall_preset,
            "max_tracking_divergence_m": None if div is None else round(float(div), 6),
            "checked_on": "measured SAPIEN fl_link6/fr_link6 pose in world",
        }

    def _solve_arm_ik(
        self,
        arm: str,
        pose: dict[str, Any],
        seed_q: list[float] | np.ndarray,
        tols: dict[str, Any],
        base_transform: np.ndarray,
    ) -> tuple[list[float], dict[str, Any]]:
        T_target = _pose_to_matrix(pose)
        pos_tol = float(tols.get("position_tolerance_m", 0.015))
        ori_tol = float(tols.get("orientation_tolerance_rad", 0.15))
        sol = robotwin_ik(
            T_target,
            seed_q,
            arm=arm,
            base_transform=base_transform,
            position_tolerance_m=min(pos_tol, 1e-3),
            orientation_tolerance_rad=min(ori_tol, 5e-3),
        )
        pos_err = float(sol.get("position_error_m", 0.0))
        ori_err = float(sol.get("orientation_error_rad", 0.0))
        ok = bool(sol.get("converged", sol.get("ok", False))) or (pos_err <= pos_tol and ori_err <= ori_tol)
        q_out = [float(v) for v in sol["q_rad"]]
        rec = {
            "ok": ok,
            "converged": bool(sol.get("converged", ok)),
            "solver": "robotwin_aloha_6dof_dls",
            "position_error_m": round(pos_err, 6),
            "orientation_error_rad": round(ori_err, 6),
            "iterations": int(sol.get("iterations", 0)),
        }
        return q_out, rec

    def _batch_digest(self, action: dict[str, Any]) -> str:
        stages = [
            {k: v for k, v in st.items() if k != "action"}
            | ({"action_path": st["action"].get("path"), "gripper_events": st["action"].get("gripper_events")} if isinstance(st.get("action"), dict) else {})
            for st in action.get("stages", [])
            if isinstance(st, dict)
        ]
        return digest(
            {
                "stages": stages,
                "frame_id": action.get("frame_id"),
                "tcp_config_id": action.get("tcp_config_id"),
                "limits_profile": action.get("limits_profile"),
            }
        )

    def _sample_entry(
        self,
        *,
        stage_id: str,
        native_step: int,
        q_by_arm: dict[str, list[float]],
        jaw_by_arm: dict[str, float],
        phase_by_arm: dict[str, str],
        bases: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        arms_entry: dict[str, Any] = {}
        for arm in ARMS:
            tcp_link = TCP_LINKS_BY_ARM[arm]
            T_tcp = robotwin_fk(q_by_arm[arm], arm=arm, base_transform=bases[arm])
            arms_entry[arm] = {
                "q_rad": [float(v) for v in q_by_arm[arm]],
                "jaw_goal_normalized": round(float(jaw_by_arm[arm]), 4),
                "phase": phase_by_arm[arm],
                "link_positions_m": {
                    BASE_LINKS_BY_ARM[arm]: bases[arm][:3, 3].tolist(),
                    tcp_link: T_tcp[:3, 3].tolist(),
                },
                f"{tcp_link}_pose": {
                    "position_m": T_tcp[:3, 3].tolist(),
                    "rotation_matrix": T_tcp[:3, :3].tolist(),
                },
            }
        return {
            "stage_id": stage_id,
            "native_step": int(native_step),
            "execution_state": "not_executed",
            "arms": arms_entry,
        }

    def _preview_state_binding(self, snap: RawRobotSnapshot | None = None) -> dict[str, Any]:
        cur = self.read_snapshot() if snap is None else snap
        return {
            "sim_step": int(self._control_step),
            "step_domain": STEP_DOMAIN,
            "q_rad": {arm: [round(float(v), 5) for v in cur.chain_q_rad[arm]] for arm in ARMS},
            "jaw_cmd": {arm: round(float(self._last_grip_cmd[arm]), 4) for arm in ARMS},
        }

    def _preview_action_digest(self, action: dict[str, Any]) -> str:
        return digest(
            {
                "type": action.get("type", "EEAction"),
                "mode": action.get("mode"),
                "frame_id": action.get("frame_id"),
                "tcp_config_id": action.get("tcp_config_id"),
                "limits_profile": action.get("limits_profile"),
                "path": action.get("path"),
                "gripper_events": action.get("gripper_events", []),
                "speed_scale": float(action.get("speed_scale", 1.0) or 1.0),
                "gripper_speed_scale": float(action.get("gripper_speed_scale", 1.0) or 1.0),
            }
        )

    def preview_motion(self, action: dict[str, Any]) -> dict[str, Any]:
        """Plan a single-arm segment without advancing SAPIEN physics; cache for single-use execution."""
        if "calibrated" not in str(self._observation_profile):
            raise ValueError("motion_preview_requires_calibrated_profile")
        prof = robotwin_aloha_agilex_profile()
        arm, target_pose = contract.validate_preview_action(action, prof)
        if self._episode_terminal().get("ended"):
            raise ValueError("motion_preview_episode_ended")

        started = time.monotonic()
        snap = self.read_snapshot()
        before = self.format_robot_state(snap)
        binding = self._preview_state_binding(snap)
        path = action.get("path") or {}
        tols = self._effective_tolerances(path)
        speed_scale = float(action.get("speed_scale", 1.0) or 1.0)
        gripper_speed_scale = float(action.get("gripper_speed_scale", 1.0) or 1.0)
        q_start = [float(v) for v in snap.chain_q_rad[arm]]
        q_target, ik_rec = self._solve_arm_ik(arm, target_pose, q_start, tols, snap.base_transform(arm))

        result: dict[str, Any] = {
            "status": "failed",
            "reason": "path_infeasible",
            "plan_id": None,
            "state_binding": binding,
            "before_state": before,
            "speed_scale": speed_scale,
            "waypoint_speed_scales": [speed_scale],
            "gripper_speed_scale": gripper_speed_scale,
            "collision_scope": "URDF joint limits and kinematic IK feasibility; no task-object or other-arm collision proof",
            "physics_advanced": False,
            "executed_native_steps": 0,
            "planning_elapsed_s": round(time.monotonic() - started, 6),
        }
        if not ik_rec["ok"]:
            result["failure_feedback"] = {"ik": ik_rec, "effective_tolerances": tols}
            result["planner_failure_stage"] = "ik"
            result["failed_waypoint_index"] = 0
            return result

        max_dq = float(np.max(np.abs(np.subtract(q_target, q_start))))
        motion_steps = max(1, int(math.ceil(max_dq / max(0.05, 0.25 * speed_scale))))
        after_events = [ev for ev in action.get("gripper_events", []) if ev.get("phase") == "after_motion"]
        gripper_steps = 0
        for ev in after_events:
            ev_arm = str(ev["arm"])
            goal = float(ev["goal_normalized"])
            gripper_steps = max(
                gripper_steps,
                max(1, int(math.ceil(abs(goal - self._last_grip_cmd[ev_arm]) / max(0.1, 0.35 * gripper_speed_scale)))),
            )
        q_arr = np.linspace(
            np.asarray(q_start, dtype=np.float64),
            np.asarray(q_target, dtype=np.float64),
            motion_steps + 1,
        )
        joint_travel = [round(abs(float(b) - float(a)), 4) for a, b in zip(q_start, q_target)]
        max_travel_limit = path.get("max_joint_travel_rad")
        if self._motion_safety_guard and max_travel_limit is not None and max_dq > float(max_travel_limit):
            result["reason"] = "motion_safety_guard_joint_travel_exceeded"
            result["failure_feedback"] = {
                "max_joint_travel_rad": round(max_dq, 4),
                "limit_rad": float(max_travel_limit),
                "joint_travel_rad": joint_travel,
            }
            return result

        plan_id = "plan-" + uuid.uuid4().hex
        while len(self._motion_previews) >= 16:
            self._motion_previews.pop(next(iter(self._motion_previews)))
        self._motion_previews[plan_id] = {
            "state_binding": binding,
            "action_digest": self._preview_action_digest(action),
            "arm": arm,
            "q_start": q_start,
            "q_target": q_target,
            "pose": dict(target_pose),
            "ik": dict(ik_rec),
            "tols": dict(tols),
            "speed_scale": speed_scale,
            "gripper_speed_scale": gripper_speed_scale,
        }
        bases = {a: self._footprint_base_transform(snap, a).tolist() for a in ARMS}
        result.update(
            status="planned",
            reason=None,
            plan_id=plan_id,
            robot_model=deepcopy(self._robot_model),
            preview_geometry={
                "available": True,
                "source_kind": "derived_from_public_proprioception_and_robot_model",
            },
            T_world_bases=bases,
            T_world_bases_source_kind="derived_from_public_proprioception_and_robot_model",
            planned_trace={
                "arm": arm,
                "waypoint_index": 0,
                "joint_names": list(ARM_JOINTS_BY_ARM[arm]),
                "q_rad": q_arr.tolist(),
                "dt_s": 1.0 / DEFAULT_CONTROL_HZ,
                "speed_scale": speed_scale,
                "gripper_speed_scale": gripper_speed_scale,
                "joint_travel_rad": joint_travel,
                "planned_motion_steps": motion_steps,
                "planned_gripper_steps": gripper_steps,
            },
            planned_native_steps=motion_steps + gripper_steps,
            planning_elapsed_s=round(time.monotonic() - started, 6),
        )
        return result

    def _consume_motion_preview(self, action: dict[str, Any]) -> dict[str, Any]:
        plan_id = action.get("preview_plan_id")
        if not isinstance(plan_id, str) or not plan_id:
            raise ValueError("invalid_preview_plan_id")
        cached = self._motion_previews.pop(plan_id, None)
        if cached is None:
            raise ValueError("preview_plan_unknown_expired_or_consumed")
        if cached["action_digest"] != self._preview_action_digest(action):
            raise ValueError("preview_plan_action_mismatch")
        if cached["state_binding"] != self._preview_state_binding():
            raise ValueError("preview_plan_stale_state")
        return cached

    def preview_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        zero = {"physics_advanced": False, "executed_native_steps": 0}
        prof = robotwin_aloha_agilex_profile()
        try:
            contract.validate_action(action, prof)
            stages = order_stages(action["stages"])
            snap = self.read_snapshot()
        except ValueError as error:
            return {"status": "failed", "reason": str(error), **zero}

        bases = {arm: snap.base_transform(arm) for arm in ARMS}
        q_cur = {arm: [float(v) for v in snap.chain_q_rad[arm]] for arm in ARMS}
        jaw_cur = {arm: float(self._last_grip_cmd[arm]) for arm in ARMS}
        start_q = {arm: list(q_cur[arm]) for arm in ARMS}
        cursor = 0
        records: dict[str, dict[str, Any]] = {}
        costs: dict[str, dict[str, Any]] = {}
        checkpoints: list[dict[str, Any]] = []
        samples: list[dict[str, Any]] = [
            self._sample_entry(
                stage_id=stages[0]["id"],
                native_step=0,
                q_by_arm=q_cur,
                jaw_by_arm=jaw_cur,
                phase_by_arm={arm: "initial_measured_state" for arm in ARMS},
                bases=bases,
            )
        ]

        for stage in stages:
            sid = str(stage["id"])
            kind = str(stage["kind"])
            begin_step = cursor
            if kind == "observe":
                checkpoints.append({"stage_id": sid, "cursor": cursor, "reason": stage["reason"]})
                records[sid] = {"kind": kind, "arm": stage.get("arm")}
            elif kind == "move":
                arm = str(stage["arm"])
                leaf = stage["action"]
                raw_pose = leaf["path"]["waypoints"][0][arm]
                eff_path = contract.effective_stage_path(stage, action)
                tols = self._effective_tolerances(eff_path)
                q_target, ik_rec = self._solve_arm_ik(arm, raw_pose, q_cur[arm], tols, bases[arm])
                if not ik_rec["ok"]:
                    return {
                        "status": "failed",
                        "reason": "planning_failed",
                        "failed_stage_id": sid,
                        "failed_arm": arm,
                        "failure_feedback": {"ik": ik_rec, "effective_tolerances": tols},
                        **zero,
                    }
                speed_scale = float(leaf.get("speed_scale", action.get("speed_scale", 1.0)) or 1.0)
                max_dq = float(np.max(np.abs(np.subtract(q_target, q_cur[arm]))))
                steps = max(1, int(math.ceil(max_dq / max(0.05, 0.25 * speed_scale))))
                event = next(iter(leaf.get("gripper_events") or []), None)
                if event is not None:
                    jaw_cur[arm] = float(event["goal_normalized"])
                rec: dict[str, Any] = {
                    "kind": kind,
                    "arm": arm,
                    "q_rad": q_target,
                    "pose": raw_pose,
                    "effective_path": eff_path,
                    "ik": ik_rec,
                    "start_q": list(q_cur[arm]),
                    "tolerances": tols,
                    "joint_travel_rad": [round(abs(float(b) - float(a)), 4) for a, b in zip(q_cur[arm], q_target)],
                }
                if event is not None:
                    rec["goal_normalized"] = jaw_cur[arm]
                    rec["gripper_motion"] = {
                        "start_fraction": float(event["start_fraction"]),
                        "end_fraction": float(event["end_fraction"]),
                        "goal_normalized": jaw_cur[arm],
                    }
                records[sid] = rec
                cursor += steps
                q_cur[arm] = q_target
                samples.append(
                    self._sample_entry(
                        stage_id=sid,
                        native_step=cursor,
                        q_by_arm=q_cur,
                        jaw_by_arm=jaw_cur,
                        phase_by_arm={a: ("move" if a == arm else "hold") for a in ARMS},
                        bases=bases,
                    )
                )
            elif kind == "gripper":
                arm = str(stage["arm"])
                leaf = stage["action"]
                goal = float(leaf["gripper_events"][0]["goal_normalized"])
                g_scale = float(leaf.get("gripper_speed_scale", 1.0) or 1.0)
                jaw_steps = max(1, int(math.ceil(abs(goal - jaw_cur[arm]) / max(0.1, 0.35 * g_scale))))
                cursor += jaw_steps
                jaw_cur[arm] = goal
                records[sid] = {"kind": kind, "arm": arm, "goal_normalized": goal}
                samples.append(
                    self._sample_entry(
                        stage_id=sid,
                        native_step=cursor,
                        q_by_arm=q_cur,
                        jaw_by_arm=jaw_cur,
                        phase_by_arm={a: ("gripper" if a == arm else "hold") for a in ARMS},
                        bases=bases,
                    )
                )

            costs[sid] = {
                "arm": stage.get("arm"),
                "kind": kind,
                "start_native_step": begin_step,
                "end_native_step": cursor,
                "native_steps": cursor - begin_step,
                **(
                    {"planned_ik_residual_m": records[sid]["ik"]["position_error_m"]}
                    if kind == "move"
                    else {}
                ),
            }

        plan_id = "robotwin-batch-" + uuid.uuid4().hex
        while len(self._plans) >= 64:
            self._plans.pop(next(iter(self._plans)))
        self._plans[plan_id] = {
            "digest": self._batch_digest(action),
            "created_at": time.monotonic(),
            "status": "planned",
            "order": [str(stage["id"]) for stage in stages],
            "records": records,
            "index": 0,
            "cursor": 0,
            "revision": 0,
            "start_q": start_q,
            "completed": [],
            "nominal_steps": cursor,
        }
        return {
            "status": "planned",
            "plan_id": plan_id,
            **zero,
            "planned_native_steps": cursor,
            "nominal_sim_time_s": round(cursor / DEFAULT_CONTROL_HZ, 4),
            "stage_costs": costs,
            "stage_plans": {
                key: {
                    k: v
                    for k, v in val.items()
                    if k in ("q_rad", "ik", "tolerances", "joint_travel_rad", "goal_normalized", "gripper_motion")
                }
                for key, val in records.items()
                if val["kind"] != "observe"
            },
            "checkpoints": checkpoints,
            "trajectory_data": {
                "source_kind": "candidate_command_trajectory_not_measurement",
                "samples": samples,
                "frame_id": ROBOTWIN_ALOHA_AGILEX.frame_id,
                "tcp_config_id": ROBOTWIN_ALOHA_AGILEX.tcp_config_id,
                "joint_names": {arm: list(ARM_JOINTS_BY_ARM[arm]) for arm in ARMS},
                "robot_model": deepcopy(self._robot_model),
                "T_world_bases": {
                    arm: self._footprint_base_transform(snap, arm).tolist() for arm in ARMS
                },
                "camera_start_q_rad": start_q,
                "execution_binding": "25 Hz synchronized dual-arm joint-position control in SAPIEN 3",
            },
            "execution_semantics": "25 Hz synchronized dual-arm joint-position control per stage",
        }

    def _grip_facts(self, arm: str, before_snap: RawRobotSnapshot, after_snap: RawRobotSnapshot) -> dict[str, Any]:
        ap_before = aperture_m_from_finger_joints(before_snap.ee_raw_joint_pos[arm])
        ap_after = aperture_m_from_finger_joints(after_snap.ee_raw_joint_pos[arm])
        jaw_before = max(0.0, min(1.0, ap_before / GRIPPER_MAX_APERTURE_M))
        jaw_after = max(0.0, min(1.0, ap_after / GRIPPER_MAX_APERTURE_M))
        return {
            "arm": arm,
            "measured_jaw_before": round(jaw_before, 4),
            "measured_jaw_after": round(jaw_after, 4),
            "jaw_delta": round(jaw_after - jaw_before, 4),
            "measured_aperture_m": round(ap_after, 6),
            "aperture_delta_m": round(ap_after - ap_before, 6),
        }

    def _close_receipt(
        self,
        receipt: dict[str, Any],
        *,
        t0: float,
        start_step: int,
        before_state: dict[str, Any],
        boundary_trace: list[dict[str, Any]],
        observe_fn: Callable[[], dict[str, Any]] | None,
    ) -> dict[str, Any]:
        delta_steps = max(0, int(self._control_step - start_step))
        receipt.update(
            physics_advanced=delta_steps > 0,
            executed_steps=delta_steps,
            executed_native_steps=delta_steps,
            completed_native_steps=delta_steps,
            executed_control_steps=delta_steps * DEFAULT_SUBSTEPS_PER_CONTROL,
            wall_clock_duration_s=round(time.monotonic() - t0, 4),
            execution_interval={
                "start_sim_step": int(start_step),
                "end_sim_step": int(self._control_step),
                "step_domain": STEP_DOMAIN,
            },
            before_state=before_state,
            planned_trace={
                "joint_names": {arm: list(ARM_JOINTS_BY_ARM[arm]) for arm in ARMS},
                "completed_native_steps": delta_steps,
                "semantics": "25 Hz synchronized dual-arm joint-position trajectory in world",
            },
            dispatched_trace={
                "scope": "25 Hz dual-arm joint commands",
                "steps": delta_steps,
            },
            actual_trace=boundary_trace,
            episode_terminal=self._episode_terminal(),
        )
        if observe_fn is not None:
            receipt["terminal_observation"] = observe_fn()
        return receipt

    def _execute_batch(
        self,
        action: dict[str, Any],
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None,
        cancel_flag: threading.Event | None,
        observe_fn: Callable[[], dict[str, Any]] | None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        plan_id = action.get("batch_plan_id") or action.get("plan_id")
        if not plan_id:
            preview = self.preview_batch(action)
            if preview.get("status") != "planned":
                return {
                    "status": "failed",
                    "reason": str(preview.get("reason") or "planning_failed"),
                    "failed_stage_id": preview.get("failed_stage_id"),
                    "failed_arm": preview.get("failed_arm"),
                    "failure_feedback": preview.get("failure_feedback"),
                    "physics_advanced": False,
                    "executed_steps": 0,
                    "executed_native_steps": 0,
                    "completed_native_steps": 0,
                }
            plan_id = preview["plan_id"]

        plan = self._plans.get(plan_id)
        if plan is None:
            return {
                "status": "rejected",
                "reason": "unknown_batch_plan_id",
                "physics_advanced": False,
                "executed_steps": 0,
                "executed_native_steps": 0,
                "completed_native_steps": 0,
            }
        expected_cursor = action.get("batch_expected_cursor")
        if expected_cursor is not None and int(expected_cursor) != int(plan.get("cursor", 0)):
            return {
                "status": "rejected",
                "reason": "batch_cursor_mismatch",
                "physics_advanced": False,
                "executed_steps": 0,
                "executed_native_steps": 0,
                "completed_native_steps": 0,
            }
        expected_rev = action.get("batch_expected_revision")
        if expected_rev is not None and int(expected_rev) != int(plan.get("revision", 0)):
            return {
                "status": "rejected",
                "reason": "batch_revision_mismatch",
                "physics_advanced": False,
                "executed_steps": 0,
                "executed_native_steps": 0,
                "completed_native_steps": 0,
            }

        start_step = self._control_step
        start_snap = self.read_snapshot()
        before_state = self.format_robot_state(start_snap)
        boundary_trace: list[dict[str, Any]] = []
        plan["status"] = "executing"
        plan["revision"] = int(plan.get("revision", 0)) + 1

        receipt: dict[str, Any] = {
            "status": "failed",
            "reason": None,
            "stage_results": {},
        }
        if observe_fn is not None:
            receipt["before_observation"] = observe_fn()
        if progress_callback is not None:
            try:
                progress_callback({"phase": "started", "sim_step": self._control_step})
            except Exception:
                pass

        by_stage_id = {str(st["id"]): st for st in action["stages"]}
        order = list(plan["order"])
        records = plan["records"]
        grip_facts_by_arm: dict[str, dict[str, Any]] = {}

        while plan["index"] < len(order):
            sid = order[plan["index"]]
            st = by_stage_id[sid]
            rec = records[sid]
            if cancel_flag is not None and cancel_flag.is_set():
                receipt["status"] = "stopped"
                receipt["reason"] = "cancelled"
                receipt["failed_stage_id"] = sid
                break

            kind = rec["kind"]
            if kind == "observe":
                plan["completed"].append(sid)
                plan["index"] += 1
                plan["status"] = "awaiting_observation"
                plan["cursor"] = int(plan.get("cursor", 0)) + max(0, self._control_step - start_step)
                receipt["stage_results"][sid] = {
                    "kind": "observe",
                    "status": "completed",
                    "reason": st.get("reason"),
                }
                receipt.update(
                    status="paused",
                    reason="observe_checkpoint",
                    checkpoint_reason=st.get("reason"),
                    checkpoint_reason_code="observe_stage",
                    stop_confirmed=True,
                )
                break

            arm = str(rec["arm"])
            leaf = st["action"]
            beg_snap = self.read_snapshot()
            try:
                if kind == "move":
                    speed_scale = float(leaf.get("speed_scale", action.get("speed_scale", 1.0)) or 1.0)
                    ee_goals: dict[str, float] = {}
                    if "goal_normalized" in rec:
                        ee_goals[arm] = float(rec["goal_normalized"])
                    end_snap = self.step_control(
                        LowLevelCommand(
                            kind="joint_position",
                            chain_q_targets_rad={arm: np.asarray(rec["q_rad"], dtype=np.float64)},
                            ee_normalized_goals=ee_goals,
                            speed_scale=speed_scale,
                            count_actor_step=True,
                        )
                    )
                    end_state = self.format_robot_state(end_snap)
                    boundary_trace.append({"sim_step": int(end_snap.native_step), "state": end_state})
                    T_actual = robotwin_fk(end_snap.chain_q_rad[arm], arm=arm, base_transform=end_snap.base_transform(arm))
                    T_target = _pose_to_matrix(rec["pose"])
                    pos_err = float(np.linalg.norm(T_actual[:3, 3] - T_target[:3, 3]))
                    stage_res: dict[str, Any] = {
                        "kind": "move",
                        "arm": arm,
                        "status": "completed",
                        "ik": rec["ik"],
                        "effective_tolerances": rec["tolerances"],
                        "position_error_m": round(pos_err, 6),
                        "sim_step": int(end_snap.native_step),
                    }
                    if ee_goals:
                        gf = self._grip_facts(arm, beg_snap, end_snap)
                        stage_res["grip_facts"] = gf
                        grip_facts_by_arm[arm] = gf
                    cfb = grasp_contact.contact_target_feedback(leaf, end_state)
                    if cfb:
                        stage_res["grasp_contact_feedback"] = cfb
                    receipt["stage_results"][sid] = stage_res
                elif kind == "gripper":
                    goal_val = float(rec["goal_normalized"])
                    g_scale = float(leaf.get("gripper_speed_scale", 1.0) or 1.0)
                    end_snap = self.step_control(
                        LowLevelCommand(
                            kind="joint_position",
                            ee_normalized_goals={arm: goal_val},
                            speed_scale=g_scale,
                            count_actor_step=True,
                        )
                    )
                    end_state = self.format_robot_state(end_snap)
                    boundary_trace.append({"sim_step": int(end_snap.native_step), "state": end_state})
                    gf = self._grip_facts(arm, beg_snap, end_snap)
                    grip_facts_by_arm[arm] = gf
                    receipt["stage_results"][sid] = {
                        "kind": "gripper",
                        "arm": arm,
                        "status": "completed",
                        "goal_normalized": goal_val,
                        "grip_facts": gf,
                        "sim_step": int(end_snap.native_step),
                    }
            except Exception as exc:
                receipt.update(
                    status="failed",
                    reason=str(exc),
                    failed_stage_id=sid,
                    failed_arm=arm,
                )
                receipt["stage_results"][sid] = {
                    "kind": kind,
                    "arm": arm,
                    "status": "failed",
                    "reason": str(exc),
                }
                plan["status"] = "failed"
                break

            plan["completed"].append(sid)
            plan["index"] += 1
            if progress_callback is not None:
                try:
                    progress_callback(
                        {
                            "phase": "executing",
                            "sim_step": self._control_step,
                            "executed_steps": max(0, self._control_step - start_step),
                            "arm_context": {arm: {"stage_id": sid}},
                        }
                    )
                except Exception:
                    pass
            if self._stop_on_success and self._episode_succeeded:
                receipt.update(status="stopped", reason="native_success")
                plan["status"] = "completed"
                break

        if plan["index"] >= len(order) and plan.get("status") == "executing":
            plan["status"] = "completed"
            plan["cursor"] = int(plan.get("cursor", 0)) + max(0, self._control_step - start_step)
            receipt.update(status="completed", reason=None)

        summarize_batch(
            plan_id,
            plan,
            order,
            receipt["stage_results"],
            receipt,
            complete_batch_native_steps=int(plan.get("nominal_steps", 0)),
        )
        if grip_facts_by_arm:
            receipt["grip_facts"] = grip_facts_by_arm

        return self._close_receipt(
            receipt,
            t0=t0,
            start_step=start_step,
            before_state=before_state,
            boundary_trace=boundary_trace,
            observe_fn=observe_fn,
        )

    def execute_action(
        self,
        action: dict[str, Any],
        *,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_flag: threading.Event | None = None,
        observe_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        action = dict(action or {})
        action_type = str(action.get("type") or "")

        if action_type == "JointPrefixAction" or "chunk" in action:
            t0 = time.monotonic()
            start_step = self._control_step
            before_state = self.format_robot_state(self.read_snapshot())
            before_obs = observe_fn() if observe_fn is not None else None
            chunk = action.get("chunk", action.get("trajectory", action.get("actions")))
            rep = str(action.get("representation", "joint_position"))
            snaps = self.step_raw_policy_chunk(chunk, rep)
            boundary_trace = [{"sim_step": int(s.native_step), "state": self.format_robot_state(s)} for s in snaps]
            rec: dict[str, Any] = {"status": "completed", "reason": None}
            if before_obs is not None:
                rec["before_observation"] = before_obs
            return self._close_receipt(
                rec,
                t0=t0,
                start_step=start_step,
                before_state=before_state,
                boundary_trace=boundary_trace,
                observe_fn=observe_fn,
            )

        if action_type == "WaitAction":
            t0 = time.monotonic()
            start_step = self._control_step
            before_state = self.format_robot_state(self.read_snapshot())
            before_obs = observe_fn() if observe_fn is not None else None
            wait_steps = max(1, int(action.get("steps", 1)))
            boundary_trace = []
            for _ in range(wait_steps):
                if cancel_flag is not None and cancel_flag.is_set():
                    break
                s = self.step_control(LowLevelCommand(kind="joint_position", count_actor_step=True))
                boundary_trace.append({"sim_step": int(s.native_step), "state": self.format_robot_state(s)})
            rec = {
                "ok": True,
                "status": "cancelled" if (cancel_flag is not None and cancel_flag.is_set()) else "completed",
                "sim_step": self._control_step,
                "wait": {"requested_steps": wait_steps, "executed_steps": len(boundary_trace)},
            }
            if before_obs is not None:
                rec["before_observation"] = before_obs
            return self._close_receipt(
                rec,
                t0=t0,
                start_step=start_step,
                before_state=before_state,
                boundary_trace=boundary_trace,
                observe_fn=observe_fn,
            )

        if action_type == "BatchAction":
            return self._execute_batch(
                action,
                progress_callback=progress_callback,
                cancel_flag=cancel_flag,
                observe_fn=observe_fn,
            )

        # Single-leaf EEAction (robot_wait via hold_native_steps, move/grasp via path.waypoints, gripper via gripper_events)
        cached_preview: dict[str, Any] | None = None
        if "preview_plan_id" in action:
            try:
                cached_preview = self._consume_motion_preview(action)
            except ValueError as error:
                return {
                    "status": "rejected",
                    "reason": str(error),
                    "preview_plan_id": action.get("preview_plan_id"),
                    "physics_advanced": False,
                    "executed_steps": 0,
                    "executed_native_steps": 0,
                    "completed_native_steps": 0,
                    "executed_control_steps": 0,
                    "planned_trace": [],
                    "dispatched_trace": [],
                    "actual_trace": [],
                    "terminal_observation": None,
                    "observation_unavailable_reason": "preview_rejected_before_dispatch",
                    "execution_interval": {
                        "start_sim_step": int(self._control_step),
                        "end_sim_step": int(self._control_step),
                        "step_domain": STEP_DOMAIN,
                    },
                }

        t0 = time.monotonic()
        start_step = self._control_step
        start_snap = self.read_snapshot()
        before_state = self.format_robot_state(start_snap)
        boundary_trace = []
        receipt: dict[str, Any] = {"status": "failed", "reason": None, "waypoint_results": []}
        if cached_preview is not None:
            receipt["preview_plan_id"] = action["preview_plan_id"]
        if observe_fn is not None:
            receipt["before_observation"] = observe_fn()
        if progress_callback is not None:
            try:
                progress_callback({"phase": "started", "sim_step": self._control_step})
            except Exception:
                pass

        path = action.get("path") or {}
        if "hold_native_steps" in action:
            req_steps = int(action["hold_native_steps"])
            executed = 0
            for idx in range(req_steps):
                if cancel_flag is not None and cancel_flag.is_set():
                    receipt.update(status="stopped", reason="cancelled")
                    break
                s = self.step_control(LowLevelCommand(kind="joint_position", count_actor_step=True))
                executed += 1
                boundary_trace.append({"sim_step": int(s.native_step), "state": self.format_robot_state(s)})
                if executed % 10 == 0 and executed < req_steps and progress_callback is not None:
                    prog_payload: dict[str, Any] = {
                        "phase": "executing",
                        "sim_step": self._control_step,
                        "executed_steps": executed,
                    }
                    if observe_fn is not None:
                        prog_payload["observation"] = observe_fn()
                    try:
                        progress_callback(prog_payload)
                    except Exception:
                        pass
            else:
                receipt.update(status="completed", reason=None)
            receipt["wait"] = {
                "requested_steps": req_steps,
                "executed_steps": executed,
                "semantics": "25 Hz simulated hold of both ALOHA-AgileX arms and grippers",
            }
            return self._close_receipt(
                receipt,
                t0=t0,
                start_step=start_step,
                before_state=before_state,
                boundary_trace=boundary_trace,
                observe_fn=observe_fn,
            )

        ok = True
        waypoints = path.get("waypoints") or []
        if path.get("kind") == "backend_free" and waypoints:
            tols = self._effective_tolerances(path)
            receipt["effective_tolerances"] = tols
            speed_scale = float(action.get("speed_scale", 1.0) or 1.0)
            ramp_events = [ev for ev in action.get("gripper_events", []) if ev.get("phase") == "during_motion"]
            for wp_idx, wp in enumerate(waypoints):
                if cancel_flag is not None and cancel_flag.is_set():
                    receipt.update(status="stopped", reason="cancelled", failed_waypoint_index=wp_idx)
                    ok = False
                    break
                cur_snap = self.read_snapshot()
                q_targets: dict[str, np.ndarray] = {}
                ik_recs: dict[str, dict[str, Any]] = {}
                for arm, pose in wp.items():
                    if cached_preview is not None and wp_idx == 0 and arm == cached_preview["arm"]:
                        q_sol = list(cached_preview["q_target"])
                        ik_rec = dict(cached_preview["ik"])
                    else:
                        q_sol, ik_rec = self._solve_arm_ik(
                            arm, pose, cur_snap.chain_q_rad[arm], tols, cur_snap.base_transform(arm)
                        )
                    if not ik_rec["ok"]:
                        return {
                            "status": "failed",
                            "reason": "planning_failed",
                            "failed_waypoint_index": wp_idx,
                            "ik_result": ik_rec,
                            "effective_tolerances": tols,
                            "physics_advanced": False,
                            "executed_steps": 0,
                            "executed_native_steps": 0,
                            "completed_native_steps": 0,
                        }
                    q_targets[arm] = np.asarray(q_sol, dtype=np.float64)
                    ik_recs[arm] = ik_rec
                ee_goals = {
                    str(ev["arm"]): float(ev["goal_normalized"])
                    for ev in ramp_events
                } if wp_idx == len(waypoints) - 1 else {}
                end_snap = self.step_control(
                    LowLevelCommand(
                        kind="joint_position",
                        chain_q_targets_rad=q_targets,
                        ee_normalized_goals=ee_goals,
                        speed_scale=speed_scale,
                        count_actor_step=True,
                    )
                )
                boundary_trace.append({"sim_step": int(end_snap.native_step), "state": self.format_robot_state(end_snap)})
                pos_errs = []
                for arm, pose in wp.items():
                    T_act = robotwin_fk(end_snap.chain_q_rad[arm], arm=arm, base_transform=end_snap.base_transform(arm))
                    T_tgt = _pose_to_matrix(pose)
                    pos_errs.append(float(np.linalg.norm(T_act[:3, 3] - T_tgt[:3, 3])))
                max_err = max(pos_errs) if pos_errs else 0.0
                receipt["waypoint_results"].append(
                    {"waypoint_index": wp_idx, "position_error_m": round(max_err, 6), "ik": ik_recs}
                )
                receipt["position_error_m"] = round(max_err, 6)

        if ok:
            after_events = [ev for ev in action.get("gripper_events", []) if ev.get("phase") == "after_motion"]
            if after_events:
                beg_g = self.read_snapshot()
                ee_goals = {str(ev["arm"]): float(ev["goal_normalized"]) for ev in after_events}
                g_scale = float(action.get("gripper_speed_scale", 1.0) or 1.0)
                end_g = self.step_control(
                    LowLevelCommand(
                        kind="joint_position",
                        ee_normalized_goals=ee_goals,
                        speed_scale=g_scale,
                        count_actor_step=True,
                    )
                )
                boundary_trace.append({"sim_step": int(end_g.native_step), "state": self.format_robot_state(end_g)})
                receipt["grip_facts"] = {
                    arm: self._grip_facts(arm, beg_g, end_g) for arm in ee_goals
                }
            receipt.update(status="completed", reason=None)

        contact_fb = grasp_contact.contact_target_feedback(action, self.format_robot_state(self.read_snapshot()))
        if contact_fb:
            receipt["grasp_contact_feedback"] = contact_fb

        return self._close_receipt(
            receipt,
            t0=t0,
            start_step=start_step,
            before_state=before_state,
            boundary_trace=boundary_trace,
            observe_fn=observe_fn,
        )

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
