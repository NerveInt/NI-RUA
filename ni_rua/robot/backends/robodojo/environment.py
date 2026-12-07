"""RoboDojo application, task setup and evaluator state; no robot dispatch.

Imports of Isaac and the external checkout remain lazy. These helpers describe
RoboDojo simulation only, not a real-hardware clock or stopping guarantee.
"""
from __future__ import annotations

import argparse
import atexit
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import fcntl
import os
from pathlib import Path

from ni_rua.robot.embodiments.arx_x5.profile import (
    ARX_X5,
    arx_x5_curobo_self_collision_buffer_m,
    arx_x5_planning_joint_limits_rad,
    rewrite_urdf_joint_limits,
)
from ni_rua.robot.model.embodiments import get_robodojo_robot
from ni_rua.core.observation_policy import ACTOR_PROFILE, actor_policy, allows_depth

# 进程级排他 Vulkan 驱动 ShaderCache 槽位文件锁句柄（进程退出或崩溃时由 OS 内核自动释放，杜绝并发竞态与遗留锁）
_SHADER_CACHE_SLOT_LOCK_FILE = None
_SHADER_CACHE_FLUSH_THRESHOLD_MB = 3200
_SHADER_CACHE_MAX_SLOTS = 256


def _release_shader_cache_slot_lock() -> None:
    global _SHADER_CACHE_SLOT_LOCK_FILE
    handle = _SHADER_CACHE_SLOT_LOCK_FILE
    _SHADER_CACHE_SLOT_LOCK_FILE = None
    if handle is not None:
        try:
            handle.close()
        except OSError:
            pass


atexit.register(_release_shader_cache_slot_lock)


def _shader_cache_pool_root(root: Path | None = None) -> Path:
    if root is not None:
        return Path(root).expanduser()
    override = os.environ.get("NI_RUA_ROBODOJO_SHADER_CACHE_ROOT")
    if override:
        return Path(override).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")
    return base / "ni-rua" / "robodojo-nv-shadercache"


def _directory_bytes(directory: Path, *, ignore_name: str = ".lock") -> int:
    total = 0
    for root_str, _dirs, files in os.walk(directory):
        for name in files:
            if name == ignore_name:
                continue
            try:
                total += (Path(root_str) / name).stat().st_size
            except OSError:
                continue
    return total


def acquire_driver_shader_cache_slot(
    root: Path | None = None,
    *,
    max_slots: int = _SHADER_CACHE_MAX_SLOTS,
    flush_threshold_mb: int = _SHADER_CACHE_FLUSH_THRESHOLD_MB,
) -> tuple[Path, bool]:
    """为当前 RoboDojo Worker 申请排他 Vulkan 驱动 ShaderCache 槽位目录，根治多进程共享 4000 MB 硬上限溢满重编。

    Isaac Sim 5.1 ``gpu.foundation.plugin`` 受 32 位字节数上限限制，将驱动磁盘缓存硬封顶在 ``4000 MB``，
    而 NVIDIA Vulkan 驱动会为每个并发进程在共享目录内新建一份约 ``180 MB`` 的 ``.bin`` 文件（22+ 并发即爆盘）。
    通过 OS ``fcntl.flock`` 排他槽位隔离后，单槽位仅存单进程约 ``180 MB``（占上限 ``4.5%``），跨波次自动热复用且零并发冲突；
    仅当当前进程排他持有的该槽位自身累计超过 ``flush_threshold_mb``（默认 ``3200 MB``，低于 Kit ``95%`` 阈值）时，
    才通知 Kit 仅对该槽位执行一次 ``driverDiskCache/flush=true``，绝不触碰他人目录或在跑进程文件。
    """
    global _SHADER_CACHE_SLOT_LOCK_FILE
    _release_shader_cache_slot_lock()
    pool_root = _shader_cache_pool_root(root)
    pool_root.mkdir(parents=True, exist_ok=True)
    for index in range(max(1, int(max_slots))):
        slot_dir = pool_root / f"slot-{index:03d}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        lock_path = slot_dir / ".lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
        handle = os.fdopen(fd, "r+")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            continue
        _SHADER_CACHE_SLOT_LOCK_FILE = handle
        used_bytes = _directory_bytes(slot_dir)
        needs_flush = used_bytes >= int(flush_threshold_mb) * 1024 * 1024
        return slot_dir, needs_flush
    raise RuntimeError(f"robodojo_shader_cache_slots_exhausted:{pool_root}:{max_slots}")


def apply_curobo_kinematics_overrides(kinematics: dict, directory: Path, robot_binding) -> dict:
    """将 ARX-X5 单源真实物理关节限位与经 STL 标定的 ``self_collision_buffer`` 注入 cuRobo 配置，绝不改写外部仓库资产。"""
    if robot_binding is None or getattr(robot_binding.robot, "robot_model_id", None) != ARX_X5.robot_model_id:
        return kinematics
    out = deepcopy(kinematics)
    urdf_raw = out.get("urdf_path")
    if urdf_raw:
        urdf_src = Path(urdf_raw)
        if not urdf_src.is_absolute() and out.get("asset_root_path"):
            urdf_src = Path(out["asset_root_path"]) / urdf_src
        if urdf_src.is_file():
            planner_dir = Path(directory) / "planner_model"
            planner_dir.mkdir(parents=True, exist_ok=True)
            sanitized_urdf = planner_dir / urdf_src.name
            rewritten = rewrite_urdf_joint_limits(
                urdf_src.read_text(encoding="utf-8"),
                arx_x5_planning_joint_limits_rad(),
            )
            sanitized_urdf.write_text(rewritten, encoding="utf-8")
            out["urdf_path"] = str(sanitized_urdf)
    calibrated = arx_x5_curobo_self_collision_buffer_m()
    existing = out.get("self_collision_buffer")
    if isinstance(existing, dict):
        merged = {
            link: calibrated[link] if link in calibrated else max(0.0, float(margin))
            for link, margin in existing.items()
        }
        for link, margin in calibrated.items():
            merged.setdefault(link, margin)
        out["self_collision_buffer"] = merged
    else:
        out["self_collision_buffer"] = dict(calibrated)
    return out


@contextmanager
def sanitized_curobo_planner(directory: Path, robot_binding):
    """在 ``create_eval_env`` 实例化 ``CuroboPlanner`` 期间注入真实物理关节限位与校准自碰缓冲。"""
    if robot_binding is None or getattr(robot_binding.robot, "robot_model_id", None) != ARX_X5.robot_model_id:
        yield
        return
    try:
        from env.planner_manager import curobo_planner as curobo_planner_mod
    except ModuleNotFoundError:
        yield
        return
    planner_cls = getattr(curobo_planner_mod, "CuroboPlanner", None)
    original_builder = getattr(planner_cls, "_build_robot_and_scene_cfg", None) if planner_cls is not None else None
    if not callable(original_builder):
        yield
        return
    from unittest.mock import patch

    def wrapped_builder(self, yml_data, table_height):
        robot_cfg_v2, scene_model = original_builder(self, yml_data, table_height)
        kin = (robot_cfg_v2.get("robot_cfg") or {}).get("kinematics")
        if isinstance(kin, dict):
            robot_cfg_v2["robot_cfg"]["kinematics"] = apply_curobo_kinematics_overrides(
                kin, Path(directory), robot_binding
            )
        return robot_cfg_v2, scene_model

    with patch.object(planner_cls, "_build_robot_and_scene_cfg", wrapped_builder):
        yield

@contextmanager
def host_articulation_properties(articulation_type):
    """Keep Isaac's NumPy DOF metadata getter compatible with CUDA views."""
    from unittest.mock import patch
    from ni_rua.robot.backends.robodojo.native_evaluator import host_array

    native_property = articulation_type.dof_properties
    def read_properties(instance):
        view = instance._articulation_view
        with ExitStack() as restore:
            for name in ("get_dof_types", "get_dof_limits", "get_drive_types", "get_max_efforts",
                         "get_joint_max_velocities", "get_gains"):
                native = getattr(view, name)
                def read_host(*args, _native=native, **kwargs):
                    value = _native(*args, **kwargs)
                    return tuple(host_array(item) for item in value) if isinstance(value, tuple) else host_array(value)
                restore.enter_context(patch.object(view, name, read_host))
            return native_property.fget(instance)
    # Only scene-object reset reads use the shim; robot control stays native.
    with patch.object(articulation_type, "dof_properties", property(read_properties)):
        yield


def configure_depth_capture(config, observation_profile=ACTOR_PROFILE):
    """Apply the actor sensor boundary after every native task/config override."""
    from omegaconf import OmegaConf, open_dict

    actor_policy(observation_profile)
    enabled = allows_depth(observation_profile)
    with open_dict(config):
        config.eval_cfg.observation.vision.depth = enabled
        config.eval_cfg.observation.vision.approximate_depth = False
        annotators = OmegaConf.to_container(config.camera.get("annotator", {}), resolve=True) or {}
        for capture in annotators.values():
            if isinstance(capture, dict):
                for name in list(capture):
                    item = capture[name]
                    if isinstance(item, dict) and item.get("type") in ("depth", "distance_to_image_plane", "distance_to_camera"):
                        del capture[name]
        if enabled:
            # Native robot setup adds wrist camera sections later. Their explicit
            # annotator settings override common, so configure both those entries
            # and the common fallback used by other cameras added during setup.
            names = set(annotators) | {"common"} | {name for name, camera in config.camera.items()
                                                   if OmegaConf.is_dict(camera) and "camera" in camera}
            for name in names:
                capture = annotators.setdefault(name, deepcopy(annotators.get("common", {})))
                capture.setdefault("enabled", True)
                capture["distance_to_image_plane_capture"] = {"type": "distance_to_image_plane", "device": "cpu"}
        config.camera.annotator = annotators
    return config


def native_eval_config(root, task, seed, layout_id, observation_profile=ACTOR_PROFILE, *, robot_binding=None):
    """Apply native per-task setup without changing this worker's selected case."""
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    root = Path(root)
    robot_binding = robot_binding or get_robodojo_robot()
    config = load_yaml(root / robot_binding.environment_config_path)
    sections = {section: load_yaml(root / "env_cfg" / section / f"{name}.yml")
                for section, name in config["config"].items()}
    # Keep native device/Fabric/physics defaults; the CUDA scene path omits fluids.
    sections["sim"]["seed"] = [layout_id]
    sections["sim"]["scene"]["num_envs"] = 1
    sections["task_env"] = load_yaml(root / "task/RoboDojo/config" / f"{task}.yml")
    sections["eval_cfg"] = {**config, "task_name": task, "num_envs": 1,
        "eval_num": 1, "seed": seed, "policy_name": "NI-RUA",
        "description": {}, "additional_info": "native-harness"}
    sections["deploy_cfg"] = {"port": 0, "policy_name": "NI-RUA"}
    # Match eval_client.main: randomization precedes task overrides (including
    # support robots and teleop PhysX stabilization), then camera frequency.
    config = process_randomization(OmegaConf.create(sections))
    config, _native_eval_count = process_config(config, task_name=task)
    config.camera.default_frequency = config.eval_cfg.observation.collect_freq
    return configure_depth_capture(config, observation_profile)


def launch_application(gpu):
    from isaaclab.app import AppLauncher
    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    slot_dir, needs_flush = acquire_driver_shader_cache_slot()
    kit_parts = [
        "--enable isaacsim.replicator.behavior",
        "--enable isaacsim.sensors.camera",
        f"--/rtx/shaderDb/driverShaderCachePath={slot_dir}",
    ]
    if needs_flush:
        kit_parts.append("--/renderer/shadercache/driverDiskCache/flush=true")

    # The IPC close acknowledgement must be sent after SimulationApp.close
    # returns. Isaac's default fast_shutdown=True exits the process inside
    # close, which makes that acknowledgement impossible.
    launcher_arguments = argparse.Namespace(headless=True, enable_cameras=True, fast_shutdown=False, device="cuda:0",
        device_id=gpu, kit_args=" ".join(kit_parts))
    add_zero_delay_kit_args(launcher_arguments)
    return AppLauncher(launcher_arguments).app


def create_environment(arguments, app, directory, config, robot_binding):
    """Create and reset one native task; policy inference remains Harness-owned."""
    from env.global_configs import ASSETS_PATH
    from src.eval_client import eval_env
    from unittest.mock import patch
    from ni_rua.robot.backends.robodojo.native_evaluator import HostPoseView
    from env.scene_manager.objects.articulation import ArticulationObject

    class HarnessPolicyReset:
        def __init__(self, **kwargs): pass
        def call(self, *, func_name, **kwargs):
            if func_name != "reset":
                raise ValueError("policy_inference_is_owned_by_Harness")

    # The native environment owns reset, interpolation, scoring and limits.
    # Only its external websocket policy reset is replaced by the local owner,
    # and ARX-X5 cuRobo receives real physical joint limits & calibrated self-collision buffer.
    with patch.object(eval_env, "WsModelClient", HarnessPolicyReset), sanitized_curobo_planner(directory, robot_binding):
        env = eval_env.create_eval_env(config, app)
    env.save_dir = str(directory / "native-eval")
    env._stream_dir = str(Path(env.save_dir) / "_stream")
    layout_acceptance = {}
    manager = env.scene_manager.layout_manager
    selected = Path(env.seed_manager.seed_info[arguments.layout_id]["scene_layout"])
    expected = Path(ASSETS_PATH) / robot_binding.layout_directory / str(arguments.seed) / f"{arguments.task}_{arguments.layout_id}.json"
    if selected.resolve() != expected.resolve():
        raise ValueError("native_seed_manager_layout_identity_mismatch")
    stability = manager.check_layout_stability
    def capture_stability(*args, **kwargs):
        result = stability(*args, **kwargs)
        layout_acceptance.update({"valid": bool(manager.layout_valid[0]), "stable": bool(result[0]),
            "unstable_envs": list(result[1]), "authority": "official EvalEnv.reset/setup_scene stability check"})
        return result
    manager.check_layout_stability = capture_stability
    parser = env.reward_manager.func_parser
    init_state = parser.init_state
    def host_init_state():
        parser.layout_manager = HostPoseView(manager)
        return init_state()
    parser.init_state = host_init_state
    with host_articulation_properties(ArticulationObject):
        env.reset(seed=[arguments.layout_id])
    return env, layout_acceptance


def episode_terminal(env):
    ended = bool(env.end_flag[0])
    success = bool(env.success[0]) if ended else None
    reason = ("native_success" if success else "native_step_limit" if env.take_action_cnt[0] >= env.step_lim
              else "native_failure") if ended else None
    return {"ended": ended, "success": success, "reason": reason,
            "native_action_count": int(env.take_action_cnt[0]), "native_step_limit": int(env.step_lim)}


def native_validity(env):
    """Snapshot native admission flags; never advance reward evaluation."""
    layout_valid = bool(env.scene_manager.layout_manager.layout_valid[0])
    unstable_envs = sorted(int(index) for index in env.unstable_envs)
    unstable = 0 in unstable_envs
    return {"env_index": 0, "layout_valid": layout_valid, "unstable": unstable,
            "unstable_envs": unstable_envs, "valid": layout_valid and not unstable,
            "authority": "live EvalEnv.unstable_envs and LayoutManager.layout_valid"}
