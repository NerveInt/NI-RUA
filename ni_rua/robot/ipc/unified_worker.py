"""Backend-neutral pure-stdlib local AF_UNIX / stdio simulator worker daemon.

Strict Gate 0B compliance: zero third-party imports at module import time (no NumPy,
Pillow, SciPy, SAPIEN, PyTorch, websockets, or aiohttp). Concrete simulator drivers
are resolved lazily only when an episode opens or a worker starts.

CLI contract:
    python -u -m ni_rua.robot.ipc.unified_worker \\
        --driver <robotwin|...> \\
        --socket <unix_sock_path> \\
        [--render-profile rt|default] \\
        [--planner cpu_mplib|shared_curobo] \\
        [--asset-root <dir>] \\
        [--max-episodes-before-recycle 30]
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import dataclasses
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
import uuid
import zlib

from .protocol import WIRE_PREFIX, serve_worker
from .socket_pool_server import serve_socket_pool

_STDIO_LOCK = threading.Lock()


def _emit_stdio(message: dict[str, Any]) -> None:
    with _STDIO_LOCK:
        print(WIRE_PREFIX + json.dumps(message, allow_nan=False), file=sys.stdout, flush=True)

DriverFactory = Callable[[dict[str, Any]], Any]


def _load_robotwin_driver(config: dict[str, Any]) -> Any:
    module = importlib.import_module("ni_rua.robot.backends.robotwin.driver")
    return module.create_driver(config)


_DRIVER_REGISTRY: dict[str, DriverFactory] = {
    "robotwin": _load_robotwin_driver,
}


def register_driver(name: str, factory: DriverFactory) -> None:
    """Register a lazy driver factory by canonical name (e.g. ``'robotwin'``)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("invalid_driver_name")
    if not callable(factory):
        raise TypeError("driver_factory_must_be_callable")
    _DRIVER_REGISTRY[name.strip()] = factory


def registered_drivers() -> tuple[str, ...]:
    """Return sorted registered driver names."""
    return tuple(sorted(_DRIVER_REGISTRY))


def resolve_driver_factory(driver_name: str) -> DriverFactory:
    """Resolve a registered driver name or ``module.path:factory`` specification."""
    key = str(driver_name or "").strip()
    if not key:
        raise ValueError("driver_name_required")
    if key in _DRIVER_REGISTRY:
        return _DRIVER_REGISTRY[key]
    if ":" in key:
        mod_name, attr_name = key.split(":", 1)
        module = importlib.import_module(mod_name)
        factory = getattr(module, attr_name)
        if not callable(factory):
            raise TypeError(f"driver_factory_not_callable:{key}")
        return factory
    raise ValueError(f"unknown_sim_driver:{key}")


def _to_json_safe(value: Any) -> Any:
    """Recursively coerce dataclasses, tuples, and array-likes into strict JSON-safe primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_json_safe(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if hasattr(value, "tolist") and callable(value.tolist):
        return _to_json_safe(value.tolist())
    if hasattr(value, "item") and callable(value.item):
        return _to_json_safe(value.item())
    return str(value)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _encode_rgb_png_stdlib(rgb: Any) -> tuple[bytes, int, int]:
    """Pure-stdlib 24-bit RGB PNG encoder (used when Pillow is absent or PNG is requested)."""
    if hasattr(rgb, "shape") and hasattr(rgb, "tobytes"):
        shape = tuple(int(d) for d in rgb.shape)
        if len(shape) != 3 or shape[2] not in (3, 4):
            raise ValueError(f"unsupported_rgb_shape:{shape}")
        height, width, channels = shape
        raw = rgb[:, :, :3].tobytes() if channels == 4 else rgb.tobytes()
        stride = width * 3
        scanlines = bytearray()
        for row in range(height):
            scanlines.append(0)
            start = row * stride
            scanlines.extend(raw[start : start + stride])
    else:
        rows = list(rgb)
        height = len(rows)
        if height == 0:
            raise ValueError("empty_rgb_image")
        width = len(rows[0])
        scanlines = bytearray()
        for row in rows:
            scanlines.append(0)
            for pixel in row:
                r = max(0, min(255, int(pixel[0])))
                g = max(0, min(255, int(pixel[1])))
                b = max(0, min(255, int(pixel[2])))
                scanlines.extend((r, g, b))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    compressed = zlib.compress(bytes(scanlines), level=6)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    return png, width, height


def _write_rgb_frame(
    rgb: Any,
    target_stem: Path,
    image_settings: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any], int, int]:
    """Encode an RGB array to disk; returns ``(path, encode_image_metadata_dict, width, height)``."""
    settings = image_settings if isinstance(image_settings, dict) else {}
    want_png = str(settings.get("storage_format", "")).lower() == "png"
    quality = int(settings.get("storage_jpeg_quality", 95))

    if not want_png:
        try:
            import io
            from PIL import Image, features, __version__ as pillow_version  # lazy optional import

            if hasattr(rgb, "shape"):
                img = Image.fromarray(rgb[:, :, :3] if rgb.shape[2] == 4 else rgb).convert("RGB")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=quality, subsampling=2, optimize=True)
                raw_bytes = buf.getvalue()
                out_path = target_stem.with_suffix(".jpg")
                out_path.write_bytes(raw_bytes)
                width, height = img.size
                encoding: dict[str, Any] = {
                    "format": "jpeg",
                    "quality": quality,
                    "mime_type": "image/jpeg",
                    "width": int(width),
                    "height": int(height),
                    "byte_size": len(raw_bytes),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "encoder": "Pillow",
                    "encoder_version": pillow_version,
                    "codec_version": features.version("jpg"),
                    "subsampling": "4:2:0",
                    "optimize": True,
                }
                return out_path, encoding, int(width), int(height)
        except Exception:
            pass

    png_bytes, width, height = _encode_rgb_png_stdlib(rgb)
    out_path = target_stem.with_suffix(".png")
    out_path.write_bytes(png_bytes)
    encoding = {
        "format": "png",
        "mime_type": "image/png",
        "width": int(width),
        "height": int(height),
        "byte_size": len(png_bytes),
        "sha256": hashlib.sha256(png_bytes).hexdigest(),
        "encoder": "stdlib_png",
    }
    return out_path, encoding, width, height


def _write_depth_frame(
    depth_m: Any,
    out_path: Path,
    *,
    clip_m: tuple[float, float] = (0.01, 10.0),
) -> dict[str, Any]:
    """Save metric float32 depth + bool validity mask to ``.npz`` matching ``validate_depth_archive``."""
    near, far = float(clip_m[0]), float(clip_m[1])
    import numpy as np  # lazy optional import

    arr = np.asarray(depth_m, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    valid = np.ascontiguousarray(
        np.isfinite(arr) & (arr > 0.0) & (arr >= near) & (arr <= far),
        dtype=np.bool_,
    )
    np.savez(out_path, depth=arr, valid=valid)
    return {
        "depth_path": str(out_path),
        "depth_kind": "z",
        "depth_unit": "m",
        "depth_clip_m": [near, far],
        "depth_shape": [int(arr.shape[0]), int(arr.shape[1])],
    }


def _namespace_to_dict(args: Any) -> dict[str, Any]:
    if args is None:
        return {}
    if isinstance(args, dict):
        return dict(args)
    if hasattr(args, "__dict__"):
        return dict(vars(args))
    return {}


class UnifiedSimAdapter:
    """Uniform RPC adapter wrapping any ``EnvironmentBackendDriver`` for AF_UNIX / stdio pools."""

    def __init__(
        self,
        driver: Any,
        *,
        driver_name: str = "unified",
        initial_payload: dict[str, Any] | None = None,
    ) -> None:
        self.driver = driver
        self.driver_name = str(driver_name)
        self._episode_payload: dict[str, Any] = {}
        self._manifest: Any = None
        self._last_snapshot: Any = None
        self._run_dir: Path = Path(os.environ.get("TMPDIR") or "/dev/shm") / "ni_rua_unified_worker"
        self._observation_profile: str = "rgbd_proprio_calibrated_v1"
        self._image_settings: dict[str, Any] = {}
        self._recording: bool = False
        self._recorded_frames: list[dict[str, Any]] = []
        self._episode_open: bool = False
        if initial_payload is not None:
            self.open_episode(initial_payload)

    def open_episode(self, args_or_payload: Any) -> dict[str, Any]:
        payload = _namespace_to_dict(args_or_payload)
        self._episode_payload = dict(payload)
        run_dir = payload.get("run_dir")
        if run_dir:
            self._run_dir = Path(str(run_dir)).expanduser()
        self._run_dir.mkdir(parents=True, exist_ok=True)
        self._observation_profile = str(payload.get("observation_profile") or "rgbd_proprio_calibrated_v1")
        img_cfg = payload.get("image_settings")
        self._image_settings = dict(img_cfg) if isinstance(img_cfg, dict) else {}
        self._recorded_frames = []
        self._recording = False

        manifest, snapshot = self.driver.open_or_reset_episode(payload)
        self._manifest = manifest
        self._last_snapshot = snapshot
        self._episode_open = True
        return self.capabilities()

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        merged = dict(self._episode_payload)
        merged.update(kwargs)
        caps = self.open_episode(merged)
        obs = self.observe()
        return {
            "reset": True,
            "capabilities": caps,
            "observation": obs,
            "valid_episode": bool(caps.get("valid_episode", True)),
        }

    def scene_manifest_dict(self) -> dict[str, Any]:
        manifest = self.driver.scene_manifest() if hasattr(self.driver, "scene_manifest") else self._manifest
        return _to_json_safe(manifest) if manifest is not None else {}

    def capabilities(self) -> dict[str, Any]:
        if hasattr(self.driver, "capabilities") and callable(self.driver.capabilities):
            caps = dict(self.driver.capabilities())
            caps["observation_profile"] = self._observation_profile
            caps["observation_profiles"] = [self._observation_profile]
            caps.setdefault("scene_manifest", self.scene_manifest_dict())
            return _to_json_safe(caps)

        manifest = self.scene_manifest_dict()
        spec = getattr(self.driver, "embodiment_spec", None)
        ctrl = getattr(self.driver, "controller_capabilities", None)
        chains = getattr(spec, "chains", ()) if spec is not None else ()
        arms = [str(c.chain_id) for c in chains] if chains else ["arm0"]
        arm_joint_names = {str(c.chain_id): [str(j) for j in c.arm_joint_names] for c in chains}
        cameras_map = manifest.get("cameras") if isinstance(manifest, dict) else {}
        cameras = list(cameras_map.keys()) if isinstance(cameras_map, dict) else []
        instruction = (
            getattr(self._last_snapshot, "dynamic_task_instruction", None)
            if self._last_snapshot is not None
            else None
        )
        return _to_json_safe(
            {
                "backend": self.driver_name,
                "data_origin": f"{self.driver_name}_simulation",
                "simulation_only": True,
                "world_kind": "observed",
                "robot_model_id": getattr(spec, "robot_model_id", self.driver_name),
                "frame_id": manifest.get("planning_frame_id", "world") if isinstance(manifest, dict) else "world",
                "arms": arms,
                "dual_arm": len(arms) > 1,
                "max_simultaneous_arms": int(getattr(spec, "max_simultaneous_chains", len(arms))),
                "observation_profile": self._observation_profile,
                "observation_profiles": [self._observation_profile],
                "camera_ids": cameras,
                "arm_joint_names": arm_joint_names,
                "native_control_hz": float(manifest.get("control_hz", getattr(ctrl, "control_hz", 25.0))),
                "step_domain": str(manifest.get("step_domain", f"{self.driver_name}_control_step")),
                "scene_manifest": manifest,
                "task_metadata": {
                    "task": self._episode_payload.get("task"),
                    "suite": self._episode_payload.get("suite"),
                    "seed": self._episode_payload.get("seed", 0),
                    "language_instruction": instruction,
                },
            }
        )

    def _want_depth(self) -> bool:
        prof = self._observation_profile.lower()
        return "rgbd" in prof or "depth" in prof

    def _want_calibration(self) -> bool:
        return "calibrated" in self._observation_profile

    def _serialize_robot_state(self, snapshot: Any) -> dict[str, Any]:
        if hasattr(self.driver, "format_robot_state") and callable(self.driver.format_robot_state):
            return _to_json_safe(self.driver.format_robot_state(snapshot))
        manifest = self.scene_manifest_dict()
        frame_id = str(manifest.get("planning_frame_id", "world"))
        step_domain = str(manifest.get("step_domain", f"{self.driver_name}_control_step"))
        spec = getattr(self.driver, "embodiment_spec", None)
        chains = {str(c.chain_id): c for c in (getattr(spec, "chains", ()) or ())}
        arms_state: dict[str, Any] = {}
        chain_q = getattr(snapshot, "chain_q_rad", {}) or {}
        chain_dq = getattr(snapshot, "chain_dq_rad_s", {}) or {}
        ee_raw = getattr(snapshot, "ee_raw_joint_pos", {}) or {}
        for arm_id, q_vec in chain_q.items():
            arm_str = str(arm_id)
            q_list = _to_json_safe(q_vec)
            ch = chains.get(arm_str)
            j_names = [str(j) for j in getattr(ch, "arm_joint_names", ())] if ch is not None else [f"{arm_str}_j{i}" for i in range(len(q_list))]
            arm_entry: dict[str, Any] = {
                "joint_names": j_names,
                "q_rad": q_list,
                "source_kind": "measurement",
                "ee_pose": {
                    "position_m": [0.0, 0.0, 0.0],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "frame_id": frame_id,
                    "tcp_config_id": f"{self.driver_name}-tcp-v1",
                    "source_kind": "measurement",
                },
            }
            if arm_id in chain_dq and chain_dq[arm_id] is not None:
                arm_entry["qdot_rad_s"] = _to_json_safe(chain_dq[arm_id])
            if arm_id in ee_raw and ee_raw[arm_id] is not None:
                pos_m = _to_json_safe(ee_raw[arm_id])
                arm_entry["gripper"] = {
                    "goal_normalized": 1.0,
                    "goal_source_kind": "command",
                    "command_normalized": 1.0,
                    "command_source_kind": "command",
                    "joint_names": [f"{arm_str}_grip{i}" for i in range(len(pos_m))],
                    "position_m": pos_m,
                    "position_source_kind": "measurement",
                    "contact_feedback": None,
                    "contact_feedback_reason": "unavailable",
                }
            arms_state[arm_str] = arm_entry
        return {
            "arms": arms_state,
            "frame_id": frame_id,
            "tcp_config_id": f"{self.driver_name}-tcp-v1",
            "sim_step": int(getattr(snapshot, "native_step", 0)),
            "step_domain": step_domain,
        }

    def observe(self, *, video_only: bool = False) -> dict[str, Any]:
        snapshot = self.driver.read_snapshot()
        self._last_snapshot = snapshot
        manifest = self.scene_manifest_dict()
        step_domain = str(manifest.get("step_domain", f"{self.driver_name}_control_step"))
        control_hz = float(manifest.get("control_hz", 25.0)) or 25.0
        step = int(getattr(snapshot, "native_step", 0))

        cameras_map = manifest.get("cameras") if isinstance(manifest, dict) else {}
        camera_ids = tuple(cameras_map.keys()) if isinstance(cameras_map, dict) and cameras_map else ()
        include_depth = self._want_depth() and not video_only
        frames = self.driver.capture_cameras(camera_ids, include_depth=include_depth)

        obs_id = "raw-" + uuid.uuid4().hex
        sub_dir = "video_frames" if video_only else "observations"
        obs_dir = self._run_dir / sub_dir / obs_id
        obs_dir.mkdir(parents=True, exist_ok=True)

        cameras_out: list[dict[str, Any]] = []
        calibration_cameras: dict[str, Any] = {}
        calibration_poses: dict[str, Any] = {}

        ordered_ids = camera_ids if camera_ids else tuple(frames.keys())
        for cam_id in ordered_ids:
            frame = frames.get(cam_id)
            if frame is None:
                continue
            rgb_path, encoding, width, height = _write_rgb_frame(
                frame.rgb,
                obs_dir / cam_id,
                self._image_settings,
            )
            frame_id = frame.frame_id or f"{obs_id}-{cam_id}"
            cam_entry: dict[str, Any] = {
                "camera_id": cam_id,
                "frame_id": frame_id,
                "rgb_path": str(rgb_path),
                "image_encoding": encoding,
                "width": width,
                "height": height,
                "pixel_transform": "identity",
                "sim_step": int(getattr(frame, "sim_step", step)),
                "step_domain": step_domain,
                "delivered_to_actor": False,
            }
            if include_depth and getattr(frame, "depth_m", None) is not None:
                dep_info = _write_depth_frame(frame.depth_m, obs_dir / f"{cam_id}_depth.npz")
                cam_entry.update(dep_info)
            cameras_out.append(cam_entry)

            if self._want_calibration() and not video_only:
                if getattr(frame, "intrinsics_K", None) is not None:
                    K = _to_json_safe(frame.intrinsics_K)
                    cal_entry: dict[str, Any] = {
                        "K": K,
                        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                        "distortion_model": "pinhole_no_distortion",
                        "image_size": [int(width), int(height)],
                        "optical_axes": "+x right,+y down,+z forward",
                    }
                    if getattr(frame, "T_world_camera", None) is not None:
                        cal_entry["T_world_camera"] = _to_json_safe(frame.T_world_camera)
                    calibration_cameras[cam_id] = cal_entry
                if getattr(frame, "T_world_camera", None) is not None:
                    calibration_poses[cam_id] = {
                        "T_world_camera": _to_json_safe(frame.T_world_camera),
                        "frame_id": frame_id,
                        "source_kind": "fixed_calibration",
                    }

        sim_time_s = round(step / control_hz, 4)
        frame_record = {
            "raw_observation_id": obs_id,
            "sim_step": step,
            "step_domain": step_domain,
            "sim_time_s": sim_time_s,
            "cameras": cameras_out,
        }
        if self._recording and (
            not self._recorded_frames or self._recorded_frames[-1]["sim_step"] != step
        ):
            self._recorded_frames.append(frame_record)
        if video_only:
            return frame_record

        spec = getattr(self.driver, "embodiment_spec", None)
        obs: dict[str, Any] = {
            "raw_observation_id": obs_id,
            "data_origin": f"{self.driver_name}_simulation",
            "world_kind": "observed",
            "observation_profile": self._observation_profile,
            "robot_model_id": getattr(spec, "robot_model_id", self.driver_name),
            "instruction": getattr(snapshot, "dynamic_task_instruction", None),
            "sim_step": step,
            "step_domain": step_domain,
            "sim_time_s": sim_time_s,
            "control_dt_s": round(1.0 / control_hz, 6),
            "captured_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "cameras": cameras_out,
            "robot_state": self._serialize_robot_state(snapshot),
        }
        if self._want_calibration():
            if hasattr(self.driver, "calibration_observation_fields") and callable(
                self.driver.calibration_observation_fields
            ):
                cal_fields = self.driver.calibration_observation_fields(snapshot, frames, cameras_out)
                if isinstance(cal_fields, dict):
                    obs.update(cal_fields)
            elif calibration_cameras or calibration_poses:
                ref_frame = manifest.get("planning_frame_id", "world")
                obs["camera_calibration"] = {
                    "profile_id": f"{self.driver_name}-pinhole-v1",
                    "source_kind": "simulator_configuration",
                    "simulation_only": True,
                    "reference_frame_id": ref_frame,
                    "cameras": calibration_cameras,
                }
                obs["camera_pose_sample"] = {
                    "reference_frame_id": ref_frame,
                    "sim_step": step,
                    "step_domain": step_domain,
                    "cameras": calibration_poses,
                }
                obs["robot_model"] = {
                    "base_link": "base_link",
                    "joints": [],
                }
                obs["scene_manifest"] = manifest
        return _to_json_safe(obs)

    def preview_motion(self, action: dict[str, Any]) -> dict[str, Any]:
        if hasattr(self.driver, "preview_motion") and callable(self.driver.preview_motion):
            return _to_json_safe(self.driver.preview_motion(action))
        if isinstance(action, dict) and action.get("type") == "BatchAction":
            return self.preview_batch(action)
        return _to_json_safe(
            {
                "ok": True,
                "status": "planned",
                "reason": None,
                "plan_id": "unified-motion-" + uuid.uuid4().hex,
                "physics_advanced": False,
                "executed_native_steps": 0,
                "planned_native_steps": 1,
            }
        )

    def preview_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        if hasattr(self.driver, "preview_batch") and callable(self.driver.preview_batch):
            return _to_json_safe(self.driver.preview_batch(action))
        stages = action.get("stages") if isinstance(action, dict) else []
        stage_list = stages if isinstance(stages, list) else []
        stage_costs = {
            str(st.get("id", f"stage_{i}")): {"kind": st.get("kind", "move"), "native_steps": 1}
            for i, st in enumerate(stage_list)
            if isinstance(st, dict)
        }
        return _to_json_safe(
            {
                "ok": True,
                "status": "planned",
                "plan_id": "unified-batch-" + uuid.uuid4().hex,
                "physics_advanced": False,
                "executed_native_steps": 0,
                "planned_native_steps": len(stage_costs),
                "stage_costs": stage_costs,
                "checkpoints": [],
            }
        )

    def reach_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        if hasattr(self.driver, "reach_batch") and callable(self.driver.reach_batch):
            return _to_json_safe(self.driver.reach_batch(action))
        stages = action.get("stages") if isinstance(action, dict) else []
        return _to_json_safe(
            {
                "ok": True,
                "stage_results": {
                    str(st.get("id", f"stage_{i}")): {"reachable": True}
                    for i, st in enumerate(stages if isinstance(stages, list) else [])
                    if isinstance(st, dict)
                },
            }
        )

    def execute(
        self,
        action: dict[str, Any],
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_flag: threading.Event | None = None,
    ) -> dict[str, Any]:
        if hasattr(self.driver, "execute_action") and callable(self.driver.execute_action):
            fn = self.driver.execute_action
            kwargs: dict[str, Any] = {
                "progress_callback": progress_callback,
                "cancel_flag": cancel_flag,
            }
            try:
                sig = inspect.signature(fn)
                if "observe_fn" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    kwargs["observe_fn"] = self.observe
            except (TypeError, ValueError):
                pass

            if "observe_fn" in kwargs:
                result = fn(action, **kwargs)
                out = _to_json_safe(result) if isinstance(result, dict) else {"status": "completed"}
            else:
                before_obs = self.observe()
                result = fn(action, **kwargs)
                out = _to_json_safe(result) if isinstance(result, dict) else {"status": "completed"}
                out.setdefault("before_observation", before_obs)
                out.pop("observation", None)
                if "terminal_observation" not in out:
                    out["terminal_observation"] = self.observe()
            out.pop("observation", None)
            return out

        # Generic EnvironmentBackendDriver execution fallback (supports policy chunks, joint commands, batch stages)
        before_obs = self.observe()
        action_type = str((action or {}).get("type") or "")
        if action_type == "JointPrefixAction" or "chunk" in (action or {}):
            chunk = action.get("chunk", action.get("trajectory", action.get("actions")))
            rep = str(action.get("representation", "joint_position"))
            snaps = self.driver.step_raw_policy_chunk(chunk, rep)
            if snaps:
                self._last_snapshot = snaps[-1]
            term_obs = self.observe()
            return _to_json_safe(
                {
                    "ok": True,
                    "status": "completed",
                    "physics_advanced": bool(snaps),
                    "executed_steps": len(snaps) if snaps else 0,
                    "executed_native_steps": len(snaps) if snaps else 0,
                    "completed_native_steps": len(snaps) if snaps else 0,
                    "sim_step": term_obs["sim_step"],
                    "before_observation": before_obs,
                    "terminal_observation": term_obs,
                }
            )

        stages = action.get("stages") if isinstance(action, dict) and isinstance(action.get("stages"), list) else [action]
        stage_results: dict[str, dict[str, Any]] = {}
        for idx, stage in enumerate(stages):
            st = stage if isinstance(stage, dict) else {}
            sid = str(st.get("id", f"stage_{idx}"))
            if cancel_flag is not None and cancel_flag.is_set():
                stage_results[sid] = {"status": "cancelled"}
                break
            cmd = SimpleNamespace(
                kind=str(st.get("command_kind", "joint_position")),
                chain_q_targets_rad=st.get("chain_q_targets_rad"),
                chain_T_targets_world=st.get("chain_T_targets_world"),
                task_stiffness_scale=st.get("task_stiffness_scale"),
                ee_normalized_goals=dict(st.get("ee_normalized_goals") or {}),
                speed_scale=float(st.get("speed_scale", 1.0)),
                count_actor_step=bool(st.get("count_actor_step", True)),
            )
            if "arm" in st and "gripper_goal" in st and not cmd.ee_normalized_goals:
                cmd.ee_normalized_goals = {str(st["arm"]): float(st["gripper_goal"])}
            snap = self.driver.step_control(cmd)
            self._last_snapshot = snap
            stage_results[sid] = {
                "kind": st.get("kind", action_type or "step"),
                "status": "completed",
                "native_step": int(getattr(snap, "native_step", 0)),
            }
            if progress_callback is not None:
                try:
                    progress_callback({"stage_index": idx, "stage_count": len(stages), "native_step": int(getattr(snap, "native_step", 0))})
                except Exception:
                    pass

        term_obs = self.observe()
        return _to_json_safe(
            {
                "ok": True,
                "status": "cancelled" if (cancel_flag is not None and cancel_flag.is_set()) else "completed",
                "physics_advanced": True,
                "executed_steps": len(stage_results),
                "executed_native_steps": len(stage_results),
                "completed_native_steps": len(stage_results),
                "stage_results": stage_results,
                "sim_step": term_obs["sim_step"],
                "before_observation": before_obs,
                "terminal_observation": term_obs,
            }
        )

    def evaluate(self, final_check: bool = True, settle_steps: int = 10) -> dict[str, Any]:
        fn = self.driver.evaluate_episode
        try:
            sig = inspect.signature(fn)
            if "final_check" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                raw = fn(final_check=bool(final_check), settle_steps=int(settle_steps))
            else:
                raw = fn()
        except (TypeError, ValueError):
            raw = fn()
        res = dict(raw) if isinstance(raw, dict) else {"task_success": bool(raw)}
        success = bool(res.get("task_success", res.get("success", False)))
        res.setdefault("task_success", success)
        res.setdefault("success", success)
        res.setdefault("reward", 1.0 if success else 0.0)
        res.setdefault("valid_episode", bool(getattr(self.driver, "valid_episode", True)))
        res.setdefault(
            "subgoal_summary",
            {
                "total_clauses": 1,
                "initial_unsatisfied_count": 1,
                "newly_satisfied_count": 1 if success else 0,
                "all_initial_maintained": True,
                "workspace_bounds_ok": bool(res.get("valid_episode", True)),
            },
        )
        res.setdefault("observer_anchor_timeline", [])
        return _to_json_safe(res)

    def observer_snapshot(self) -> dict[str, Any]:
        if hasattr(self.driver, "observer_snapshot") and callable(self.driver.observer_snapshot):
            return _to_json_safe(self.driver.observer_snapshot())
        snap = self.driver.read_snapshot()
        self._last_snapshot = snap
        return _to_json_safe({"robot_state": self._serialize_robot_state(snap)})

    def record(self, enabled: bool = True) -> dict[str, Any]:
        self._recording = bool(enabled)
        return {"recording": self._recording, "frames": len(self._recorded_frames)}

    def save_video(self) -> dict[str, Any]:
        if hasattr(self.driver, "save_video") and callable(self.driver.save_video):
            return _to_json_safe(self.driver.save_video())
        return {"saved": False, "frames": len(self._recorded_frames)}

    def close_episode(self) -> dict[str, Any]:
        res = self.driver.close_episode() if hasattr(self.driver, "close_episode") else {"closed": True}
        out = dict(res) if isinstance(res, dict) else {"closed": True}
        out.setdefault("closed", True)
        self._episode_open = False
        self._recorded_frames = []
        return _to_json_safe(out)

    def close(self, _progress: Any = None) -> None:
        try:
            if hasattr(self.driver, "close") and callable(self.driver.close):
                self.driver.close()
        finally:
            self._episode_open = False


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ni_rua.robot.ipc.unified_worker",
        description="Unified pure-stdlib AF_UNIX / stdio simulator worker daemon.",
    )
    parser.add_argument("--driver", required=True, help="Registered simulator driver name (e.g. robotwin) or module:factory")
    parser.add_argument("--socket", default=None, help="Unix domain socket path for persistent warm pool mode")
    parser.add_argument("--stdio", action="store_true", help="Single-episode stdin/stdout JSONL worker mode")
    parser.add_argument("--render-profile", default="rt", choices=("rt", "default"), help="Renderer quality profile")
    parser.add_argument("--planner", default="cpu_mplib", choices=("cpu_mplib", "shared_curobo"), help="Motion planner backend")
    parser.add_argument("--asset-root", default=None, help="Path to local simulator assets directory")
    parser.add_argument(
        "--max-episodes-before-recycle",
        "--max-episodes",
        dest="max_episodes_before_recycle",
        type=int,
        default=30,
        help="Maximum episodes before advertising needs_recycle=true (0 disables)",
    )
    parser.add_argument("--run-dir", default=None, help="Episode run directory (used in --stdio mode)")
    parser.add_argument("--task", default=None, help="Task name (used in --stdio mode)")
    parser.add_argument("--suite", default="demo_clean", help="Benchmark suite / config name")
    parser.add_argument("--seed", type=int, default=0, help="Episode random seed")
    parser.add_argument("--layout-id", type=int, default=0, help="Episode layout id")
    parser.add_argument("--observation-profile", default="rgbd_proprio_calibrated_v1", help="Observation profile")
    parser.add_argument("--max-episode-steps", type=int, default=400, help="Episode control step limit")
    parser.add_argument("--stop-on-success", action="store_true", help="Stop episode immediately upon task success")
    parser.add_argument("--episode-json", default=None, help="Optional JSON dict merged into initial episode payload")
    return parser


def _create_adapter_from_args(ns: Any) -> UnifiedSimAdapter:
    payload = _namespace_to_dict(ns)
    driver_name = str(payload.get("driver") or "robotwin")
    factory = resolve_driver_factory(driver_name)
    driver_cfg = {
        "driver": driver_name,
        "render_profile": payload.get("render_profile", "rt"),
        "planner": payload.get("planner", "cpu_mplib"),
        "asset_root": payload.get("asset_root"),
        "max_episodes_before_recycle": int(payload.get("max_episodes_before_recycle", 30) or 0),
    }
    driver = factory(driver_cfg)
    return UnifiedSimAdapter(driver, driver_name=driver_name, initial_payload=payload)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    # Harmonize with serve_socket_pool which inspects default_args.max_episodes.
    args.max_episodes = max(0, int(args.max_episodes_before_recycle))
    if args.episode_json:
        extra = json.loads(args.episode_json)
        if not isinstance(extra, dict):
            raise ValueError("episode_json_must_be_object")
        for key, value in extra.items():
            setattr(args, str(key), value)

    if args.socket:
        serve_socket_pool(
            args.socket,
            _create_adapter_from_args,
            args,
            backend_name=f"unified_{args.driver}",
            simulation_only=True,
            exit_process_on_shutdown=True,
        )
        return 0

    if args.stdio:
        serve_worker(
            _create_adapter_from_args,
            args,
            _emit_stdio,
            on_eof=lambda adapter: adapter.close(),
        )
        return 0

    parser.error("either --socket <path> or --stdio must be specified")
    return 2


__all__ = [
    "UnifiedSimAdapter",
    "build_arg_parser",
    "main",
    "register_driver",
    "registered_drivers",
    "resolve_driver_factory",
]

if __name__ == "__main__":
    raise SystemExit(main())
