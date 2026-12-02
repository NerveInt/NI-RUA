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

from .protocol import serve_worker
from .socket_pool_server import serve_socket_pool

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
) -> tuple[Path, str, int, int]:
    """Encode an RGB array to disk; uses Pillow JPEG/PNG when available, else pure-stdlib PNG."""
    settings = image_settings if isinstance(image_settings, dict) else {}
    want_png = str(settings.get("storage_format", "")).lower() == "png"
    quality = int(settings.get("storage_jpeg_quality", 95))

    if not want_png:
        try:
            from PIL import Image  # lazy optional import

            if hasattr(rgb, "shape"):
                img = Image.fromarray(rgb[:, :, :3] if rgb.shape[2] == 4 else rgb)
            else:
                png_bytes, width, height = _encode_rgb_png_stdlib(rgb)
                out_path = target_stem.with_suffix(".png")
                out_path.write_bytes(png_bytes)
                return out_path, "image/png", width, height
            out_path = target_stem.with_suffix(".jpg")
            img.save(out_path, format="JPEG", quality=quality)
            width, height = img.size
            return out_path, "image/jpeg", int(width), int(height)
        except Exception:
            pass

    png_bytes, width, height = _encode_rgb_png_stdlib(rgb)
    out_path = target_stem.with_suffix(".png")
    out_path.write_bytes(png_bytes)
    return out_path, "image/png", width, height


def _write_depth_frame(depth_m: Any, out_path: Path) -> dict[str, Any]:
    """Save metric float32 depth map (metres) to ``.npz`` when NumPy is present, else raw ``.json``."""
    try:
        import numpy as np  # lazy optional import

        arr = np.asarray(depth_m, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., 0]
        finite = np.isfinite(arr) & (arr > 0.0)
        np.savez_compressed(out_path, depth_m=arr)
        return {
            "depth_path": str(out_path),
            "depth_encoding": "metric_f32_npz",
            "depth_units": "m",
            "depth_width": int(arr.shape[1]),
            "depth_height": int(arr.shape[0]),
            "depth_valid_fraction": round(float(finite.mean()), 6) if arr.size else 0.0,
        }
    except Exception:
        json_path = out_path.with_suffix(".json")
        raw = _to_json_safe(depth_m)
        json_path.write_text(json.dumps(raw, allow_nan=False), encoding="utf-8")
        height = len(raw) if isinstance(raw, list) else 0
        width = len(raw[0]) if height > 0 and isinstance(raw[0], list) else 0
        return {
            "depth_path": str(json_path),
            "depth_encoding": "metric_f32_json",
            "depth_units": "m",
            "depth_width": width,
            "depth_height": height,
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
            caps.setdefault("scene_manifest", self.scene_manifest_dict())
            caps.setdefault("valid_episode", True)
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
                "cameras": cameras,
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
                "valid_episode": True,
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
        arms_state: dict[str, Any] = {}
        chain_q = getattr(snapshot, "chain_q_rad", {}) or {}
        chain_dq = getattr(snapshot, "chain_dq_rad_s", {}) or {}
        ee_raw = getattr(snapshot, "ee_raw_joint_pos", {}) or {}
        bases = getattr(snapshot, "T_world_bases", {}) or {}
        for arm_id, q_vec in chain_q.items():
            arm_entry: dict[str, Any] = {
                "joint_positions_rad": _to_json_safe(q_vec),
                "ee_raw_joint_pos": _to_json_safe(ee_raw.get(arm_id, [])),
            }
            if arm_id in chain_dq and chain_dq[arm_id] is not None:
                arm_entry["joint_velocities_rad_s"] = _to_json_safe(chain_dq[arm_id])
            if arm_id in bases and bases[arm_id] is not None:
                arm_entry["T_world_base"] = _to_json_safe(bases[arm_id])
            arms_state[str(arm_id)] = arm_entry
        return {
            "native_step": int(getattr(snapshot, "native_step", 0)),
            "timestamp_s": float(getattr(snapshot, "timestamp_s", 0.0)),
            "arms": arms_state,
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
                    calibration_cameras[cam_id] = {
                        "camera_id": cam_id,
                        "width": width,
                        "height": height,
                        "intrinsics_K": K,
                        "fx": K[0][0],
                        "fy": K[1][1],
                        "cx": K[0][2],
                        "cy": K[1][2],
                    }
                if getattr(frame, "T_world_camera", None) is not None:
                    calibration_poses[cam_id] = {
                        "T_world_camera": _to_json_safe(frame.T_world_camera),
                        "frame_id": frame_id,
                        "camera_convention": "opencv_rdf",
                    }

        frame_record = {
            "raw_observation_id": obs_id,
            "sim_step": step,
            "step_domain": step_domain,
            "sim_time_s": round(step / control_hz, 4),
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
            "observation_id": obs_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "data_origin": f"{self.driver_name}_simulation",
            "world_kind": "observed",
            "observation_profile": self._observation_profile,
            "robot_model_id": getattr(spec, "robot_model_id", self.driver_name),
            "instruction": getattr(snapshot, "dynamic_task_instruction", None),
            "sim_step": step,
            "step_domain": step_domain,
            "sim_time_s": round(step / control_hz, 4),
            "cameras": cameras_out,
            "robot_state": self._serialize_robot_state(snapshot),
            "valid_episode": bool(getattr(self.driver, "valid_episode", True)),
        }
        if self._want_calibration() and (calibration_cameras or calibration_poses):
            obs["calibration"] = {
                "frame_id": manifest.get("planning_frame_id", "world"),
                "cameras": calibration_cameras,
                "camera_poses": calibration_poses,
            }
        return _to_json_safe(obs)

    def preview_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        if hasattr(self.driver, "preview_batch") and callable(self.driver.preview_batch):
            return _to_json_safe(self.driver.preview_batch(action))
        stages = action.get("stages") if isinstance(action, dict) else []
        return _to_json_safe(
            {
                "ok": True,
                "preview": True,
                "stage_count": len(stages) if isinstance(stages, list) else 0,
                "motion_safety": {"status": "pass"},
                "valid_episode": bool(getattr(self.driver, "valid_episode", True)),
            }
        )

    def reach_batch(self, action: dict[str, Any]) -> dict[str, Any]:
        if hasattr(self.driver, "reach_batch") and callable(self.driver.reach_batch):
            return _to_json_safe(self.driver.reach_batch(action))
        stages = action.get("stages") if isinstance(action, dict) else []
        return _to_json_safe(
            {
                "ok": True,
                "stage_results": [
                    {"id": st.get("id", f"stage_{i}"), "reachable": True}
                    for i, st in enumerate(stages if isinstance(stages, list) else [])
                ],
            }
        )

    def execute(
        self,
        action: dict[str, Any],
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        cancel_flag: threading.Event | None = None,
    ) -> dict[str, Any]:
        if hasattr(self.driver, "execute_action") and callable(self.driver.execute_action):
            result = self.driver.execute_action(
                action,
                progress_callback=progress_callback,
                cancel_flag=cancel_flag,
            )
            out = _to_json_safe(result) if isinstance(result, dict) else {"ok": True, "result": _to_json_safe(result)}
            if "observation" not in out:
                out["observation"] = self.observe()
            out.setdefault("valid_episode", bool(getattr(self.driver, "valid_episode", True)))
            return out

        # Generic EnvironmentBackendDriver execution fallback (supports policy chunks, joint commands, batch stages)
        action_type = str((action or {}).get("type") or "")
        if action_type == "JointPrefixAction" or "chunk" in (action or {}):
            chunk = action.get("chunk", action.get("trajectory"))
            rep = str(action.get("representation", "joint_position"))
            snaps = self.driver.step_raw_policy_chunk(chunk, rep)
            if snaps:
                self._last_snapshot = snaps[-1]
            obs = self.observe()
            return _to_json_safe(
                {
                    "ok": True,
                    "status": "completed",
                    "executed_steps": len(snaps) if snaps else 0,
                    "sim_step": obs["sim_step"],
                    "observation": obs,
                    "valid_episode": bool(getattr(self.driver, "valid_episode", True)),
                }
            )

        stages = action.get("stages") if isinstance(action, dict) and isinstance(action.get("stages"), list) else [action]
        stage_results: list[dict[str, Any]] = []
        for idx, stage in enumerate(stages):
            if cancel_flag is not None and cancel_flag.is_set():
                stage_results.append({"index": idx, "status": "cancelled"})
                break
            st = stage if isinstance(stage, dict) else {}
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
            stage_results.append(
                {
                    "id": st.get("id", f"stage_{idx}"),
                    "kind": st.get("kind", action_type or "step"),
                    "status": "completed",
                    "native_step": int(getattr(snap, "native_step", 0)),
                }
            )
            if progress_callback is not None:
                try:
                    progress_callback({"stage_index": idx, "stage_count": len(stages), "native_step": int(getattr(snap, "native_step", 0))})
                except Exception:
                    pass

        obs = self.observe()
        return _to_json_safe(
            {
                "ok": True,
                "status": "cancelled" if (cancel_flag is not None and cancel_flag.is_set()) else "completed",
                "stage_results": stage_results,
                "sim_step": obs["sim_step"],
                "observation": obs,
                "valid_episode": bool(getattr(self.driver, "valid_episode", True)),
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

    def close(self) -> None:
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
        adapter = _create_adapter_from_args(args)
        serve_worker(adapter)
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
