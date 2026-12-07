"""动作终态观测上的轨迹寻址后验测量（P1-4a）。

在 `robot_action` 物理执行完成并获得终态观测 `observation_id` 后，按需执行只读后验测量：
- `focus_view`：按目标物体（`track`）包围框或 3D 包络反投影做无损 ROI 裁剪放大；
- `track_geometry`：提取各相机下目标物体的 2D 质心（px）、主轴端点（px）与多视角三角化 3D 点（m）及重投影误差（px）；
- `geometry_query`：经中央工具注册表（`ToolRegistry` / `ToolContext`）在终态观测上调用既有 `geometry_query` 工具。

设计红线：
1. 所有测量均为严格只读，绝不推进物理世界、绝不修改动作回执、绝不重放动作；
2. 任一测量失败只返回 `{index, kind, status: "unavailable", reason}`，绝不向外抛出异常；
3. 严禁将哈希摘要或存储引用元数据暴露进模型可见结果。
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import cv2
import numpy as np

from ...core.presentation.actor_output import project_metadata
from ...core.tool_errors import ToolInputError
from ...perception.external import embodiment_of as run_embodiment
from ...perception.external.object_table import _object_id, mask_centre_px
from ...perception.focus_3d import (
    DEFAULT_PATCH_PX,
    MAX_RADIUS_M,
    MIN_RADIUS_M,
    _deliver_extra_crop,
    project_sphere_to_camera,
    resolve_object_target,
)
from ...perception.world_model import get_world_observation
from ...robot.model.geometry import GeometryTools, pixel_or_none, project, triangulate

MAX_POST_MEASURE_ITEMS = 4
MAX_TRACK_GEOMETRY_CAMERAS = 4
MIN_FOCUS_SCALE = 1
MAX_FOCUS_SCALE = 4
POST_MEASURE_KINDS = ("focus_view", "track_geometry", "geometry_query")

_TWO_VIEW_GEOMETRY_KINDS = frozenset({"triangulate", "sparse_track", "build_scene"})
_FORBIDDEN_RESULT_KEYS = frozenset(
    {
        "sha256",
        "source_sha256",
        "sha_256",
        "md5",
        "hash",
        "hashes",
        "digest",
        "input_digest",
        "implementation_digest",
        "encoding",
        "filename",
        "source_filename",
        "source_url",
    }
)


def _camera_hint(profile: Any) -> str:
    overview = getattr(profile, "overview_camera", None) or "cam_head"
    raw_wrist = getattr(profile, "wrist_cameras", ()) or ()
    wrist = tuple(raw_wrist.values()) if isinstance(raw_wrist, dict) else tuple(raw_wrist)
    if wrist:
        return f"cameras: {', '.join([overview, *wrist])}"
    return f"default camera: {overview}"


def post_measure_schema(profile: Any = None) -> dict[str, Any]:
    """返回 `robot_action.post_measure` 的 JSON Schema 契约（英文精简，与 robot_action 同源且经 5000 B 压缩后仍完整可读）。"""
    cam_hint = _camera_hint(profile)
    overview = getattr(profile, "overview_camera", None) or "cam_head"
    raw_wrist = getattr(profile, "wrist_cameras", ()) or ()
    wrist = tuple(raw_wrist.values()) if isinstance(raw_wrist, dict) else tuple(raw_wrist)
    example_cams = [overview, wrist[0]] if wrist else [overview]
    example_cam = wrist[0] if wrist else overview
    return {
        "type": "array",
        "minItems": 1,
        "maxItems": MAX_POST_MEASURE_ITEMS,
        "description": (
            f"Optional 1..{MAX_POST_MEASURE_ITEMS} read-only measurements executed on the action's terminal observation "
            "in the same reply (avoids a follow-up history_view_observation or geometry_query round trip). "
            "Each item is one of: "
            f"(1) {{kind:'focus_view', camera_id?:'{example_cam}', track?:'o3', roi?:[x,y,w,h], scale?:1..4}} — "
            f"camera_id only attaches the full terminal camera frame (e.g. '{example_cam}'); camera_id+roi crops/zooms explicit pixels (px); track crops around tracked object; "
            f"(2) {{kind:'track_geometry', track:'o3', cameras?:{example_cams}}} — per-camera 2D centroid/axis (px) + triangulated 3D (m) and reprojection error (px); "
            f"(3) {{kind:'geometry_query', request:{{kind:'camera_pose'|'pixel_plane'|'triangulate'|..., ...}}}} — runs geometry_query bound to the terminal observation_id. "
            "Failures return status='unavailable' + reason without altering or replaying the physical receipt. "
            f"Example: [{{'kind':'focus_view','camera_id':'{example_cam}'}},{{'kind':'focus_view','track':'o3','scale':2}}]."
        ),
        "items": {
            "oneOf": [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind"],
                    "anyOf": [{"required": ["track"]}, {"required": ["camera_id"]}],
                    "dependentRequired": {"roi": ["camera_id"]},
                    "allOf": [{"not": {"required": ["track", "roi"]}}],
                    "properties": {
                        "kind": {
                            "const": "focus_view",
                            "description": "Attach a full terminal camera frame (camera_id only), an explicit pixel ROI crop (camera_id + roi), or a tracked-object ROI crop (track) in the same reply.",
                        },
                        "track": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Optional tracked object short_id/row id from the terminal tracked-object table (e.g. 'o3'); mutually exclusive with roi.",
                        },
                        "camera_id": {
                            "type": "string",
                            "minLength": 1,
                            "description": f"Source camera ID (required when track is omitted or roi is set; alone returns full frame; default with track: table primary or '{overview}'; {cam_hint}).",
                        },
                        "roi": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                            "description": "Optional explicit pixel crop [x, y, width, height] in sensor px (x>=0, y>=0, width>=1, height>=1 inside image); requires camera_id and mutually exclusive with track.",
                        },
                        "scale": {
                            "type": "integer",
                            "minimum": MIN_FOCUS_SCALE,
                            "maximum": MAX_FOCUS_SCALE,
                            "default": 1,
                            "description": "Display zoom factor (int 1..4, default 1 = 1:1 sensor pixels; 2..4 = Lanczos).",
                        },
                    },
                },
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "track"],
                    "properties": {
                        "kind": {
                            "const": "track_geometry",
                            "description": "Extract per-camera 2D centroid/principal-axis endpoints (px) and multi-view triangulated 3D point (m) + reprojection error (px).",
                        },
                        "track": {
                            "type": "string",
                            "minLength": 1,
                            "description": "Tracked object short_id/row id from the terminal tracked-object table (required, e.g. 'o3').",
                        },
                        "cameras": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": MAX_TRACK_GEOMETRY_CAMERAS,
                            "uniqueItems": True,
                            "items": {"type": "string", "minLength": 1},
                            "description": f"1..{MAX_TRACK_GEOMETRY_CAMERAS} unique camera IDs (default: all calibrated cameras; {cam_hint}; e.g. {example_cams}).",
                        },
                    },
                },
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["kind", "request"],
                    "properties": {
                        "kind": {
                            "const": "geometry_query",
                            "description": "Invoke central geometry_query bound to the terminal observation_id.",
                        },
                        "request": {
                            "type": "object",
                            "required": ["kind"],
                            "properties": {
                                "kind": {
                                    "type": "string",
                                    "minLength": 1,
                                    "description": "geometry_query sub-kind (e.g. 'pixel_plane', 'camera_pose', 'triangulate', 'project_points').",
                                }
                            },
                            "additionalProperties": True,
                            "description": f"geometry_query request object (px/m/deg; observation_id auto-bound; e.g. {{'kind':'camera_pose','camera_id':'{overview}'}}).",
                        },
                    },
                },
            ]
        },
    }


def validate_post_measure(specs: Any, profile: Any = None) -> None:
    """请求期校验 `robot_action.post_measure`，非法输入立即抛出 `ValueError`。"""
    del profile  # 相机集合以终态观测实际标定相机为准，请求期不做硬编码白名单过滤
    if not isinstance(specs, list) or not specs:
        raise ValueError("post_measure_must_be_nonempty_list")
    if len(specs) > MAX_POST_MEASURE_ITEMS:
        raise ValueError(f"post_measure_max_items_exceeded:{len(specs)}>{MAX_POST_MEASURE_ITEMS}")

    for idx, item in enumerate(specs):
        prefix = f"post_measure[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{prefix}:must_be_object")
        kind = item.get("kind")
        if kind not in POST_MEASURE_KINDS:
            raise ValueError(f"{prefix}:invalid_kind:{kind!r}")

        if kind == "focus_view":
            extra = set(item) - {"kind", "track", "camera_id", "roi", "scale"}
            if extra:
                raise ValueError(f"{prefix}:unknown_fields:{sorted(extra)}")
            track = item.get("track")
            camera_id = item.get("camera_id")
            roi = item.get("roi")
            if track is None and camera_id is None:
                raise ValueError(f"{prefix}:requires_track_or_camera_id")
            if track is not None and (not isinstance(track, str) or not track.strip()):
                raise ValueError(f"{prefix}:invalid_track")
            if camera_id is not None and (not isinstance(camera_id, str) or not camera_id.strip()):
                raise ValueError(f"{prefix}:invalid_camera_id")
            if roi is not None:
                if track is not None:
                    raise ValueError(f"{prefix}:track_and_roi_mutually_exclusive")
                if camera_id is None:
                    raise ValueError(f"{prefix}:roi_requires_camera_id")
                if (
                    not isinstance(roi, list)
                    or len(roi) != 4
                    or any(type(v) is not int for v in roi)
                    or roi[0] < 0
                    or roi[1] < 0
                    or roi[2] < 1
                    or roi[3] < 1
                ):
                    raise ValueError(f"{prefix}:invalid_roi")
            scale = item.get("scale", 1)
            if scale is not None and (type(scale) is not int or not MIN_FOCUS_SCALE <= scale <= MAX_FOCUS_SCALE):
                raise ValueError(f"{prefix}:invalid_scale")

        elif kind == "track_geometry":
            extra = set(item) - {"kind", "track", "cameras"}
            if extra:
                raise ValueError(f"{prefix}:unknown_fields:{sorted(extra)}")
            track = item.get("track")
            if not isinstance(track, str) or not track.strip():
                raise ValueError(f"{prefix}:invalid_track")
            cameras = item.get("cameras")
            if cameras is not None:
                if (
                    not isinstance(cameras, list)
                    or not (1 <= len(cameras) <= MAX_TRACK_GEOMETRY_CAMERAS)
                    or any(not isinstance(c, str) or not c.strip() for c in cameras)
                ):
                    raise ValueError(f"{prefix}:invalid_cameras")
                if len(set(cameras)) != len(cameras):
                    raise ValueError(f"{prefix}:duplicate_cameras")

        elif kind == "geometry_query":
            extra = set(item) - {"kind", "request"}
            if extra:
                raise ValueError(f"{prefix}:unknown_fields:{sorted(extra)}")
            req = item.get("request")
            if not isinstance(req, dict):
                raise ValueError(f"{prefix}:invalid_request")
            req_kind = req.get("kind")
            if not isinstance(req_kind, str) or not req_kind.strip():
                raise ValueError(f"{prefix}:invalid_request_kind")


def _unavailable(index: int, kind: str, reason: str, **extra: Any) -> dict[str, Any]:
    out = {"index": index, "kind": kind, "status": "unavailable", "reason": reason}
    for key, value in extra.items():
        if value is not None:
            out[key] = value
    return out


def _short_error_code(error: BaseException, default: str) -> str:
    if isinstance(error, ToolInputError) and isinstance(error.code, str) and error.code:
        return error.code
    msg = str(error).strip()
    if msg and len(msg) <= 80 and " " not in msg:
        return msg
    return default


def _sanitize_model_payload(value: Any) -> Any:
    """递归移除哈希与存储引用字段，防止泄露至模型可见结果。"""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            if isinstance(key, str) and (key in _FORBIDDEN_RESULT_KEYS or key.endswith("_ref")):
                continue
            cleaned[key] = _sanitize_model_payload(item)
        return cleaned
    if isinstance(value, list):
        return [_sanitize_model_payload(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_model_payload(item) for item in value]
    return value


def _load_bundle(harness: Any, observation_id: str | None) -> dict[str, Any] | None:
    if not isinstance(observation_id, str) or not observation_id:
        return None
    latest = getattr(harness, "latest", None)
    if isinstance(latest, dict) and latest.get("observation_id") == observation_id:
        return latest
    store = getattr(harness, "store", None)
    if store is None:
        return None
    try:
        bundle = store.read("observation", observation_id)
        return bundle if isinstance(bundle, dict) else None
    except Exception:
        return None


def _bundle_identity(harness: Any, bundle: dict[str, Any]) -> dict[str, Any]:
    identity = {k: bundle[k] for k in ("run_id", "episode_id", "env_instance_id", "env_generation") if k in bundle}
    if len(identity) == 4:
        return identity
    return dict(getattr(harness, "identity", {}) or {})


def _geometry_tools(harness: Any) -> GeometryTools:
    existing = getattr(harness, "geometry", None)
    if existing is not None:
        return existing
    return GeometryTools(harness.scene, settings=getattr(harness, "image_settings", None), profile=run_embodiment(harness))


def _resolve_track_record(
    harness: Any, bundle: dict[str, Any], observation_id: str, track: str
) -> dict[str, Any] | None:
    """从与 `observation_id` 精确对齐的 `WorldObservation3D` / `object_table` 中解析目标物体记录。"""
    target_id = track.strip()
    wobs = get_world_observation(harness, observation_id)
    if wobs is not None and wobs.observation_id != observation_id:
        wobs = None

    raw_obj: dict[str, Any] | None = None
    source_camera_id: str | None = wobs.camera_id if wobs is not None else None
    if wobs is not None:
        for idx, item in enumerate(wobs.raw_objects() or ()):
            if not isinstance(item, dict):
                continue
            oid = str(item.get("id") or _object_id(item, idx))
            if oid == target_id:
                raw_obj = item
                break

    row = wobs.row(target_id) if wobs is not None else None
    envelope = wobs.envelope_target(target_id, min_radius_m=MIN_RADIUS_M, max_radius_m=MAX_RADIUS_M) if wobs is not None else None

    if raw_obj is None and row is None and envelope is None:
        try:
            envelope = resolve_object_target(harness, bundle, target_id)
        except Exception:
            envelope = None

    if raw_obj is None and row is None and envelope is None:
        return None

    centre_m: list[float] | None = None
    if envelope is not None and envelope.get("centre_m") is not None:
        centre_m = [float(v) for v in envelope["centre_m"]]
    elif row is not None and row.centre_m is not None:
        centre_m = [float(v) for v in row.centre_m]
    elif raw_obj is not None and isinstance(raw_obj.get("centre_m"), (list, tuple)) and len(raw_obj["centre_m"]) == 3:
        centre_m = [float(v) for v in raw_obj["centre_m"]]

    length_m = row.length if (row is not None and row.length is not None) else (
        float(raw_obj["length_m"]) if raw_obj and raw_obj.get("length_m") is not None else None
    )
    width_m = row.width if (row is not None and row.width is not None) else (
        float(raw_obj["width_m"]) if raw_obj and raw_obj.get("width_m") is not None else None
    )
    yaw_deg = row.yaw_deg if (row is not None and row.yaw_deg is not None) else (
        float(raw_obj["yaw_deg"]) if raw_obj and raw_obj.get("yaw_deg") is not None else None
    )
    envelope_radius_m = (
        float(envelope["envelope_radius_m"])
        if envelope is not None and envelope.get("envelope_radius_m") is not None
        else float(np.clip(0.5 * max(length_m or 0.08, width_m or 0.08), MIN_RADIUS_M, MAX_RADIUS_M))
    )

    return {
        "track": target_id,
        "source_camera_id": source_camera_id,
        "raw": raw_obj,
        "row": row,
        "centre_m": centre_m,
        "length_m": length_m,
        "width_m": width_m,
        "yaw_deg": yaw_deg,
        "envelope_radius_m": envelope_radius_m,
    }


def _bbox_from_raw(raw_obj: dict[str, Any] | None) -> tuple[list[float] | None, str | None]:
    """提取 `[x0, y0, x1, y1]`（px）及来源标记。"""
    if not isinstance(raw_obj, dict):
        return None, None
    bbox = raw_obj.get("bbox_px")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in bbox):
        x0, y0, x1, y1 = (float(v) for v in bbox)
        if x1 > x0 and y1 > y0:
            return [x0, y0, x1, y1], "bbox_px"
    contour = np.asarray(raw_obj.get("contour_px") or [], dtype=np.float64).reshape(-1, 2)
    if len(contour) >= 3 and np.isfinite(contour).all():
        x0, y0 = float(np.min(contour[:, 0])), float(np.min(contour[:, 1]))
        x1, y1 = float(np.max(contour[:, 0])), float(np.max(contour[:, 1]))
        if x1 > x0 and y1 > y0:
            return [x0, y0, x1, y1], "contour_px"
    return None, None


def _clamped_crop_from_bbox(bbox_xyxy: list[float], img_w: int, img_h: int) -> list[int]:
    x0, y0, x1, y1 = bbox_xyxy
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad_x = max(16.0, 0.2 * bw)
    pad_y = max(16.0, 0.2 * bh)
    left = max(0, int(math.floor(x0 - pad_x)))
    top = max(0, int(math.floor(y0 - pad_y)))
    right = min(img_w, int(math.ceil(x1 + pad_x)))
    bottom = min(img_h, int(math.ceil(y1 + pad_y)))
    width = max(1, right - left)
    height = max(1, bottom - top)
    if left + width > img_w:
        left = max(0, img_w - width)
    if top + height > img_h:
        top = max(0, img_h - height)
    return [left, top, width, height]


def _run_focus_view(
    harness: Any,
    index: int,
    spec: dict[str, Any],
    bundle: dict[str, Any],
    observation_id: str,
    correlation: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_track = spec.get("track")
    track = raw_track.strip() if isinstance(raw_track, str) and raw_track.strip() else None
    roi = spec.get("roi")
    scale = int(spec.get("scale") or 1)
    bundle_cams = {
        cam["camera_id"]: cam
        for cam in bundle.get("cameras", [])
        if isinstance(cam, dict) and isinstance(cam.get("camera_id"), str)
    }

    req_camera_id = spec.get("camera_id")
    if req_camera_id is not None and req_camera_id not in bundle_cams:
        return _unavailable(index, "focus_view", "unknown_camera", track=track, camera_id=req_camera_id), []

    # 模式 1/2：无 track 时按 camera_id 直接附带完整相机帧或显式像素 ROI 放大裁剪
    if track is None:
        if req_camera_id is None:
            return _unavailable(index, "focus_view", "camera_id_required"), []
        camera_id = req_camera_id
        cam_entry = bundle_cams[camera_id]
        img_w = int(cam_entry.get("width") or 0)
        img_h = int(cam_entry.get("height") or 0)
        if img_w <= 0 or img_h <= 0:
            return _unavailable(index, "focus_view", "camera_unavailable", camera_id=camera_id), []
        if roi is not None:
            if (
                not isinstance(roi, list)
                or len(roi) != 4
                or any(type(v) is not int for v in roi)
                or roi[0] < 0
                or roi[1] < 0
                or roi[2] < 1
                or roi[3] < 1
                or roi[0] + roi[2] > img_w
                or roi[1] + roi[3] > img_h
            ):
                return _unavailable(index, "focus_view", "roi_out_of_bounds", camera_id=camera_id), []
            crop_xywh = [int(v) for v in roi]
            roi_source = "explicit_roi"
        else:
            crop_xywh = [0, 0, img_w, img_h]
            roi_source = "full_frame"
        image_part, _ = _deliver_extra_crop(
            harness,
            bundle,
            cam_entry,
            crop_xywh,
            correlation,
            display_scale=scale,
            enhance_contrast="none",
        )
        x, y, w, h = crop_xywh
        return (
            {
                "index": index,
                "kind": "focus_view",
                "status": "ok",
                "observation_id": observation_id,
                "camera_id": camera_id,
                "crop_xywh_px": [x, y, w, h],
                "display_scale": scale,
                "output_size_px": [w * scale, h * scale],
                "full_uv_offset_px": [x, y],
                "roi_source": roi_source,
            },
            [image_part],
        )

    record = _resolve_track_record(harness, bundle, observation_id, track)
    if record is None:
        return _unavailable(index, "focus_view", "track_not_found", track=track), []

    profile = run_embodiment(harness)
    overview = getattr(profile, "overview_camera", None) or "cam_head"
    camera_id = req_camera_id
    if camera_id is None:
        for cand in (record["source_camera_id"], overview, next(iter(bundle_cams), None)):
            if cand and cand in bundle_cams:
                camera_id = cand
                break
    if camera_id is None or camera_id not in bundle_cams:
        return _unavailable(index, "focus_view", "camera_unavailable", track=track), []

    cam_entry = bundle_cams[camera_id]
    img_w = int(cam_entry.get("width") or 0)
    img_h = int(cam_entry.get("height") or 0)
    if img_w <= 0 or img_h <= 0:
        return _unavailable(index, "focus_view", "camera_unavailable", track=track, camera_id=camera_id), []

    crop_xywh: list[int] | None = None
    roi_source: str | None = None
    if record["source_camera_id"] == camera_id or (record["source_camera_id"] is None and req_camera_id is None):
        bbox_xyxy, bbox_src = _bbox_from_raw(record["raw"])
        if bbox_xyxy is not None:
            crop_xywh = _clamped_crop_from_bbox(bbox_xyxy, img_w, img_h)
            roi_source = bbox_src

    if crop_xywh is None:
        if record["centre_m"] is None:
            return _unavailable(index, "focus_view", "track_geometry_unavailable", track=track, camera_id=camera_id), []
        if not cam_entry.get("calibration_ref"):
            return _unavailable(index, "focus_view", "camera_uncalibrated", track=track, camera_id=camera_id), []
        cam_model = _geometry_tools(harness).camera(_bundle_identity(harness, bundle), observation_id, camera_id)
        proj = project_sphere_to_camera(
            target_m=record["centre_m"],
            radius_m=record["envelope_radius_m"],
            K=cam_model["K"],
            T_world_camera=cam_model["T"],
            width=int(cam_model["width"]),
            height=int(cam_model["height"]),
            D=cam_model.get("D"),
            patch_px=DEFAULT_PATCH_PX,
            camera_id=camera_id,
            pose_source=cam_model.get("pose_source"),
            display_scale=scale,
        )
        if not proj.get("in_frustum") or not proj.get("crop_xywh_px"):
            return _unavailable(index, "focus_view", "track_outside_camera_frustum", track=track, camera_id=camera_id), []
        crop_xywh = [int(v) for v in proj["crop_xywh_px"]]
        roi_source = "projected_3d_envelope"

    image_part, _ = _deliver_extra_crop(
        harness,
        bundle,
        cam_entry,
        crop_xywh,
        correlation,
        display_scale=scale,
        enhance_contrast="none",
    )
    x, y, w, h = crop_xywh
    return (
        {
            "index": index,
            "kind": "focus_view",
            "status": "ok",
            "track": track,
            "observation_id": observation_id,
            "camera_id": camera_id,
            "crop_xywh_px": [x, y, w, h],
            "display_scale": scale,
            "output_size_px": [w * scale, h * scale],
            "full_uv_offset_px": [x, y],
            "roi_source": roi_source,
        },
        [image_part],
    )


def _axis_endpoints_from_2d(raw_obj: dict[str, Any] | None, centroid_px: list[float]) -> list[list[float]] | None:
    """从 2D 轮廓主成分或包围框中轴线提取主轴两端点（px）。"""
    if not isinstance(raw_obj, dict):
        return None
    contour = np.asarray(raw_obj.get("contour_px") or [], dtype=np.float64).reshape(-1, 2)
    if len(contour) >= 3 and np.isfinite(contour).all():
        center = np.asarray(centroid_px, dtype=np.float64)
        centered = contour - center
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        if float(eigvals[-1]) > 1e-9:
            axis = eigvecs[:, -1]
            proj = centered @ axis
            p0 = center + float(np.min(proj)) * axis
            p1 = center + float(np.max(proj)) * axis
            return [[round(float(p0[0]), 2), round(float(p0[1]), 2)], [round(float(p1[0]), 2), round(float(p1[1]), 2)]]
    bbox_xyxy, _ = _bbox_from_raw(raw_obj)
    if bbox_xyxy is not None:
        x0, y0, x1, y1 = bbox_xyxy
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if (x1 - x0) >= (y1 - y0):
            return [[round(x0, 2), round(cy, 2)], [round(x1, 2), round(cy, 2)]]
        return [[round(cx, 2), round(y0, 2)], [round(cx, 2), round(y1, 2)]]
    return None


def _axis_endpoints_3d(record: dict[str, Any]) -> np.ndarray | None:
    centre = record.get("centre_m")
    length_m = record.get("length_m")
    yaw_deg = record.get("yaw_deg")
    if centre is None or length_m is None or yaw_deg is None or float(length_m) <= 1e-6:
        return None
    half = 0.5 * float(length_m)
    rad = math.radians(float(yaw_deg))
    offset = np.array([half * math.cos(rad), half * math.sin(rad), 0.0], dtype=np.float64)
    c = np.asarray(centre, dtype=np.float64)
    return np.vstack([c - offset, c + offset])


def _run_track_geometry(
    harness: Any,
    index: int,
    spec: dict[str, Any],
    bundle: dict[str, Any],
    observation_id: str,
) -> dict[str, Any]:
    track = spec["track"].strip()
    bundle_cams = {
        cam["camera_id"]: cam
        for cam in bundle.get("cameras", [])
        if isinstance(cam, dict) and isinstance(cam.get("camera_id"), str)
    }

    req_cameras = spec.get("cameras")
    if req_cameras is not None:
        missing = [cid for cid in req_cameras if cid not in bundle_cams]
        if missing:
            return _unavailable(index, "track_geometry", "unknown_camera", track=track, missing_cameras=missing)
        camera_ids = list(req_cameras)
    else:
        camera_ids = list(bundle_cams.keys())

    if not camera_ids:
        return _unavailable(index, "track_geometry", "camera_unavailable", track=track)

    record = _resolve_track_record(harness, bundle, observation_id, track)
    if record is None:
        return _unavailable(index, "track_geometry", "track_not_found", track=track)

    tools = _geometry_tools(harness)
    identity = _bundle_identity(harness, bundle)
    axis_3d = _axis_endpoints_3d(record)
    views: list[dict[str, Any]] = []
    tri_candidates: list[tuple[str, dict[str, Any], list[float]]] = []

    for cid in camera_ids:
        cam_entry = bundle_cams[cid]
        cam_model: dict[str, Any] | None = None
        if cam_entry.get("calibration_ref"):
            try:
                cam_model = tools.camera(identity, observation_id, cid)
            except Exception:
                cam_model = None

        centroid_px: list[float] | None = None
        axis_px: list[list[float]] | None = None
        source: str | None = None

        if record["raw"] is not None and (record["source_camera_id"] == cid or record["source_camera_id"] is None):
            centroid_px = mask_centre_px(record["raw"])
            if centroid_px is not None:
                source = "mask_contour" if len(record["raw"].get("contour_px") or []) >= 3 else "label_px"
            else:
                bbox_xyxy, _ = _bbox_from_raw(record["raw"])
                if bbox_xyxy is not None:
                    centroid_px = [0.5 * (bbox_xyxy[0] + bbox_xyxy[2]), 0.5 * (bbox_xyxy[1] + bbox_xyxy[3])]
                    source = "bbox_px"
            if centroid_px is not None:
                axis_px = _axis_endpoints_from_2d(record["raw"], centroid_px)

        if centroid_px is None and cam_model is not None and record["centre_m"] is not None:
            pts, _, vis = project(cam_model, np.asarray(record["centre_m"], dtype=np.float64).reshape(1, 3))
            px = pixel_or_none(pts[0])
            if bool(vis[0]) and px is not None:
                centroid_px = px
                source = "projected_3d"

        if axis_px is None and cam_model is not None and axis_3d is not None:
            pts, _, vis = project(cam_model, axis_3d)
            p0, p1 = pixel_or_none(pts[0]), pixel_or_none(pts[1])
            if bool(vis[0]) and bool(vis[1]) and p0 is not None and p1 is not None:
                axis_px = [[round(p0[0], 2), round(p0[1], 2)], [round(p1[0], 2), round(p1[1], 2)]]

        if centroid_px is None:
            continue

        view_entry: dict[str, Any] = {
            "camera_id": cid,
            "centroid_px": [round(float(centroid_px[0]), 2), round(float(centroid_px[1]), 2)],
            "source": source,
        }
        if axis_px is not None:
            view_entry["axis_endpoints_px"] = axis_px
        views.append(view_entry)

        if cam_model is not None:
            w, h = int(cam_model["width"]), int(cam_model["height"])
            if 0.0 <= centroid_px[0] < w and 0.0 <= centroid_px[1] < h:
                tri_candidates.append((cid, cam_model, centroid_px))

    if not views:
        return _unavailable(index, "track_geometry", "track_not_visible_in_cameras", track=track)

    triangulated_3d: dict[str, Any] | None = None
    if len(tri_candidates) >= 2:
        best_parallax = -1.0
        for i in range(len(tri_candidates)):
            cid_a, cam_a, px_a = tri_candidates[i]
            for j in range(i + 1, len(tri_candidates)):
                cid_b, cam_b, px_b = tri_candidates[j]
                try:
                    tri = triangulate(cam_a, cam_b, [px_a], [px_b], min_angle_deg=0.5, max_error_px=10.0)
                except Exception:
                    continue
                if tri.get("accepted") == 1 and tri.get("points_m"):
                    parallax = float(tri["parallax_deg"][0])
                    if parallax > best_parallax:
                        best_parallax = parallax
                        err_px = tri["reprojection_error_px"][0]
                        triangulated_3d = {
                            "point_m": [round(float(v), 5) for v in tri["points_m"][0]],
                            "reprojection_error_px": round(float(err_px), 3) if err_px is not None else None,
                            "parallax_deg": round(parallax, 2),
                            "cameras": [cid_a, cid_b],
                        }

    result: dict[str, Any] = {
        "index": index,
        "kind": "track_geometry",
        "status": "ok",
        "track": track,
        "observation_id": observation_id,
        "views": views,
    }
    if triangulated_3d is not None:
        result["triangulated_3d"] = triangulated_3d
    if record["centre_m"] is not None:
        result["table_centre_m"] = [round(float(v), 5) for v in record["centre_m"]]
    return result


def _bind_geometry_request(request: dict[str, Any], observation_id: str) -> dict[str, Any]:
    """将 `geometry_query` 请求中的观测引用统一绑定至终态 `observation_id`。"""
    bound = deepcopy(request)
    kind = bound.get("kind")
    if kind in _TWO_VIEW_GEOMETRY_KINDS:
        bound["observation_ids"] = [observation_id, observation_id]
        bound.pop("observation_id", None)
    elif kind == "batch":
        bound["observation_id"] = observation_id
        if isinstance(bound.get("queries"), list):
            bound["queries"] = [
                _bind_geometry_request(sub, observation_id) if isinstance(sub, dict) else sub
                for sub in bound["queries"]
            ]
    elif kind != "help":
        bound["observation_id"] = observation_id
        if isinstance(bound.get("observation_ids"), list):
            bound["observation_ids"] = [observation_id for _ in bound["observation_ids"]]
    return bound


def _run_geometry_query(
    harness: Any,
    index: int,
    spec: dict[str, Any],
    observation_id: str,
    correlation: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bound_request = _bind_geometry_request(spec["request"], observation_id)
    role = "program" if correlation.get("program_id") else "actor"
    sub_corr = {**correlation, "post_measure_index": index}
    response = harness.tool_registry.invoke(
        "geometry_query",
        {"request": bound_request},
        sub_corr,
        runtime=harness,
        role=role,
    )
    if not getattr(response, "success", False) or getattr(response, "contract_error", None):
        reason = str(getattr(response, "contract_error", None) or "geometry_query_failed")
        return _unavailable(index, "geometry_query", reason, query_kind=bound_request.get("kind")), []

    projected = project_metadata(response.data, "geometry_result")
    if isinstance(projected, dict) and projected.get("status") in {"unknown", "unsupported", "unavailable", "failed", "error"}:
        reason = str(projected.get("reason") or projected.get("status") or "geometry_query_unavailable")
        return _unavailable(index, "geometry_query", reason, query_kind=bound_request.get("kind")), []
    cleaned = _sanitize_model_payload(projected)
    extra_images = [
        part
        for part in (getattr(response, "content", None) or ())
        if isinstance(part, dict) and part.get("type") == "inputImage"
    ]
    return (
        {
            "index": index,
            "kind": "geometry_query",
            "status": "ok",
            "observation_id": observation_id,
            "query_kind": bound_request.get("kind"),
            "result": cleaned,
        },
        extra_images,
    )


def run_post_measure(
    harness: Any,
    specs: list[dict[str, Any]],
    observation_id: str | None,
    correlation: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """在终态观测 `observation_id` 上执行后验测量列表。

    返回 `(results, extra_content_parts)`：
    - `results`：与 `specs` 等长，每项含 `{index, kind, status: "ok"|"unavailable", reason?, ...}`；
    - `extra_content_parts`：要附加到工具回执的图像内容部件列表（与 `ToolOutput(extra_content=...)` 同类型）。
    """
    corr = dict(correlation or {})
    if not isinstance(specs, list):
        return [_unavailable(0, "unknown", "invalid_spec")], []

    bundle = _load_bundle(harness, observation_id)
    results: list[dict[str, Any]] = []
    extra_content: list[dict[str, Any]] = []

    for idx, spec in enumerate(specs):
        kind = spec.get("kind") if isinstance(spec, dict) else "unknown"
        if kind not in POST_MEASURE_KINDS:
            results.append(_unavailable(idx, str(kind), "invalid_spec"))
            continue
        if bundle is None or not isinstance(observation_id, str) or not observation_id:
            results.append(_unavailable(idx, kind, "observation_not_found"))
            continue
        try:
            if kind == "focus_view":
                item, images = _run_focus_view(harness, idx, spec, bundle, observation_id, corr)
                results.append(item)
                extra_content.extend(images)
            elif kind == "track_geometry":
                results.append(_run_track_geometry(harness, idx, spec, bundle, observation_id))
            elif kind == "geometry_query":
                item, images = _run_geometry_query(harness, idx, spec, observation_id, corr)
                results.append(item)
                extra_content.extend(images)
        except Exception as error:
            default_code = {
                "focus_view": "crop_unavailable",
                "track_geometry": "track_geometry_unavailable",
                "geometry_query": "geometry_query_unavailable",
            }[kind]
            results.append(_unavailable(idx, kind, _short_error_code(error, default_code)))

    return results, extra_content
