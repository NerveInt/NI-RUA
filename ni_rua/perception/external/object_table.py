"""features.object_table (on by default with external_perception): geometry_query kind 'object_table'.

With the switch on, geometry_query accepts {kind:'object_table', observation_id, camera_id?, pixels?, labels?,
target_camera_ids?}. labels are noun phrases chosen by the model; they are forwarded verbatim and the service (object
table v5, SAM 3.1 text prompts) segments each phrase; the harness never names objects itself.
The harness sends the saved RGB image of camera_id (default: default_camera, the embodiment's overview camera), its
calibrated K and T_world_camera, the configured support (table) height and the robot link segments of the same
observation (public FK of the measured joint state, plus the profile's gripper mask segment; used only to drop robot
masks) to the local VGGT service (features.vggt_endpoint, POST /object_table).
The service segments the image automatically (SAM 2.1, point-prompt grid restricted to pixels whose VGGT point lies
above the support plane), drops support / background / robot masks and returns, per object mask, VGGT-based geometry in the
observation's reference frame (EmbodimentProfile.frame_id):
centre, top and bottom height, oriented footprint (PCA yaw, length, width), principal-axis tilt, support (table or
the object below) and quality flags. The tool reports this table with ids o1..oN (no names: the model matches ids to
what it sees) and one overlay image per camera: ids at the mask in camera_id, and at the projected centres in each
target_camera_ids view (same ids; a projection, not a detection in that view). Inputs are permitted RGB, calibration
and proprioception only; no simulator truth is read. All values are estimates from monocular depth, not measurements.

Embodiment (design 13 section 5.3): the grasp hints, the default camera, the gripper mask segment, the frame label and
the held-object switch are read from the run's EmbodimentProfile (perception.external.embodiment_of); the hint fields
are documented at grasp_hints_from.

Cross-view check (embodiments whose profile lists ``cross_view`` in ``supports``; SO-101): with target_camera_ids
the result also carries ``value.cross_view[target camera]``. The rows of this table are matched to the object masks
of the target camera's table of the same observation (the table already attached to the observation when it is of
that camera, else one more /object_table call for that camera) by their monocular centres, and each pair is
triangulated from the two mask-centre rays (``cross_view_rows``). Per paired id it reports the target view's own
monocular centre and its offset from the row, the two-view point and its offset, the ray gap and the parallax; ids
without a pair are in ``unmatched`` and ids that were not compared (held rows, rows without a centre or a mask pixel)
in ``skipped`` with the reason. Rows are never replaced or corrected: the monocular row, the other view's monocular
estimate and the two-view point are three estimates with their provenance, and the model decides which to use.

Arm occlusion (profile tag ``robot_occlusion``; SO-101 deployment ``perception.robot_occlusion_report``, default on):
every model-facing table also carries ``value.robot_occlusion`` (``robot_view.occlusion``): the share of the table
within the arm's reach that the arm's FK silhouette covers in this camera, and the rows of the camera's previous table
now under it. Two-view top height (profile tag ``contact_top``; deployment ``perception.contact_top_estimate``, default
on): cross_view rows that stand on the table, or on rows that do, also get ``contact_top_z`` (``contact_rows``,
``contact_height.contact_top``). Both are reports: no row is added, removed or changed.

With the switch off only enabled() is consulted: tool definitions and handler behaviour are unchanged.
"""
from __future__ import annotations

import base64
import contextlib
import http.client
import json
import math
import time
import urllib.error
import urllib.request
from copy import deepcopy

import cv2
import numpy as np

from ...core.config import SUPPORT_Z_FROM_PROFILE
from ...core.episode_state import StateSlot, slot_get, slot_peek
from ...core.pose_math import (
    closure_yaws_deg,
    nearest_yaw_deg,
    posture_transition_angles_deg,
    wrap90,
    wrap180,
)
from ...robot.model.embodiments import X5_MASK_REACH_M, X5_OVERVIEW_CAMERA, EmbodimentProfile
from . import embodiment_of
from ._service_http import (
    close_pool,
    make_image_cache_key,
    normalize_priority,
    note_image_upload_finished,
    note_image_upload_started,
    parse_http_endpoint,
    post_json_keepalive,
    runtime_endpoint,
)
from .rectify import Rectified, rectified_cached

KIND = "object_table"
SOURCE = "vggt_object_table"
# 按 (episode_id, camera_id) 维护感知单写者高水位：(epoch, capture_seq, observation_id)
PERCEPTION_WRITER_HIGHWATER_SLOT: StateSlot[dict] = StateSlot(
    "perception_writer_highwater", dict, scope="episode"
)
# features.vggt_camera_id default (the ARX-X5 head camera); the X5 head-camera mount box
# (features.object_table_head_exclude_px) applies only to this camera id.
DEFAULT_CAMERA = X5_OVERVIEW_CAMERA
MAX_PIXELS = 16
MAX_LABELS = 16
MAX_TARGETS = 3
# ARX-X5 gripper mask reach (m, link6 origin -> beyond the fingertips); the code reads profile.gripper.mask_segment.
GRIPPER_REACH_M = X5_MASK_REACH_M
LINK_RADIUS_M = 0.06            # robot capsule radius (m) sent to the service around every robot segment
# opening_check: "tight" when the visible width is within this of the gripper's full opening (m).
OPENING_TIGHT_MARGIN_M = 0.010
ELONGATED_RATIO = 1.5
COLUMNS = ["id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support", "quality", "label_px"]
# cross-view check (profile support tag CROSS_VIEW_TAG): matching bounds of cross_view_rows, reported with the result
CROSS_VIEW_TAG = "cross_view"
#: Profile tag of value.robot_occlusion (robot_view.TAG; deployment perception.robot_occlusion_report).
ROBOT_OCCLUSION_TAG = "robot_occlusion"
CROSS_VIEW_MAX_CENTRE_M = 0.06        # m: two views' monocular centres of one object lie within this of each other
CROSS_VIEW_MIN_PARALLAX_DEG = 5.0     # deg: smaller angles between the two rays give no usable depth
CROSS_VIEW_FIELD = (" On this robot the result also carries cross_view per target camera: each row paired with the "
                    "same object in that camera's own table (target_view_centre_m, target_view_top_z and the offset "
                    "from the row) and triangulated from the two mask-centre rays (stereo_centre_m, its offset from the "
                    "row, ray_gap_m, parallax_deg); rows are not replaced.")
#: Appended to CROSS_VIEW_FIELD with the profile tag ``contact_top`` (contact_height.contact_top).
CONTACT_TOP_TAG = "contact_top"
CONTACT_TOP_FIELD = (" Paired rows standing on the table (or on rows that do) also get contact_top_z, "
                     "contact_top_z_range and contact_fit_iou: the top height of a prism standing on the table fitted "
                     "to both views' outlines.")
# What exact calibrations leave (ratios to the object's longest side): the two mask-centre rays go through the area
# centroids of two masks that show different faces of the object, so they need not meet. Synthetic check with exact
# calibrations (boxes 30 mm to 120 mm, overview camera plus a wrist-like camera 0.10-0.25 m away at 20-70 deg
# elevation; 895 pairs in tests/test_so101_held_perception.py CrossView.test_exact_calibrations_leave_a_size_
# dependent_ray_gap, 2385 in a larger run; docs/object_table.md#cross-view-check): ray_gap_m up to about 0.25 x
# (p90 0.08 x; a 30 mm cube <= 2 mm, a 120 x 30 mm bar 22-25 mm); stereo_centre_m within 0.16 x of the true centre at
# p90, further at small parallax. Reported facts for the model's judgement; no code decides with them.
CROSS_VIEW_EXACT_GAP_MAX = 0.25
CROSS_VIEW_EXACT_GAP_P90 = 0.08
CROSS_VIEW_EXACT_MIDPOINT_P90 = 0.16
CROSS_VIEW_ASSUMPTION = ("cross_view: a row is paired with the row of the target camera's own table whose monocular "
                         "centre is its mutual nearest within %g m (ambiguous: a second one is that close). "
                         "target_view_centre_m and target_view_top_z are that camera's monocular estimates of the same "
                         "object. stereo_centre_m "
                         "is the midpoint of the closest approach of the two mask-centre rays, independent of "
                         "monocular depth and of the table plane; ray_gap_m is the rays' closest distance. The two "
                         "masks show different faces of the object, so the rays need not meet even with exact "
                         "calibrations: in synthetic exact-calibration checks ray_gap_m was up to about %g x the "
                         "object's longest side (p90 %g x) and the midpoint lay within %g x of the object's centre at "
                         "p90, further at small parallax_deg. A gap beyond what the object's size explains can also "
                         "come from a camera calibration that no longer holds, a mask covering only part of the object "
                         "or more than it, a wrong pairing, or the arm moving between the two images. Large "
                         "target_view_minus_row_m or stereo_minus_row_m means the views disagree about this object. "
                         "No row was changed."
                         % (CROSS_VIEW_MAX_CENTRE_M, CROSS_VIEW_EXACT_GAP_MAX, CROSS_VIEW_EXACT_GAP_P90,
                            CROSS_VIEW_EXACT_MIDPOINT_P90))

_KIND_SENTENCE = ("object_table (this run; {camera}): estimated table of the objects on the "
                  "support with ids o1..oN (centre, top/bottom height, footprint length/width/yaw, axis tilt, support, quality; "
                  "VGGT monocular depth + automatic SAM masks, estimates not measurements) and an id overlay image per camera.")
KIND_SENTENCE = _KIND_SENTENCE.format(camera="camera_id optional, default " + DEFAULT_CAMERA)   # kind_sentence(None)
FIELD_DESCRIPTIONS = {
    "pixels": "Up to 16 [u,v] pixels on objects to include.",
    "target_camera_ids": "Up to 3 other cameras (e.g. wrist) to project ids onto.",
    "labels": "Noun phrases segmented by text into column label.",
    "query_intent": "Scene focus: manipuland (default), fixture_container, articulated_part, full_scene.",
}


def kind_sentence(profile=None):
    """Catalogue help of kind object_table for ``profile`` (None = the default ARX-X5 robot): the default camera is
    the profile's ``overview_camera``; an embodiment without one needs camera_id."""
    profile = profile if profile is not None else embodiment_of(None)
    camera = profile.overview_camera
    return _KIND_SENTENCE.format(camera="camera_id optional, default " + camera if camera else "camera_id required")


def _observed_robot_model_id(runtime, observation):
    """robot_model_id of ``observation``, else of the latest observation, else of the capabilities; None."""
    for source in (observation, getattr(runtime, "latest", None), getattr(runtime, "capabilities", None)):
        if isinstance(source, dict) and source.get("robot_model_id"):
            return source.get("robot_model_id")
    return None


def _legacy_robot_model_id(runtime, cfg, observation):
    """The robot id rule of default_camera before EmbodimentProfile (configured id, overridden by the observation, and
    by the latest observation / capabilities when the configured id is the default robot's)."""
    model_id = getattr(getattr(cfg, "backend", None), "robot_model_id", None)
    if isinstance(observation, dict) and observation.get("robot_model_id"):
        return observation.get("robot_model_id")
    default_id = getattr(embodiment_of(None), "robot_model_id", None)
    if model_id in (None, default_id):
        return _observed_robot_model_id(runtime, None) or model_id
    return model_id


def default_camera(runtime, observation=None) -> str:
    """features.vggt_camera_id: the camera used when a request omits camera_id and for the obs3d attachments.

    The configured id wins, except the shared default ``DEFAULT_CAMERA`` on an embodiment that has no camera of that
    id: then the profile's ``overview_camera``. Offline recomputation of an archived run restores the run's archived
    profile; for legacy observations without an attached profile, resolves the embodiment's overview camera from its
    registered robot descriptor."""
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    cam = str(getattr(features, "vggt_camera_id", None) or DEFAULT_CAMERA)
    profile = getattr(runtime, "embodiment", None)
    if isinstance(profile, EmbodimentProfile) and _observed_robot_model_id(runtime, observation) in (
            None, profile.robot_model_id):
        if cam == DEFAULT_CAMERA and cam not in profile.cameras and profile.overview_camera:
            return profile.overview_camera
        return cam
    if cam == DEFAULT_CAMERA:
        legacy_id = _legacy_robot_model_id(runtime, cfg, observation)
        if legacy_id:
            from ...robot.model import embodiments

            if legacy_id == embodiments.SO101.robot_model_id:
                return "fixed"
            if legacy_id == embodiments.LIBERO_FRANKA_PANDA.robot_model_id:
                return embodiments.LIBERO_FRANKA_PANDA_PROFILE.overview_camera or cam
    return cam


camera_of = default_camera


def camera_prior_support_surfaces(camera) -> list[dict]:
    """Extract normalized ``prior_support_surfaces`` dicts from ``camera`` or ``camera['calibration']``."""
    if not isinstance(camera, dict):
        return []
    raw = camera.get("prior_support_surfaces")
    if raw is None and isinstance(camera.get("calibration"), dict):
        raw = camera["calibration"].get("prior_support_surfaces")
    if not isinstance(raw, (list, tuple)) or not raw:
        return []
    surfaces: list[dict] = []
    for item in raw:
        if hasattr(item, "to_dict") and callable(item.to_dict):
            item = item.to_dict()
        elif not isinstance(item, dict) and hasattr(item, "origin_m"):
            item = {
                "surface_id": getattr(item, "surface_id", "table"),
                "origin_m": list(getattr(item, "origin_m")),
                "normal_world": list(getattr(item, "normal_world", (0.0, 0.0, 1.0))),
            }
        if isinstance(item, dict):
            surfaces.append(item)
    return surfaces


def effective_support_z_m(features, camera=None, profile=None) -> float:
    """Resolve support-plane height in m in the frozen observation's reference frame.

    ``features.vggt_support_z_m`` (core.config): ``"profile"`` (the default; also when ``features`` carries no such
    field) = ``profile.support_surface_z_m`` (ARX-X5 0.765 m), or the camera's joint calibration / prior support
    surfaces when the embodiment has no fixed support height (SO-101 / LIBERO: None); an explicit finite number in
    [-3, 3] m (authoritative for every robot); None = the supplied camera's joint calibration or prior surfaces.
    ``profile``: the run's EmbodimentProfile (None = the default ARX-X5 robot).
    ``camera``: GeometryTools.camera payload from the same archived observation as RGB/K/T;
    its joint_calibration.table_z_m or prior_support_surfaces is used only in the calibration form.
    Returns the effective scalar m sent to the service; raises ValueError if unavailable/invalid.
    """
    configured = getattr(features, "vggt_support_z_m", SUPPORT_Z_FROM_PROFILE)
    if configured == SUPPORT_Z_FROM_PROFILE:
        configured = (profile if profile is not None else embodiment_of(None)).support_surface_z_m
    if configured is not None:
        if type(configured) not in (int, float) or not np.isfinite(configured) or not -3 <= configured <= 3:
            raise ValueError("invalid_configured_support_z_m")
        return float(configured)
    jc = camera.get("joint_calibration") if isinstance(camera, dict) else None
    if jc is None and isinstance(camera, dict) and isinstance(camera.get("calibration"), dict):
        jc = camera["calibration"].get("joint_calibration")
    has_explicit_table_z = isinstance(jc, dict) and "table_z_m" in jc and jc["table_z_m"] is not None
    if has_explicit_table_z:
        table_z = jc["table_z_m"]
        if type(table_z) not in (int, float) or not np.isfinite(table_z) or not -3 <= table_z <= 3:
            raise ValueError("observation_support_z_unavailable_or_invalid")
        return float(table_z)
    for surf in camera_prior_support_surfaces(camera):
        origin = surf.get("origin_m")
        if not isinstance(origin, (list, tuple)) or len(origin) != 3:
            continue
        normal = surf.get("normal_world", (0.0, 0.0, 1.0))
        if isinstance(normal, (list, tuple)) and len(normal) == 3:
            try:
                nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
                norm_n = math.sqrt(nx * nx + ny * ny + nz * nz)
                if norm_n <= 1e-9 or (nz / norm_n) < 0.85:
                    continue
            except (TypeError, ValueError):
                continue
        z_val = origin[2]
        if isinstance(z_val, (int, float, np.floating)) and not isinstance(z_val, bool) and np.isfinite(z_val) and -3 <= float(z_val) <= 3:
            return float(z_val)
    raise ValueError("observation_support_z_unavailable_or_invalid")


def enabled(runtime) -> bool:
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    return bool(getattr(features, "object_table", False))


def persistent_tracking_enabled(runtime) -> bool:
    """判定是否启用跨帧流式持久物体身份跟踪（默认关闭，需显式开启）。"""
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    return bool(getattr(features, "persistent_object_tracking", False))


def held_perception_enabled(runtime) -> bool:
    """features.held_perception on an embodiment that supports it (``"held_perception" in profile.supports``: an FK
    render of the arm meshes, ``held_perception.X5Body`` / ``SO101Body``); off for every other robot whatever the
    switch says."""
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    return bool(getattr(features, "held_perception", False)) and "held_perception" in embodiment_of(runtime).supports


def applies(runtime, request):
    return enabled(runtime) and isinstance(request, dict) and request.get("kind") == KIND


def schema_branch():
    v2 = dict(type="array", items=dict(type="number"), minItems=2, maxItems=2)
    return dict(type="object", properties=dict(
        kind=dict(type="string", const=KIND), observation_id=dict(type="string", minLength=1),
        camera_id=dict(type="string", minLength=1),
        pixels=dict(type="array", items=v2, minItems=1, maxItems=MAX_PIXELS),
        labels=dict(type="array", items=dict(type="string"), maxItems=MAX_LABELS),
        query_intent=dict(type="string", enum=["manipuland", "fixture_container", "articulated_part", "full_scene"]),
        target_camera_ids=dict(type="array", items=dict(type="string", minLength=1), minItems=1, maxItems=MAX_TARGETS,
                               uniqueItems=True)),
        required=["kind", "observation_id"], additionalProperties=False)


def extend_definition(geometry_schema, descriptions):
    """Model-facing schema/description changes, applied only when the switch is on (after other extensions)."""
    geometry_schema["oneOf"].append(schema_branch())
    return descriptions


def describe_branch(geometry_schema, profile=None):
    """Branch-specific field help (called after the shared descriptions were applied); ``profile`` = the run's
    EmbodimentProfile (None = the default ARX-X5 robot)."""
    for branch in geometry_schema["oneOf"]:
        if branch.get("properties", {}).get("kind", {}).get("const") == KIND:
            branch["properties"]["kind"]["description"] = kind_sentence(profile)
            for field, text in FIELD_DESCRIPTIONS.items():
                branch["properties"][field]["description"] = text
            supports = (profile if profile is not None else embodiment_of(None)).supports
            if CROSS_VIEW_TAG in supports:
                branch["properties"]["target_camera_ids"]["description"] += CROSS_VIEW_FIELD
                if CONTACT_TOP_TAG in supports:
                    branch["properties"]["target_camera_ids"]["description"] += CONTACT_TOP_FIELD


class ServiceError(RuntimeError):
    pass


_STDLIB_URLOPEN = urllib.request.urlopen


def _validate_service_object_table_payload(answer: dict) -> None:
    """校验上游 `/object_table` 返回载荷结构与有限数值字段，防止畸形载荷穿透成假 `KeyError`/`TypeError`。"""
    objs = answer.get("objects")
    if objs is not None:
        if not isinstance(objs, list):
            raise ServiceError("malformed_service_payload:objects_must_be_list")
        for idx, item in enumerate(objs):
            if not isinstance(item, dict):
                raise ServiceError(f"malformed_service_payload:object_{idx}_not_dict")
            cm = item.get("centre_m")
            if (
                not isinstance(cm, (list, tuple))
                or len(cm) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in cm)
            ):
                raise ServiceError(f"malformed_service_payload:object_{idx}_centre_m")
            for num_field in ("top_z_m", "bottom_z_m", "length_m", "width_m", "yaw_deg"):
                val = item.get(num_field)
                if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val))):
                    raise ServiceError(f"malformed_service_payload:object_{idx}_{num_field}")
            if any(item.get(req_f) is None for req_f in ("top_z_m", "bottom_z_m", "length_m", "width_m", "yaw_deg")):
                raise ServiceError(f"malformed_service_payload:object_{idx}_missing_geometry")
    for list_field in ("held", "requested", "labels"):
        val = answer.get(list_field)
        if val is not None and (not isinstance(val, list) or any(not isinstance(x, dict) for x in val)):
            raise ServiceError(f"malformed_service_payload:{list_field}")


def query_service(endpoint, body, timeout_s, slack_s=5.0, *, on_sent=None):
    payload = json.dumps(body).encode()
    target_info = (
        parse_http_endpoint(endpoint, "/object_table")
        if urllib.request.urlopen is _STDLIB_URLOPEN and isinstance(endpoint, str)
        else None
    )
    if target_info is not None:
        host, port, target = target_info
        _, answer = post_json_keepalive(
            host,
            port,
            target,
            payload,
            timeout_s + slack_s,
            on_sent=on_sent,
            service_error_cls=ServiceError,
        )
    else:
        request = urllib.request.Request(
            endpoint.rstrip("/") + "/object_table",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        sent_fired = False

        def _fire_sent():
            nonlocal sent_fired
            if not sent_fired and callable(on_sent):
                sent_fired = True
                on_sent()

        _fire_sent()
        try:
            with urllib.request.urlopen(request, timeout=timeout_s + slack_s) as response:
                _fire_sent()
                answer = json.loads(response.read())
        except urllib.error.HTTPError as error:
            _fire_sent()
            with contextlib.closing(error):
                raw_err = error.read()
            try:
                answer = json.loads(raw_err)
            except ValueError:
                raise ServiceError("http_" + str(error.code)) from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            _fire_sent()
            raise ServiceError(type(error).__name__ + ":" + str(getattr(error, "reason", error))[:200]) from None
        finally:
            _fire_sent()
    if not isinstance(answer, dict) or answer.get("status") != "ok":
        raise ServiceError(str((answer if isinstance(answer, dict) else {}).get("error", "service_error"))[:200])
    _validate_service_object_table_payload(answer)
    return answer


_DEFAULT_QUERY_SERVICE = query_service


_DEFAULT_ROBOT = object()


class _RobotSegments(list):
    """兼容原生 `list` 的机械臂胶囊线段表，额外记录 FK 求解降级的相机映射 `degraded_cameras`。"""

    def __init__(self, iterable=(), *, degraded_cameras=None):
        super().__init__(iterable)
        self.degraded_cameras = dict(degraded_cameras or {})


def robot_segments(tools, full, observation, mask_segment=_DEFAULT_ROBOT):
    """Line segments of the robot links (public FK of the measured joint state) for dropping robot masks.

    ``mask_segment``: the profile's ``gripper.mask_segment`` (``LinkSegment``: from URDF link ``link`` along
    ``axis_local`` for ``length_m`` m), added so the gripper beyond the last joint is covered; None (SO-101: the
    joint chain ends at the TCP between the fingertips) adds nothing; omitted = the default ARX-X5 robot's
    (link6 -> 0.19 m along link6 +x)."""
    if mask_segment is _DEFAULT_ROBOT:
        mask_segment = embodiment_of(None).gripper.mask_segment
    segments = []
    degraded_cameras = {}
    model = None
    for frame in observation.get("cameras", []):
        cam_id = frame.get("camera_id") if isinstance(frame, dict) else None
        try:
            result = tools.execute({**full, "kind": "fk", "camera_id": cam_id})
        except Exception as exc:
            if cam_id:
                degraded_cameras[str(cam_id)] = f"{type(exc).__name__}:{str(exc)[:120]}"
            continue
        poses = (result.get("value") or {}).get("link_poses") if isinstance(result, dict) else None
        if not poses:
            reason = result.get("reason") if isinstance(result, dict) else None
            if cam_id and reason and reason != "missing_robot_link_calibration":
                degraded_cameras[str(cam_id)] = str(reason)[:120]
            continue
        if model is None:
            model = tools.store.resolve_json(observation["robot_model_ref"])
        poses = {name: np.asarray(item, dtype=np.float64) for name, item in poses.items()}
        for joint in model.get("joints", []):
            parent, child = poses.get(joint.get("parent")), poses.get(joint.get("child"))
            if parent is not None and child is not None and np.linalg.norm(parent[:3, 3] - child[:3, 3]) > 1e-4:
                segments.append([parent[:3, 3].tolist(), child[:3, 3].tolist()])
        if mask_segment is not None and mask_segment.link in poses:
            pose = poses[mask_segment.link]
            reach = mask_segment.length_m * np.asarray(mask_segment.axis_local, dtype=np.float64)
            tip = pose[:3, 3] + pose[:3, :3] @ reach
            segments.append([pose[:3, 3].tolist(), tip.tolist()])
    unique = {json.dumps(np.round(np.asarray(s), 4).tolist()): s for s in segments}
    return _RobotSegments(unique.values(), degraded_cameras=degraded_cameras)


def _r(value, digits=3):
    return None if value is None else round(float(value), digits)


def _object_id(item, index: int) -> str:
    """获取物体的持久 `track_id`（如 `'o3'`）；无持久 ID 时按列表下标回退 `'o1'..'oN'`。"""
    tid = item.get("track_id") if isinstance(item, dict) else None
    if isinstance(tid, str) and tid.strip():
        return tid.strip()
    return "o%d" % (index + 1)


def _normalize_persistent_ids(objects: list[dict], held_meta: dict | None = None) -> list[dict]:
    """在持久跟踪模式下为追加的夹持物行分配不冲突的持久 ID，严禁重编已有 `track_id`。"""
    if not any(isinstance(o, dict) and isinstance(o.get("track_id"), str) and o["track_id"].strip() for o in objects):
        return objects
    used: set[str] = set()
    max_num = 0
    for o in objects:
        if isinstance(o, dict) and isinstance(o.get("track_id"), str) and o["track_id"].strip():
            tid = o["track_id"].strip()
            used.add(tid)
            if len(tid) >= 2 and tid[0] in ("o", "O") and tid[1:].isdigit():
                max_num = max(max_num, int(tid[1:]))
    out = []
    for idx, o in enumerate(objects):
        if not isinstance(o, dict):
            out.append(o)
            continue
        tid = o.get("track_id")
        if isinstance(tid, str) and tid.strip():
            out.append(o)
            continue
        meta = (held_meta or {}).get(idx) if isinstance(held_meta, dict) else None
        pre_id = meta.get("pregrasp_row_id") if isinstance(meta, dict) else None
        if isinstance(pre_id, str) and pre_id.strip() and pre_id.strip() not in used:
            chosen = pre_id.strip()
        else:
            max_num = max(max_num, idx) + 1
            while ("o%d" % max_num) in used:
                max_num += 1
            chosen = "o%d" % max_num
        used.add(chosen)
        copied = dict(o)
        copied["track_id"] = chosen
        out.append(copied)
    return out


def _build_track_meta(answer: dict, objects: list[dict]) -> dict:
    """提取与 4D 动作账本严格对齐的紧凑跨帧跟踪元数据 `track_meta`。"""
    raw = answer.get("tracking") if isinstance(answer.get("tracking"), dict) else {}
    has_track_ids = any(isinstance(o, dict) and isinstance(o.get("track_id"), str) and o["track_id"].strip() for o in objects)
    persistent_ids = bool(raw["persistent_ids"]) if "persistent_ids" in raw else has_track_ids
    min_tc = raw.get("min_track_conf")
    min_track_conf = _r(min_tc, 3) if isinstance(min_tc, (int, float)) and not isinstance(min_tc, bool) else None
    low_conf_ids = [str(x) for x in (raw.get("low_conf_ids") or []) if isinstance(x, str)]
    active_raw = raw.get("active_tracks")
    active_tracks = (
        int(active_raw)
        if isinstance(active_raw, int) and not isinstance(active_raw, bool)
        else (len(objects) if persistent_ids else 0)
    )
    return dict(
        persistent_ids=persistent_ids,
        min_track_conf=min_track_conf,
        low_conf_ids=low_conf_ids,
        active_tracks=active_tracks,
    )


def rows_from(objects, with_label=False):
    rows = []
    for index, item in enumerate(objects):
        support = item.get("support")
        if isinstance(support, int):
            support = _object_id(objects[support], support) if 0 <= support < len(objects) else ("o%d" % (support + 1))
        tilt = _r(item.get("axis_tilt_deg"), 0) if (item.get("elongation") or 0) >= 1.8 else None
        quality = item.get("quality", "ok")
        if item.get("flags"):
            quality = "low:" + ",".join(item["flags"])
        raw_px = item.get("label_px")
        label_px = (
            [int(round(float(v))) for v in raw_px]
            if isinstance(raw_px, (list, tuple)) and len(raw_px) == 2 and all(_finite_num(v) for v in raw_px)
            else None
        )
        row = [_object_id(item, index), [_r(v) for v in item["centre_m"]], _r(item["top_z_m"]), _r(item["bottom_z_m"]),
               _r(item["length_m"]), _r(item["width_m"]), _r(item["yaw_deg"], 0), tilt, support, quality, label_px]
        if with_label:
            row.append(item.get("label"))
        rows.append(row)
    return rows


def is_horizontally_elongated_graspable(length, width, top_z=None, bottom_z=None, tilt_deg=None, *, max_opening_m=None):
    """判定物体是否为适合单爪横跨长轴抓取的水平细长单体（排除超宽容器/连体块、近似等轴物体及竖直高耸物体）。

    ``length`` / ``width`` (m): footprint of the table row; ``top_z`` / ``bottom_z`` (m) and ``tilt_deg`` (deg from
    vertical) optional. ``max_opening_m`` (m): the gripper's full opening (``profile.gripper.full_open_aperture_m``;
    None = the default ARX-X5 robot, 0.088 m): a wider object does not fit across the jaws."""
    if max_opening_m is None:
        max_opening_m = embodiment_of(None).gripper.full_open_aperture_m
    if width <= 0 or width > max_opening_m or (length / width) < ELONGATED_RATIO:
        return False
    if isinstance(top_z, (int, float)) and isinstance(bottom_z, (int, float)):
        if (float(top_z) - float(bottom_z)) >= 0.85 * float(length):
            return False
    if isinstance(tilt_deg, (int, float)) and float(tilt_deg) < 35.0:
        return False
    return True


MIN_CAVITY_DEPTH_M: float = 0.004
MIN_SUPPORT_SURFACE_INLIERS: int = 12
_TABLE_SURFACE_PRIOR_IDS = frozenset({"table", "surf_main_table", "main_table"})


def _finite_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_public_oid(val) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    return len(s) >= 2 and s[0] == "o" and s[1:].isdigit()


def _is_table_surface_id(val) -> bool:
    return str(val or "").strip().lower() in _TABLE_SURFACE_PRIOR_IDS


def _map_public_parent_id(raw_parent, valid_public_ids: set[str], parent_id_map: dict | None = None) -> str | None:
    if raw_parent is None:
        return None
    cand = (parent_id_map or {}).get(raw_parent, raw_parent)
    if isinstance(cand, str):
        s = cand.strip()
        if s in valid_public_ids and _is_public_oid(s):
            return s
    return None


def sanitize_support_surfaces_payload(
    raw_surfaces,
    *,
    min_inliers: int = MIN_SUPPORT_SURFACE_INLIERS,
    support_z_m: float | None = None,
    valid_public_ids: set[str] | None = None,
    parent_id_map: dict | None = None,
) -> tuple[list[dict], dict[str, str]]:
    """Benchmark-legality guard for model-visible ``support_surfaces``:

    1. Filters strictly to visually RANSAC-verified planes (``inlier_count >= min_inliers``).
    2. Sorts deterministically by ``(-z_m, x_m, y_m)`` so ordering never leaks simulator geom iteration order.
    3. Anonymizes ``surface_id`` strictly to ``"table"``, ``"surf_1"``, ``"surf_2"``, ... (zero MuJoCo body/geom names).
    4. Maps ``parent_entity_id`` strictly to public ``o1..oN`` IDs.
    """
    if not isinstance(raw_surfaces, (list, tuple)) or not raw_surfaces:
        return [], {}
    eff_min = max(1, int(min_inliers))
    pub_ids = valid_public_ids or set()
    kept: list[dict] = []
    for item in raw_surfaces:
        if hasattr(item, "to_dict") and callable(item.to_dict):
            item = item.to_dict()
        if not isinstance(item, dict):
            continue
        inl_raw = item.get("inlier_count")
        if not isinstance(inl_raw, (int, float)) or isinstance(inl_raw, bool) or int(inl_raw) < eff_min:
            continue
        origin = item.get("origin_m")
        normal = item.get("normal_world")
        if (
            not isinstance(origin, (list, tuple))
            or len(origin) != 3
            or not all(_finite_num(v) for v in origin)
            or not isinstance(normal, (list, tuple))
            or len(normal) != 3
            or not all(_finite_num(v) for v in normal)
        ):
            continue
        nx, ny, nz = float(normal[0]), float(normal[1]), float(normal[2])
        nn = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nn <= 1e-9:
            continue
        nx, ny, nz = nx / nn, ny / nn, nz / nn
        if nz < 0.0:
            nx, ny, nz = -nx, -ny, -nz
        tilt = (
            float(item["tilt_deg"])
            if _finite_num(item.get("tilt_deg"))
            else math.degrees(math.acos(min(1.0, abs(nz))))
        )
        kept.append(
            {
                "_raw_id": str(item.get("surface_id") or ""),
                "kind": str(item.get("kind") or ("horizontal" if tilt <= 10.0 else "sloped")),
                "origin_m": [round(float(origin[0]), 4), round(float(origin[1]), 4), round(float(origin[2]), 4)],
                "normal_world": [round(nx, 5), round(ny, 5), round(nz, 5)],
                "axis_u_world": (
                    [round(float(v), 5) for v in item["axis_u_world"]]
                    if isinstance(item.get("axis_u_world"), (list, tuple)) and len(item["axis_u_world"]) == 3
                    else None
                ),
                "axis_v_world": (
                    [round(float(v), 5) for v in item["axis_v_world"]]
                    if isinstance(item.get("axis_v_world"), (list, tuple)) and len(item["axis_v_world"]) == 3
                    else None
                ),
                "polygon_uv_m": (
                    [[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in item["polygon_uv_m"] if len(pt) == 2]
                    if isinstance(item.get("polygon_uv_m"), (list, tuple))
                    else None
                ),
                "fit_rms_m": round(float(item["fit_rms_m"]), 5) if _finite_num(item.get("fit_rms_m")) else 0.0,
                "tilt_deg": round(tilt, 2),
                "inlier_count": int(inl_raw),
                "parent_entity_id": _map_public_parent_id(item.get("parent_entity_id"), pub_ids, parent_id_map),
            }
        )
    if not kept:
        return [], {}

    table_idx: int | None = None
    explicit_tables = [i for i, s in enumerate(kept) if _is_table_surface_id(s["_raw_id"])]
    if explicit_tables:
        table_idx = max(explicit_tables, key=lambda i: kept[i]["inlier_count"])
    elif _finite_num(support_z_m):
        z_ref = float(support_z_m)
        near_sup = [
            i for i, s in enumerate(kept)
            if float(s["tilt_deg"]) <= 12.0 and abs(float(s["origin_m"][2]) - z_ref) <= 0.035
        ]
        if near_sup:
            table_idx = max(near_sup, key=lambda i: kept[i]["inlier_count"])
    if table_idx is None:
        horiz = [i for i, s in enumerate(kept) if float(s["tilt_deg"]) <= 10.0]
        if horiz:
            table_idx = min(horiz, key=lambda i: (round(float(kept[i]["origin_m"][2]), 3), -kept[i]["inlier_count"]))

    order = sorted(
        range(len(kept)),
        key=lambda i: (
            round(-float(kept[i]["origin_m"][2]), 5),
            round(float(kept[i]["origin_m"][0]), 5),
            round(float(kept[i]["origin_m"][1]), 5),
            -int(kept[i]["inlier_count"]),
            round(float(kept[i]["tilt_deg"]), 4),
        ),
    )
    sanitized: list[dict] = []
    id_map: dict[str, str] = {}
    surf_seq = 0
    for i in order:
        s = dict(kept[i])
        raw_id = s.pop("_raw_id", "")
        if i == table_idx:
            new_id = "table"
        else:
            surf_seq += 1
            new_id = f"surf_{surf_seq}"
        if raw_id:
            id_map[raw_id] = new_id
        out_entry = {"surface_id": new_id, **s}
        if out_entry.get("axis_u_world") is None:
            out_entry.pop("axis_u_world", None)
        if out_entry.get("axis_v_world") is None:
            out_entry.pop("axis_v_world", None)
        sanitized.append(out_entry)
    return sanitized, id_map


_ALLOWED_SUPPRESSED_ENTITY_ROLES: frozenset[str] = frozenset({
    "articulated_part",
    "manipuland",
    "fixture_container",
    "part_knob",
    "part_button",
    "part_handle",
    "part_lid",
    "control_element",
})
_ALLOWED_SUBMASK_REASONS: frozenset[str] = frozenset({
    "control_element",
    "control_element_lab_contrast",
    "quadratic_collar_step",
    "concave_containment",
    "explicit_semantic_match",
    "suppressed_subpart",
})


def sanitize_suppressed_parts_payload(
    raw_parts,
    *,
    valid_public_ids: set[str],
    parent_id_map: dict | None = None,
    rectified: Rectified | None = None,
) -> list[dict]:
    """Sanitize ``suppressed_parts`` (knobs/buttons/handles) with strict role/reason allowlists and ``(-z, x, y)`` order."""
    if not isinstance(raw_parts, (list, tuple)) or not raw_parts:
        return []
    out: list[dict] = []
    for sp in raw_parts:
        if not isinstance(sp, dict):
            continue
        cm = sp.get("centre_m")
        if not isinstance(cm, (list, tuple)) or len(cm) != 3 or not all(_finite_num(v) for v in cm):
            continue
        raw_role = str(sp.get("entity_role") or "").strip()
        safe_role = raw_role if raw_role in _ALLOWED_SUPPRESSED_ENTITY_ROLES else "articulated_part"
        raw_reason = str(sp.get("submask_reason") or "").strip()
        safe_reason = raw_reason if raw_reason in _ALLOWED_SUBMASK_REASONS else "control_element"
        entry: dict = {
            "centre_m": [_r(v, 4) for v in cm],
            "entity_role": safe_role,
            "submask_reason": safe_reason,
            "parent_entity_id": _map_public_parent_id(sp.get("parent_entity_id"), valid_public_ids, parent_id_map),
        }
        if _finite_num(sp.get("delta_e_lab")):
            entry["delta_e_lab"] = _r(sp["delta_e_lab"], 2)
        for opt_k in ("top_z_m", "bottom_z_m", "length_m", "width_m"):
            if _finite_num(sp.get(opt_k)):
                entry[opt_k] = _r(sp[opt_k], 4)
        if _finite_num(sp.get("yaw_deg")):
            entry["yaw_deg"] = _r(sp["yaw_deg"], 1)
        lpx = sp.get("label_px")
        if isinstance(lpx, (list, tuple)) and len(lpx) == 2 and all(_finite_num(v) for v in lpx):
            pt = [float(lpx[0]), float(lpx[1])]
            if rectified is not None and rectified.active:
                pt = list(rectified.to_original([pt])[0])
            entry["label_px"] = [int(round(pt[0])), int(round(pt[1]))]
        bpx = sp.get("bbox_px")
        if isinstance(bpx, (list, tuple)) and len(bpx) == 4 and all(_finite_num(v) for v in bpx):
            p0 = [float(bpx[0]), float(bpx[1])]
            p1 = [float(bpx[2]), float(bpx[3])]
            if rectified is not None and rectified.active:
                mapped = rectified.to_original([p0, p1])
                p0, p1 = list(mapped[0]), list(mapped[1])
            entry["bbox_px"] = [int(round(p0[0])), int(round(p0[1])), int(round(p1[0])), int(round(p1[1]))]
        out.append(entry)
    out.sort(
        key=lambda e: (
            round(-float(e["centre_m"][2]), 5),
            round(float(e["centre_m"][0]), 5),
            round(float(e["centre_m"][1]), 5),
            str(e["entity_role"]),
            str(e.get("parent_entity_id") or ""),
        )
    )
    return out


def _sample_rim_ring_points(
    item: dict,
    wall_t_m: float,
    max_samples: int = 8,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict | None]:
    """Extract rim contact candidates ``(xy_m, outward_normal_xy)`` + ``cavity_aabb_m`` from ``surface_slices_m`` or OBB."""
    cx, cy, cz = (float(v) for v in item["centre_m"])
    length = float(item["length_m"])
    width = float(item["width_m"])
    yaw_rad = math.radians(float(item["yaw_deg"]))
    top_z = float(item["top_z_m"]) if _finite_num(item.get("top_z_m")) else (cz + 0.02)
    bot_z = float(item["bottom_z_m"]) if _finite_num(item.get("bottom_z_m")) else (cz - 0.02)
    cav_raw = float(item["cavity_depth_m"]) if _finite_num(item.get("cavity_depth_m")) else 0.0
    eff_cav = cav_raw if cav_raw >= MIN_CAVITY_DEPTH_M else max(0.0, 0.6 * (top_z - bot_z))
    floor_z = max(bot_z, top_z - eff_cav)

    slices = item.get("surface_slices_m")
    top_hull: np.ndarray | None = None
    if isinstance(slices, (list, tuple)) and slices:
        valid_slices = [
            s for s in slices
            if isinstance(s, dict)
            and _finite_num(s.get("z_m"))
            and isinstance(s.get("hull_xy_m"), (list, tuple))
            and len(s["hull_xy_m"]) >= 3
        ]
        if valid_slices:
            best_s = max(valid_slices, key=lambda s: float(s["z_m"]))
            pts = np.asarray(best_s["hull_xy_m"], dtype=np.float64).reshape(-1, 2)
            if len(pts) >= 3 and np.isfinite(pts).all():
                top_hull = pts
                top_z = max(top_z, float(best_s["z_m"]))

    candidates: list[tuple[np.ndarray, np.ndarray]] = []
    if top_hull is not None:
        hull_cen = top_hull.mean(axis=0)
        n_v = len(top_hull)
        edge_pts: list[tuple[float, np.ndarray, np.ndarray]] = []
        for idx in range(n_v):
            a = top_hull[idx]
            b = top_hull[(idx + 1) % n_v]
            seg = b - a
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-4:
                continue
            mid = 0.5 * (a + b)
            rad = mid - hull_cen
            rad_n = float(np.linalg.norm(rad))
            t_hat = seg / seg_len
            n_perp = np.array([t_hat[1], -t_hat[0]], dtype=np.float64)
            if rad_n > 1e-6 and float(np.dot(n_perp, rad)) < 0.0:
                n_perp = -n_perp
            rim_pt = mid - 0.5 * wall_t_m * n_perp
            edge_pts.append((seg_len, rim_pt, n_perp))
        edge_pts.sort(key=lambda tup: -tup[0])
        for _, r_pt, n_out in edge_pts[:max_samples]:
            candidates.append((r_pt, n_out))
        lo_xy = top_hull.min(axis=0) + wall_t_m
        hi_xy = top_hull.max(axis=0) - wall_t_m
        if np.any(hi_xy <= lo_xy):
            lo_xy = hull_cen - 0.005
            hi_xy = hull_cen + 0.005
    else:
        u_long = np.array([math.cos(yaw_rad), math.sin(yaw_rad)], dtype=np.float64)
        u_short = np.array([-u_long[1], u_long[0]], dtype=np.float64)
        a_r = max(0.010, 0.5 * length - 0.5 * wall_t_m)
        b_r = max(0.010, 0.5 * width - 0.5 * wall_t_m)
        cen_xy = np.array([cx, cy], dtype=np.float64)
        for k in range(max_samples):
            theta = (2.0 * math.pi * k) / float(max_samples)
            ct, st = math.cos(theta), math.sin(theta)
            offset = (a_r * ct) * u_long + (b_r * st) * u_short
            # Exact outward normal of oriented ellipse
            grad = (ct / max(a_r, 1e-4)) * u_long + (st / max(b_r, 1e-4)) * u_short
            gn = float(np.linalg.norm(grad))
            n_out = grad / gn if gn > 1e-9 else np.array([1.0, 0.0], dtype=np.float64)
            candidates.append((cen_xy + offset, n_out))
        corners = np.array(
            [
                cen_xy + sx * max(0.005, 0.5 * length - wall_t_m) * u_long + sy * max(0.005, 0.5 * width - wall_t_m) * u_short
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
            ],
            dtype=np.float64,
        )
        lo_xy = corners.min(axis=0)
        hi_xy = corners.max(axis=0)

    cavity_aabb = None
    if top_z - floor_z >= MIN_CAVITY_DEPTH_M:
        cavity_aabb = {
            "min_m": [_r(lo_xy[0], 4), _r(lo_xy[1], 4), _r(floor_z, 4)],
            "max_m": [_r(hi_xy[0], 4), _r(hi_xy[1], 4), _r(top_z, 4)],
        }
    return candidates, cavity_aabb


def _resolve_default_mounts_and_seeds(
    spec,
    robot_state: dict | None,
    T_world_bases: dict | None,
    contract=None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    mounts: dict[str, np.ndarray] = {}
    seeds: dict[str, np.ndarray] = {}
    contract_bases = getattr(contract, "T_world_bases", None) if contract is not None else None
    if isinstance(contract_bases, dict):
        for k, m in contract_bases.items():
            arr = np.asarray(m, dtype=np.float64)
            if arr.shape == (4, 4):
                mounts[str(k)] = arr.copy()
    if isinstance(T_world_bases, dict):
        for k, m in T_world_bases.items():
            arr = np.asarray(m, dtype=np.float64)
            if arr.shape == (4, 4):
                mounts[str(k)] = arr.copy()
    if not mounts and spec is not None:
        slug = str(spec.robot_model_id).strip().replace("-", "_")
        try:
            from ...robot.embodiments.arx_x5.profile import physical_facts
            from ...robot.model.kinematics import quat_wxyz_to_matrix

            kin_d = (physical_facts(slug) or {}).get("kinematics") or {}
            for item in kin_d.get("default_mounts") or ():
                tf = np.eye(4, dtype=np.float64)
                tf[:3, :3] = quat_wxyz_to_matrix(item["quaternion_wxyz"])
                tf[:3, 3] = [float(v) for v in item["position_environment_m"]]
                mounts[str(item["arm"])] = tf
        except Exception:
            pass
    arms_rs = (robot_state or {}).get("arms") if isinstance(robot_state, dict) else None
    if spec is not None:
        for ch in spec.chains:
            aid = ch.chain_id
            mounts.setdefault(aid, np.eye(4, dtype=np.float64))
            q_cand = None
            if isinstance(arms_rs, dict) and isinstance(arms_rs.get(aid), dict):
                arm_d = arms_rs[aid]
                tb_rs = arm_d.get("T_world_base")
                if tb_rs is not None:
                    arr_tb = np.asarray(tb_rs, dtype=np.float64)
                    if arr_tb.shape == (4, 4):
                        mounts[aid] = arr_tb.copy()
                q_raw = arm_d.get("q_rad")
                j_names = arm_d.get("joint_names")
                if isinstance(q_raw, (list, tuple)):
                    if isinstance(j_names, (list, tuple)) and len(j_names) == len(q_raw):
                        by_n = {str(n): float(v) for n, v in zip(j_names, q_raw) if _finite_num(v)}
                        if all(jn in by_n for jn in ch.arm_joint_names):
                            q_cand = np.array([by_n[jn] for jn in ch.arm_joint_names], dtype=np.float64)
                    elif len(q_raw) >= ch.dof and all(_finite_num(v) for v in q_raw[:ch.dof]):
                        q_cand = np.asarray(q_raw[:ch.dof], dtype=np.float64)
            if q_cand is None:
                q_cand = np.asarray(ch.home_q_rad, dtype=np.float64)
            seeds[aid] = q_cand
    return mounts, seeds


def _compute_rim_grasp_anchors(
    item: dict,
    *,
    max_opening_m: float,
    fingertip_m: float,
    support_z_m: float | None,
    profile,
    contract=None,
    robot_state: dict | None = None,
    T_world_bases: dict | None = None,
    max_anchors: int = 4,
) -> tuple[dict | None, list[dict]]:
    """Compute N-DoF IK-screened ``rim_grasp_anchors`` + ``cavity_aabb_m`` strictly gated on ``pose_input_forms``."""
    from scipy.spatial.transform import Rotation
    from ...core.specs.embodiment_spec import quat_wxyz_to_rotmat, rotmat_to_quat_wxyz
    from ._embodiment_adapter import extract_embodiment_spec, extract_run_contract

    eff_contract = contract if contract is not None else extract_run_contract(profile)
    spec = extract_embodiment_spec(eff_contract or profile)
    if spec is None:
        try:
            from ...core.embodiment import get_embodiment_spec

            spec = get_embodiment_spec(str(profile.robot_model_id))
        except Exception:
            spec = None

    if eff_contract is not None and getattr(eff_contract, "embodiment", None) is not None:
        pose_forms = frozenset(eff_contract.embodiment.pose_input_forms)
    elif spec is not None:
        pose_forms = frozenset(spec.pose_input_forms)
    else:
        pose_forms = frozenset(profile.pose_inputs)

    width = float(item["width_m"])
    length = float(item["length_m"])
    wall_t_m = min(max(0.008, 0.10 * min(length, width)), max(0.010, min(0.022, 0.55 * float(max_opening_m))))
    rim_ring, cavity_aabb = _sample_rim_ring_points(item, wall_t_m=wall_t_m, max_samples=8)
    if not rim_ring:
        return cavity_aabb, []

    top_z = float(item["top_z_m"]) if _finite_num(item.get("top_z_m")) else float(item["centre_m"][2]) + 0.02
    bot_z = float(item["bottom_z_m"]) if _finite_num(item.get("bottom_z_m")) else (
        float(support_z_m) if _finite_num(support_z_m) else float(item["centre_m"][2]) - 0.02
    )
    cav_d = float(item["cavity_depth_m"]) if _finite_num(item.get("cavity_depth_m")) else max(0.0, 0.5 * (top_z - bot_z))
    bite_m = min(0.018, max(0.008, 0.45 * max(cav_d, 0.018)))
    floor_guard_z = bot_z + max(0.0, float(fingertip_m)) + 0.004
    z_contact = min(top_z - 0.003, max(floor_guard_z, top_z - bite_m))

    mounts, seeds = _resolve_default_mounts_and_seeds(spec, robot_state, T_world_bases, contract=eff_contract)
    uni_model = None
    if spec is not None:
        try:
            from ...robot.model.universal_pinocchio import get_universal_pinocchio_model

            uni_model = get_universal_pinocchio_model(spec)
        except Exception:
            uni_model = None

    chains = list(spec.chains) if spec is not None else []
    max_dof = max((ch.dof for ch in chains if ch.end_effector is not None), default=6)
    use_jaw_centre = "jaw_grasp_centre" in pose_forms
    use_constrained_4dof = (not use_jaw_centre) and max_dof <= 4
    use_grasp_angles = (not use_jaw_centre) and (not use_constrained_4dof) and ("grasp_angles" in pose_forms)

    so101_offset_fn = None
    if use_jaw_centre:
        try:
            from ...robot.embodiments.so101.gripper_cad import grasp_centre_tcp_offset_m as _so101_off

            so101_offset_fn = _so101_off
        except Exception:
            so101_offset_fn = None

    scored_anchors: list[tuple[float, float, int, dict]] = []
    for r_idx, (xy_m, n_out_xy) in enumerate(rim_ring):
        p_rim = np.array([float(xy_m[0]), float(xy_m[1]), float(z_contact)], dtype=np.float64)
        c_dir = np.array([float(n_out_xy[0]), float(n_out_xy[1]), 0.0], dtype=np.float64)
        cn = float(np.linalg.norm(c_dir))
        if cn <= 1e-9:
            continue
        c_dir = c_dir / cn

        if not chains:
            yaw_d = round(wrap90(math.degrees(math.atan2(c_dir[1], c_dir[0]))), 1)
            entry = {"rim_normal_xy": [_r(c_dir[0], 3), _r(c_dir[1], 3)], "reachable": True}
            if use_grasp_angles:
                entry.update(grasp_position_m=[_r(v, 4) for v in p_rim], angles_deg=[0.0, 0.0, yaw_d])
            elif use_jaw_centre:
                entry.update(
                    grasp_centre_m=[_r(v, 4) for v in p_rim],
                    object_width_m=_r(wall_t_m, 3),
                    fixed_jaw_yaw_deg=round(wrap180(math.degrees(math.atan2(c_dir[1], c_dir[0]))), 1),
                )
            else:
                entry.update(position_m=[_r(v, 4) for v in p_rim])
            scored_anchors.append((0.0, float(r_idx), r_idx, entry))
            continue

        for ch in chains:
            if ch.end_effector is None:
                continue
            aid = ch.chain_id
            tb = ch.end_effector.tool_basis
            T_wb = mounts.get(aid, np.eye(4, dtype=np.float64))
            q_seed = seeds.get(aid, np.asarray(ch.home_q_rad, dtype=np.float64))
            base_dist = float(np.linalg.norm(p_rim - T_wb[:3, 3]))

            if use_jaw_centre:
                # Score both +c_dir (fixed jaw outside rim) and -c_dir (fixed jaw inside cavity) on 5-DoF rotary jaw
                best_jaw_cand: tuple[float, dict] | None = None
                for sign in (1.0, -1.0):
                    jaw_vec = sign * c_dir
                    fj_yaw = round(wrap180(math.degrees(math.atan2(jaw_vec[1], jaw_vec[0]))), 1)
                    R_tcp = tb.top_down_rot_world_tcp(
                        world_down=(0.0, 0.0, -1.0),
                        world_closing_ref=(float(jaw_vec[0]), float(jaw_vec[1]), 0.0),
                    )
                    off_local = (
                        np.asarray(so101_offset_fn(wall_t_m), dtype=np.float64)
                        if so101_offset_fn is not None
                        else np.array([0.5 * wall_t_m, 0.0, 0.0], dtype=np.float64)
                    )
                    T_tcp = np.eye(4, dtype=np.float64)
                    T_tcp[:3, :3] = R_tcp
                    T_tcp[:3, 3] = p_rim + R_tcp @ off_local
                    if uni_model is not None:
                        ik = uni_model.solve_ik(
                            aid,
                            T_tcp,
                            q_seed,
                            T_world_base=T_wb,
                            position_tolerance_m=0.004,
                            orientation_tolerance_rad=0.38,
                            restarts=2,
                        )
                        if not ik["converged"]:
                            continue
                        travel = float(np.max(np.abs(np.asarray(ik["q_rad"], dtype=np.float64) - q_seed)))
                    else:
                        travel = base_dist
                    cand_d = {
                        "arm": aid,
                        "grasp_centre_m": [_r(v, 4) for v in p_rim],
                        "object_width_m": _r(wall_t_m, 3),
                        "fixed_jaw_yaw_deg": fj_yaw,
                        "rim_normal_xy": [_r(c_dir[0], 3), _r(c_dir[1], 3)],
                        "joint_travel_rad": _r(travel, 4),
                        "reachable": True,
                    }
                    if best_jaw_cand is None or travel < best_jaw_cand[0]:
                        best_jaw_cand = (travel, cand_d)
                if best_jaw_cand is not None:
                    scored_anchors.append((best_jaw_cand[0], base_dist, r_idx, best_jaw_cand[1]))
                continue

            if use_constrained_4dof:
                # Restrict 4-DoF rim points to radial normals aligned with the fixed world closing axis
                R_home = T_wb[:3, :3] @ tb.top_down_rot_world_tcp()
                c_fixed_w = R_home @ np.asarray(tb.closing_axis_local, dtype=np.float64)
                cf_xy = c_fixed_w[:2]
                cf_n = float(np.linalg.norm(cf_xy))
                if cf_n > 1e-6:
                    cf_xy = cf_xy / cf_n
                    if abs(float(np.dot(c_dir[:2], cf_xy))) < math.cos(math.radians(30.0)):
                        continue
                p_tcp_4d = tb.tcp_position_from_contact_point(p_rim, rotmat_to_quat_wxyz(R_home))
                if uni_model is not None:
                    T_tcp = np.eye(4, dtype=np.float64)
                    T_tcp[:3, :3] = R_home
                    T_tcp[:3, 3] = p_tcp_4d
                    ik = uni_model.solve_ik(
                        aid,
                        T_tcp,
                        q_seed,
                        T_world_base=T_wb,
                        position_tolerance_m=0.004,
                        orientation_tolerance_rad=math.pi,
                        restarts=2,
                    )
                    if not ik["converged"]:
                        continue
                    travel = float(np.max(np.abs(np.asarray(ik["q_rad"], dtype=np.float64) - q_seed)))
                else:
                    if eff_contract is not None and getattr(eff_contract, "scene", None) is not None:
                        w_lo = np.asarray(eff_contract.scene.workspace_min_m, dtype=np.float64)
                        w_hi = np.asarray(eff_contract.scene.workspace_max_m, dtype=np.float64)
                        if not bool(np.all((p_tcp_4d >= w_lo) & (p_tcp_4d <= w_hi))):
                            continue
                    travel = base_dist
                scored_anchors.append(
                    (
                        travel,
                        base_dist,
                        r_idx,
                        {
                            "arm": aid,
                            "position_m": [_r(v, 4) for v in p_tcp_4d],
                            "rim_normal_xy": [_r(c_dir[0], 3), _r(c_dir[1], 3)],
                            "joint_travel_rad": _r(travel, 4),
                            "reachable": True,
                        },
                    )
                )
                continue

            # 6/7-DoF arm (Panda, ARX-X5, etc.)
            R_0 = tb.top_down_rot_world_tcp(
                world_down=(0.0, 0.0, -1.0),
                world_closing_ref=(float(c_dir[0]), float(c_dir[1]), 0.0),
            )
            q_0 = rotmat_to_quat_wxyz(R_0)
            p_tcp_0 = tb.tcp_position_from_contact_point(p_rim, q_0)
            T_tcp_0 = np.eye(4, dtype=np.float64)
            T_tcp_0[:3, :3] = R_0
            T_tcp_0[:3, 3] = p_tcp_0

            allow_sym = tb.rotational_symmetry_order == 0 or (
                tb.rotational_symmetry_order >= 2 and tb.rotational_symmetry_order % 2 == 0
            )
            if uni_model is not None:
                ik = uni_model.solve_ik(
                    aid,
                    T_tcp_0,
                    q_seed,
                    T_world_base=T_wb,
                    position_tolerance_m=0.003,
                    orientation_tolerance_rad=0.03,
                    restarts=2,
                    allow_symmetry=allow_sym,
                    tilt_candidates_deg=(0.0, 20.0, -20.0),
                )
                if not ik["converged"]:
                    continue
                T_sel = ik["T_target_world"]
                q_sel = rotmat_to_quat_wxyz(T_sel[:3, :3])
                p_sel_contact = tb.contact_point_from_tcp_pose(T_sel[:3, 3], q_sel)
                travel = float(np.max(np.abs(np.asarray(ik["q_rad"], dtype=np.float64) - q_seed)))
            else:
                T_sel = T_tcp_0
                q_sel = q_0
                p_sel_contact = p_rim
                travel = base_dist

            if use_grasp_angles:
                p_d, r_d, y_d = tb.quat_wxyz_to_angles_deg(q_sel)
                pose_fields = {
                    "grasp_position_m": [_r(v, 4) for v in p_sel_contact],
                    "angles_deg": [round(wrap180(p_d), 1), round(float(np.clip(r_d, -90.0, 90.0)), 1), round(wrap180(y_d), 1)],
                }
            else:
                q_xyzw = Rotation.from_matrix(quat_wxyz_to_rotmat(q_sel)).as_quat()
                pose_fields = {
                    "position_m": [_r(v, 4) for v in T_sel[:3, 3]],
                    "quaternion_xyzw": [round(float(v), 5) for v in q_xyzw],
                }
            scored_anchors.append(
                (
                    travel,
                    base_dist,
                    r_idx,
                    {
                        "arm": aid,
                        **pose_fields,
                        "rim_normal_xy": [_r(c_dir[0], 3), _r(c_dir[1], 3)],
                        "joint_travel_rad": _r(travel, 4),
                        "reachable": True,
                    },
                )
            )

    scored_anchors.sort(key=lambda tup: (round(tup[0], 5), round(tup[1], 5), tup[2]))
    deduped: list[dict] = []
    seen_r: set[tuple[str, int]] = set()
    for _, _, r_idx, entry in scored_anchors:
        key = (str(entry.get("arm", "")), r_idx)
        if key in seen_r:
            continue
        seen_r.add(key)
        deduped.append(entry)
        if len(deduped) >= max_anchors:
            break
    return cavity_aabb, deduped


def height_hint_field(profile):
    """Name of the grasp-height hint for ``profile``: ``pad_z_m`` when the embodiment accepts grasp-point poses
    (``grasp_angles``: the commanded ``grasp_position_m`` is the ARX-X5 pad centre), ``grasp_centre_z_m`` when it
    accepts the grasp centre between a fixed and a moving jaw (``jaw_grasp_centre``: the commanded ``grasp_centre_m``),
    else ``tcp_z_m`` (the commanded ``position_m`` is the TCP link, ``profile.tcp_label``)."""
    if "grasp_angles" in profile.pose_inputs:
        return "pad_z_m"
    return "grasp_centre_z_m" if "jaw_grasp_centre" in profile.pose_inputs else "tcp_z_m"


def jaw_opening_check(width_m, jaw_grasp):
    """``opening_check`` of an object ``width_m`` (m) wide against a fixed-jaw / moving-jaw gripper
    (``gripper.jaw_grasp``): ``too_wide`` above ``max_gap_m`` (the widest gap between the fingertips along the jaw
    line); ``beyond_parallel_range`` above ``tcp_plane_gap_m`` (the moving fingertip has swung behind the TCP plane
    there, so it meets the object behind a centre commanded at grasp_depth_m 0); ``tight`` within
    ``OPENING_TIGHT_MARGIN_M`` (0.010 m) below ``tcp_plane_gap_m``; else ``ok``."""
    if width_m > jaw_grasp.max_gap_m:
        return "too_wide"
    if width_m > jaw_grasp.tcp_plane_gap_m:
        return "beyond_parallel_range"
    return "tight" if width_m > jaw_grasp.tcp_plane_gap_m - OPENING_TIGHT_MARGIN_M else "ok"


def jaw_line_hints(yaw_deg, length_m, width_m, jaw_grasp):
    """The two horizontal jaw lines along an object's face axes, as inputs of a straight-down ``grasp_centre_m``
    move: ``[{"fixed_jaw_yaw_deg": [a, a +/- 180], "object_width_m": w}, ...]``, first the line across the long
    axis (``yaw_deg + 90``; the object spans its ``width_m`` there), then the line along it (``yaw_deg``;
    ``length_m``). The two yaws of a line put the fixed jaw on opposite sides (degrees about frame +z from +x, in
    [-180, 180)); a line the widest jaw gap (``jaw_grasp.max_gap_m``) cannot span is left out. Facts about the
    object's box only: whether the arm reaches a pose is not implied."""
    lines = []
    for line_yaw, span in ((float(yaw_deg) + 90.0, float(width_m)), (float(yaw_deg), float(length_m))):
        if span <= jaw_grasp.max_gap_m:
            first = round(wrap180(line_yaw), 1)
            lines.append({"fixed_jaw_yaw_deg": [first, round(wrap180(first + 180.0), 1)], "object_width_m": _r(span, 3)})
    return lines


def is_geom_fallback_item(item) -> bool:
    """判定对象字典（服务端对象或按列映射的物体表行）是否为低置信纯 3D 几何兜底行。"""
    if not isinstance(item, dict):
        return False
    if item.get("source") == "geom_3d_fallback" or item.get("track_status") == "geom_fallback":
        return True
    raw_flags = item.get("flags")
    if isinstance(raw_flags, (list, tuple, set, frozenset)) and "geom_3d_fallback" in raw_flags:
        return True
    quality = item.get("quality")
    if isinstance(quality, str):
        tail = quality.partition(":")[2] if ":" in quality else quality
        if any(tok.strip() == "geom_3d_fallback" for tok in tail.split(",")):
            return True
    return False


def grasp_hints_from(
    objects,
    support_z_m=None,
    profile=None,
    *,
    contract=None,
    robot_state=None,
    T_world_bases=None,
):
    """为每个识别到的物体预计算零回合税抓取几何提示（仅对水平细长可抓单体输出 across_yaw_deg 及平躺立起 3D 姿态）。

    Per object id (rows of held objects, low-confidence ``geom_3d_fallback`` rows, and rows without numeric yaw /
    width / length get none), computed from the table row and ``profile`` (the run's EmbodimentProfile; None = the
    default ARX-X5 robot):

    * ``opening_check`` (``ok`` | ``tight`` | ``too_wide``): visible width against ``gripper.full_open_aperture_m``
      (m); ``tight`` within ``OPENING_TIGHT_MARGIN_M`` (0.010 m) of it. A ``too_wide`` row gets ``elongated: false``
      (plus ``cavity_depth_m`` when >= 0.004 m).
    * height (``height_hint_field``: ``pad_z_m`` with ``grasp_angles``, else ``tcp_z_m``; m in frame_id): the object's
      centre z, the height of the commanded grasp point (X5 pad centre / TCP) level with the object's centre.
    * ``elongated`` (bool): horizontally elongated and narrower than the opening (``is_horizontally_elongated_graspable``).
    * ``fingertip_support_clearance_m`` (m, when a support height is known): height - ``gripper.
      fingertip_beyond_reference_m`` - support, i.e. how far the fingertips stay above the support with the approach
      axis pointing down; negative = they reach the support first.
    * elongated rows, with ``grasp_angles`` (the RoboProbe ``angles_deg`` convention, ARX-X5): ``across_yaw_deg`` (the
      two angles_deg yaws closing across the long axis) and, for lying objects, ``stand_upright_angles_deg``.
    * elongated rows, without ``grasp_angles`` (decision Q5: convention-free facts): ``jaw_line_yaw_deg`` (deg in
      [-90, 90), about frame +z from frame +x): the horizontal line across the long axis (row ``yaw_deg`` + 90,
      undirected), along which the fingertips close to span the narrow side. No tool angle convention is implied.
    * with ``jaw_grasp_centre`` (a fixed and a moving jaw, SO-101; replaces the two items above): the height field is
      ``grasp_centre_z_m``; ``opening_check`` is ``jaw_opening_check`` of the row width (``ok`` | ``tight`` |
      ``beyond_parallel_range`` | ``too_wide``); every row that is not ``too_wide`` gets ``jaw_lines``
      (``jaw_line_hints``: per face axis the two ``fixed_jaw_yaw_deg`` and the ``object_width_m`` along it), which
      together with the row's ``centre_m`` are the inputs of a straight-down ``grasp_centre_m`` move."""
    profile = profile if profile is not None else embodiment_of(None)
    max_opening = profile.gripper.full_open_aperture_m
    fingertip_m = profile.gripper.fingertip_beyond_reference_m
    height_field = height_hint_field(profile)
    angles = "grasp_angles" in profile.pose_inputs
    jaw_grasp = profile.gripper.jaw_grasp if "jaw_grasp_centre" in profile.pose_inputs else None
    hints = {}
    for index, item in enumerate(objects):
        oid = _object_id(item, index)
        if str(item.get("support") or "").startswith("held_") or item.get("quality") == "held_fk_depth":
            continue
        if is_geom_fallback_item(item):
            continue
        if (
            not isinstance(item.get("yaw_deg"), (int, float))
            or not isinstance(item.get("width_m"), (int, float))
            or not isinstance(item.get("length_m"), (int, float))
        ):
            continue
        yaw = float(item["yaw_deg"])
        width = float(item["width_m"])
        length = float(item["length_m"])
        centre_z = float(item["centre_m"][2])
        top = item.get("top_z_m")
        bottom = item.get("bottom_z_m")
        tilt = _r(item.get("axis_tilt_deg"), 0) if (item.get("elongation") or 0) >= 1.8 else item.get("tilt_deg")
        support = bottom if isinstance(bottom, (int, float)) else support_z_m
        cav_raw = item.get("cavity_depth_m")
        has_cavity = (
            isinstance(cav_raw, (int, float))
            and not isinstance(cav_raw, bool)
            and float(cav_raw) >= MIN_CAVITY_DEPTH_M
        )
        # The height hint is the object's centre height, the grasp-point height that engages the whole gripping face. It
        # is not raised to keep the fingertips clear of the support: for a thin object (such as a 15 mm block, centre
        # 7.5 mm above the table) that would lift the pads above the object's half height and leave less of it under
        # the face, which slips. The two facts the model needs to decide are given beside it instead.
        pad_z = centre_z
        fit = "too_wide" if width > max_opening else ("tight" if width > max_opening - OPENING_TIGHT_MARGIN_M else "ok")
        if jaw_grasp is not None:
            max_opening, fit = jaw_grasp.max_gap_m, jaw_opening_check(width, jaw_grasp)
        if fit == "too_wide":
            too_wide_hint = dict(opening_check="too_wide", elongated=False)
            if has_cavity:
                too_wide_hint["cavity_depth_m"] = _r(cav_raw, 3)
            snap_c = item.get("support_snapped_centre_m")
            if isinstance(snap_c, (list, tuple)) and len(snap_c) == 3 and all(_finite_num(v) for v in snap_c):
                too_wide_hint["support_snapped_centre_m"] = [_r(v, 4) for v in snap_c]
            p_eid = item.get("parent_entity_id")
            if _is_public_oid(p_eid):
                too_wide_hint["parent_entity_id"] = str(p_eid).strip()
            has_rim_evidence = (
                has_cavity
                or bool(item.get("surface_slices_m"))
                or bool(item.get("contour_px"))
                or contract is not None
                or robot_state is not None
                or T_world_bases is not None
            )
            if has_rim_evidence:
                cav_aabb, rim_anchors = _compute_rim_grasp_anchors(
                    item,
                    max_opening_m=max_opening,
                    fingertip_m=fingertip_m,
                    support_z_m=support,
                    profile=profile,
                    contract=contract,
                    robot_state=robot_state,
                    T_world_bases=T_world_bases,
                )
                if cav_aabb is not None:
                    too_wide_hint["cavity_aabb_m"] = cav_aabb
                if rim_anchors:
                    too_wide_hint["rim_grasp_anchors"] = rim_anchors
            hints[oid] = too_wide_hint
            continue
        elongated = is_horizontally_elongated_graspable(length, width, top, bottom, tilt, max_opening_m=max_opening)
        hint = {height_field: _r(pad_z, 3), "opening_check": fit, "elongated": bool(elongated)}
        if has_cavity:
            hint["cavity_depth_m"] = _r(cav_raw, 3)
        snap_c = item.get("support_snapped_centre_m")
        if isinstance(snap_c, (list, tuple)) and len(snap_c) == 3 and all(_finite_num(v) for v in snap_c):
            hint["support_snapped_centre_m"] = [_r(v, 4) for v in snap_c]
        p_eid = item.get("parent_entity_id")
        if _is_public_oid(p_eid):
            hint["parent_entity_id"] = str(p_eid).strip()
        if isinstance(support, (int, float)):
            # fingertips reach fingertip_beyond_reference_m beyond the grasp point; negative clearance means they reach
            # the support before the grasp point reaches the centre, which is normal for thin objects. No "safe floor"
            # is offered: a floor value is read as the height to use and lifts the pads above a thin object's half
            # height.
            hint["fingertip_support_clearance_m"] = _r(pad_z - fingertip_m - float(support), 3)
        if jaw_grasp is not None:
            hint["jaw_lines"] = jaw_line_hints(yaw, length, width, jaw_grasp)
        elif elongated and not angles:
            hint["jaw_line_yaw_deg"] = round(wrap90(yaw + 90.0), 1)
        if elongated and angles:
            yaws = sorted(closure_yaws_deg(yaw), key=lambda value: (abs(value), value))
            hint["across_yaw_deg"] = yaws
            if isinstance(tilt, (int, float)) and float(tilt) >= 55.0:
                up = posture_transition_angles_deg(nearest_yaw_deg(yaws, 0.0), "lying", "upright")
                hint["stand_upright_angles_deg"] = up["release_angles_deg"]
        hints[oid] = hint
    return hints


#: Overlay drawing size: label font scale 0.45 and 1 px lines on images up to OVERLAY_REFERENCE_WIDTH_PX wide; a wider
#: image (a 1280 or 1920 px camera mode) scales both with width / 640, so the ids keep their share of the image when a
#: model or viewer sees the overlay downscaled. Images up to 640 px wide are drawn exactly as before.
OVERLAY_REFERENCE_WIDTH_PX = 640
LABEL_SCALE = 0.45


def overlay_scale(image):
    """Drawing scale of an overlay image (H, W[, 3]): max(1, W / OVERLAY_REFERENCE_WIDTH_PX)."""
    return max(1.0, float(image.shape[1]) / OVERLAY_REFERENCE_WIDTH_PX)


def _draw_label(image, text, u, v, scale=LABEL_SCALE):
    grow = overlay_scale(image)
    scale, thickness, pad = scale * grow, max(1, int(round(grow))), int(round(2 * grow))
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(round(u - w / 2)), int(round(v + h / 2))
    cv2.rectangle(image, (x - pad, y - h - pad), (x + w + pad - 1, y + pad + 1), (0, 0, 0), -1)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def render_source(image, objects):
    line = max(1, int(round(overlay_scale(image))))
    for index, item in enumerate(objects):
        contour = np.asarray(item.get("contour_px") or [], dtype=np.int32).reshape(-1, 1, 2)
        if len(contour) >= 3:
            cv2.polylines(image, [contour], True, (0, 255, 255) if item.get("flags") else (0, 255, 0), line, cv2.LINE_AA)
    for index, item in enumerate(objects):
        u, v = item["label_px"]
        _draw_label(image, _object_id(item, index), u, v)
    return image


def render_target(image, camera, objects):
    from ...robot.model.geometry import project
    if not objects:
        return image, []
    pixels, depths, visible = project(camera, np.asarray([o["centre_m"] for o in objects], dtype=np.float64))
    shown = []
    grow = overlay_scale(image)
    for index, (pixel, ok) in enumerate(zip(pixels, visible)):
        if ok:
            oid = _object_id(objects[index], index)
            cv2.circle(image, tuple(np.rint(pixel).astype(int)), int(round(3 * grow)), (0, 255, 255), -1)
            _draw_label(image, oid, pixel[0], pixel[1] - 12 * grow)
            shown.append(oid)
    return image, shown


def triangulate_object_centres(camera_src, camera_dst, objects, dst_pixels, *, max_skew_gap_m=0.035):
    """利用副视角（如腕部相机）匹配像素对主视角 object_table 的三维中心与高度执行双目三角化深度锚定修正。"""
    from .scene3d_helpers import triangulate_rays
    K1, T1 = camera_src["K"], camera_src["T"]
    K2, T2 = camera_dst["K"], camera_dst["T"]
    anchored = []
    for index, obj in enumerate(objects):
        oid = _object_id(obj, index)
        dst_uv = (dst_pixels or {}).get(oid) if isinstance(dst_pixels, dict) else (
            dst_pixels[index] if isinstance(dst_pixels, (list, tuple)) and index < len(dst_pixels) else None
        )
        src_uv = obj.get("label_px")
        if dst_uv is None or src_uv is None or len(dst_uv) != 2 or len(src_uv) != 2:
            continue
        tri = triangulate_rays(src_uv[0], src_uv[1], K1, T1, dst_uv[0], dst_uv[1], K2, T2)
        if tri.get("status") != "ok" or tri.get("skew_gap_m") is None or tri["skew_gap_m"] > max_skew_gap_m:
            continue
        pt = tri["point_m"]
        old_c = [float(v) for v in obj["centre_m"]]
        dz = float(pt[2]) - old_c[2]
        anchored.append(
            dict(
                id=oid,
                vggt_centre_m=[_r(v) for v in old_c],
                stereo_centre_m=pt,
                dz_correction_m=_r(dz, 4),
                stereo_top_z_m=_r(float(obj["top_z_m"]) + dz) if obj.get("top_z_m") is not None else None,
                stereo_bottom_z_m=_r(float(obj["bottom_z_m"]) + dz) if obj.get("bottom_z_m") is not None else None,
                skew_gap_m=tri["skew_gap_m"],
            )
        )
    return anchored


def mask_centre_px(item):
    """[u, v] (original-image px) of an object's mask: the area centroid of its outline ``contour_px``; ``label_px``
    (the mask's most interior pixel) when the outline has fewer than 3 points or no area; None when neither exists."""
    contour = np.asarray(item.get("contour_px") or [], dtype=np.float32).reshape(-1, 2)
    if len(contour) >= 3:
        moments = cv2.moments(contour.reshape(-1, 1, 2))
        if abs(moments["m00"]) > 1e-9:
            return [float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"])]
    label = item.get("label_px")
    return [float(label[0]), float(label[1])] if isinstance(label, (list, tuple)) and len(label) == 2 else None


def _pinhole_px(camera, pixel):
    """An original-image pixel as the pixel of the same ray in the ideal pinhole image of ``camera["K"]`` (a camera
    without ``D`` or with zero distortion: unchanged)."""
    D = np.asarray(camera.get("D", []), dtype=np.float64).reshape(-1)
    if not D.size or not np.any(np.abs(D) > 1e-12):
        return [float(pixel[0]), float(pixel[1])]
    K = np.asarray(camera["K"], dtype=np.float64)
    out = cv2.undistortPoints(np.asarray(pixel, dtype=np.float64).reshape(1, 1, 2), K, D, P=K).reshape(2)
    return [float(out[0]), float(out[1])]


def _is_held_row(item):
    return str(item.get("support") or "").startswith("held_") or item.get("quality") == "held_fk_depth"


def cross_view_rows(camera_src, objects_src, camera_dst, objects_dst, *, max_centre_distance_m=CROSS_VIEW_MAX_CENTRE_M,
                    min_parallax_deg=CROSS_VIEW_MIN_PARALLAX_DEG, pairs_out=None):
    """Two-view check of object-table rows against the object table of a second calibrated camera of the same
    observation. Returns ``(rows, unmatched, skipped)``."""
    from .scene3d_helpers import triangulate_rays
    K1, T1 = np.asarray(camera_src["K"], dtype=np.float64), np.asarray(camera_src["T"], dtype=np.float64)
    K2, T2 = np.asarray(camera_dst["K"], dtype=np.float64), np.asarray(camera_dst["T"], dtype=np.float64)

    def direction(K, T, pixel):
        ray = T[:3, :3] @ np.linalg.inv(K) @ np.array([pixel[0], pixel[1], 1.0])
        return ray / max(float(np.linalg.norm(ray)), 1e-12)

    def usable(camera, objects, skipped):
        out = []
        for index, item in enumerate(objects or []):
            oid = _object_id(item, index)
            centre = item.get("centre_m")
            pixel = mask_centre_px(item)
            if _is_held_row(item):
                skipped[oid] = "held_row"
            elif not isinstance(centre, (list, tuple)) or len(centre) != 3:
                skipped[oid] = "no_centre"
            elif pixel is None:
                skipped[oid] = "no_mask_pixel"
            else:
                out.append((index, oid, _pinhole_px(camera, pixel), np.asarray(centre, dtype=np.float64)))
        return out

    skipped = {}
    source, target = usable(camera_src, objects_src, skipped), usable(camera_dst, objects_dst, {})
    rows, used = [], set()
    if source and target:
        distance = np.array([[float(np.linalg.norm(a[3] - b[3])) for b in target] for a in source])
        for si, (i, oid, src_px, src_centre) in enumerate(source):
            ti = int(np.argmin(distance[si]))
            if distance[si, ti] > max_centre_distance_m or int(np.argmin(distance[:, ti])) != si:
                continue
            j, _, dst_px, dst_centre = target[ti]
            used.add(i)
            if pairs_out is not None:
                pairs_out.append((i, j))
            found = triangulate_rays(src_px[0], src_px[1], K1, T1, dst_px[0], dst_px[1], K2, T2)
            cosine = float(np.clip(direction(K1, T1, src_px) @ direction(K2, T2, dst_px), -1.0, 1.0))
            parallax = float(np.degrees(np.arccos(cosine)))
            ok = found.get("status") == "ok" and found.get("point_m") is not None and parallax >= min_parallax_deg
            point = np.asarray(found["point_m"], dtype=np.float64) if ok else None
            row = dict(id=oid, target_view_centre_m=[_r(v) for v in dst_centre],
                       target_view_top_z=_r(objects_dst[j].get("top_z_m")),
                       target_view_minus_row_m=[_r(v) for v in dst_centre - src_centre],
                       stereo_centre_m=None if point is None else [_r(v) for v in point],
                       stereo_minus_row_m=None if point is None else [_r(v) for v in point - src_centre],
                       ray_gap_m=_r(found["skew_gap_m"], 4) if ok else None, parallax_deg=_r(parallax, 1))
            if int((distance[si] <= max_centre_distance_m).sum()) > 1:
                row["ambiguous"] = True
            rows.append(row)
    unmatched = [oid for i, oid, _, _ in source if i not in used]
    return rows, unmatched, skipped


def _robot_occlusion(runtime, tools, full, observation, camera, camera_id, prepared, support_z):
    """``(value, diagnostics)`` of ``value.robot_occlusion`` (profile tag ``robot_occlusion``; robot_view.occlusion)."""
    from . import held_perception as hp
    from . import robot_view
    started = time.monotonic()
    try:
        if prepared is not None:
            body, meshes, poses, robot = prepared.body, prepared.meshes, prepared.poses, prepared.mask
            wrist = prepared.wrist_cameras
        else:
            body, body_profile = hp.body_and_profile(runtime)
            meshes = body.meshes(runtime)
            poses = hp.arm_link_poses(tools, full, full["observation_id"], observation)
            robot, wrist = None, body_profile.wrist_cameras
        if not meshes or not poses:
            return dict(unavailable="robot_meshes_or_fk_unavailable"), dict(error="robot_meshes_or_fk_unavailable")
    except Exception as error:
        return dict(unavailable="robot_meshes_or_fk_unavailable"), dict(error=type(error).__name__ + ":" + str(error)[:120])
    try:
        robot, base = robot_view.silhouettes(body, meshes, poses, camera, camera_id, wrist, robot=robot)
        value, diagnostics = robot_view.occlusion(runtime, camera, camera_id, robot, base, support_z,
                                                  full["observation_id"])
    except Exception as error:
        return dict(unavailable="render_failed"), dict(error=type(error).__name__ + ":" + str(error)[:120])
    diagnostics["latency_s"] = round(time.monotonic() - started, 4)
    return value, diagnostics


def _support_chain(objects, index):
    """Indices from row ``index`` down through its supporting rows to the one standing on the table, or None."""
    chain, seen = [], set()
    while isinstance(index, int) and 0 <= index < len(objects) and index not in seen:
        seen.add(index)
        chain.append(index)
        support = objects[index].get("support")
        if support == "table":
            return chain
        index = support
    return None


def contact_rows(camera_src, objects_src, camera_dst, objects_dst, rows, pairs, support_z_m, max_height_m):
    """Adds ``contact_top_z`` / ``contact_top_z_range`` / ``contact_fit_iou`` (m, m, 0..1), or ``contact_reason``,
    to each paired cross-view row in ``rows``."""
    from .contact_height import contact_top, pinhole_polygon
    partner = dict(pairs)
    by_id = {row["id"]: row for row in rows}

    def polygons(camera, items, indices):
        return [pinhole_polygon(camera, items[k]["contour_px"]) for k in indices
                if len(items[k].get("contour_px") or []) >= 3]
    for i, j in pairs:
        oid = _object_id(objects_src[i], i) if 0 <= i < len(objects_src) else ("o%d" % (i + 1))
        row = by_id.get(oid)
        if row is None:
            continue
        chain = _support_chain(objects_src, i)
        if chain is None:
            row["contact_reason"] = "not_on_table"
            continue
        targets = sorted({partner[k] for k in chain if k in partner})
        try:
            found = contact_top([(camera_src["K"], camera_src["T"], polygons(camera_src, objects_src, chain),
                                  (int(camera_src["width"]), int(camera_src["height"]))),
                                 (camera_dst["K"], camera_dst["T"], polygons(camera_dst, objects_dst, targets),
                                  (int(camera_dst["width"]), int(camera_dst["height"])))], support_z_m, max_height_m)
        except Exception:
            found = dict(contact_reason="fit_failed")
        unpaired = [_object_id(objects_src[k], k) if 0 <= k < len(objects_src) else ("o%d" % (k + 1))
                    for k in chain if k not in partner]
        if unpaired and "contact_top_z" in found:
            found["contact_unpaired_support"] = unpaired
        row.update(found)
    return rows


def attached_table(runtime, observation_id):
    """Object table attached to ``observation_id`` (delegates to ``obs3d.attached_table`` without importing ``pose_skill``)."""
    from .obs3d import attached_table as _attached_table
    return _attached_table(runtime, observation_id)


def _target_view_objects(runtime, request, target_id, labels, timeout_s, max_objects, slack_s, *, allow_geom_fallback=True):
    """(rows, origin) of the object table of camera ``target_id`` for the request's observation."""
    from .obs3d import _memo
    from ..world_model import get_world_observation
    obs_id = request["observation_id"]
    wobs = get_world_observation(runtime, obs_id)
    if wobs is not None and wobs.camera_id == target_id:
        raw = wobs.raw_objects()
        if raw is not None:
            return raw, "attached"
    entry = _memo(runtime, obs_id).get("object_table")
    result = entry[2] if isinstance(entry, tuple) and len(entry) == 3 and isinstance(entry[2], dict) else {}
    rows = (result.get("diagnostics") or {}).get("objects")
    if (result.get("value") or {}).get("camera_id") == target_id and isinstance(rows, list):
        return rows, "attached"
    query = {"kind": KIND, "observation_id": request["observation_id"], "camera_id": target_id}
    if labels:
        query["labels"] = list(labels)
    result, _ = object_table_query(runtime, query, timeout_s=timeout_s, max_objects=max_objects, slack_s=slack_s,
                                   track_held=False, allow_geom_fallback=allow_geom_fallback)
    if result.get("status") != "conditional":
        raise ServiceError(str(result.get("reason") or "object_table_unavailable")[:120])
    return (result.get("diagnostics") or {}).get("objects") or [], "computed"


def _extract_writer_seq(runtime, observation: dict | None) -> tuple[int, int | None]:
    """提取观测对应的感知单写者序号 `(epoch, capture_seq)`。"""
    obs = observation if isinstance(observation, dict) else {}
    raw_epoch = obs.get("epoch")
    if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool):
        epoch = int(raw_epoch)
    else:
        rt_epoch = getattr(runtime, "perception_epoch", 0)
        epoch = int(rt_epoch) if isinstance(rt_epoch, int) and not isinstance(rt_epoch, bool) else 0
    capture_seq = None
    for key in ("capture_seq", "sim_step", "observation_seq"):
        raw = obs.get(key)
        if isinstance(raw, int) and not isinstance(raw, bool):
            capture_seq = int(raw)
            break
    return epoch, capture_seq


def _is_historical_observation(
    runtime,
    observation_id: str,
    ep_id: str | None,
    camera_id: str,
    epoch: int,
    capture_seq: int | None,
) -> bool:
    """判定本次 `object_table` 查询是否指向历史或迟到观测帧（绝不允许改写当前持久会话）。"""
    latest = getattr(runtime, "latest", None)
    if isinstance(latest, dict):
        latest_id = latest.get("observation_id")
        if isinstance(latest_id, str) and latest_id and latest_id != observation_id:
            return True
    if capture_seq is None:
        return False
    highwater = slot_peek(runtime, PERCEPTION_WRITER_HIGHWATER_SLOT, None)
    if not isinstance(highwater, dict):
        return False
    prev = highwater.get((str(ep_id or ""), str(camera_id)))
    if not isinstance(prev, dict):
        return False
    prev_seq = prev.get("capture_seq")
    if not isinstance(prev_seq, int) or isinstance(prev_seq, bool):
        return False
    prev_epoch = int(prev.get("epoch", 0)) if isinstance(prev.get("epoch"), int) else 0
    return (epoch, capture_seq) < (prev_epoch, prev_seq)


def _advance_writer_highwater(
    runtime,
    ep_id: str | None,
    camera_id: str,
    epoch: int,
    capture_seq: int | None,
    observation_id: str,
    *,
    force: bool = False,
) -> None:
    """仅由实时主视角有状态写入成功后推进 `(episode_id, camera_id)` 高水位。"""
    if capture_seq is None:
        return
    try:
        highwater = slot_get(runtime, PERCEPTION_WRITER_HIGHWATER_SLOT)
    except Exception:
        return
    if not isinstance(highwater, dict):
        return
    key = (str(ep_id or ""), str(camera_id))
    prev = highwater.get(key)
    prev_seq = prev.get("capture_seq") if isinstance(prev, dict) else None
    prev_epoch = int(prev.get("epoch", 0)) if isinstance(prev, dict) and isinstance(prev.get("epoch"), int) else 0
    if force or not isinstance(prev_seq, int) or (epoch, capture_seq) >= (prev_epoch, prev_seq):
        highwater[key] = {
            "epoch": int(epoch),
            "capture_seq": int(capture_seq),
            "observation_id": str(observation_id),
        }


def _try_reuse_historical_snapshot(
    runtime,
    observation_id: str,
    camera_id: str,
    request: dict,
    req_labels: list[str],
    max_objects_eff: int,
    include_overlay: bool,
    started: float,
    *,
    allow_geom_fallback: bool = True,
):
    """历史默认 `object_table` 查询优先命中观测快照，零 RPC 且绝不触碰持久 `/track` 会话。"""
    if request.get("pixels") or request.get("target_camera_ids") or request.get("query_intent") is not None:
        return None
    from .obs3d import _memo

    entry = _memo(runtime, observation_id).get("object_table")
    if not (isinstance(entry, tuple) and len(entry) == 3):
        return None
    _, overlay_tuple, cached_res = entry
    if not isinstance(cached_res, dict) or cached_res.get("status") != "conditional":
        return None
    cached_val = cached_res.get("value")
    if not isinstance(cached_val, dict) or cached_val.get("camera_id") != camera_id:
        return None
    cached_labels = [str(t).strip()[:80] for t in (cached_res.get("object_labels") or []) if str(t).strip()]
    if cached_labels != req_labels:
        return None
    cached_rows = cached_val.get("rows") or []
    cached_allow_gfb = cached_res.get("allow_geom_fallback")
    if cached_allow_gfb is None:
        cached_allow_gfb = (cached_res.get("diagnostics") or {}).get("allow_geom_fallback")
    if allow_geom_fallback and cached_allow_gfb is False and not cached_rows:
        return None
    cached_omitted = int(cached_val.get("omitted") or 0)
    if cached_omitted > 0 and max_objects_eff > len(cached_rows):
        return None
    if include_overlay and overlay_tuple is None:
        return None
    reused_res = deepcopy(cached_res)
    reused_diag = dict(reused_res.get("diagnostics") or {})
    reused_diag["snapshot_reused"] = True
    reused_diag["writer_mode"] = "snapshot"
    reused_res["diagnostics"] = reused_diag
    reused_res["duration_s"] = time.monotonic() - started
    overlays = [(camera_id, overlay_tuple[0], overlay_tuple[1])] if (include_overlay and overlay_tuple is not None) else []
    return reused_res, overlays


def object_table_query(
    runtime,
    request,
    *,
    timeout_s=None,
    max_objects=None,
    slack_s=5.0,
    reanchor=None,
    include_overlay=True,
    query_type=KIND,
    on_before_send=None,
    track_held=True,
    priority=None,
    allow_geom_fallback=True,
):
    """Returns (result, overlays) where overlays is a list of (camera_id, encoded JPEG bytes, original rgb_ref).

    timeout_s / max_objects default to features.vggt_timeout_s / object_table_max_objects (obs3d passes its own).
    ``allow_geom_fallback`` (default ``True``): forwarded to ``/object_table`` to permit 3D geometric foreground
    fallback on zero SAM 3.1 detections; post-action ``obs3d`` attachments pass ``False``.
    ``track_held`` (features.held_perception only): True (default) for a table the model receives (geometry_query,
    the obs3d attachment): held perception keeps it as a candidate pre-grasp table and numbers it (``object table
    #<n>`` in held-row notes). False for a table the model never receives (the cross-view check's target-camera
    table): held rows are still computed, but the table is not kept and takes no number."""
    from ...robot.model.geometry import GeometryTools
    from ...core.storage.images import encode_storage_and_transport
    from PIL import Image
    features = runtime.config.features
    profile = embodiment_of(runtime)
    request = dict(request)
    camera_id = request.get("camera_id") or default_camera(runtime)
    full = {**request, "camera_id": camera_id, **runtime.identity, "schema_version": "0.1"}
    tools = GeometryTools(runtime.scene, settings=runtime.image_settings, profile=profile)
    started = time.monotonic()
    limit = float(features.vggt_timeout_s if timeout_s is None else timeout_s)
    result = {"schema_version": "0.1", **runtime.identity, "world_kind": "internal", "query_type": query_type,
              "observation_ids": [request.get("observation_id")], "status": "supported", "frame_id": profile.frame_id,
              "unit": "m", "value": None}
    notified_before_send = False

    def _notify_before_send():
        nonlocal notified_before_send
        if not notified_before_send and callable(on_before_send):
            notified_before_send = True
            on_before_send()

    try:
        obs_id_req = request.get("observation_id")
        if not isinstance(obs_id_req, str) or not obs_id_req:
            raise ValueError("invalid_observation_id")
        try:
            observation = runtime.scene.observation(runtime.identity, obs_id_req)
        except KeyError as exc:
            raise ValueError("unknown_observation") from exc
        if not request.get("camera_id"):
            camera_id = default_camera(runtime, observation)
            full["camera_id"] = camera_id
        ep_id = (getattr(runtime, "identity", None) or {}).get("episode_id")
        eff_reanchor = reanchor if isinstance(reanchor, dict) and reanchor else (
            request.get("reanchor") if isinstance(request.get("reanchor"), dict) and request.get("reanchor") else None
        )
        req_labels = [str(text).strip()[:80] for text in request.get("labels") or [] if str(text).strip()]
        max_objects_eff = int(features.object_table_max_objects if max_objects is None else max_objects)
        obs_epoch, obs_capture_seq = _extract_writer_seq(runtime, observation)
        is_historical = _is_historical_observation(runtime, obs_id_req, ep_id, camera_id, obs_epoch, obs_capture_seq)
        is_primary_camera = camera_id == default_camera(runtime, observation)
        if is_historical and eff_reanchor is None:
            snap = _try_reuse_historical_snapshot(
                runtime,
                obs_id_req,
                camera_id,
                request,
                req_labels,
                max_objects_eff,
                include_overlay,
                started,
                allow_geom_fallback=bool(allow_geom_fallback),
            )
            if snap is not None:
                _notify_before_send()
                return snap
        camera = tools.camera(full, full["observation_id"], camera_id)
        targets = []
        for target_id in request.get("target_camera_ids") or []:
            if target_id == camera_id:
                continue
            targets.append((target_id, tools.camera(full, full["observation_id"], target_id)))
        try:
            _, image_bytes = runtime.scene.resolve_artifact(camera["frame"]["rgb_ref"])
        except KeyError as exc:
            raise ValueError("unknown_artifact") from exc
        rectified = rectified_cached(camera, image_bytes)   # pinhole service: distorted cameras are sent undistorted
        image_bytes = rectified.image_bytes
        pixel_domain = "rectified" if rectified.active else "raw"
        prepared, held_error = None, None
        if held_perception_enabled(runtime):   # features.held_perception: FK robot pixel mask + held rows
            try:
                from .held_perception import Prepared
                prepared = Prepared(runtime, tools, full, observation, camera, camera_id)
                if not prepared.meshes or not prepared.poses:
                    prepared, held_error = None, "robot_meshes_or_fk_unavailable"
            except Exception as error:   # the capsule path below stays available
                prepared, held_error = None, type(error).__name__ + ":" + str(error)[:120]
        segments = robot_segments(tools, full, observation, profile.gripper.mask_segment)
        support_z = effective_support_z_m(features, camera, profile)
        cache_key = make_image_cache_key(rectified.sha256, camera["K"], camera["T"], support_z)
        body = dict(image_b64=base64.b64encode(image_bytes).decode("ascii"), K=np.asarray(camera["K"]).tolist(),
                    T_world_camera=np.asarray(camera["T"]).tolist(), support_z_m=support_z,
                    pixel_domain=pixel_domain,
                    robot_segments_m=segments, robot_radius_m=LINK_RADIUS_M,
                    max_objects=max_objects_eff,
                    max_object_height_m=float(features.object_table_max_height_m),
                    allow_geom_fallback=bool(allow_geom_fallback),
                    timeout_s=limit,
                    params={
                        "min_above": float(getattr(features, "obs3d_min_above_m", 0.002)),
                        "min_relief": float(getattr(features, "obs3d_min_relief_m", 0.002)),
                        "relief_sigma_multiplier": float(getattr(features, "obs3d_relief_sigma_multiplier", 1.75)),
                        "above_frac": float(getattr(features, "obs3d_above_support_frac", 0.30)),
                        "suppress_non_fixture_color_submasks": bool(
                            getattr(features, "obs3d_suppress_non_fixture_color_submasks", True)
                        ),
                        "control_element_min_collar_step_m": float(
                            getattr(features, "obs3d_control_element_min_collar_step_m", 0.0015)
                        ),
                    })
        prior_surfaces = camera_prior_support_surfaces(camera)
        if prior_surfaces:
            body["prior_support_surfaces"] = list(prior_surfaces)
        writer_mode = "stateless"
        is_full_reset = bool(isinstance(eff_reanchor, dict) and eff_reanchor.get("reset"))
        if eff_reanchor is not None:
            body["reanchor"] = eff_reanchor
            body["session_id"] = str(ep_id or "default")
            # 主视角省略 camera_id，与 5Hz /stream_step 共享同一 bare session_id 记忆库与单写者水位
            if not is_primary_camera:
                body["camera_id"] = camera_id
            if obs_capture_seq is not None:
                body["epoch"] = obs_epoch
                body["capture_seq"] = obs_capture_seq
            writer_mode = "stateful_reanchor"
        elif persistent_tracking_enabled(runtime) and ep_id:
            if is_historical or not is_primary_camera:
                # 历史观测重算或非主视角相机严禁修改持久 /track 会话状态
                body["stateless"] = True
                writer_mode = "stateless_historical" if is_historical else "stateless_secondary_camera"
            else:
                body["session_id"] = str(ep_id)
                if obs_capture_seq is not None:
                    body["epoch"] = obs_epoch
                    body["capture_seq"] = obs_capture_seq
                writer_mode = "stateful_primary"
        box = str(getattr(features, "object_table_head_exclude_px", "") or "")
        if camera_id == DEFAULT_CAMERA and box.strip():   # the X5 head-camera mount; never another camera
            body["exclude_boxes_px"] = [[int(float(v)) for v in box.split(",")]]
        if prepared is not None:
            body.update(prepared.body_fields())
            # 若任一臂 FK/网格不完整，同步保留胶囊线段掩码兜底
            if segments and (prepared.keep_segments or getattr(prepared, "mask_incomplete", False)):
                body["robot_segments_m"] = segments
        if request.get("pixels"):
            raw_pixels = request["pixels"]
            if not isinstance(raw_pixels, (list, tuple)) or any(
                not isinstance(pt, (list, tuple)) or len(pt) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt)
                for pt in raw_pixels
            ):
                raise ValueError("invalid_pixels")
            body["pixels"] = [[float(u), float(v)] for u, v in rectified.to_rectified(raw_pixels)]
        labels = req_labels
        if labels:
            body["labels"] = labels
        raw_qi = request.get("query_intent")
        if raw_qi is not None:
            from ..intent_extraction import infer_query_intent

            body["query_intent"] = infer_query_intent(labels, explicit_intent=raw_qi).value
        elif labels:
            from ..intent_extraction import infer_query_intent

            inferred_qi = infer_query_intent(labels)
            if inferred_qi.value != "manipuland":
                body["query_intent"] = inferred_qi.value
        eff_priority = normalize_priority(priority)
        if eff_priority is not None:
            body["priority"] = eff_priority
        if body.get("session_id"):
            mark_active = getattr(runtime, "mark_perception_session_active", None)
            if callable(mark_active):
                mark_active(body["session_id"])
        endpoint = runtime_endpoint(runtime)
        track_upload = urllib.request.urlopen is _STDLIB_URLOPEN and query_service is _DEFAULT_QUERY_SERVICE
        upload_started = False
        upload_ok = False

        def _on_ot_sent():
            nonlocal upload_started
            if track_upload and not upload_started:
                upload_started = True
                note_image_upload_started(endpoint, cache_key)
            _notify_before_send()

        try:
            if callable(on_before_send):
                answer = query_service(endpoint, body, limit, slack_s, on_sent=_on_ot_sent)
            else:
                if track_upload:
                    upload_started = True
                    note_image_upload_started(endpoint, cache_key)
                answer = query_service(endpoint, body, limit, slack_s)
            if prepared is not None and answer.get("version") == "object-table-v5" and not answer.get("robot_mask"):
                # Backward-compatibility with an un-restarted object-table-v5 service: re-run with capsule segments
                # if available so robot links are still filtered while keeping client-side held rows.
                segments = robot_segments(tools, full, observation, profile.gripper.mask_segment)
                if segments:
                    fallback_body = {
                        k: v for k, v in body.items() if k not in ("robot_mask_b64", "robot_mask_shape", "held")
                    }
                    fallback_body["robot_segments_m"] = segments
                    answer = query_service(endpoint, fallback_body, limit, slack_s)
            upload_ok = True
            if track_upload:
                note_image_upload_finished(endpoint, cache_key, ok=True, answer=answer)
            if writer_mode in ("stateful_primary", "stateful_reanchor") and not bool(
                (answer.get("tracking") or {}).get("stale_frame_stateless")
            ):
                _advance_writer_highwater(
                    runtime,
                    ep_id,
                    camera_id,
                    obs_epoch,
                    obs_capture_seq,
                    obs_id_req,
                    force=is_full_reset,
                )
        finally:
            if upload_started and not upload_ok:
                note_image_upload_finished(endpoint, cache_key, ok=False)
        # 纵深防御：若服务端携带 backend_error 且分割未产出任何跟踪/文本结果与物体（无显式 pixels），拒绝把服务故障伪装为空桌面
        if (
            answer.get("backend_error")
            and not (answer.get("objects") or [])
            and not body.get("pixels")
            and not str(answer.get("backend") or "").startswith(("sam31_track", "sam31_text"))
        ):
            raise ServiceError(f"backend_error:{answer['backend_error']}")
    except ServiceError as error:
        _notify_before_send()
        result.update(status="unknown", reason="object_table_unavailable:" + str(error)[:200])
        result["duration_s"] = time.monotonic() - started
        return result, []
    except ValueError as error:
        _notify_before_send()
        err_text = str(error)[:200]
        if err_text.startswith("invalid_") or err_text == "pixel_out_of_bounds":
            result.update(status="invalid_input", reason=err_text)
        else:
            result.update(status="unknown", reason="object_table_unavailable:" + err_text)
        result["duration_s"] = time.monotonic() - started
        return result, []
    finally:
        _notify_before_send()
    raw_svc_objs = answer.get("objects") or []
    raw_idx_to_pre_tid = {
        idx: str(item.get("track_id") or f"o{idx + 1}").strip()
        for idx, item in enumerate(raw_svc_objs)
        if isinstance(item, dict)
    }
    objects = rectified.map_objects(raw_svc_objs)
    held_meta = {}
    if prepared is not None:
        rectified.map_objects([item for item in answer.get("held") or [] if isinstance(item, dict)])
        objects, held_meta = prepared.apply(objects, answer, endpoint, limit, record=track_held)
    objects = _normalize_persistent_ids(objects, held_meta=held_meta)

    public_ids = {_object_id(o, idx) for idx, o in enumerate(objects) if isinstance(o, dict)}
    parent_id_map: dict = {}
    for idx, o in enumerate(objects):
        if not isinstance(o, dict):
            continue
        pub_oid = _object_id(o, idx)
        parent_id_map[idx] = pub_oid
        parent_id_map[pub_oid] = pub_oid
        if idx in raw_idx_to_pre_tid:
            parent_id_map[raw_idx_to_pre_tid[idx]] = pub_oid

    sanitized_surfaces, surf_id_map = sanitize_support_surfaces_payload(
        answer.get("support_surfaces"),
        min_inliers=MIN_SUPPORT_SURFACE_INLIERS,
        support_z_m=answer.get("support_z_m", support_z),
        valid_public_ids=public_ids,
        parent_id_map=parent_id_map,
    )
    sanitized_parts = sanitize_suppressed_parts_payload(
        answer.get("suppressed_parts"),
        valid_public_ids=public_ids,
        parent_id_map=parent_id_map,
        rectified=rectified,
    )

    # Sanitize object-level support / support_surface_id / parent_entity_id against raw MuJoCo surf_* leaks
    cleaned_objects: list[dict] = []
    slices_by_oid: dict[str, list[dict]] = {}
    snapped_by_oid: dict[str, list[float]] = {}
    for idx, o in enumerate(objects):
        if not isinstance(o, dict):
            cleaned_objects.append(o)
            continue
        oid = _object_id(o, idx)
        co = dict(o)
        co["parent_entity_id"] = _map_public_parent_id(co.get("parent_entity_id"), public_ids, parent_id_map)
        sup_val = co.get("support")
        if isinstance(sup_val, str) and not sup_val.startswith("held_") and sup_val not in ("table", "unknown") and not _is_public_oid(sup_val):
            if sup_val in surf_id_map:
                co["support"] = surf_id_map[sup_val]
            elif _is_table_surface_id(sup_val):
                co["support"] = "table"
            elif sup_val in parent_id_map:
                co["support"] = parent_id_map[sup_val]
            else:
                co["support"] = "unknown"
        ssid = co.get("support_surface_id")
        if isinstance(ssid, str):
            if ssid in surf_id_map:
                co["support_surface_id"] = surf_id_map[ssid]
            elif _is_table_surface_id(ssid):
                co["support_surface_id"] = "table"
            else:
                co.pop("support_surface_id", None)
                co.pop("support_gap_m", None)
                co["support_snapped_centre_m"] = None
        s_slices = co.get("surface_slices_m")
        if isinstance(s_slices, list) and s_slices:
            slices_by_oid[oid] = deepcopy(s_slices)
        s_snap = co.get("support_snapped_centre_m")
        if isinstance(s_snap, (list, tuple)) and len(s_snap) == 3 and all(_finite_num(v) for v in s_snap):
            snapped_by_oid[oid] = [_r(v, 4) for v in s_snap]
        cleaned_objects.append(co)
    objects = cleaned_objects
    occlusion = occlusion_diagnostics = None
    if track_held and ROBOT_OCCLUSION_TAG in profile.supports:   # a model-facing table: report the arm's silhouette
        occlusion, occlusion_diagnostics = _robot_occlusion(runtime, tools, full, observation, camera, camera_id,
                                                            prepared, support_z)
    overlays = []
    projected = {}
    if include_overlay:
        source = render_source(tools.image(camera), objects)
        encoded, _ = encode_storage_and_transport(Image.fromarray(cv2.cvtColor(source, cv2.COLOR_BGR2RGB)), tools.image_settings)
        overlays.append((camera_id, encoded, camera["frame"]["rgb_ref"]))
        for target_id, target in targets:
            drawn, shown = render_target(tools.image(target), target, objects)
            encoded, _ = encode_storage_and_transport(Image.fromarray(cv2.cvtColor(drawn, cv2.COLOR_BGR2RGB)), tools.image_settings)
            overlays.append((target_id, encoded, target["frame"]["rgb_ref"]))
            projected[target_id] = shown
    requested = []
    for item in answer.get("requested") or []:
        index = item.get("index")
        pixel = item.get("pixel")
        if rectified.active and isinstance(pixel, (list, tuple)) and len(pixel) == 2:
            pixel = [round(float(v), 1) for v in rectified.to_original([pixel])[0]]
        req_oid = (
            _object_id(objects[index], index)
            if isinstance(index, int) and 0 <= index < len(objects)
            else ("o%d" % (index + 1) if isinstance(index, int) else None)
        )
        requested.append(dict(pixel=pixel, status=item.get("status"), id=req_oid))
    with_label = bool(body.get("labels"))
    track_meta = _build_track_meta(answer, objects)
    from ._embodiment_adapter import extract_run_contract
    from .local_kdtree_field import derive_table_spatial_meta

    obs_robot_state = observation.get("robot_state") if isinstance(observation, dict) else None
    if not isinstance(obs_robot_state, dict) and isinstance(observation, dict) and observation.get("robot_state_ref"):
        try:
            _, rs_bytes = runtime.scene.resolve_artifact(observation["robot_state_ref"])
            obs_robot_state = json.loads(rs_bytes)
        except Exception:
            obs_robot_state = None
    run_contract = extract_run_contract(runtime)
    spatial_meta = derive_table_spatial_meta(objects, answer.get("support_z_m"))
    truncated_count = int(answer.get("truncated_count") or answer.get("omitted") or 0)
    if truncated_count > 0:
        spatial_meta = dict(spatial_meta or {}, truncated_count=truncated_count)
    value = dict(source=SOURCE, measured=False, camera_id=camera_id, support_z_m=_r(answer.get("support_z_m")),
                 columns=COLUMNS + ["label"] if with_label else COLUMNS, rows=rows_from(objects, with_label),
                 grasp_hints=grasp_hints_from(
                     objects,
                     answer.get("support_z_m"),
                     profile,
                     contract=run_contract,
                     robot_state=obs_robot_state,
                 ),
                 track_meta=track_meta,
                 omitted=answer.get("omitted", 0), overlay_cameras=[name for name, _, _ in overlays])
    if truncated_count > 0:
        value["truncated_count"] = truncated_count
    geom_fb = answer.get("geom_fallback")
    if isinstance(geom_fb, dict) and geom_fb.get("triggered"):
        value["geom_fallback"] = dict(
            source=str(geom_fb.get("source") or "geom_3d_fallback"),
            n_accepted=int(geom_fb.get("n_accepted", len(objects))),
        )
    if sanitized_surfaces or "support_surfaces" in answer:
        value["support_surfaces"] = sanitized_surfaces
    if sanitized_parts or "suppressed_parts" in answer:
        value["suppressed_parts"] = sanitized_parts
    if slices_by_oid:
        value["surface_slices_m"] = slices_by_oid
    if snapped_by_oid:
        value["support_snapped_centres_m"] = snapped_by_oid
    if spatial_meta:
        value["spatial_meta"] = spatial_meta
    if requested:
        value["requested"] = requested
    if with_label:
        value["labels"] = [dict(label=item.get("label"), status=item.get("status"),
                                ids=[_object_id(objects[index], index) if 0 <= index < len(objects) else ("o%d" % (index + 1))
                                     for index in item.get("indices") or [] if isinstance(index, int)],
                                **({"filtered": item["filtered"]} if item.get("filtered") else {}))
                           for item in answer.get("labels") or []]
    generic = answer.get("generic")
    if isinstance(generic, dict) and isinstance(generic.get("phrase"), str):
        # Class-agnostic discovery prompt: its score threshold, accepted instances and best candidate score (below the
        # threshold too), so a near-empty table reads as low detector confidence rather than an empty scene.
        value["generic"] = dict(phrase=generic["phrase"], threshold=_r(generic.get("threshold")),
                                n_instances=generic.get("n_instances"), max_score=_r(generic.get("max_score")))
    if projected:
        value["projected_ids"] = projected
    if held_meta:
        value["held"] = {
            (_object_id(objects[index], index) if 0 <= index < len(objects) else ("o%d" % (index + 1))): meta
            for index, meta in sorted(held_meta.items())
        }
    if occlusion is not None:
        value["robot_occlusion"] = occlusion
    mask_degraded = {}
    seg_degraded = getattr(segments, "degraded_cameras", None)
    if seg_degraded:
        mask_degraded["segment_fk_cameras"] = dict(seg_degraded)
    if prepared is not None and getattr(prepared, "mask_incomplete", False):
        if getattr(prepared, "degraded_arms", None):
            mask_degraded["degraded_arms"] = dict(prepared.degraded_arms)
        if getattr(prepared, "degraded_meshes", None):
            mask_degraded["degraded_meshes"] = list(prepared.degraded_meshes)
    elif held_error and held_perception_enabled(runtime):
        mask_degraded["held_mask_error"] = held_error
    if mask_degraded:
        value["robot_mask_degraded"] = mask_degraded
    id_semantics = "Ids are persistent episode tracks when track_meta.persistent_ids is true, else per call"
    assumptions = [
        "Values are VGGT-Omega monocular-depth estimates scaled to the configured table plane "
        "(top = 98th-percentile height of the visible mask points; length/width/yaw from the "
        "visible points); tilt is given for elongated objects only; low:<flags> marks implausible "
        f"depth. {id_semantics}; target views show projected centres, not detections."
    ]
    cross_diagnostics = {}
    if targets and CROSS_VIEW_TAG in profile.supports:   # two-view check against each target camera's own masks
        cross = {}
        for target_id, target in targets:
            t0 = time.monotonic()
            try:
                rows_dst, origin = _target_view_objects(runtime, request, target_id, labels, limit,
                                                        body["max_objects"], slack_s,
                                                        allow_geom_fallback=bool(allow_geom_fallback))
                pairs = []
                matched, unmatched, skipped = cross_view_rows(camera, objects, target, rows_dst, pairs_out=pairs)
                if CONTACT_TOP_TAG in profile.supports:
                    contact_rows(camera, objects, target, rows_dst, matched, pairs, support_z,
                                 float(features.object_table_max_height_m))
                cross[target_id] = dict(method="mask_centre_rays", target_table=origin, rows=matched,
                                        unmatched=unmatched, skipped=skipped)
                cross_diagnostics[target_id] = dict(target_objects=len(rows_dst), matched=len(matched), origin=origin,
                                                    latency_s=round(time.monotonic() - t0, 3))
            except Exception as error:   # the table itself stays valid without the optional check
                cross[target_id] = dict(unavailable=str(error)[:120] or type(error).__name__)
                cross_diagnostics[target_id] = dict(error=type(error).__name__ + ":" + str(error)[:120])
        value["cross_view"] = cross
        if CONTACT_TOP_TAG in profile.supports:
            from .contact_height import ASSUMPTION as CONTACT_ASSUMPTION
            assumptions.append(CONTACT_ASSUMPTION)
        assumptions.append(CROSS_VIEW_ASSUMPTION)   # the last entry states the pairing bounds (docs)
    result.update(status="conditional", value=value, frame_ids=[camera["frame"]["frame_id"]], assumptions=assumptions)
    diagnostics_objects = []
    for idx, o in enumerate(objects):
        supp = o.get("support")
        supp_id = (_object_id(objects[supp], supp) if 0 <= supp < len(objects) else ("o%d" % (supp + 1))) if isinstance(supp, int) else supp
        item_diag = {
            "id": _object_id(o, idx),
            "label": o.get("label"),
            "label_score": _r(o.get("label_score")),
            "labels": o.get("labels"),
            "bbox_px": o.get("bbox_px"),
            "contour_px": o.get("contour_px"),
            "label_px": o.get("label_px"),
            "centre_m": [_r(v) for v in o.get("centre_m", [])] if o.get("centre_m") is not None else None,
            "top_z_m": _r(o.get("top_z_m")),
            "bottom_z_m": _r(o.get("bottom_z_m")),
            "height_m": _r(o.get("height_m")),
            "length_m": _r(o.get("length_m")),
            "width_m": _r(o.get("width_m")),
            "yaw_deg": _r(o.get("yaw_deg"), 0),
            "axis_tilt_deg": _r(o.get("axis_tilt_deg"), 0),
            "support": supp_id,
            "quality": o.get("quality", "ok"),
            "flags": o.get("flags") or [],
            "mask_px": o.get("mask_px"),
            "n_points": o.get("n_points"),
            "iou_pred": _r(o.get("iou_pred")),
            "conf_rank_p50": _r(o.get("conf_rank_p50")),
            "contact_gap_m": _r(o.get("contact_gap_m")),
            "cluster_frac": _r(o.get("cluster_frac")),
            "elongation": _r(o.get("elongation")),
            "track_conf": o.get("track_conf"),
            "track_status": o.get("track_status"),
            "cavity_depth_m": o.get("cavity_depth_m"),
            "surface_slices_m": o.get("surface_slices_m"),
        }
        if o.get("source"):
            item_diag["source"] = o["source"]
        diagnostics_objects.append(item_diag)
    svc_timing = answer.get("timing")
    queue_wait_s = answer.get("queue_wait_s")
    if queue_wait_s is None and isinstance(svc_timing, dict):
        queue_wait_s = svc_timing.get("queue_wait_s")
    result["diagnostics"] = dict(service_version=answer.get("version"), backend=answer.get("backend"),
                                 latency_s=round(time.monotonic() - started, 3),
                                 queue_wait_s=round(float(queue_wait_s), 4) if _finite_num(queue_wait_s) else None,
                                 service_timing=svc_timing, dropped=answer.get("dropped"),
                                 writer_mode=writer_mode, pixel_domain=pixel_domain,
                                 allow_geom_fallback=bool(allow_geom_fallback),
                                 n_prompts=answer.get("n_prompts"), robot_segments=len(segments),
                                 support_fit=answer.get("support_fit"), scale=_r(answer.get("scale")),
                                 objects=diagnostics_objects)
    if cross_diagnostics:
        result["diagnostics"]["cross_view"] = cross_diagnostics
    if occlusion_diagnostics is not None:
        result["diagnostics"]["robot_occlusion"] = occlusion_diagnostics
    if prepared is not None or held_error:
        result["diagnostics"]["held_perception"] = (dict(prepared.diagnostics, service_held_s=answer.get("held_s"))
                                                    if prepared is not None else dict(error=held_error))
    if mask_degraded:
        result["diagnostics"]["robot_mask_degraded"] = mask_degraded
    result["duration_s"] = time.monotonic() - started
    return result, overlays


def _is_held_table_row(row):
    """判断 object_table 行是否为随夹爪运动的夹持物合成行。"""
    return str(row.get("support") or "").startswith("held_") or row.get("quality") == "held_fk_depth"


def _table_has_persistent_ids(table):
    """检查 object_table 是否携带持久追踪身份标志（兼容 track_meta 与 tracking 元信息）。"""
    if not isinstance(table, dict):
        return False
    if bool((table.get("track_meta") or {}).get("persistent_ids")):
        return True
    return bool((table.get("tracking") or {}).get("persistent_ids"))


def _principal_yaw_delta_deg(before_yaw, after_yaw):
    """计算主分支 [-90, 90) 上的最短有向偏航角差（单位 deg，180° 对称主轴）。"""
    if (
        not isinstance(before_yaw, (int, float))
        or isinstance(before_yaw, bool)
        or not isinstance(after_yaw, (int, float))
        or isinstance(after_yaw, bool)
    ):
        return None
    b_val, a_val = float(before_yaw), float(after_yaw)
    if not (math.isfinite(b_val) and math.isfinite(a_val)):
        return None
    diff = ((a_val - b_val + 90.0) % 180.0) - 90.0
    rounded = round(diff, 2)
    return 0.0 if abs(rounded) < 1e-9 else rounded


def compute_object_table_delta(before_table, after_table, *, before_observation_id=None,
                               move_threshold_m=0.015, match_radius_m=0.14):
    """对比动作前后两帧 3D object_table，识别发生明显位移/抬升、从原位消失或新出现的 3D 物体。

    当前后表均具备持久追踪身份（track_meta.persistent_ids == True）时，优先按相同持久 id 精确配对，
    彻底解除 0.14m 最近邻距离上限；未命中持久 id 的剩余行或旧表回退使用 0.14m 最近邻匹配。
    未匹配的前帧行若出现在本次手臂遮挡报告中，单列其投影覆盖比例；原位与当前位置均未得到确认。
    """
    if not isinstance(before_table, dict) or not isinstance(after_table, dict):
        return None
    b_cols, a_cols = list(before_table.get("columns") or []), list(after_table.get("columns") or [])
    b_rows = [
        row for r in (before_table.get("rows") or [])
        if isinstance(r, (list, tuple)) and len(r) >= len(b_cols)
        and not _is_held_table_row(row := dict(zip(b_cols, r)))
    ]
    a_rows = [
        row for r in (after_table.get("rows") or [])
        if isinstance(r, (list, tuple)) and len(r) >= len(a_cols)
        and not _is_held_table_row(row := dict(zip(a_cols, r)))
    ]
    if not b_rows and not a_rows:
        return None

    persistent_mode = _table_has_persistent_ids(before_table) and _table_has_persistent_ids(after_table)
    matched_b = {}
    used_after = set()

    if persistent_mode:
        stationary_tol_m = 0.035
        id_pairs = []
        for b_idx, b in enumerate(b_rows):
            bid = b.get("id")
            bc = b.get("centre_m")
            if not isinstance(bid, str) or not bid or not isinstance(bc, list) or len(bc) != 3:
                continue
            bx, by, bz = float(bc[0]), float(bc[1]), float(bc[2])
            for a_idx, a in enumerate(a_rows):
                ac = a.get("centre_m")
                if a.get("id") == bid and isinstance(ac, list) and len(ac) == 3:
                    ax, ay, az = float(ac[0]), float(ac[1]), float(ac[2])
                    d3 = math.sqrt((bx - ax) ** 2 + (by - ay) ** 2 + (bz - az) ** 2)
                    if d3 > match_radius_m:
                        origin_still_occupied = any(
                            oa.get("id") != bid
                            and isinstance(oa.get("centre_m"), list)
                            and len(oa["centre_m"]) == 3
                            and math.dist((bx, by, bz), (float(oa["centre_m"][0]), float(oa["centre_m"][1]), float(oa["centre_m"][2]))) <= stationary_tol_m
                            for oa in a_rows
                        )
                        dest_previously_occupied = any(
                            ob.get("id") != bid
                            and isinstance(ob.get("centre_m"), list)
                            and len(ob["centre_m"]) == 3
                            and math.dist((ax, ay, az), (float(ob["centre_m"][0]), float(ob["centre_m"][1]), float(ob["centre_m"][2]))) <= stationary_tol_m
                            for ob in b_rows
                        )
                        if origin_still_occupied and dest_previously_occupied:
                            continue
                    id_pairs.append((d3, b_idx, a_idx))
        id_pairs.sort(key=lambda item: (round(item[0], 6), item[1], item[2]))
        for d3, b_idx, a_idx in id_pairs:
            if b_idx in matched_b or a_idx in used_after:
                continue
            matched_b[b_idx] = (a_idx, d3, True)
            used_after.add(a_idx)

    # IDs may be local even when the same observation is queried with different cameras or limits.
    # Both producers export the same rounded centre for the source row.
    hidden = {
        (item.get("id"), tuple(item["centre_m"])): item["covered"]
        for item in (after_table.get("robot_occlusion") or {}).get("hidden", [])
        if isinstance(item, dict) and before_observation_id and item.get("seen_in") == before_observation_id
        and isinstance(item.get("centre_m"), list)
        and type(item.get("covered")) in (float, int) and 0 < item["covered"] <= 1
    }
    moved, unchanged, vacated, unmatched_under_arm = [], [], [], []
    for b_idx, b in enumerate(b_rows):
        bc = b.get("centre_m")
        if not isinstance(bc, list) or len(bc) != 3:
            continue
        bx, by, bz = float(bc[0]), float(bc[1]), float(bc[2])
        if b_idx in matched_b:
            best_idx, best_d, is_persistent = matched_b[b_idx]
        else:
            best_idx, best_d, is_persistent = None, math.inf, False
            for idx, a in enumerate(a_rows):
                if idx in used_after:
                    continue
                ac = a.get("centre_m")
                if not isinstance(ac, list) or len(ac) != 3:
                    continue
                d3 = math.sqrt((bx - float(ac[0])) ** 2 + (by - float(ac[1])) ** 2 + (bz - float(ac[2])) ** 2)
                if d3 <= match_radius_m and d3 < best_d:
                    best_idx, best_d = idx, d3
            if best_idx is None:
                covered = hidden.get((b["id"], tuple(bc)))
                if covered is None:
                    vacated.append(dict(before_id=b["id"], before_centre_m=[round(bx, 3), round(by, 3), round(bz, 3)]))
                else:
                    unmatched_under_arm.append(dict(before_id=b["id"], covered=covered))
                continue
            used_after.add(best_idx)
        a = a_rows[best_idx]
        ax, ay, az = (float(v) for v in a["centre_m"])
        dx, dy, dz = round(ax - bx, 4), round(ay - by, 4), round(az - bz, 4)
        if best_d >= move_threshold_m or abs(dz) >= move_threshold_m:
            moved_item = dict(
                before_id=b["id"],
                after_id=a["id"],
                from_centre_m=[round(bx, 3), round(by, 3), round(bz, 3)],
                to_centre_m=[round(ax, 3), round(ay, 3), round(az, 3)],
                delta_m=[dx, dy, dz],
                displacement_m=round(best_d, 4),
                lifted=bool(dz >= 0.020),
            )
            yaw_delta = _principal_yaw_delta_deg(b.get("yaw_deg"), a.get("yaw_deg"))
            if is_persistent:
                moved_item["yaw_delta_deg"] = yaw_delta
                moved_item["persistent_match"] = True
            elif yaw_delta is not None:
                moved_item["yaw_delta_deg"] = yaw_delta
            moved.append(moved_item)
        else:
            unchanged.append(dict(before_id=b["id"], after_id=a["id"]))
    appeared = [
        dict(after_id=a["id"], centre_m=[round(float(v), 3) for v in a["centre_m"]])
        for idx, a in enumerate(a_rows)
        if idx not in used_after and isinstance(a.get("centre_m"), list) and len(a["centre_m"]) == 3
    ]
    delta = dict(moved=moved, vacated=vacated, appeared=appeared, unchanged_count=len(unchanged))
    if unmatched_under_arm:
        delta["unmatched_under_arm"] = unmatched_under_arm
    return delta
