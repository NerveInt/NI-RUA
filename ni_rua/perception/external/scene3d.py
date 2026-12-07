"""features.scene3d (on by default with external_perception): geometry_query kind 'scene3d' and the program helper module scene3d_helpers.

With the switch on, geometry_query accepts {kind:'scene3d', observation_id, camera_id?, voxel_m?}. The harness sends
the saved RGB image of camera_id (default: object_table.default_camera, the embodiment's overview camera), its
calibrated K and T_world_camera, the configured support (table) height and the robot link segments of the same
observation (public FK of the measured joints; used only to flag points near the robot) to the local VGGT service
(features.vggt_endpoint, POST /points). The service returns the VGGT-Omega point cloud of that image in the
observation's reference frame (EmbodimentProfile.frame_id), scaled to the support plane and voxel-downsampled, with a per-point
depth-confidence rank, the source pixel and a near-robot flag, as an npz file. The harness stores it as an artifact
(kind scene3d_points) and returns only a short summary: the artifact handle, point count, bounding boxes, table
height, a usage note and the helper API. Program jobs get scene3d_helpers.py in their workspace and query the cloud
there (nearest points, points in a box/cylinder, top surface height of a region, local table height, cluster at a
pixel); the cloud itself never enters the model context unless a program prints it. Inputs are permitted RGB,
calibration and proprioception only; no simulator truth is read. Values are monocular-depth estimates: no per-object
depth correction is applied (thin or white objects can appear above their true position; see conf and table_z).

With the switch off only enabled() is consulted: tool definitions, handler behaviour and program workspaces are
unchanged.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import json
import math
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np

from . import embodiment_of
from ._service_http import (
    close_pool,
    evict_cached_image_key,
    get_endpoint_sha_mode,
    make_image_cache_key,
    normalize_priority,
    note_image_uploaded,
    note_server_response,
    parse_http_endpoint,
    post_json_keepalive,
    runtime_endpoint,
    should_try_points_sha256,
)
from .object_table import DEFAULT_CAMERA, default_camera, effective_support_z_m
from .rectify import Rectified, map_npz_uv, rectified_cached

KIND = "scene3d"
SOURCE = "vggt_scene3d"
ARTIFACT_KIND = "scene3d_points"
ARTIFACT_MIME = "application/x-npz"
WORKSPACE_MODULE = "scene3d_helpers.py"
WORKSPACE_COMPANION_MODULES = ("pose_math.py", "field_ops.py", "ik_prefilter.py")

_KIND_SENTENCE = "scene3d ({camera}): VGGT point cloud of one RGB image in {frame_id} m for scene3d_helpers in program_run (or in-process via queries)."
KIND_SENTENCE = _KIND_SENTENCE.format(camera="default " + DEFAULT_CAMERA, frame_id="env_origin")   # kind_sentence(None)
FIELD_DESCRIPTIONS = {
    "voxel_m": "Voxel size in m (0.002..0.05, default 0.01).",
    "include_wrist_views": "Fuse wrist RGB views via FK (default false).",
    "include_progress_wrist_views": "Fuse cached action wrist views (default false).",
    "artifact": "Optional scene3d_points ref (auto-resolved).",
    "queries": "<5ms in-process [{op: top_z|cavity_profile|fit_surface_plane|...}].",
}
USAGE = (
    "<5ms: geometry_query(kind='scene3d',observation_id=...,queries=[{'op':...}]) or "
    "program_run: import scene3d_helpers as s3; s3.load(artifact) (VGGT m; robot=True adds <6cm arm)."
)
API = [
    "load(artifact)->cloud; info()->n,bbox,table_z,voxel_m; table_z(xy=None,radius=0.08)->z (m)",
    "points_in_box(lo,hi) / points_in_cylinder(center_xy,radius,z_min=None,z_max=None) -> n,centroid,min,max,top_z,conf_p50",
    "top_z(region,q=98) -> pct z (m) above table; region=(lo,hi)|{center:[x,y],radius:r}|{polygon:[[x,y],...]} (+z_min,z_max)",
    "nearest(p,k=5) -> xyz,dist,conf,uv; cluster_at_pixel(u,v,radius=0.015) -> n,centroid,min,max,top_z,bottom_z,seed",
    "surface_extrema(region,radius=0.04,min_conf=0.05) -> floor_z,rim_z,lowest_point_m,highest_point_m; triangulate_rays(u1,v1,K1,T1,u2,v2,K2,T2) -> point_m,skew_gap_m",
    "camera(observation_id,camera_id) -> Camera(K,width,height,T_world_camera,T_camera_world,position_m; .project(pts)->px, .pixel_ray(u,v)->(o,d), .backproject(u,v,depth_m)->world_m)",
    "cavity_profile(region_or_obj_id,radius=0.06,min_conf=0.05) -> rim_z_m,floor_z_m,cavity_depth_m,opening_center_xy_m,inner_clearance_radius_m,n_points",
    "fit_surface_plane(region_or_obj_id=None,radius=0.08,min_conf=0.05) -> centroid_m,normal_world,tilt_deg,down_slope_axis_world,across_slope_axis_world,planarity_score,n_points",
    "in_hand_axis(grasp_center_m,radius=0.065,cloud=None,min_conf=0.1)->yaw_deg,tilt_deg,posture,elongation,bottom_point_m,tip_offset_from_grasp_m (robot=True)",
    "surface_slices(object_id=None)->{oid:[{z_m,hull_xy_m}]}|list(m); support_surfaces(surface_id=None)->list|dict(m,deg)",
    "check_reachability(arm,position_m,angles_deg,contact_region='pad_center') -> reachable,joint_q_rad,pos_err_m,rot_err_rad,min_joint_margin_rad (<1ms N-DoF IK; yaw+-180 deg)",
    "check_reachability_batch(arm,positions_m,angles_deg=None)->list; reachability_grid(arm,positions_m,pitch_deg=None,roll_deg=None,yaw_deg=None)->reachable_poses,reason_counts (m,deg)",
    "prefilter_stages(stages) -> valid,blocking_stage_ids,reasons,min_bimanual_clearance_m (<3ms N-DoF IK, travel rad, clearance m)",
    "solve_reachable_pose(arm,position_m,angles_deg)->selected_angles_deg; check_source_to_dest(source_pos_m,source_angles_deg,dest_pos_m,dest_angles_deg=None)->recommended_arm,requires_handoff; plan_joint_safe_return(target_robot_state)->valid,stages",
    "align_feature_to_target(grasp_pos_m,grasp_angles_deg,feature_point_m,feature_axis,target_point_m,target_axis,arm=None) -> target_grasp_position_m,target_pos_m,target_angles_deg,feature_pos_err_m,feature_axis_err_deg (m,deg); arm: +reachability, reachable_roll_about_target_axis_deg",
    "se3_screw(start_pose,axis,pivot_m=None,angle_rad=0.0,distance_m=0.0,pitch_m_per_rad=0.0,n_steps=4,arm=None) -> list[{s,grasp_position_m,angles_deg}] (m,rad,deg; arm: +reachability per waypoint)",
    "kwargs: min_conf=0.1 (surface_extrema/cavity_profile/fit_surface_plane=0.05; 0-1), robot=False, xyz=False",
]


def enabled(runtime) -> bool:
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    return bool(getattr(features, "scene3d", False))


def applies(runtime, request):
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    active = enabled(runtime) or bool(getattr(features, "scene3d_observe", False))
    return active and isinstance(request, dict) and request.get("kind") == KIND


def workspace_modules(runtime):
    """Files copied into each program job workspace when the switch (or features.scene3d_observe) is on."""
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    return (WORKSPACE_MODULE,) if enabled(runtime) or bool(getattr(features, "scene3d_observe", False)) else ()


def _facts_place_every_joint(kinematics) -> bool:
    """Whether a ``physical.json`` ``kinematics`` block gives every joint its parent-to-joint transform
    (``origin`` or ``T_parent_joint``), i.e. is a complete kinematic model rather than a joint list."""
    joints = kinematics.get("joints")
    return bool(joints) and all(isinstance(j, dict) and ("origin" in j or "T_parent_joint" in j) for j in joints)


def _ik_staging(profile=None, *, contract=None):
    """``(effective_profile_or_embodiment, supports N-DoF IK prefilter, packaged kinematics facts or None)``."""
    from ...core.embodiment import EmbodimentProfile, get_embodiment_spec, registered_robot_model_ids
    from ...robot.embodiments.arx_x5.profile import physical_facts
    from ._embodiment_adapter import extract_embodiment_spec, extract_run_contract

    eff_contract = contract if contract is not None else extract_run_contract(profile)
    if eff_contract is not None and getattr(eff_contract, "embodiment", None) is not None:
        emb = eff_contract.embodiment
        eff_target = profile if isinstance(profile, EmbodimentProfile) else emb
        robot_model_id = str(emb.robot_model_id)
        pose_inputs = getattr(emb, "pose_input_forms", frozenset())
    else:
        eff_target = profile if isinstance(profile, EmbodimentProfile) else embodiment_of(profile)
        robot_model_id = str(eff_target.robot_model_id)
        pose_inputs = eff_target.pose_inputs

    kin_facts = None
    try:
        raw_facts = physical_facts(robot_model_id.replace("-", "_"))
        if isinstance(raw_facts, dict) and isinstance(raw_facts.get("kinematics"), dict):
            kin_facts = dict(raw_facts["kinematics"])
    except Exception:
        kin_facts = None
    if kin_facts is not None and not _facts_place_every_joint(kin_facts):
        # e.g. so101/physical.json lists joint axes and limits but no origins: a chain built from it would put every
        # joint at its parent's origin, so the sandbox IK would solve a different robot. Use the URDF bundle instead.
        kin_facts = None

    spec = extract_embodiment_spec(eff_contract or eff_target)
    if spec is None and robot_model_id in registered_robot_model_ids():
        try:
            spec = get_embodiment_spec(robot_model_id)
        except Exception:
            spec = None

    if kin_facts is None and spec is not None and spec.urdf_package_dir and spec.urdf_archive_member:
        try:
            from ...robot.model.universal_pinocchio import load_urdf_bundle

            _, manifest, _ = load_urdf_bundle(
                spec.robot_model_id,
                spec.urdf_package_dir,
                spec.urdf_archive_member,
            )
            primary_chain = next((ch for ch in spec.chains if ch.end_effector is not None), None)
            if primary_chain is not None and 4 <= primary_chain.dof <= 12:
                kin_facts = {
                    "base_link": manifest["base_link"],
                    "joints": manifest["joints"],
                    "arm_joint_order": list(primary_chain.arm_joint_names),
                    "end_effector_link": primary_chain.end_effector.tool_basis.tcp_link,
                    "chains": {
                        ch.chain_id: {
                            "dof": ch.dof,
                            "arm_joint_order": list(ch.arm_joint_names),
                            "end_effector_link": ch.end_effector.tool_basis.tcp_link,
                            "joint_lower_rad": list(ch.joint_lower_rad),
                            "joint_upper_rad": list(ch.joint_upper_rad),
                            "home_q_rad": list(ch.home_q_rad),
                        }
                        for ch in spec.chains
                        if ch.end_effector is not None
                    },
                }
        except Exception:
            kin_facts = None

    arm_order = kin_facts.get("arm_joint_order") if isinstance(kin_facts, dict) else None
    supports_ndof_ik = (
        bool(pose_inputs)
        and isinstance(kin_facts, dict)
        and isinstance(arm_order, (list, tuple))
        and 4 <= len(arm_order) <= 12
    )
    return eff_target, supports_ndof_ik, kin_facts


def ik_prefilter_staged(profile=None, *, contract=None) -> bool:
    """Whether ``copy_workspace_modules`` stages ik_prefilter.py with scene3d_helpers for ``profile`` / ``contract``."""
    _, supports_6r_ik, kin_facts = _ik_staging(profile, contract=contract)
    return supports_6r_ik and kin_facts is not None


def stage_sandbox_contract(workspace, *, profile=None, contract=None) -> tuple[str, dict]:
    """Write ``<workspace>/_embodiment_contract.json`` (mode ``0o444``) and return ``(contract_sha256, contract_dict)``."""
    import os
    from pathlib import Path
    from ._embodiment_adapter import (
        SANDBOX_CONTRACT_FILENAME,
        build_sandbox_contract_dict,
        load_sandbox_contract_dict,
        serialize_canonical_json,
    )

    ws = Path(workspace)
    contract_path = ws / SANDBOX_CONTRACT_FILENAME
    source = contract if contract is not None else profile
    contract_dict = build_sandbox_contract_dict(source)
    json_text = serialize_canonical_json(contract_dict)
    if contract_path.exists():
        try:
            os.chmod(contract_path, 0o644)
        except OSError:
            pass
        contract_path.unlink()
    contract_path.write_text(json_text, encoding="utf-8")
    os.chmod(contract_path, 0o444)
    verified = load_sandbox_contract_dict(contract_path)
    return str(verified["contract_sha256"]), verified


def verify_sandbox_contract_integrity(workspace, expected_sha256: str) -> dict:
    """Verify ``<workspace>/_embodiment_contract.json`` exists, passes self-hash check, and matches ``expected_sha256``."""
    from pathlib import Path
    from ._embodiment_adapter import SANDBOX_CONTRACT_FILENAME, load_sandbox_contract_dict

    contract_path = Path(workspace) / SANDBOX_CONTRACT_FILENAME
    if not contract_path.is_file():
        raise ValueError(f"missing_sandbox_embodiment_contract:{contract_path}")
    verified = load_sandbox_contract_dict(contract_path)
    actual = str(verified.get("contract_sha256") or "")
    if actual != str(expected_sha256):
        raise ValueError(
            f"sandbox_embodiment_contract_tampered: expected={expected_sha256} actual={actual}"
        )
    return verified


def copy_workspace_modules(modules, workspace, *, profile=None, contract=None) -> bool:
    """Copy requested perception helper modules, stage ``_embodiment_contract.json`` (``0o444``), and kinematics companions."""
    import os
    from pathlib import Path
    import shutil

    workspace = Path(workspace)
    ext_dir = Path(__file__).parent
    ni_rua_root = Path(__file__).resolve().parents[2]
    core_pose_math = ni_rua_root / "core" / "pose_math.py"
    eff_target, supports_6r_ik, kin_facts = _ik_staging(profile, contract=contract)
    robot_model_id = str(getattr(eff_target, "robot_model_id", eff_target))
    default_prof = embodiment_of(None)
    is_default_emb = robot_model_id == getattr(default_prof, "robot_model_id", None)
    kin_json_name = "_x5_kinematics.json" if is_default_emb else "_kinematics.json"
    has_packaged_kinematics = kin_facts is not None
    copied_scene3d = False
    for module in modules:
        dest_mod = workspace / module
        if dest_mod.exists():
            try:
                os.chmod(dest_mod, 0o644)
            except OSError:
                pass
        shutil.copyfile(ext_dir / module, dest_mod)
        if module == WORKSPACE_MODULE:
            copied_scene3d = True
            stage_sandbox_contract(workspace, profile=profile, contract=contract)
            for extra_mod in WORKSPACE_COMPANION_MODULES:
                if (
                    extra_mod == "ik_prefilter.py"
                    and not (supports_6r_ik and has_packaged_kinematics)
                    and "ik_prefilter.py" not in modules
                ):
                    continue
                extra_path = ext_dir / extra_mod
                if extra_path.is_file():
                    shutil.copyfile(extra_path, workspace / extra_mod)
                if extra_mod == "pose_math.py" and core_pose_math.is_file():
                    shutil.copyfile(core_pose_math, workspace / "_pose_math_core.py")
                if extra_mod == "ik_prefilter.py" and (workspace / "ik_prefilter.py").is_file():
                    kin_src = ni_rua_root / "robot" / "model" / "kinematics.py"
                    reach_src = ni_rua_root / "robot" / "motion" / "reachability.py"
                    if kin_src.is_file():
                        shutil.copyfile(kin_src, workspace / "kinematics.py")
                    if reach_src.is_file():
                        shutil.copyfile(reach_src, workspace / "_reachability.py")
                    if kin_facts is not None:
                        payload = {
                            "joints": kin_facts["joints"],
                            "arm_joint_order": kin_facts["arm_joint_order"],
                            "end_effector_link": kin_facts.get("end_effector_link") or kin_facts.get("tcp_link"),
                        }
                        if "base_link" in kin_facts:
                            payload["base_link"] = kin_facts["base_link"]
                        if "default_mounts" in kin_facts:
                            payload["default_mounts"] = kin_facts["default_mounts"]
                        if "chains" in kin_facts:
                            payload["chains"] = kin_facts["chains"]
                        (workspace / kin_json_name).write_text(json.dumps(payload), encoding="utf-8")
                        if kin_json_name != "_kinematics.json":
                            (workspace / "_kinematics.json").write_text(json.dumps(payload), encoding="utf-8")
    if not copied_scene3d and any(m in ("pose_math.py", "field_ops.py", "ik_prefilter.py") for m in modules):
        stage_sandbox_contract(workspace, profile=profile, contract=contract)
    return copied_scene3d


def schema_branch():
    return dict(type="object", properties=dict(
        kind=dict(type="string", const=KIND), observation_id=dict(type="string", minLength=1),
        camera_id=dict(type="string", minLength=1), voxel_m=dict(type="number", minimum=0.002, maximum=0.05),
        include_wrist_views=dict(type="boolean"),
        include_progress_wrist_views=dict(type="boolean"),
        artifact=dict(type="string", minLength=1),
        queries=dict(type="array", minItems=1, maxItems=32, items=dict(type="object"))),
        required=["kind"], minProperties=2, additionalProperties=False)


def extend_definition(geometry_schema, descriptions):
    """Model-facing schema change, applied only when the switch is on."""
    geometry_schema["oneOf"].append(schema_branch())
    return descriptions


def kind_sentence(profile=None):
    """Catalogue help of kind scene3d for ``profile`` (None = the default ARX-X5 robot): default camera =
    ``overview_camera``, frame = ``frame_id``."""
    profile = profile if profile is not None else embodiment_of(None)
    camera = profile.overview_camera
    return _KIND_SENTENCE.format(camera="default " + camera if camera else "camera_id required", frame_id=profile.frame_id)


def describe_branch(geometry_schema, profile=None):
    """Branch-specific field help; ``profile`` = the run's EmbodimentProfile (None = the default ARX-X5 robot)."""
    p = profile if profile is not None else embodiment_of(None)
    wrists = list(p.wrist_cameras.values())
    wrist_text = (
        f"Fuse wrist RGB views ({'/'.join(wrists)}) via FK (default false)."
        if wrists
        else "Fuse wrist RGB views via FK (default false)."
    )
    period_hz = f"{int(p.control_hz) if float(p.control_hz).is_integer() else p.control_hz} Hz" if p.clock != "simulated_steps" else "5 Hz"
    progress_text = f"Fuse cached {period_hz} action wrist views (default false)."
    for branch in geometry_schema["oneOf"]:
        if branch.get("properties", {}).get("kind", {}).get("const") == KIND:
            branch["properties"]["kind"]["description"] = kind_sentence(p)
            for field, text in FIELD_DESCRIPTIONS.items():
                if field == "include_wrist_views":
                    branch["properties"][field]["description"] = wrist_text
                elif field == "include_progress_wrist_views":
                    branch["properties"][field]["description"] = progress_text
                else:
                    branch["properties"][field]["description"] = text


class ServiceError(RuntimeError):
    pass


class ImageCacheMiss(ServiceError):
    """Raised when a sha256-only ``/points`` request misses ``CACHE`` or hits a server requiring ``image_b64``."""

    def __init__(self, message: str = "image_cache_miss", *, legacy: bool = False):
        super().__init__(message)
        self.legacy = bool(legacy)


_STDLIB_URLOPEN = urllib.request.urlopen


def _is_legacy_missing_image_error(endpoint: str, http_status: int | None, answer: object) -> bool:
    if isinstance(answer, dict):
        err_text = str(answer.get("error") or "")
        reason = str(answer.get("reason") or "")
        if "image_b64" in err_text or "image_b64" in reason:
            return True
    return http_status == 500 and get_endpoint_sha_mode(str(endpoint or "")) == "unknown"


def _validate_service_points_payload(answer: dict) -> None:
    """校验上游 `/points` 返回字典的必要字段与有限数值类型。"""
    if not isinstance(answer.get("npz_b64"), str) or not answer["npz_b64"]:
        raise ServiceError("missing_points")
    for int_field in ("n_points", "n_above_support", "n_robot"):
        val = answer.get(int_field)
        if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val))):
            raise ServiceError(f"malformed_service_payload:{int_field}")
    for float_field in ("voxel_m", "support_z_m", "multiview_residual_m"):
        val = answer.get(float_field)
        if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val))):
            raise ServiceError(f"malformed_service_payload:{float_field}")
    for box_field in ("bbox_m", "bbox_above_support_m"):
        box = answer.get(box_field)
        if box is not None:
            if (
                not isinstance(box, (list, tuple))
                or len(box) != 2
                or any(
                    not isinstance(pt, (list, tuple))
                    or len(pt) != 3
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in pt)
                    for pt in box
                )
            ):
                raise ServiceError(f"malformed_service_payload:{box_field}")


def query_service(endpoint, body, timeout_s, slack_s=5.0):
    import contextlib
    sha_only = isinstance(body, dict) and "image_b64" not in body and bool(body.get("image_sha256"))
    payload = json.dumps(body).encode()
    http_status: int | None = None
    target_info = (
        parse_http_endpoint(endpoint, "/points")
        if urllib.request.urlopen is _STDLIB_URLOPEN and isinstance(endpoint, str)
        else None
    )
    if target_info is not None:
        host, port, target = target_info
        try:
            http_status, answer = post_json_keepalive(
                host,
                port,
                target,
                payload,
                timeout_s + slack_s,
                service_error_cls=ServiceError,
            )
        except ServiceError as error:
            if sha_only and str(error) == "http_500" and get_endpoint_sha_mode(str(endpoint or "")) == "unknown":
                raise ImageCacheMiss("http_500", legacy=True) from None
            raise
    else:
        request = urllib.request.Request(
            endpoint.rstrip("/") + "/points",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_s + slack_s) as response:
                http_status = getattr(response, "status", 200)
                answer = json.loads(response.read())
        except urllib.error.HTTPError as error:
            http_status = error.code
            with contextlib.closing(error):
                raw_err = error.read()
            try:
                answer = json.loads(raw_err)
            except ValueError:
                if sha_only and error.code == 500 and get_endpoint_sha_mode(str(endpoint or "")) == "unknown":
                    raise ImageCacheMiss("http_500", legacy=True) from None
                raise ServiceError("http_" + str(error.code)) from None
        except (urllib.error.URLError, OSError, ValueError) as error:
            raise ServiceError(type(error).__name__ + ":" + str(getattr(error, "reason", error))[:200]) from None
    if not isinstance(answer, dict) or answer.get("status") != "ok":
        if sha_only:
            if isinstance(answer, dict) and (
                answer.get("reason") == "image_cache_miss" or answer.get("error") == "image_cache_miss"
            ):
                raise ImageCacheMiss("image_cache_miss", legacy=False)
            if _is_legacy_missing_image_error(str(endpoint or ""), http_status, answer):
                raise ImageCacheMiss(
                    str((answer if isinstance(answer, dict) else {}).get("error", "legacy_missing_image_b64"))[:200],
                    legacy=True,
                )
        raise ServiceError(str((answer if isinstance(answer, dict) else {}).get("error", "service_error"))[:200])
    _validate_service_points_payload(answer)
    note_server_response(endpoint, answer)
    return answer


_DEFAULT_QUERY_SERVICE = query_service


def _r(values, digits=3):
    return None if values is None else [round(float(v), digits) for v in values]


def _resolve_cloud_artifact(runtime, ref):
    """解析点云 artifact 引用（支持完整 artifact:<sha256>-... 或短别名 artifact:ref_N / ref_N）。"""
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError("invalid_scene3d_artifact_ref")
    store = getattr(runtime, "store", None)
    scene = getattr(runtime, "scene", None)
    resolver = getattr(store, "resolve_artifact", None) or getattr(scene, "resolve_artifact", None)
    if resolver is None:
        raise ValueError("scene3d_artifact_resolver_unavailable")
    candidate = ref.strip()
    try:
        info, data = resolver(candidate)
    except Exception:
        short = candidate.split(":", 1)[-1] if candidate.startswith("artifact:") else candidate
        read_state = getattr(store, "read_state", None)
        record = read_state("actor_reference", short) if callable(read_state) else None
        target = (record.get("reference") or record.get("value")) if isinstance(record, dict) else None
        if not isinstance(target, str) or not target:
            raise ValueError(f"unknown_scene3d_artifact:{ref}") from None
        info, data = resolver(target)
    return data


def _extract_region(q):
    if "region" in q and q["region"] is not None:
        return q["region"]
    if "lo" in q and "hi" in q:
        return (q["lo"], q["hi"])
    region = {k: q[k] for k in ("center", "radius", "polygon", "z_min", "z_max") if k in q}
    if "center" not in region and ("center_xy" in q or "xy" in q):
        region["center"] = q.get("center_xy") if "center_xy" in q else q.get("xy")
    return region


def _resolve_observation_id(runtime, observation_id=None, q=None):
    if isinstance(q, dict) and q.get("observation_id"):
        return q["observation_id"]
    if observation_id:
        return observation_id
    latest = getattr(runtime, "latest", None)
    if isinstance(latest, dict):
        if latest.get("observation_id"):
            return latest["observation_id"]
        obs = latest.get("observation")
        if isinstance(obs, dict) and obs.get("observation_id"):
            return obs["observation_id"]
        if isinstance(obs, str) and obs:
            return obs
    store = getattr(runtime, "store", None)
    records_fn = getattr(store, "records", None)
    if callable(records_fn):
        try:
            obs_list = records_fn("observation")
            if obs_list and isinstance(obs_list[-1], dict):
                return obs_list[-1].get("observation_id")
        except Exception:
            pass
    return None


def _resolve_arm_grasp_center(runtime, arm, observation_id=None, q=None):
    """Grasp centre (m, observation frame) of ``arm`` for in_hand_axis(arm=...): the observation's measured
    ``grasp_pose.position_m`` when present, else the profile's grasp reference of the measured TCP pose
    (``geometry.grasp_reference``: pad centre at ``grasp_reference_offset_m`` along ``approach_axis_local``, or CAD
    inner-fingertip midpoint at the measured jaw angle). Never substitutes a different observation's state or a
    non-finite/offset flange pose."""
    from ...robot.model.geometry import grasp_reference
    profile = embodiment_of(runtime)
    explicit_obs_id = (q.get("observation_id") if isinstance(q, dict) and q.get("observation_id") else None) or observation_id
    obs_id = _resolve_observation_id(runtime, observation_id=observation_id, q=q)
    latest = getattr(runtime, "latest", None)
    latest_obs = None
    if isinstance(latest, dict):
        latest_obs = latest if ("observation_id" in latest or "robot_state" in latest or "robot_state_ref" in latest) else latest.get("observation")
    latest_obs_id = latest_obs.get("observation_id") if isinstance(latest_obs, dict) else None
    strict_historical = bool(explicit_obs_id and explicit_obs_id != latest_obs_id)

    obs = None
    if obs_id and getattr(runtime, "scene", None) is not None:
        try:
            obs = runtime.scene.observation(runtime.identity, obs_id)
        except Exception:
            obs = None
    if not isinstance(obs, dict):
        if strict_historical:
            return None
        obs = latest_obs
    if not isinstance(obs, dict):
        return None

    robot_state = obs.get("robot_state")
    if not isinstance(robot_state, dict) and obs.get("robot_state_ref"):
        resolve_json = getattr(getattr(runtime, "scene", None), "resolve_json", None)
        if callable(resolve_json):
            try:
                robot_state = resolve_json(obs["robot_state_ref"])
            except Exception:
                robot_state = None
        if not isinstance(robot_state, dict):
            store = getattr(runtime, "store", None)
            resolve_art = getattr(store, "resolve_artifact", None)
            if callable(resolve_art):
                try:
                    _, state_bytes = resolve_art(obs["robot_state_ref"])
                    robot_state = json.loads(state_bytes)
                except Exception:
                    robot_state = None
    # 仅当目标观测即当前最新观测且存储记录未携带 arms 时，才允许回退读取同观测的内联 robot_state
    if (
        not strict_historical
        and not isinstance((robot_state or {}).get("arms"), dict)
        and isinstance(latest_obs, dict)
        and isinstance(latest_obs.get("robot_state"), dict)
        and (latest_obs_id is None or obs_id is None or latest_obs_id == obs_id)
    ):
        robot_state = latest_obs["robot_state"]

    arm_state = ((robot_state or {}).get("arms") or {}).get(arm) or {}
    gp = (arm_state.get("grasp_pose") or {}).get("position_m")
    if gp is not None:
        try:
            gp_arr = np.asarray(gp, dtype=np.float64)
        except (ValueError, TypeError):
            return None
        if gp_arr.shape != (3,) or not np.isfinite(gp_arr).all():
            return None
        return [float(v) for v in gp_arr]

    ee = arm_state.get("ee_pose") or {}
    pos = ee.get("position_m")
    if not isinstance(pos, (list, tuple)) or len(pos) != 3:
        return None
    try:
        origin = np.asarray(pos, dtype=np.float64)
    except (ValueError, TypeError):
        return None
    if origin.shape != (3,) or not np.isfinite(origin).all():
        return None

    same_tcp = ee.get("tcp_config_id") in (None, profile.tcp_config_id)
    if not same_tcp:
        return None

    requires_tcp_offset = (
        profile.gripper.grasp_reference == "tcp_offset"
        and float(getattr(profile.gripper, "grasp_reference_offset_m", 0.0) or 0.0) > 0.0
    )
    quat = ee.get("quaternion_xyzw")
    if isinstance(quat, (list, tuple)) and len(quat) == 4:
        try:
            q_arr = np.asarray(quat, dtype=np.float64)
            q_norm = float(np.linalg.norm(q_arr))
            if q_arr.shape == (4,) and np.isfinite(q_arr).all() and q_norm > 1e-6:
                from ...robot.model.roboprobe_pose import quat_to_matrix
                x, y, z, w = (q_arr / q_norm).tolist()
                rotation = quat_to_matrix([w, x, y, z])
                jaw_rad = None
                jaw = (profile.jaw_joint_names.get(arm) or (None,))[0]
                names, joints = arm_state.get("joint_names") or [], arm_state.get("q_rad") or []
                if (
                    profile.gripper.grasp_reference != "tcp_offset"
                    and arm_state.get("source_kind") == "measurement"
                    and len(names) == len(joints)
                    and names.count(jaw) == 1
                ):
                    cand_jaw = float(joints[names.index(jaw)])
                    if math.isfinite(cand_jaw):
                        jaw_rad = cand_jaw
                located = grasp_reference(profile.gripper, origin, rotation, jaw_rad)
                if located is not None:
                    loc_pt = np.asarray(located[0], dtype=np.float64)
                    if loc_pt.shape == (3,) and np.isfinite(loc_pt).all():
                        return [float(v) for v in loc_pt]
        except Exception:
            if requires_tcp_offset:
                return None
    if requires_tcp_offset:
        # 严禁在指尖前移偏移量未知或姿态四元数缺失时将 link6 法兰坐标（偏后 15cm）冒充指尖抓取中心返回
        return None
    return [float(v) for v in origin]


def _execute_one_cloud_query(runtime, cloud, q, observation_id=None):
    from copy import deepcopy
    from . import scene3d_helpers as s3
    if not isinstance(q, dict):
        raise ValueError("scene3d_query_item_must_be_object")
    op = str(q.get("op") or q.get("fn") or "info").strip()
    common = {}
    if "min_conf" in q:
        common["min_conf"] = float(q["min_conf"])
    if "robot" in q:
        common["robot"] = bool(q["robot"])
    if "xyz" in q:
        common["xyz"] = bool(q["xyz"])
    if op == "info":
        return dict(op=op, **cloud.info())
    if op == "table_z":
        xy = q.get("xy") if "xy" in q else (q.get("center") if "center" in q else q.get("point"))
        radius = float(q.get("radius", 0.08))
        res = cloud.table_z(xy=xy, radius=radius)
        return dict(op=op, **(res if isinstance(res, dict) else {"table_z": res}))
    if op == "points_in_box":
        lo = q.get("lo") if "lo" in q else (q.get("min_m") if "min_m" in q else q.get("min"))
        hi = q.get("hi") if "hi" in q else (q.get("max_m") if "max_m" in q else q.get("max"))
        if lo is None or hi is None:
            raise ValueError("points_in_box_requires_lo_and_hi")
        return dict(op=op, **cloud.points_in_box(lo, hi, **common))
    if op == "points_in_cylinder":
        center = q.get("center_xy") if "center_xy" in q else (q.get("center") if "center" in q else q.get("xy"))
        if center is None or "radius" not in q:
            raise ValueError("points_in_cylinder_requires_center_and_radius")
        return dict(op=op, **cloud.points_in_cylinder(
            center, float(q["radius"]), z_min=q.get("z_min"), z_max=q.get("z_max"), **common))
    if op == "top_z":
        region = _extract_region(q)
        if not region:
            raise ValueError("top_z_requires_region")
        pct = float(q.get("q", 98))
        return dict(op=op, **cloud.top_z(
            region, q=pct, min_conf=float(q.get("min_conf", 0.1)), robot=bool(q.get("robot", False))))
    if op == "nearest":
        p = q.get("p") if "p" in q else (q.get("point") if "point" in q else (q.get("xyz") if "xyz" in q else (q.get("xy") if "xy" in q else q.get("center"))))
        if p is None:
            raise ValueError("nearest_requires_point_p")
        return dict(op=op, **cloud.nearest(
            p, k=int(q.get("k", 5)), min_conf=float(q.get("min_conf", 0.1)), robot=bool(q.get("robot", False))))
    if op == "cluster_at_pixel":
        pixel = q.get("pixel") if "pixel" in q else q.get("uv")
        if isinstance(pixel, (list, tuple)) and len(pixel) == 2:
            u, v = pixel[0], pixel[1]
        elif "u" in q and "v" in q:
            u, v = q["u"], q["v"]
        else:
            raise ValueError("cluster_at_pixel_requires_pixel_or_u_v")
        return dict(op=op, **cloud.cluster_at_pixel(u, v, radius=float(q.get("radius", 0.015)), **common))
    if op in ("in_hand_axis", "in_hand_geometry"):
        center = (q.get("grasp_center_m") if "grasp_center_m" in q else
                  (q.get("grasp_position_m") if "grasp_position_m" in q else
                   (q.get("center") if "center" in q else q.get("p"))))
        if center is None and q.get("arm") in embodiment_of(runtime).arms:
            center = _resolve_arm_grasp_center(runtime, q["arm"], observation_id=observation_id, q=q)
        if center is None:
            raise ValueError("in_hand_axis_requires_grasp_center_m_or_arm")
        return dict(op=op, **cloud.in_hand_axis(
            center, radius=float(q.get("radius", 0.065)), min_conf=float(q.get("min_conf", 0.1)),
            above=float(q.get("above", q.get("z_clearance_above_table", 0.015))), xyz=bool(q.get("xyz", False))))
    if op == "surface_extrema":
        region = _extract_region(q)
        if not region:
            region = q.get("center") if "center" in q else (q.get("xy") if "xy" in q else q.get("p"))
        if region is None:
            raise ValueError("surface_extrema_requires_region_or_center")
        return dict(op=op, **cloud.surface_extrema(
            region, radius=float(q.get("radius", 0.04)), min_conf=float(q.get("min_conf", 0.05)),
            robot=bool(q.get("robot", False)), xyz=bool(q.get("xyz", False))))
    if op == "triangulate_rays":
        p1 = q.get("pixel_a") or q.get("uv1") or ([q["u1"], q["v1"]] if "u1" in q and "v1" in q else None)
        p2 = q.get("pixel_b") or q.get("uv2") or ([q["u2"], q["v2"]] if "u2" in q and "v2" in q else None)
        if not (isinstance(p1, (list, tuple)) and len(p1) == 2 and isinstance(p2, (list, tuple)) and len(p2) == 2):
            raise ValueError("triangulate_rays_requires_pixel_pairs")
        K1, T1, K2, T2 = q.get("K1"), q.get("T1"), q.get("K2"), q.get("T2")
        eff_obs_id = _resolve_observation_id(runtime, observation_id=observation_id, q=q)
        if (K1 is None or T1 is None or K2 is None or T2 is None) and eff_obs_id:
            from ...robot.model.geometry import GeometryTools
            from .sensor_frame_contract import list_wrist_camera_ids, select_primary_fixed_camera_id
            profile = embodiment_of(runtime)
            tools = GeometryTools(runtime.scene, settings=runtime.image_settings, profile=profile)
            full = {"observation_id": eff_obs_id, **runtime.identity, "schema_version": "0.1"}
            obs_doc = runtime.scene.observation(runtime.identity, eff_obs_id) if runtime.scene is not None else None
            resolve_json = getattr(runtime.scene, "resolve_json", None)
            cam_a = q.get("camera_id") or default_camera(runtime, obs_doc) or select_primary_fixed_camera_id(obs_doc, resolve_json=resolve_json)
            wrist_ids = list_wrist_camera_ids(obs_doc, resolve_json=resolve_json)
            profile_wrists = [profile.wrist_cameras[arm] for arm in profile.arms if arm in profile.wrist_cameras]
            cam_b = q.get("camera_id_b") or q.get("camera_id_2") or (wrist_ids[-1] if wrist_ids else (profile_wrists[-1] if profile_wrists else None))
            if cam_b is None:
                raise ValueError("triangulate_rays_requires_camera_id_b")
            c1 = tools.camera(full, eff_obs_id, cam_a)
            c2 = tools.camera(full, eff_obs_id, cam_b)
            K1, T1, K2, T2 = c1["K"], c1["T"], c2["K"], c2["T"]
        if K1 is None or T1 is None or K2 is None or T2 is None:
            raise ValueError("triangulate_rays_requires_K_T_or_observation_cameras")
        return dict(op=op, **s3.triangulate_rays(p1[0], p1[1], K1, T1, p2[0], p2[1], K2, T2))
    if op in ("cavity_profile", "inspect_cavity"):
        target = q.get("target_id") or q.get("object") or _extract_region(q)
        if not target:
            target = q.get("center") if "center" in q else (q.get("xy") if "xy" in q else q.get("p"))
        if not target:
            raise ValueError("cavity_profile_requires_target_id_or_region")
        eff_obs_id = _resolve_observation_id(runtime, observation_id=observation_id, q=q)
        objs = q.get("objects") or q.get("object_table")
        if objs is None and eff_obs_id:
            from .obs3d import attached_table
            objs = attached_table(runtime, eff_obs_id)
        return dict(
            op=op,
            **s3.cavity_profile(
                region_or_obj_id=target,
                radius=float(q.get("radius", q.get("radius_m", 0.06))),
                cloud=cloud,
                objects=objs,
                min_conf=float(q.get("min_conf", 0.05)),
                robot=bool(q.get("robot", False)),
                xyz=bool(q.get("xyz", False)),
            ),
        )
    if op == "fit_surface_plane":
        target = q.get("target_id") or q.get("object") or _extract_region(q)
        if not target:
            target = q.get("center") if "center" in q else (q.get("xy") if "xy" in q else q.get("p"))
        eff_obs_id = _resolve_observation_id(runtime, observation_id=observation_id, q=q)
        objs = q.get("objects") or q.get("object_table")
        if objs is None and eff_obs_id:
            from .obs3d import attached_table
            objs = attached_table(runtime, eff_obs_id)
        return dict(
            op=op,
            **s3.fit_surface_plane(
                region_or_obj_id=target,
                radius=float(q.get("radius", q.get("radius_m", 0.08))),
                cloud=cloud,
                objects=objs,
                min_conf=float(q.get("min_conf", 0.05)),
                robot=bool(q.get("robot", False)),
            ),
        )
    if op in ("check_reachability", "check_pose_reachability"):
        prof = embodiment_of(runtime)
        arm = q.get("arm") or (prof.arms[0] if len(prof.arms) == 1 else None)
        pos = q.get("position_m") if "position_m" in q else q.get("grasp_position_m")
        if not arm or pos is None:
            raise ValueError("check_reachability_requires_arm_and_position_m")
        return dict(
            op=op,
            **s3.check_reachability(
                arm=str(arm),
                position_m=pos,
                angles_deg=q.get("angles_deg"),
                contact_region=str(q.get("contact_region", "pad_center")),
                quaternion_xyzw=q.get("quaternion_xyzw"),
                pose_kind=str(q.get("pose_kind", "flange" if "quaternion_xyzw" in q and "angles_deg" not in q else "grasp")),
                contact_depth_m=q.get("contact_depth_m"),
                q_seed=q.get("q_seed"),
                robot_model=prof,
                table_z_m=q.get("table_z_m"),
            ),
        )
    if op == "solve_reachable_pose":
        prof = embodiment_of(runtime)
        arm = q.get("arm") or (prof.arms[0] if len(prof.arms) == 1 else None)
        pos = q.get("position_m") if "position_m" in q else q.get("grasp_position_m")
        ang = q.get("angles_deg")
        if not arm or pos is None or ang is None:
            raise ValueError("solve_reachable_pose_requires_arm_position_m_and_angles_deg")
        return dict(
            op=op,
            **s3.solve_reachable_pose(
                arm=str(arm),
                position_m=pos,
                angles_deg=ang,
                contact_region=str(q.get("contact_region", "pad_center")),
                q_seed=q.get("q_seed"),
                robot_model=prof,
                table_z_m=q.get("table_z_m"),
            ),
        )
    if op == "surface_slices":
        eff_obs_id = _resolve_observation_id(runtime, observation_id=observation_id, q=q)
        objs = _resolve_full_object_table(runtime, eff_obs_id, q)
        oid = q.get("object_id") if "object_id" in q else (q.get("target_id") if "target_id" in q else q.get("id"))
        slices = s3.surface_slices(object_id=oid, objects=objs if objs is not None else {})
        out = dict(op=op, observation_id=eff_obs_id, unit="m", surface_slices_m=slices)
        if oid is not None:
            out["object_id"] = str(oid)
        return out
    if op == "support_surfaces":
        eff_obs_id = _resolve_observation_id(runtime, observation_id=observation_id, q=q)
        objs = _resolve_full_object_table(runtime, eff_obs_id, q)
        sid = q.get("surface_id") if "surface_id" in q else q.get("id")
        surfs = s3.support_surfaces(surface_id=sid, objects=objs if objs is not None else {})
        if sid is not None:
            return dict(op=op, observation_id=eff_obs_id, surface_id=str(sid), unit="m", surface=surfs)
        return dict(op=op, observation_id=eff_obs_id, unit="m", support_surfaces=surfs)
    if op == "se3_screw":
        start_pose = q.get("start_pose")
        axis = q.get("axis") if "axis" in q else q.get("axis_dir")
        if start_pose is None or axis is None:
            raise ValueError("se3_screw_requires_start_pose_and_axis")
        return dict(
            op=op,
            waypoints=s3.se3_screw(
                start_pose,
                axis,
                pivot_m=q.get("pivot_m"),
                angle_rad=float(q.get("angle_rad", 0.0)),
                distance_m=float(q.get("distance_m", 0.0)),
                pitch_m_per_rad=float(q.get("pitch_m_per_rad", 0.0)),
                n_steps=int(q.get("n_steps", 4)),
            ),
        )
    raise ValueError(f"unsupported_scene3d_op:{op}")


_TABLE_METADATA_OPS = frozenset({"surface_slices", "support_surfaces"})
_CLOUD_FREE_OPS = frozenset({
    "surface_slices",
    "support_surfaces",
    "check_reachability",
    "check_pose_reachability",
    "solve_reachable_pose",
    "triangulate_rays",
    "se3_screw",
})


def _resolve_full_object_table(runtime, observation_id, q):
    """按需解析完整内部 `object_table`（含完整 `surface_slices_m` 与 `support_surfaces`）。"""
    objs = q.get("objects") if isinstance(q, dict) else None
    if objs is None and isinstance(q, dict):
        objs = q.get("object_table")
    if objs is not None:
        return objs
    if not observation_id:
        return None
    from .obs3d import attached_table
    tbl = attached_table(runtime, observation_id)
    if isinstance(tbl, dict):
        return tbl
    read_state = getattr(getattr(runtime, "store", None), "read_state", None)
    if callable(read_state):
        try:
            rec = read_state("perception", observation_id)
            if isinstance(rec, dict) and isinstance(rec.get("table"), dict):
                return rec["table"]
        except Exception:
            pass
    return None


def execute_cloud_queries(runtime, data_bytes, raw_queries, observation_id=None):
    from copy import deepcopy
    from . import scene3d_helpers as s3
    cloud = data_bytes if isinstance(data_bytes, s3.Cloud) else s3.from_bytes(data_bytes)
    results = []
    for item in raw_queries:
        try:
            results.append(_execute_one_cloud_query(runtime, cloud, item, observation_id=observation_id))
        except Exception as error:
            err_text = str(error)
            formatted = err_text[:200] if isinstance(error, ValueError) and err_text else f"{type(error).__name__}: {err_text}"[:200]
            results.append(dict(op=(item.get("op") if isinstance(item, dict) else None),
                                status="error", error=formatted))
    return cloud, results


WRIST_CAMERA_IDS = ("cam_left_wrist", "cam_right_wrist")


def _extract_wrist_camera_from_bundle(runtime, observation: dict, wrist_id: str) -> dict | None:
    """从 `ObservationBundle` 解析腕部相机的无畸变内参 `K`、RGB 图像与动态外参 `T_world_camera`。

    同时支持 `camera_calibration["cameras"]` 与 `camera_pose_sample["cameras"]` 以 `camera_id` 为键的 `dict` 结构，
    优先取动态位姿采样 `camera_pose_sample` / `pose_sample_ref`，缺失时兼容回退 `camera_calibration`。
    """
    frame = next(
        (item for item in (observation.get("cameras") or []) if isinstance(item, dict) and item.get("camera_id") == wrist_id),
        None,
    )
    if frame is None:
        return None
    if frame.get("rgb_ref"):
        _, image_bytes = runtime.scene.resolve_artifact(frame["rgb_ref"])
        image_b64 = base64.b64encode(image_bytes).decode("ascii")
    elif isinstance(frame.get("image_b64"), str) and frame["image_b64"]:
        image_b64 = frame["image_b64"]
    else:
        return None

    resolve_json = getattr(runtime.scene, "resolve_json", None)
    cal_doc = frame.get("calibration") or observation.get("camera_calibration")
    cal_ref = frame.get("calibration_ref") or observation.get("camera_calibration_ref")
    if not isinstance(cal_doc, dict) and cal_ref and callable(resolve_json):
        cal_doc = resolve_json(cal_ref)
    if not isinstance(cal_doc, dict):
        return None

    cams_cal = cal_doc.get("cameras")
    if isinstance(cams_cal, dict):
        cal_entry = cams_cal.get(wrist_id)
    elif isinstance(cams_cal, list):
        cal_entry = next((c for c in cams_cal if isinstance(c, dict) and c.get("camera_id") == wrist_id), None)
    else:
        cal_entry = cal_doc if (cal_doc.get("camera_id") in (None, wrist_id) and "K" in cal_doc) else None
    if not isinstance(cal_entry, dict) or cal_entry.get("K") is None:
        return None

    dist = cal_entry.get("distortion")
    d_coeffs = (
        dist.get("coefficients", [])
        if isinstance(dist, dict)
        else (dist if isinstance(dist, (list, tuple, np.ndarray)) else [])
    )
    if len(d_coeffs) > 0 and np.any(np.abs(np.asarray(d_coeffs, dtype=float)) > 1e-12):
        return None

    K = np.asarray(cal_entry["K"], dtype=float).reshape(3, 3)
    if not np.all(np.isfinite(K)) or K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
        return None

    T_raw = None
    pose_doc = frame.get("pose_sample") or observation.get("camera_pose_sample")
    pose_ref = frame.get("pose_sample_ref") or observation.get("camera_pose_sample_ref")
    if not isinstance(pose_doc, dict) and pose_ref and callable(resolve_json):
        pose_doc = resolve_json(pose_ref)
    if isinstance(pose_doc, dict):
        cams_pose = pose_doc.get("cameras")
        if isinstance(cams_pose, dict) and isinstance(cams_pose.get(wrist_id), dict):
            T_raw = cams_pose[wrist_id].get("T_world_camera")
        elif isinstance(cams_pose, list):
            pe = next((p for p in cams_pose if isinstance(p, dict) and p.get("camera_id") == wrist_id), None)
            T_raw = pe.get("T_world_camera") if isinstance(pe, dict) else None
        elif pose_doc.get("camera_id") in (None, wrist_id):
            T_raw = pose_doc.get("T_world_camera")

    if T_raw is None:
        state = observation.get("robot_state")
        if not isinstance(state, dict) and observation.get("robot_state_ref") and callable(resolve_json):
            state = resolve_json(observation["robot_state_ref"])
        if isinstance(state, dict):
            cp = (state.get("camera_poses") or {}).get(wrist_id)
            if isinstance(cp, dict):
                T_raw = cp.get("T_world_camera")

    if T_raw is None:
        T_raw = cal_entry.get("T_world_camera")
    if T_raw is None:
        return None

    T = np.asarray(T_raw, dtype=float).reshape(4, 4)
    if not np.all(np.isfinite(T)) or not np.allclose(T[3], [0.0, 0.0, 0.0, 1.0], atol=1e-4):
        return None
    if abs(float(np.linalg.det(T[:3, :3])) - 1.0) > 1e-2:
        return None

    return dict(
        camera_id=wrist_id,
        image_b64=image_b64,
        K=K.tolist(),
        T_world_camera=T.tolist(),
    )


def _wrist_view_overlaps_workspace(
    wrist_T: np.ndarray,
    main_K: np.ndarray | None = None,
    main_T: np.ndarray | None = None,
    main_hw: tuple[int, int] | None = None,
    support_z_m: float | None = None,
    *,
    max_range_m: float = 0.40,
) -> bool:
    """校验腕部相机外参有限正交且近场有效测距视线落在主相机前方工作扇区内（零台面高度走廊硬锁）。

    参数:
        wrist_T: 腕部相机位姿矩阵 `T_world_camera`，形状 `(4, 4)`，平移单位 `m`。
        main_K: 可选主相机内参矩阵 `(3, 3)`，像素单位 `px`。
        main_T: 可选主相机外参矩阵 `T_world_camera`，形状 `(4, 4)`，平移单位 `m`。
        main_hw: 可选主相机图像分辨率 `(height, width)`，单位 `px`。
        support_z_m: 保留兼容签名（单位 `m`），不再对腕部高度或视线高程做任何台面走廊裁剪。
        max_range_m: 腕部深度融合有效近场测距上限，单位 `m` (`> 0.05`)，默认 `0.40`。

    返回:
        若相机外参有限有效且近场视线 `[0.05, max_range_m]` 位于有效测距工作扇区内返回 `True`，否则返回 `False`。
    """
    _ = support_z_m
    Tw = np.asarray(wrist_T, dtype=np.float64).reshape(4, 4)
    max_r = float(max_range_m)
    if not (np.isfinite(Tw).all() and math.isfinite(max_r) and max_r > 0.05):
        return False
    rw = Tw[:3, :3]
    if abs(float(np.linalg.det(rw)) - 1.0) > 5e-2:
        return False
    cw = Tw[:3, 3]
    fwd = rw[:, 2]
    fwd_norm = float(np.linalg.norm(fwd))
    if fwd_norm < 1e-8:
        return False
    fwd = fwd / fwd_norm

    ds = np.linspace(0.05, max_r, 8)
    pts = cw[None, :] + ds[:, None] * fwd[None, :]
    if not np.isfinite(pts).all():
        return False

    if main_T is None or main_K is None or main_hw is None:
        return True

    Th = np.asarray(main_T, dtype=np.float64).reshape(4, 4)
    Kh = np.asarray(main_K, dtype=np.float64).reshape(3, 3)
    if not (np.isfinite(Th).all() and np.isfinite(Kh).all()):
        return False
    mh, mw = int(main_hw[0]), int(main_hw[1])
    if mh <= 0 or mw <= 0:
        return False

    # 沿主相机水平前向与右向校验方位角视锥重叠，不施加任何竖直高度走廊裁剪（支持高塔、立柜、挂架操作）
    c_main = Th[:3, 3]
    main_fwd = Th[:3, 2]
    horiz_fwd = np.array([main_fwd[0], main_fwd[1]], dtype=np.float64)
    horiz_norm = float(np.linalg.norm(horiz_fwd))
    if horiz_norm >= 1e-6:
        horiz_fwd = horiz_fwd / horiz_norm
        horiz_right = np.array([Th[0, 0], Th[1, 0]], dtype=np.float64)
        right_norm = float(np.linalg.norm(horiz_right))
        if right_norm >= 1e-6:
            horiz_right = horiz_right / right_norm
        else:
            horiz_right = np.array([horiz_fwd[1], -horiz_fwd[0]], dtype=np.float64)
        rel_xy = pts[:, :2] - c_main[None, :2]
        depth_fwd = rel_xy @ horiz_fwd
        lat_x = rel_xy @ horiz_right
        in_range = (depth_fwd >= 0.08) & (depth_fwd <= 2.00) & (np.abs(pts[:, 2] - float(c_main[2])) <= 2.00)
        d_safe = np.maximum(depth_fwd, 1e-6)
        u = Kh[0, 0] * (lat_x / d_safe) + Kh[0, 2]
        in_azimuth = in_range & (u >= 0.0) & (u < float(mw))
        return int(np.sum(in_azimuth)) >= 2

    # 主相机纯竖直俯视时（水平光轴投影接近 0），仅校验水平工作区半径与测距深度范围，不裁剪高于主相机的立柜/高架视角
    xy_dist = np.linalg.norm(pts[:, :2] - c_main[None, :2], axis=1)
    in_workspace = (xy_dist <= 1.20) & (np.abs(pts[:, 2] - float(c_main[2])) <= 2.00)
    return int(np.sum(in_workspace)) >= 2


def _collect_wrist_extra_views(
    runtime,
    tools,
    full: dict,
    observation: dict,
    main_camera_id: str,
    *,
    include_current_wrist_views: bool = True,
    include_progress_wrist_views: bool = False,
    filter_idle_by_frustum: bool = False,
    main_K: np.ndarray | None = None,
    main_T: np.ndarray | None = None,
    main_hw: tuple[int, int] | None = None,
    support_z_m: float | None = None,
) -> tuple[list[dict], list[str]]:
    """收集同观测随动腕部视图，并仅在显式启用 `include_progress_wrist_views=True` 时合并动作期准静态腕部视图。"""
    from .sensor_frame_contract import list_wrist_camera_ids
    from .wrist_progress_cache import (
        WristProgressCache,
        make_artifact_bytes_resolver,
        make_artifact_json_resolver,
    )

    extra_views: list[dict] = []
    progress_obs_ids: list[str] = []
    obs_id = full.get("observation_id")
    resolve_json = getattr(getattr(runtime, "scene", None), "resolve_json", None)

    if include_current_wrist_views:
        wrist_ids = list_wrist_camera_ids(observation, resolve_json=resolve_json)
        for wrist_id in wrist_ids:
            if wrist_id == main_camera_id:
                continue
            frame_doc = next(
                (item for item in (observation.get("cameras") or []) if isinstance(item, dict) and item.get("camera_id") == wrist_id),
                None,
            )
            if frame_doc is None:
                continue
            view = None
            has_formal_cal = bool(frame_doc.get("calibration_ref") or observation.get("camera_calibration_ref"))
            if obs_id and has_formal_cal:
                # 正式存储观测严格经过 GeometryTools.camera 验证（时钟对齐、FK 一致性、坐标系校验）；拒绝时绝不绕过
                try:
                    w_cam = tools.camera(full, obs_id, wrist_id)
                    if np.all(np.abs(w_cam["D"]) <= 1e-12) and w_cam["frame"].get("rgb_ref"):
                        w_T = np.asarray(w_cam["T"], dtype=np.float64)
                        if (
                            filter_idle_by_frustum
                            and main_K is not None
                            and main_T is not None
                            and main_hw is not None
                            and not _wrist_view_overlaps_workspace(w_T, main_K, main_T, main_hw, support_z_m)
                        ):
                            continue
                        _, w_bytes = runtime.scene.resolve_artifact(w_cam["frame"]["rgb_ref"])
                        view = dict(
                            camera_id=wrist_id,
                            image_b64=base64.b64encode(w_bytes).decode("ascii"),
                            K=np.asarray(w_cam["K"]).tolist(),
                            T_world_camera=w_T.tolist(),
                        )
                except (ValueError, KeyError):
                    view = None
            elif not has_formal_cal:
                try:
                    cand = _extract_wrist_camera_from_bundle(runtime, observation, wrist_id)
                    if (
                        cand is not None
                        and filter_idle_by_frustum
                        and main_K is not None
                        and main_T is not None
                        and main_hw is not None
                        and not _wrist_view_overlaps_workspace(
                            np.asarray(cand["T_world_camera"], dtype=np.float64),
                            main_K,
                            main_T,
                            main_hw,
                            support_z_m,
                        )
                    ):
                        cand = None
                    view = cand
                except (ValueError, KeyError):
                    view = None
            if view is not None:
                extra_views.append(view)

    run_profile = embodiment_of(runtime)
    allow_progress_cache = (run_profile.clock == "simulated_steps" and "grasp_angles" in run_profile.pose_inputs)
    if include_progress_wrist_views and allow_progress_cache and len(extra_views) < 6:
        progress_cache = getattr(runtime, "_wrist_progress_cache", None)
        if isinstance(progress_cache, WristProgressCache):
            overlap_fn = (
                (lambda t_mat: _wrist_view_overlaps_workspace(t_mat, main_K, main_T, main_hw, support_z_m))
                if (main_K is not None and main_T is not None and main_hw is not None)
                else None
            )
            cached_views, progress_obs_ids = progress_cache.select_extra_views(
                observation,
                resolve_bytes=make_artifact_bytes_resolver(runtime),
                resolve_json=make_artifact_json_resolver(runtime),
                main_camera_id=main_camera_id,
                existing_views=extra_views,
                overlap_fn=overlap_fn,
                max_views=6 - len(extra_views),
            )
            if cached_views:
                extra_views.extend(cached_views)
    return extra_views, progress_obs_ids


def scene3d_query(
    runtime,
    request,
    *,
    timeout_s=None,
    slack_s=5.0,
    auto_filter_wrist_views=False,
    priority=None,
    _skip_lazy_hydrate=False,
):
    """Returns (result, npz bytes or None). The caller stores the bytes and fills value.artifact.

    ``priority``：服务端 GPU 队列优先级（``_service_http.PRIORITY_*``，越大越先出队）；None/0 不写入请求体（普通）。
    ``/points`` 发往 ``runtime_endpoint(runtime)``（多副本按 episode_id 亲和，与同帧 ``/object_table`` 同副本）。"""
    from copy import deepcopy
    from ...robot.model.geometry import GeometryTools
    from .object_table import robot_segments, LINK_RADIUS_M, persistent_tracking_enabled
    from .sensor_frame_contract import select_primary_fixed_camera_id
    features = runtime.config.features
    profile = embodiment_of(runtime)
    request = dict(request)
    requested_camera_id = request.get("camera_id")
    default_cam = default_camera(runtime)
    camera_id = requested_camera_id or default_cam
    obs_id = request.get("observation_id")
    include_wrist_views = bool(request.get("include_wrist_views", False))
    include_progress_wrist_views = bool(request.get("include_progress_wrist_views", False))
    raw_queries = list(request.get("queries") or ([] if request.get("query") is None else [request["query"]]))
    started = time.monotonic()
    result = {"schema_version": "0.1", **runtime.identity, "world_kind": "internal", "query_type": KIND,
              "observation_ids": [obs_id] if obs_id else [], "status": "supported", "frame_id": profile.frame_id,
              "unit": "m", "value": None}
    # Fast path 1: 纯元数据 / 纯运动学 / 射线三角化查询无需 3D 点云，零 `/points` HTTP 调用直接进程内执行
    artifact_ref = request.get("artifact")
    if (
        artifact_ref is None
        and raw_queries
        and all(
            isinstance(item, dict) and str(item.get("op") or item.get("fn") or "").strip() in _CLOUD_FREE_OPS
            for item in raw_queries
        )
    ):
        query_results = []
        for item in raw_queries:
            try:
                query_results.append(_execute_one_cloud_query(runtime, None, item, observation_id=obs_id))
            except Exception as error:
                err_text = str(error)
                formatted = err_text[:200] if isinstance(error, ValueError) and err_text else f"{type(error).__name__}: {err_text}"[:200]
                query_results.append(dict(op=item.get("op"), status="error", error=formatted))
        value = dict(source=SOURCE, measured=False, camera_id=camera_id, query_results=query_results)
        if request.get("query") is not None and len(query_results) == 1:
            value["query_result"] = query_results[0]
        if all(isinstance(r, dict) and r.get("status") == "error" for r in query_results):
            result.update(
                status="unknown",
                value=value,
                reason="all_cloud_queries_failed:" + str(query_results[0].get("error", "error"))[:160],
                assumptions=["In-process geometry/kinematic query resolved without fetching dense point cloud."],
            )
        else:
            result.update(
                status="conditional",
                value=value,
                assumptions=["In-process geometry/kinematic query resolved without fetching dense point cloud."],
            )
        result["duration_s"] = time.monotonic() - started
        return result, None

    # Fast path 2: 复用已水合 obs3d 点云，或对 obs3d 懒句柄按需透明水合（单次命中服务端缓存并落盘回填）
    hydrated_bytes = None
    can_use_memo = (
        artifact_ref is None
        and not _skip_lazy_hydrate
        and bool(obs_id)
        and requested_camera_id in (None, default_cam)
        and not request.get("voxel_m")
        and "include_wrist_views" not in request
        and "include_progress_wrist_views" not in request
    )
    if can_use_memo:
        from .obs3d import _memo, ensure_scene3d_hydrated
        memo_entry = _memo(runtime, obs_id)
        cached = memo_entry.get("scene3d")
        if isinstance(cached, tuple) and len(cached) == 2 and isinstance(cached[0], dict) and cached[0].get("artifact"):
            if raw_queries:
                artifact_ref = cached[0]["artifact"]
            elif isinstance(cached[1], dict) and cached[1].get("status") == "conditional" and isinstance(cached[1].get("value"), dict) and cached[1]["value"].get("artifact"):
                reused_res = deepcopy(cached[1])
                reused_res["duration_s"] = time.monotonic() - started
                return reused_res, None
        elif isinstance(memo_entry.get("scene3d_lazy"), dict):
            h_cloud, h_bytes, h_res = ensure_scene3d_hydrated(
                runtime,
                obs_id,
                camera_id=requested_camera_id,
                timeout_s=timeout_s,
                priority=priority,
            )
            if isinstance(h_cloud, dict) and h_cloud.get("artifact"):
                if not raw_queries and isinstance(h_res, dict) and isinstance(h_res.get("value"), dict):
                    out_res = deepcopy(h_res)
                    out_res["duration_s"] = time.monotonic() - started
                    return out_res, None
                artifact_ref = h_cloud["artifact"]
                hydrated_bytes = h_bytes
            else:
                reason = (h_res.get("reason") if isinstance(h_res, dict) else None) or "scene3d_unavailable:lazy_hydrate_failed"
                result.update(status="unknown", reason=str(reason)[:200])
                result["duration_s"] = time.monotonic() - started
                return result, None

    if artifact_ref is not None:
        import zipfile
        try:
            data = hydrated_bytes if hydrated_bytes is not None else _resolve_cloud_artifact(runtime, artifact_ref)
            cloud, query_results = execute_cloud_queries(runtime, data, raw_queries or [{"op": "info"}], observation_id=obs_id)
            info = cloud.info()
        except (ServiceError, ValueError, OSError, zipfile.BadZipFile, EOFError) as error:
            result.update(status="unknown", reason="scene3d_unavailable:" + str(error)[:200])
            result["duration_s"] = time.monotonic() - started
            return result, None
        value = dict(source=SOURCE, measured=False, camera_id=camera_id, artifact=artifact_ref,
                     points=info["n"], voxel_m=round(float(info["voxel_m"]), 4),
                     table_z=round(float(info["table_z"]), 4), bbox=info["bbox"],
                     query_results=query_results)
        if request.get("query") is not None and len(query_results) == 1:
            value["query_result"] = query_results[0]
        if raw_queries and all(isinstance(r, dict) and r.get("status") == "error" for r in query_results):
            result.update(
                status="unknown",
                value=value,
                reason="all_cloud_queries_failed:" + str(query_results[0].get("error", "error"))[:160],
                assumptions=["VGGT-Omega monocular depth point cloud queried in-process via scene3d_helpers."],
            )
        else:
            result.update(status="conditional", value=value,
                          assumptions=["VGGT-Omega monocular depth point cloud queried in-process via scene3d_helpers."])
        result["duration_s"] = time.monotonic() - started
        return result, None
    full = {**request, "camera_id": camera_id, **runtime.identity, "schema_version": "0.1"}
    tools = GeometryTools(runtime.scene, settings=runtime.image_settings, profile=profile)
    limit = float(features.vggt_timeout_s if timeout_s is None else timeout_s)
    try:
        obs_id_req = request.get("observation_id")
        if not isinstance(obs_id_req, str) or not obs_id_req:
            raise ValueError("invalid_observation_id")
        try:
            observation = runtime.scene.observation(runtime.identity, obs_id_req)
        except KeyError as exc:
            raise ValueError("unknown_observation") from exc
        if not requested_camera_id:
            preferred = default_camera(runtime, observation)
            obs_cam_ids = {c.get("camera_id") for c in (observation.get("cameras") or []) if isinstance(c, dict)}
            camera_id = (
                preferred
                if preferred in obs_cam_ids
                else select_primary_fixed_camera_id(
                    observation, resolve_json=getattr(runtime.scene, "resolve_json", None)
                )
            )
            full["camera_id"] = camera_id
        camera = tools.camera(full, full["observation_id"], camera_id)
        try:
            _, image_bytes = runtime.scene.resolve_artifact(camera["frame"]["rgb_ref"])
        except KeyError as exc:
            raise ValueError("unknown_artifact") from exc
        rectified = rectified_cached(camera, image_bytes)   # pinhole service: distorted cameras are sent undistorted
        image_bytes = rectified.image_bytes
        segments = robot_segments(tools, full, observation, profile.gripper.mask_segment)
        voxel = float(request.get("voxel_m") or features.scene3d_voxel_m)
        support_z = effective_support_z_m(features, camera, profile)
        cache_key = make_image_cache_key(rectified.sha256, camera["K"], camera["T"], support_z)
        base_body = dict(
            K=np.asarray(camera["K"]).tolist(),
            T_world_camera=np.asarray(camera["T"]).tolist(),
            support_z_m=support_z,
            voxel_m=voxel,
            robot_segments_m=segments,
            robot_radius_m=LINK_RADIUS_M,
            params=dict(z_above=float(features.scene3d_z_above_m), z_below=float(features.scene3d_z_below_m)),
            timeout_s=limit,
        )
        from .object_table import camera_prior_support_surfaces
        prior_surfaces = camera_prior_support_surfaces(camera)
        if prior_surfaces:
            base_body["prior_support_surfaces"] = list(prior_surfaces)
        ep_id = (getattr(runtime, "identity", None) or {}).get("episode_id")
        if persistent_tracking_enabled(runtime) and ep_id:
            base_body["session_id"] = str(ep_id)
        if include_wrist_views or include_progress_wrist_views:
            main_K_arr = np.asarray(camera["K"], dtype=np.float64)
            main_T_arr = np.asarray(camera["T"], dtype=np.float64)
            frame_doc = camera.get("frame") if isinstance(camera.get("frame"), dict) else {}
            main_h = int(frame_doc.get("height") or max(1, round(2.0 * float(main_K_arr[1, 2]))))
            main_w = int(frame_doc.get("width") or max(1, round(2.0 * float(main_K_arr[0, 2]))))
            extra_views, progress_obs_ids = _collect_wrist_extra_views(
                runtime,
                tools,
                full,
                observation,
                camera_id,
                include_current_wrist_views=include_wrist_views,
                include_progress_wrist_views=include_progress_wrist_views,
                filter_idle_by_frustum=bool(auto_filter_wrist_views),
                main_K=main_K_arr,
                main_T=main_T_arr,
                main_hw=(main_h, main_w),
                support_z_m=support_z,
            )
            if extra_views:
                base_body["extra_views"] = extra_views
            if progress_obs_ids:
                merged_segments = list(segments)
                for hist_obs_id in progress_obs_ids:
                    hist_obs = runtime.scene.observation(runtime.identity, hist_obs_id)
                    merged_segments.extend(
                        robot_segments(tools, {**full, "observation_id": hist_obs_id}, hist_obs, profile.gripper.mask_segment)
                    )
                unique_segs = {
                    json.dumps(np.round(np.asarray(seg), 4).tolist()): seg
                    for seg in merged_segments
                }
                segments = list(unique_segs.values())
                base_body["robot_segments_m"] = segments
        eff_priority = normalize_priority(priority)
        if eff_priority is not None:
            base_body["priority"] = eff_priority
        if base_body.get("session_id"):
            mark_active = getattr(runtime, "mark_perception_session_active", None)
            if callable(mark_active):
                mark_active(base_body["session_id"])
        endpoint = runtime_endpoint(runtime)
        use_std_transport = urllib.request.urlopen is _STDLIB_URLOPEN and query_service is _DEFAULT_QUERY_SERVICE
        if use_std_transport and should_try_points_sha256(endpoint, cache_key):
            sha_body = dict(base_body, image_sha256=rectified.sha256)
            t_call = time.monotonic()
            try:
                answer = query_service(endpoint, sha_body, limit, slack_s)
            except ImageCacheMiss as miss:
                evict_cached_image_key(endpoint, cache_key, legacy_unsupported=miss.legacy)
                rem_limit = max(0.05, limit - (time.monotonic() - t_call))
                full_body = dict(
                    base_body,
                    image_b64=base64.b64encode(image_bytes).decode("ascii"),
                    timeout_s=rem_limit,
                )
                answer = query_service(endpoint, full_body, rem_limit, slack_s)
                note_image_uploaded(endpoint, cache_key, answer=answer)
        else:
            full_body = dict(base_body, image_b64=base64.b64encode(image_bytes).decode("ascii"))
            answer = query_service(endpoint, full_body, limit, slack_s)
            if use_std_transport:
                note_image_uploaded(endpoint, cache_key, answer=answer)
        data = map_npz_uv(base64.b64decode(answer["npz_b64"]), rectified)   # uv in the original image
        from . import scene3d_helpers as s3
        parsed_cloud = s3.from_bytes(data)
        bbox, above = answer.get("bbox_m"), answer.get("bbox_above_support_m")
        value = dict(source=SOURCE, measured=False, camera_id=camera_id, artifact=None, points=int(answer.get("n_points", 0)),
                     points_above_table=int(answer.get("n_above_support", 0)), near_robot=int(answer.get("n_robot", 0)),
                     voxel_m=round(float(answer.get("voxel_m", voxel)), 4),
                     table_z=round(float(answer.get("support_z_m", support_z)), 4),
                     bbox=[_r(bbox[0]), _r(bbox[1])] if bbox else None,
                     bbox_above_table=[_r(above[0]), _r(above[1])] if above else None,
                     usage=USAGE, api=list(s3.api_for(ik_prefilter_staged(profile))))
        if isinstance(answer.get("fused_views"), list):
            value["fused_views"] = [str(v) for v in answer["fused_views"]]
        if answer.get("multiview_residual_m") is not None:
            value["multiview_residual_m"] = round(float(answer["multiview_residual_m"]), 4)
        if raw_queries:
            _, query_results = execute_cloud_queries(runtime, parsed_cloud, raw_queries, observation_id=obs_id)
            value["query_results"] = query_results
            if request.get("query") is not None and len(query_results) == 1:
                value["query_result"] = query_results[0]
    except (ServiceError, ValueError, OSError, EOFError) as error:
        err_text = str(error)[:200]
        if isinstance(error, ValueError) and (err_text.startswith("invalid_") or err_text.startswith("voxel_m")):
            result.update(status="invalid_input", reason=err_text)
        else:
            result.update(status="unknown", reason="scene3d_unavailable:" + err_text)
        result["duration_s"] = time.monotonic() - started
        return result, None
    if raw_queries and all(isinstance(r, dict) and r.get("status") == "error" for r in value.get("query_results", ())):
        result.update(
            status="unknown",
            value=value,
            reason="all_cloud_queries_failed:" + str(value["query_results"][0].get("error", "error"))[:160],
            frame_ids=[camera["frame"]["frame_id"]],
            assumptions=["VGGT-Omega monocular depth of one image, back-projected with the calibrated camera and "
                         "scaled so the fitted table plane lies at table_z; no per-object correction."],
        )
    else:
        result.update(status="conditional", value=value, frame_ids=[camera["frame"]["frame_id"]],
                      assumptions=["VGGT-Omega monocular depth of one image, back-projected with the calibrated camera and "
                                   "scaled so the fitted table plane lies at table_z; no per-object correction."])
    result["diagnostics"] = dict(service_version=answer.get("version"), latency_s=time.monotonic() - started,
                                 service_timing=answer.get("timing"), npz_bytes=len(data), cache_hit=answer.get("cache_hit"),
                                 n_pixels_kept=answer.get("n_pixels_kept"), support_fit=answer.get("support_fit"),
                                 scale=answer.get("scale"), robot_segments=len(segments),
                                 fused_views=answer.get("fused_views"),
                                 multiview_residual_m=answer.get("multiview_residual_m"))
    result["duration_s"] = time.monotonic() - started
    return result, data


def _build_rgbd_cloud_from_runtime(runtime, obs_id: str, profile) -> tuple[Any, str] | None:
    """When calibrated metric RGB-D is available on ``obs_id``, back-project into an ``s3.Cloud``."""
    try:
        from ...core.observation_policy import allows_depth
        from ...robot.model.geometry import GeometryTools
        from ..depth.depth_capture import validate_depth_archive
        from . import scene3d_helpers as s3
        from .object_table import LINK_RADIUS_M, default_camera, effective_support_z_m, robot_segments
        import cv2
    except Exception:
        return None

    obs_prof = getattr(runtime, "observation_profile", None)
    if obs_prof is not None and not allows_depth(obs_prof):
        return None
    scene = getattr(runtime, "scene", None)
    identity = getattr(runtime, "identity", None) or {}
    if scene is None:
        return None
    try:
        observation = scene.observation(identity, obs_id)
    except Exception:
        return None
    cam_id = default_camera(runtime, observation)
    cams = [c for c in (observation.get("cameras") or []) if isinstance(c, dict)]
    if not any(c.get("camera_id") == cam_id and c.get("depth_ref") for c in cams):
        depth_cams = [c["camera_id"] for c in cams if c.get("camera_id") and c.get("depth_ref")]
        if not depth_cams:
            return None
        cam_id = depth_cams[0]
    try:
        tools = GeometryTools(scene, settings=getattr(runtime, "image_settings", None), profile=profile)
        cam = tools.camera({**identity, "observation_id": obs_id, "camera_id": cam_id}, obs_id, cam_id)
        frame = cam.get("frame") or {}
        depth_ref = frame.get("depth_ref")
        if not depth_ref:
            return None
        meta, raw = scene.resolve_artifact(depth_ref)
        if meta.get("access_scope") not in (None, "actor"):
            return None
        depth, valid = validate_depth_archive(raw, frame)
    except Exception:
        return None

    vs, us = np.nonzero(valid & np.isfinite(depth) & (depth > 0.05) & (depth < 2.5))
    if len(us) == 0:
        return None
    max_pts = 8192
    if len(us) > max_pts:
        idx = np.linspace(0, len(us) - 1, max_pts, dtype=int)
        us, vs = us[idx], vs[idx]
    pixels = np.column_stack((us.astype(np.float64), vs.astype(np.float64)))
    z_vals = depth[vs, us].astype(np.float64)
    uv_norm = cv2.undistortPoints(pixels.reshape(-1, 1, 2), np.asarray(cam["K"], dtype=np.float64), np.asarray(cam.get("D") if cam.get("D") is not None else np.zeros(5), dtype=np.float64)).reshape(-1, 2)
    local_pts = np.column_stack((uv_norm, np.ones(len(uv_norm), dtype=np.float64))) * z_vals[:, None]
    t_wc = np.asarray(cam["T"], dtype=np.float64)
    xyz = local_pts @ t_wc[:3, :3].T + t_wc[:3, 3]

    robot_mask = np.zeros(len(xyz), dtype=bool)
    try:
        segs = robot_segments(tools, {**identity, "observation_id": obs_id}, observation, profile.gripper.mask_segment)
        for seg in segs:
            p0 = np.asarray(seg[0], dtype=np.float64)
            p1 = np.asarray(seg[1], dtype=np.float64)
            ab = p1 - p0
            denom = float(np.dot(ab, ab))
            if denom <= 1e-12:
                d = np.linalg.norm(xyz - p0[None, :], axis=1)
            else:
                t_proj = np.clip(((xyz - p0[None, :]) @ ab) / denom, 0.0, 1.0)
                proj = p0[None, :] + t_proj[:, None] * ab[None, :]
                d = np.linalg.norm(xyz - proj, axis=1)
            robot_mask |= d <= float(LINK_RADIUS_M)
    except Exception:
        pass

    features = getattr(getattr(runtime, "config", None), "features", None)
    sup_z = effective_support_z_m(features, cam, profile) if features is not None else float(np.percentile(xyz[~robot_mask, 2], 15) if np.any(~robot_mask) else np.min(xyz[:, 2]))
    cloud = s3.Cloud(
        dict(
            xyz=xyz.astype(np.float32),
            conf=np.full(len(xyz), 240, dtype=np.uint8),
            uv=pixels.astype(np.uint16),
            count=np.ones(len(xyz), dtype=np.uint16),
            robot=robot_mask,
            support_z=float(sup_z),
            voxel_m=0.005,
            image_size=[int(cam["width"]), int(cam["height"])],
        )
    )
    return cloud, "calibrated_rgbd"


def compute_placement_candidates(
    *,
    runtime_or_cloud,
    target_surface_or_object_id,
    held_dims_m=(0.05, 0.05, 0.05),
    observation_id=None,
    profile=None,
    contract=None,
    arm=None,
    max_candidates=5,
) -> dict:
    """Compute collision-free, N-DoF IK-screened placement candidates on a surface or hollow container.

    Works seamlessly on both calibrated RGB-D clouds and VGGT ``scene3d`` clouds, enforces
    Rim-Safe Hollow-Cavity Carving (§1.2.3: ``r_cav >= max(0.015 m, 0.5 * r_held)`` & ``N >= 6``),
    and strictly anonymizes/filters ``support_surfaces`` (Gate 7: ``inlier_count >= min_inliers``,
    zero ``surf_<mujoco>`` body/geom identifiers).
    """
    from copy import deepcopy
    from . import scene3d_helpers as s3
    from ._embodiment_adapter import extract_embodiment_spec, extract_run_contract
    from .clearance_oracle import evaluate_rim_safe_hollow_cavity
    from .geometry_ops import OBB3D, obb_to_points_signed_distance
    from .object_table import sanitize_support_surfaces_payload
    from .pointcloud_field import PointCloudSpatialField
    from .pose_math import matrix_to_quat_xyzw, quat_xyzw_to_angles_deg

    target_raw = str(target_surface_or_object_id or "").strip()
    if not target_raw or (
        target_raw.startswith("surf_")
        and not (len(target_raw) > 5 and target_raw[5:].isdigit())
    ):
        return dict(
            status="invalid_target",
            target_id=None,
            reason="unknown_or_unverified_target_id",
            candidates=[],
        )

    dims = list(held_dims_m) if isinstance(held_dims_m, (list, tuple, np.ndarray)) and len(held_dims_m) >= 3 else [0.05, 0.05, 0.05]
    held_l = max(0.004, float(dims[0]))
    held_w = max(0.004, float(dims[1]))
    held_h = max(0.004, float(dims[2]))
    r_held = 0.5 * max(held_l, held_w)
    max_k = max(1, min(16, int(max_candidates)))

    cloud_obj = None
    cloud_source = "point_cloud"
    ot_dict: dict | None = None
    raw_surfaces: list = []
    robot_state: dict | None = None
    t_world_bases: dict[str, np.ndarray] = {}
    eff_contract = contract
    eff_profile = profile

    is_runtime = (
        runtime_or_cloud is not None
        and not isinstance(runtime_or_cloud, (dict, bytes, bytearray, str, s3.Cloud, PointCloudSpatialField, np.ndarray))
        and (hasattr(runtime_or_cloud, "scene") or hasattr(runtime_or_cloud, "store") or hasattr(runtime_or_cloud, "latest"))
    )

    if is_runtime:
        rt = runtime_or_cloud
        if eff_contract is None:
            eff_contract = extract_run_contract(rt)
        if eff_profile is None:
            eff_profile = embodiment_of(rt)
        latest = getattr(rt, "latest", None)
        obs_id = observation_id or (latest.get("observation_id") if isinstance(latest, dict) else None)
        obs_bundle = latest if (isinstance(latest, dict) and latest.get("observation_id") == obs_id) else None
        if obs_bundle is None and obs_id and hasattr(rt, "store"):
            try:
                obs_bundle = rt.store.read("observation", obs_id)
            except Exception:
                obs_bundle = None
        if obs_bundle is None and obs_id and hasattr(rt, "scene"):
            try:
                obs_bundle = rt.scene.observation(getattr(rt, "identity", {}), obs_id)
            except Exception:
                obs_bundle = None
        if isinstance(obs_bundle, dict):
            robot_state = obs_bundle.get("robot_state")
            if not isinstance(robot_state, dict) and isinstance(obs_bundle.get("robot_state_ref"), str) and hasattr(rt, "store"):
                try:
                    import json as _json
                    _, raw_rs = rt.store.resolve_artifact(obs_bundle["robot_state_ref"], allowed_scopes=("actor",))
                    parsed_rs = _json.loads(raw_rs)
                    if isinstance(parsed_rs, dict):
                        robot_state = parsed_rs
                except Exception:
                    pass
            rm = obs_bundle.get("robot_model")
            if not isinstance(rm, dict) and isinstance(obs_bundle.get("robot_model_ref"), str) and hasattr(rt, "store"):
                try:
                    import json as _json
                    _, raw_rm = rt.store.resolve_artifact(obs_bundle["robot_model_ref"], allowed_scopes=("actor",))
                    parsed_rm = _json.loads(raw_rm)
                    if isinstance(parsed_rm, dict):
                        rm = parsed_rm
                except Exception:
                    pass
            if isinstance(rm, dict) and rm.get("T_world_base") is not None:
                tb = np.asarray(rm["T_world_base"], dtype=np.float64).reshape(4, 4)
                for a_id in getattr(eff_profile, "arms", ("right",)):
                    t_world_bases[str(a_id)] = tb

        if obs_id:
            wobs = None
            memo_entry = {}
            try:
                from ..world_model import get_world_observation

                wobs = get_world_observation(rt, obs_id)
                if wobs is not None:
                    tbl_attr = getattr(wobs, "table_dict", None)
                    wobs_tbl = tbl_attr() if callable(tbl_attr) else (getattr(wobs, "raw_table_dict", None) or tbl_attr)
                    if isinstance(wobs_tbl, dict):
                        ot_dict = dict(wobs_tbl)
            except Exception:
                wobs = None

            try:
                from .obs3d import _memo

                memo_entry = _memo(rt, obs_id) or {}
                if ot_dict is None and isinstance(memo_entry.get("object_table"), tuple) and memo_entry["object_table"]:
                    if isinstance(memo_entry["object_table"][0], dict):
                        ot_dict = dict(memo_entry["object_table"][0])
                elif ot_dict is None and isinstance(memo_entry.get("object_table"), dict):
                    ot_dict = dict(memo_entry["object_table"])
            except Exception:
                pass
            if ot_dict is None and isinstance(obs_bundle, dict) and isinstance(obs_bundle.get("object_table"), dict):
                ot_dict = dict(obs_bundle["object_table"])
            if ot_dict is not None:
                if "rows" not in ot_dict and isinstance(ot_dict.get("objects"), list):
                    ot_dict["rows"] = [
                        dict(
                            r,
                            length=r.get("length", r.get("length_m")),
                            width=r.get("width", r.get("width_m")),
                        )
                        if isinstance(r, dict)
                        else r
                        for r in ot_dict["objects"]
                    ]
                if isinstance(ot_dict.get("support_surfaces"), list):
                    raw_surfaces = [
                        (
                            {
                                **s,
                                "surface_id": s.get("surface_id") or s.get("id") or "",
                                "origin_m": s.get("origin_m") or s.get("centroid_m"),
                            }
                            if isinstance(s, dict)
                            else s
                        )
                        for s in ot_dict["support_surfaces"]
                    ]

            try:
                rgbd_pair = _build_rgbd_cloud_from_runtime(rt, obs_id, eff_profile)
                if rgbd_pair is not None:
                    cloud_obj, cloud_source = rgbd_pair
                else:
                    art_ref = None
                    wobs_art = getattr(wobs, "cloud_artifact_ref", None) if wobs is not None else None
                    if wobs_art:
                        art_ref = wobs_art
                    elif isinstance(memo_entry.get("scene3d"), tuple) and memo_entry["scene3d"] and isinstance(memo_entry["scene3d"][0], dict):
                        art_ref = memo_entry["scene3d"][0].get("artifact")
                    if art_ref is not None:
                        cloud_obj = s3.from_bytes(_resolve_cloud_artifact(rt, art_ref))
                        cloud_source = "vggt_scene3d"
                    elif isinstance(memo_entry.get("scene3d_lazy"), dict):
                        from .obs3d import ensure_scene3d_hydrated
                        _, h_bytes, _ = ensure_scene3d_hydrated(rt, obs_id)
                        if h_bytes is not None:
                            cloud_obj = s3.from_bytes(h_bytes)
                            cloud_source = "vggt_scene3d"
                    elif getattr(getattr(getattr(rt, "config", None), "features", None), "vggt_endpoint", None):
                        q_res, q_bytes = scene3d_query(rt, {"observation_id": obs_id})
                        if q_bytes is not None:
                            cloud_obj = s3.from_bytes(q_bytes)
                            cloud_source = "vggt_scene3d"
            except Exception:
                pass
    elif isinstance(runtime_or_cloud, PointCloudSpatialField):
        field_in = runtime_or_cloud
        cloud_obj = field_in.cloud if isinstance(field_in.cloud, s3.Cloud) else (s3.load(field_in.cloud) if field_in.cloud is not None else None)
        ot_dict = dict(
            rows=[o.to_dict() for o in field_in.objects.values()],
            table_z=field_in.table_z,
            grasp_hints={k: {"cavity_depth_m": v} for k, v in field_in.cavity_depths_m.items()},
            surface_slices_m=deepcopy(field_in.surface_slices_m),
        )
    elif isinstance(runtime_or_cloud, dict):
        cloud_in = runtime_or_cloud.get("cloud", runtime_or_cloud.get("cloud_npz"))
        if isinstance(cloud_in, s3.Cloud):
            cloud_obj = cloud_in
        elif cloud_in is not None:
            cloud_obj = s3.load(cloud_in)
        elif "xyz" in runtime_or_cloud:
            xyz_arr = np.asarray(runtime_or_cloud["xyz"], dtype=np.float32).reshape(-1, 3)
            sup = float(runtime_or_cloud.get("table_z", runtime_or_cloud.get("support_z", np.min(xyz_arr[:, 2]) if len(xyz_arr) else 0.0)))
            cloud_obj = s3.Cloud(
                dict(
                    xyz=xyz_arr,
                    conf=np.full(len(xyz_arr), 240, dtype=np.uint8),
                    uv=np.zeros((len(xyz_arr), 2), dtype=np.uint16),
                    count=np.ones(len(xyz_arr), dtype=np.uint16),
                    robot=np.zeros(len(xyz_arr), dtype=bool),
                    support_z=sup,
                    voxel_m=float(runtime_or_cloud.get("voxel_m", 0.005)),
                    image_size=[256, 256],
                )
            )
        cloud_source = str(runtime_or_cloud.get("cloud_source") or "point_cloud")
        if isinstance(runtime_or_cloud.get("object_table"), dict):
            ot_dict = dict(runtime_or_cloud["object_table"])
        if isinstance(runtime_or_cloud.get("support_surfaces"), list):
            raw_surfaces = list(runtime_or_cloud["support_surfaces"])
        elif ot_dict is not None and isinstance(ot_dict.get("support_surfaces"), list):
            raw_surfaces = list(ot_dict["support_surfaces"])
        if isinstance(runtime_or_cloud.get("robot_state"), dict):
            robot_state = runtime_or_cloud["robot_state"]
        if isinstance(runtime_or_cloud.get("T_world_bases"), dict):
            t_world_bases = {str(k): np.asarray(v, dtype=np.float64).reshape(4, 4) for k, v in runtime_or_cloud["T_world_bases"].items()}
    elif isinstance(runtime_or_cloud, s3.Cloud):
        cloud_obj = runtime_or_cloud
    elif runtime_or_cloud is not None:
        cloud_obj = s3.load(runtime_or_cloud)

    if eff_contract is None and eff_profile is not None:
        eff_contract = extract_run_contract(eff_profile)
    spec = extract_embodiment_spec(eff_contract if eff_contract is not None else eff_profile)

    sanitized_surfaces, _ = sanitize_support_surfaces_payload(raw_surfaces, min_inliers=24)
    ot_tz = (
        ot_dict.get("table_z", ot_dict.get("table_z_m", ot_dict.get("support_z_m")))
        if isinstance(ot_dict, dict)
        else None
    )
    table_z_est = (
        float(ot_tz)
        if isinstance(ot_tz, (int, float))
        else (float(cloud_obj.table) if cloud_obj is not None else None)
    )
    if table_z_est is None and sanitized_surfaces:
        table_surf = next((s for s in sanitized_surfaces if s["surface_id"] == "table"), sanitized_surfaces[0])
        table_z_est = float(table_surf.get("z_m", table_surf["origin_m"][2]))

    pc_field = PointCloudSpatialField(
        objects=ot_dict,
        cloud=cloud_obj,
        table_z=table_z_est,
        robot_state=robot_state,
        surface_slices_m=(ot_dict.get("surface_slices_m") if isinstance(ot_dict, dict) else None),
        profile=eff_profile,
    )

    is_hollow = False
    cavity_guard_reason = None
    inner_safe_r = None
    normal_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    support_z_m: float = float(table_z_est) if table_z_est is not None else 0.0
    sample_xy_list: list[np.ndarray] = []
    plane_origin = np.array([0.0, 0.0, support_z_m], dtype=np.float64)

    if target_raw == "table" or (target_raw.startswith("surf_") and target_raw[5:].isdigit()):
        matched_surf = next((s for s in sanitized_surfaces if s["surface_id"] == target_raw), None)
        if matched_surf is None and target_raw != "table":
            return dict(
                status="unavailable",
                target_id=target_raw,
                reason="target_surface_not_verified",
                cloud_source=cloud_source,
                support_surfaces=sanitized_surfaces,
                candidates=[],
            )
        if matched_surf is not None:
            plane_origin = np.asarray(matched_surf["origin_m"], dtype=np.float64)
            normal_w = np.asarray(matched_surf["normal_world"], dtype=np.float64)
            n_norm = float(np.linalg.norm(normal_w))
            normal_w = (normal_w / n_norm) if n_norm > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if normal_w[2] < 0.0:
                normal_w = -normal_w
            support_z_m = float(matched_surf.get("z_m", matched_surf["origin_m"][2]))
            poly = matched_surf.get("polygon_xy_m")
            if isinstance(poly, list) and len(poly) >= 3:
                poly_arr = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                lo_xy = np.min(poly_arr, axis=0) + max(0.010, r_held)
                hi_xy = np.max(poly_arr, axis=0) - max(0.010, r_held)
            elif isinstance(matched_surf.get("polygon_uv_m"), list) and len(matched_surf["polygon_uv_m"]) >= 3:
                uv_arr = np.asarray(matched_surf["polygon_uv_m"], dtype=np.float64).reshape(-1, 2)
                span_uv = np.max(uv_arr, axis=0) - np.min(uv_arr, axis=0)
                lo_xy = plane_origin[:2] - np.maximum(0.02, 0.5 * span_uv - r_held)
                hi_xy = plane_origin[:2] + np.maximum(0.02, 0.5 * span_uv - r_held)
            else:
                sx, sy = (matched_surf.get("span_xy_m") or [0.30, 0.30])[:2]
                lo_xy = plane_origin[:2] - np.array([max(0.02, 0.5 * float(sx) - r_held), max(0.02, 0.5 * float(sy) - r_held)])
                hi_xy = plane_origin[:2] + np.array([max(0.02, 0.5 * float(sx) - r_held), max(0.02, 0.5 * float(sy) - r_held)])
        else:
            if cloud_obj is not None and len(cloud_obj.xyz) >= 6:
                try:
                    pf = s3.fit_surface_plane(cloud_obj, radius=0.25)
                    plane_origin = np.asarray(pf["centroid_m"], dtype=np.float64)
                    normal_w = np.asarray(pf["normal_world"], dtype=np.float64)
                    support_z_m = float(plane_origin[2])
                except Exception:
                    pass
                valid_pts = cloud_obj.xyz[~cloud_obj.robot]
                if len(valid_pts) > 0:
                    lo_xy = np.percentile(valid_pts[:, :2], 15, axis=0) + r_held
                    hi_xy = np.percentile(valid_pts[:, :2], 85, axis=0) - r_held
                else:
                    lo_xy = np.array([-0.15, -0.25], dtype=np.float64)
                    hi_xy = np.array([0.25, 0.15], dtype=np.float64)
            else:
                lo_xy = np.array([-0.15, -0.25], dtype=np.float64)
                hi_xy = np.array([0.25, 0.15], dtype=np.float64)

        center_xy = 0.5 * (lo_xy + hi_xy)
        sample_xy_list.append(center_xy)
        if np.all(hi_xy > lo_xy + 1e-4):
            gx = np.linspace(float(lo_xy[0]), float(hi_xy[0]), 5)
            gy = np.linspace(float(lo_xy[1]), float(hi_xy[1]), 5)
            for xv in gx:
                for yv in gy:
                    sample_xy_list.append(np.array([xv, yv], dtype=np.float64))
    else:
        target_obj = pc_field.objects.get(target_raw)
        if target_obj is None:
            return dict(
                status="unavailable",
                target_id=target_raw,
                reason=f"target_object_not_found:{target_raw}",
                cloud_source=cloud_source,
                candidates=[],
            )
        cav_eval = evaluate_rim_safe_hollow_cavity(pc_field, target_obj, r_held_m=r_held)
        if cav_eval["carved"]:
            is_hollow = True
            inner_safe_r = float(cav_eval["r_cav_m"])
            support_z_m = float(cav_eval["floor_z_m"])
            open_xy = np.asarray(cav_eval["opening_center_xy_m"], dtype=np.float64)
            plane_origin = np.array([float(open_xy[0]), float(open_xy[1]), support_z_m], dtype=np.float64)
            normal_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            sample_xy_list.append(open_xy)
            usable_r = max(0.0, inner_safe_r - 0.5 * min(held_l, held_w))
            if usable_r >= 0.004:
                for ring_r in (0.5 * usable_r, usable_r):
                    for ang_i in range(8):
                        th = 2.0 * math.pi * float(ang_i) / 8.0
                        sample_xy_list.append(open_xy + ring_r * np.array([math.cos(th), math.sin(th)], dtype=np.float64))
        elif cav_eval["is_cavity_candidate"]:
            is_hollow = False
            cavity_guard_reason = str(cav_eval["reason"])
            inner_safe_r = float(cav_eval["r_cav_m"])
            return dict(
                status="no_collision_free_candidates",
                target_id=target_raw,
                cloud_source=cloud_source,
                is_hollow_cavity=False,
                cavity_guard_reason=cavity_guard_reason,
                inner_safe_radius_m=round(inner_safe_r, 4),
                support_z_m=round(float(target_obj.top_z), 4),
                surface_normal_world=[0.0, 0.0, 1.0],
                candidates=[],
            )
        else:
            support_z_m = float(target_obj.top_z)
            plane_origin = np.array([float(target_obj.centre_m[0]), float(target_obj.centre_m[1]), support_z_m], dtype=np.float64)
            if cloud_obj is not None and len(cloud_obj.xyz) >= 6:
                try:
                    pf = s3.fit_surface_plane(cloud_obj, target_raw, objects=ot_dict)
                    normal_w = np.asarray(pf["normal_world"], dtype=np.float64)
                    plane_origin = np.asarray(pf["centroid_m"], dtype=np.float64)
                    support_z_m = float(plane_origin[2])
                except Exception:
                    normal_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            sample_xy_list.append(plane_origin[:2].copy())
            hx = max(0.0, 0.5 * float(target_obj.length) - max(0.008, 0.5 * held_l))
            hy = max(0.0, 0.5 * float(target_obj.width) - max(0.008, 0.5 * held_w))
            if hx > 0.004 or hy > 0.004:
                axes_2d = target_obj.world_axes()[:2, :2]
                for sx_f in (-hx, 0.0, hx):
                    for sy_f in (-hy, 0.0, hy):
                        if sx_f == 0.0 and sy_f == 0.0:
                            continue
                        off = axes_2d @ np.array([sx_f, sy_f], dtype=np.float64)
                        sample_xy_list.append(plane_origin[:2] + off)

    # Deduplicate XY samples deterministically
    unique_xy: list[np.ndarray] = []
    seen_keys: set[tuple[int, int]] = set()
    for xy in sample_xy_list:
        key = (int(round(float(xy[0]) * 500.0)), int(round(float(xy[1]) * 500.0)))
        if key not in seen_keys:
            seen_keys.add(key)
            unique_xy.append(xy)

    # Build orthonormal frame on support plane
    up_n = normal_w / max(float(np.linalg.norm(normal_w)), 1e-9)
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(up_n[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    tan_x = ref_x - float(np.dot(ref_x, up_n)) * up_n
    tan_x /= max(float(np.linalg.norm(tan_x)), 1e-9)
    tan_y = np.cross(up_n, tan_x)
    tan_y /= max(float(np.linalg.norm(tan_y)), 1e-9)
    cand_axes = np.column_stack([tan_x, tan_y, up_n])

    # Clutter cloud points above support surface (excluding target object itself)
    clutter_pts = np.empty((0, 3), dtype=np.float64)
    if cloud_obj is not None and len(cloud_obj.xyz) > 0 and (target_raw == "table" or target_raw.startswith("surf_")):
        valid_m = (~cloud_obj.robot) & (cloud_obj.conf >= 0.1)
        pts_all = np.asarray(cloud_obj.xyz[valid_m], dtype=np.float64)
        if len(pts_all) > 0:
            signed_h = (pts_all - plane_origin[None, :]) @ up_n
            clutter_pts = pts_all[(signed_h > 0.014) & (signed_h < 0.30)]

    # Optional N-DoF Pinocchio IK model
    pin_model = None
    pose_forms = frozenset(
        getattr(spec, "pose_input_forms", None)
        or getattr(eff_profile, "pose_inputs", None)
        or ("grasp_angles",)
    )
    max_chain_dof = max((ch.dof for ch in spec.chains if ch.end_effector is not None), default=6) if spec is not None else 6
    if "jaw_grasp_centre" in pose_forms:
        pose_mode = "jaw_grasp_centre"
    elif max_chain_dof <= 4 or "position_m_only" in pose_forms:
        pose_mode = "position_m_only"
    elif "grasp_angles" in pose_forms:
        pose_mode = "grasp_angles"
    else:
        pose_mode = "quaternion_xyzw"
    arm_ids = [str(arm)] if arm else ["right"]
    if spec is not None:
        if not arm:
            arm_ids = list(spec.arm_ids) if spec.arm_ids else ["right"]
        try:
            from ...robot.model.universal_pinocchio import get_universal_pinocchio_model
            pin_model = get_universal_pinocchio_model(spec)
        except Exception:
            pin_model = None

    q_live_by_arm: dict[str, np.ndarray] = {}
    if isinstance(robot_state, dict) and isinstance(robot_state.get("arms"), dict):
        for a_id in arm_ids:
            ad = robot_state["arms"].get(a_id)
            if isinstance(ad, dict) and isinstance(ad.get("q_rad"), (list, tuple)):
                q_live_by_arm[a_id] = np.asarray(ad["q_rad"], dtype=np.float64)

    scored_candidates: list[tuple[tuple, dict]] = []
    release_gap_m = 0.005
    nz_safe = float(up_n[2]) if abs(float(up_n[2])) > 0.15 else 1.0

    for xy in unique_xy:
        z_surf = float(plane_origin[2]) - (
            float(up_n[0]) * (float(xy[0]) - float(plane_origin[0]))
            + float(up_n[1]) * (float(xy[1]) - float(plane_origin[1]))
        ) / nz_safe
        support_pt = np.array([float(xy[0]), float(xy[1]), z_surf], dtype=np.float64)
        place_center = support_pt + (0.5 * held_h + release_gap_m) * up_n
        held_obb = OBB3D(
            place_center,
            cand_axes,
            np.array([0.5 * held_l, 0.5 * held_w, 0.5 * held_h], dtype=np.float64),
            label="held_preview",
        )

        min_clr = 0.25
        blocked = False
        for oid, other in pc_field.objects.items():
            if other.held_by_arm is not None:
                continue
            if oid == target_raw and not is_hollow:
                continue
            d_obj = pc_field.object_signed_distance(held_obb, other)
            if d_obj < min_clr:
                min_clr = float(d_obj)
            if d_obj < -0.001:
                blocked = True
                break
        if blocked:
            continue
        if len(clutter_pts) > 0:
            d_clut = float(obb_to_points_signed_distance(held_obb, clutter_pts, voxel_radius_m=0.005))
            if d_clut < min_clr:
                min_clr = d_clut
            if d_clut < -0.001:
                continue

        # Screen IK reachability across candidate arms
        reachable = True
        chosen_arm = arm_ids[0]
        joint_travel = 0.0
        pose_fields: dict[str, Any] = {}
        app_w = -up_n
        close_w = tan_y
        third_w = np.cross(app_w, close_w)
        r_world_des = np.column_stack([app_w, close_w, third_w])

        if pin_model is not None and spec is not None:
            best_arm_ik = None
            for a_id in arm_ids:
                try:
                    chain = spec.chain(a_id)
                except KeyError:
                    continue
                ee = chain.end_effector
                tb_mat = t_world_bases.get(a_id, np.eye(4, dtype=np.float64))
                r_local = np.eye(3, dtype=np.float64)
                if ee is not None:
                    a_loc = np.asarray(ee.tool_basis.approach_axis_local, dtype=np.float64)
                    c_loc = np.asarray(ee.tool_basis.closing_axis_local, dtype=np.float64)
                    r_local = np.column_stack([a_loc, c_loc, np.cross(a_loc, c_loc)])
                r_world_tcp = r_world_des @ r_local.T
                off_m = float(ee.tool_basis.grasp_point_offset_m) if ee is not None else 0.0
                app_world_tcp = r_world_tcp @ (
                    np.asarray(ee.tool_basis.approach_axis_local, dtype=np.float64)
                    if ee is not None
                    else np.array([1.0, 0.0, 0.0], dtype=np.float64)
                )
                p_tcp_w = place_center - off_m * app_world_tcp
                t_tcp_w = np.eye(4, dtype=np.float64)
                t_tcp_w[:3, :3] = r_world_tcp
                t_tcp_w[:3, 3] = p_tcp_w

                q_seed = q_live_by_arm.get(a_id)
                if q_seed is None:
                    q_seed = np.asarray(chain.home_q_rad, dtype=np.float64)
                ik_res = pin_model.solve_ik(
                    a_id,
                    t_tcp_w,
                    q_seed,
                    T_world_base=tb_mat,
                    position_tolerance_m=0.008,
                    orientation_tolerance_rad=0.15 if chain.dof >= 6 else 0.55,
                    restarts=2,
                )
                if ik_res.get("converged") or float(ik_res.get("position_error_m", ik_res.get("pos_err_m", 1.0))) <= 0.012:
                    q_sol = np.asarray(ik_res["q_rad"], dtype=np.float64)
                    travel = float(np.linalg.norm(q_sol - q_seed)) if len(q_seed) == len(q_sol) else float(np.linalg.norm(q_sol))
                    t_sel = ik_res.get("T_target_world")
                    r_sel = np.asarray(t_sel[:3, :3], dtype=np.float64) if t_sel is not None else r_world_tcp
                    if best_arm_ik is None or travel < best_arm_ik[0]:
                        best_arm_ik = (travel, a_id, r_sel)
            if best_arm_ik is None:
                reachable = False
            else:
                joint_travel, chosen_arm, r_world_tcp = best_arm_ik
                q_xyzw = matrix_to_quat_xyzw(r_world_tcp)
                if pose_mode == "grasp_angles":
                    tb_ee = None
                    try:
                        ch_ee = spec.chain(chosen_arm).end_effector
                        tb_ee = ch_ee.tool_basis if ch_ee is not None else None
                    except Exception:
                        tb_ee = None
                    angs = quat_xyzw_to_angles_deg(q_xyzw, tool_basis=tb_ee)
                    pose_fields = dict(
                        grasp_position_m=[round(float(v), 4) for v in place_center],
                        angles_deg=[round(float(v), 1) for v in angs],
                    )
                elif pose_mode == "jaw_grasp_centre":
                    pose_fields = dict(
                        grasp_centre_m=[round(float(v), 4) for v in place_center],
                        fixed_jaw_yaw_deg=round(math.degrees(math.atan2(float(close_w[1]), float(close_w[0]))), 1),
                    )
                elif pose_mode == "position_m_only":
                    pose_fields = dict(position_m=[round(float(v), 4) for v in place_center])
                else:
                    pose_fields = dict(
                        position_m=[round(float(v), 4) for v in place_center],
                        quaternion_xyzw=[round(float(v), 5) for v in q_xyzw],
                    )
        else:
            if pose_mode == "grasp_angles":
                pose_fields = dict(
                    grasp_position_m=[round(float(v), 4) for v in place_center],
                    angles_deg=[0.0, 0.0, 0.0],
                )
            elif pose_mode == "jaw_grasp_centre":
                pose_fields = dict(
                    grasp_centre_m=[round(float(v), 4) for v in place_center],
                    fixed_jaw_yaw_deg=round(math.degrees(math.atan2(float(close_w[1]), float(close_w[0]))), 1),
                )
            elif pose_mode == "position_m_only":
                pose_fields = dict(position_m=[round(float(v), 4) for v in place_center])
            else:
                q_xyzw = matrix_to_quat_xyzw(r_world_des)
                pose_fields = dict(
                    position_m=[round(float(v), 4) for v in place_center],
                    quaternion_xyzw=[round(float(v), 5) for v in q_xyzw],
                )

        dist_center = float(np.linalg.norm(xy - plane_origin[:2]))
        cand_entry = {
            "position_m": [round(float(v), 4) for v in support_pt],
            "release_position_m": [round(float(v), 4) for v in place_center],
            "normal_world": [round(float(v), 5) for v in up_n],
            "clearance_m": round(float(min_clr), 4),
            "reachable": bool(reachable),
            "arm": chosen_arm,
            "joint_travel_rad": round(float(joint_travel), 4),
            **pose_fields,
        }
        sort_key = (0 if reachable else 1, -round(float(min_clr), 3), round(dist_center, 3), round(float(joint_travel), 3))
        scored_candidates.append((sort_key, cand_entry))

    scored_candidates.sort(key=lambda item: item[0])
    chosen_list = [item[1] for item in scored_candidates[:max_k]]

    out: dict[str, Any] = dict(
        status="ok" if chosen_list else "no_collision_free_candidates",
        target_id=target_raw,
        cloud_source=cloud_source,
        support_z_m=round(float(support_z_m), 4),
        surface_normal_world=[round(float(v), 5) for v in up_n],
        is_hollow_cavity=bool(is_hollow),
        candidates=chosen_list,
    )
    if inner_safe_r is not None:
        out["inner_safe_radius_m"] = round(float(inner_safe_r), 4)
    if cavity_guard_reason is not None:
        out["cavity_guard_reason"] = cavity_guard_reason
    if sanitized_surfaces:
        out["support_surfaces"] = sanitized_surfaces
    return out
