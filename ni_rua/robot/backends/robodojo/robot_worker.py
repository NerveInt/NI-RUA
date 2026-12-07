"""Isaac-thread-owned RoboDojo execution. Invoke with the installed simulator Python."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import uuid

from ni_rua.robot.model.arx_contract import FRAME_ID, TCP_CONFIG_ID, validate_action, validate_joint_prefix, validate_preview_action
from ni_rua.robot.backends.robodojo.worker_protocol import WIRE_PREFIX, serve_worker
from ni_rua.core.storage.images import camera_path, encode_image, image_settings
from ni_rua.core.contracts import MAX_HOLD_NATIVE_STEPS
from ni_rua.core.observation_policy import ACTOR_PROFILE, ACTOR_PROFILES, allows_depth, has_calibration
from ni_rua.core.specs.scene_spec import SceneArenaManifest, SupportSurface3D

from ni_rua.robot.model.embodiments import get_robodojo_robot
from ni_rua.robot.backends.robodojo.environment import (
    configure_depth_capture, host_articulation_properties, native_eval_config,
    launch_application, create_environment, episode_terminal, native_validity,
)

protocol_output = sys.stdout
protocol_lock = threading.Lock()
MAX_OBSERVER_ANCHOR_TIMELINE_LEN = 256
ANCHOR_COARSE_ZONE_M = 0.25
ANCHOR_SURFACE_XY_MARGIN_M = 0.025
ANCHOR_SURFACE_NEAR_MIN_DZ_M = -0.03
ANCHOR_SURFACE_NEAR_MAX_DZ_M = 0.12
ANCHOR_SURFACE_ABOVE_MAX_DZ_M = 0.35


def _polygon_area_2d(polygon_uv):
    if polygon_uv is None or len(polygon_uv) < 3:
        return math.inf
    area2 = 0.0
    x0, y0 = polygon_uv[-1]
    for x1, y1 in polygon_uv:
        area2 += x0 * y1 - x1 * y0
        x0, y0 = x1, y1
    return 0.5 * abs(area2)


def _coerce_support_surfaces(raw_surfaces):
    if raw_surfaces is None:
        return ()
    if isinstance(raw_surfaces, SceneArenaManifest):
        raw_surfaces = raw_surfaces.prior_support_surfaces
    elif hasattr(raw_surfaces, "prior_support_surfaces") and not callable(raw_surfaces.prior_support_surfaces):
        raw_surfaces = raw_surfaces.prior_support_surfaces
    elif hasattr(raw_surfaces, "surfaces") and not callable(raw_surfaces.surfaces):
        raw_surfaces = raw_surfaces.surfaces
    if not isinstance(raw_surfaces, (list, tuple)):
        return ()
    out = []
    for item in raw_surfaces:
        if isinstance(item, SupportSurface3D):
            out.append(item)
        elif isinstance(item, dict):
            try:
                poly = item.get("polygon_uv_m")
                out.append(
                    SupportSurface3D(
                        surface_id=str(item["surface_id"]),
                        kind=item.get("kind", "horizontal"),
                        origin_m=tuple(item["origin_m"]),
                        normal_world=tuple(item.get("normal_world", (0.0, 0.0, 1.0))),
                        axis_u_world=tuple(item.get("axis_u_world", (1.0, 0.0, 0.0))),
                        axis_v_world=tuple(item.get("axis_v_world", (0.0, 1.0, 0.0))),
                        polygon_uv_m=tuple(tuple(pt) for pt in poly) if poly is not None else None,
                        fit_rms_m=float(item.get("fit_rms_m", 0.0)),
                        parent_entity_id=item.get("parent_entity_id"),
                    )
                )
            except Exception:
                continue
    return tuple(out)


def _resolve_semantic_workspace_zone(pos_xyz, support_surfaces=()):
    """Resolve coarse semantic workspace zone (`<surface_id>_{near,above}` or `z25:<ix>,<iy>,<iz>`)."""
    if pos_xyz is None:
        return "z25:0,0,0"
    try:
        vals = [float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2])]
    except Exception:
        return "z25:0,0,0"
    if not all(math.isfinite(v) for v in vals):
        return "z25:0,0,0"
    x, y, z = vals

    surfaces = _coerce_support_surfaces(support_surfaces)
    best_key = None
    best_zone = None
    for surf in surfaces:
        try:
            if not surf.contains_xy(x, y, max_xy_margin_m=ANCHOR_SURFACE_XY_MARGIN_M):
                continue
            surf_z = surf.plane_z_at_xy(x, y)
        except Exception:
            continue
        if surf_z is None or not math.isfinite(surf_z):
            continue
        dz = z - float(surf_z)
        if ANCHOR_SURFACE_NEAR_MIN_DZ_M <= dz <= ANCHOR_SURFACE_NEAR_MAX_DZ_M:
            band = "near"
        elif ANCHOR_SURFACE_NEAR_MAX_DZ_M < dz <= ANCHOR_SURFACE_ABOVE_MAX_DZ_M:
            band = "above"
        else:
            continue
        is_generic_table = 1 if surf.surface_id in ("table", "surf_main_table") else 0
        cand_key = (is_generic_table, abs(dz), _polygon_area_2d(surf.polygon_uv_m), surf.surface_id)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_zone = f"{surf.surface_id}_{band}"

    if best_zone is not None:
        return best_zone

    ix = math.floor(x / ANCHOR_COARSE_ZONE_M + 1e-9)
    iy = math.floor(y / ANCHOR_COARSE_ZONE_M + 1e-9)
    iz = math.floor(z / ANCHOR_COARSE_ZONE_M + 1e-9)
    return f"z25:{ix},{iy},{iz}"
# Keep extracted setup and robot bindings in the native adapter's provenance.
ADAPTER_SOURCE_SHA256 = hashlib.sha256(b"\0".join(
    (Path(__file__).parent / name).read_bytes()
    for name in ("robot_worker.py", "environment.py", "../../model/embodiments.py")
)).hexdigest()

def emit(message):
    with protocol_lock:
        print(WIRE_PREFIX + json.dumps(message, allow_nan=False), file=protocol_output, flush=True)


def save_depth_capture(path, depth, image_shape, clip_m):
    """Save metric z-depth and validity without sending arrays through the IPC protocol."""
    import numpy as np
    from ni_rua.core.contracts import validate_depth_metadata

    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    height, width = image_shape[:2]
    fields = dict(depth_path=str(path), depth_kind="z", depth_unit="m",
                  depth_clip_m=[float(item) for item in clip_m], depth_shape=[int(height), int(width)])
    validate_depth_metadata(dict(fields, width=int(width), height=int(height)), "depth_path")
    if depth.shape != (height, width):
        raise ValueError("depth_rgb_shape_mismatch")
    near, far = fields["depth_clip_m"]
    valid = np.isfinite(depth) & (depth > 0) & (depth >= near) & (depth <= far)
    np.savez(path, depth=depth, valid=valid)
    return fields


class RoboDojoAdapter:
    robot_binding = get_robodojo_robot()
    robot_description = robot_binding.robot

    def __init__(self, arguments):
        self.tracking_guard_enabled = bool(getattr(arguments, "tracking_guard", False))
        self.joint_replan_enabled = bool(getattr(arguments, "joint_replan", False))
        self.motion_safety_guard_enabled = bool(getattr(arguments, "motion_safety_guard", True))
        self.trajectory_preview_enabled = bool(getattr(arguments, "trajectory_preview", True))
        self.motion_execution_mode = getattr(arguments, "motion_execution_mode", "resampled")
        if self.motion_execution_mode not in {"resampled", "feedback"}:
            raise ValueError("invalid_motion_execution_mode")
        if self.motion_execution_mode == "feedback" and self.tracking_guard_enabled:
            raise ValueError("feedback_requires_tracking_guard_disabled")
        self.robot_binding = get_robodojo_robot(getattr(arguments, "robot_model_id", "arx-x5"))
        self.robot_description = self.robot_binding.robot
        self.app = launch_application(arguments.gpu)
        import numpy as np

        self.np, self.directory = np, Path(arguments.run_dir)
        self.root, self.task = Path(arguments.robodojo_root), arguments.task
        self.observation_profile = arguments.observation_profile
        # The parent serialized its resolved run settings; do not overlay host
        # configuration again inside the worker, especially during resume.
        self.image_settings = image_settings(json.loads(os.environ["NI_RUA_IMAGE_SETTINGS"])) if "NI_RUA_IMAGE_SETTINGS" in os.environ else image_settings()
        from ni_rua.core.config import motion_thresholds
        self.motion_thresholds = (
            motion_thresholds(json.loads(os.environ["NI_RUA_MOTION_THRESHOLDS"]))
            if "NI_RUA_MOTION_THRESHOLDS" in os.environ
            else motion_thresholds()
        )
        # A parent imported before the image upgrade still expects PNG-only IPC.
        # New RobotBackend always supplies the frozen settings environment field.
        self.legacy_png_ipc = "NI_RUA_IMAGE_SETTINGS" not in os.environ
        self.recording, self.recorded_frames = False, []
        # 缓存当前仿真步已渲染落盘的相机图像，避免同一 sim_step 内录屏与正式观测重复渲染两次
        self._step_capture_cache = None
        self.episode_index, self.evaluator_actions = 0, 0
        self.directory.mkdir(parents=True, exist_ok=True)
        root = self.root
        # Keep this alias call compatible with hd_replay's camera override.
        config = native_eval_config(root, arguments.task, arguments.seed, arguments.layout_id,
                                    self.observation_profile, robot_binding=self.robot_binding)
        self.env, self.layout_acceptance = create_environment(
            arguments, self.app, self.directory, config, self.robot_binding)
        self.robot, self.obs = self.env.robot_manager, self.env.obs_manager
        self.goals = {"left": 1.0, "right": 1.0}
        self.last_dispatched_goals = dict(self.goals)
        self.control_step, self.dispatch_log = 0, None
        # Controller budget counters are also available on a real deployment.
        # Snapshot the configured public limit; never use task score/success.
        self.native_action_budget_limit = int(self.env.step_lim)
        self.native_actions_dispatched = 0
        self.control_hz = float(self.obs.collect_freq)
        self.native_step_ticks = int(self.obs.collect_interval)
        from ni_rua.robot.embodiments.arx_x5.profile import (
            ARX_X5,
            apply_joint_limits_to_manifest,
            arx_x5_planning_joint_limits_rad,
            intersect_joint_limits,
        )
        physical_limits = (
            arx_x5_planning_joint_limits_rad()
            if self.robot_binding.robot.robot_model_id == ARX_X5.robot_model_id
            else {}
        )
        self.arm_step_limits, self.arm_velocity_step_limits = {}, {}
        self.arm_joint_limits, self.arm_joint_names = {}, {}
        for robot, asset in zip(self.robot.robot_list, self.robot.robot_key):
            if robot.type == "target":
                velocity = asset.data.joint_vel_limits[0, robot.arm_joint_indices].cpu().numpy()
                side = robot.arm_name.split("_")[0]
                self.arm_step_limits[side] = np.minimum(velocity / self.control_hz, 0.05)
                self.arm_velocity_step_limits[side] = velocity / self.control_hz
                live_limits = asset.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().tolist()
                joint_names = list(robot.arm_joints_name)
                self.arm_joint_limits[side] = (
                    intersect_joint_limits(live_limits, joint_names, physical_limits)
                    if physical_limits
                    else live_limits
                )
                self.arm_joint_names[side] = joint_names
        self.gripper_step_limit = min(1.0, 0.2 * self.native_step_ticks, 0.25)
        self.eef_gripper_dwell_step = min(self.gripper_step_limit, 0.18)
        native_step = self.env.step
        def tracked_step(env_idx_list, decimation=1):
            self._invalidate_step_capture_cache()
            result = native_step(env_idx_list, decimation=decimation)
            self.control_step += decimation
            self._invalidate_step_capture_cache()
            if self.dispatch_log is not None:
                self.dispatch_log.append({"sim_step": self.control_step, "commands": {
                    name: {kind: np.asarray(value).tolist() for kind, value in command.items()}
                    for name, command in self.robot.control_manager.prev_control[0].items()}})
            if self.recording and self.control_step % 50 == 0:
                self.observe(video_only=True)
            return result
        self.env.step = tracked_step
        self.versions = self._versions(root)
        from ni_rua.robot.model.robot_model import urdf_manifest
        raw_manifest = urdf_manifest(root / self.robot_binding.urdf_path) if has_calibration(self.observation_profile) else None
        self.robot_model = (
            apply_joint_limits_to_manifest(raw_manifest, physical_limits)
            if (raw_manifest is not None and physical_limits)
            else raw_manifest
        )
        self.seed, self.layout_id = arguments.seed, arguments.layout_id
        self._initialize_evaluator()
        self.camera_calibration = self._camera_calibration() if has_calibration(self.observation_profile) else None
        self._segment_plan_cache = {}
        from ni_rua.robot.backends.robodojo.scene_truth import make_recorder as make_scene_truth_recorder
        self.scene_truth = make_scene_truth_recorder(getattr(arguments, "scene_truth_log", None), self.env)

    def _versions(self, root):
        def git(*arguments):
            return subprocess.check_output(["git", "-C", str(root), *arguments], text=True).strip()
        isaaclab_diff = subprocess.check_output(["git", "-C", str(root / "third_party/IsaacLab"), "diff"], text=True)
        return {"adapter_source_sha256": ADAPTER_SOURCE_SHA256,
                "robodojo_commit": git("rev-parse", "HEAD"), "robodojo_local_diff_sha256": hashlib.sha256(git("diff").encode()).hexdigest(),
                "isaaclab_local_diff_sha256": hashlib.sha256(isaaclab_diff.encode()).hexdigest(),
                "submodules": git("submodule", "status"), "python": sys.version,
                "packages": {name: importlib.metadata.version(name) for name in ("isaacsim", "isaaclab", "torch")},
                "robot_config_sha256": hashlib.sha256((root / self.robot_binding.robot_config_path).read_bytes()).hexdigest(),
                "curobo_config_sha256": hashlib.sha256((root / self.robot_binding.curobo_config_path).read_bytes()).hexdigest()}

    def capabilities(self):
        from ni_rua.robot.model.roboprobe_pose import GRASP_POINT_OFFSET_M
        from ni_rua.robot.model.grasp_contact import contact_capabilities
        feedback = getattr(self, "motion_execution_mode", "resampled") == "feedback"
        return {"backend": "robodojo_curobo", "data_origin": "robodojo_runtime", "world_kind": "observed",
                "motion_execution_mode": "feedback" if feedback else "resampled",
                "action_speed": {"available": not feedback,
                    "speed_scale": {"min": .25, "max": 2., "default": 1.},
                    "gripper_speed_scale": {"min": .25, "max": 1., "default": 1.},
                    "waypoint_speed_scales": {"available": not feedback, "min": .25, "max": 2.,
                        "semantics": "one resolved scale per waypoint, overriding top-level speed_scale; omitted list inherits top-level for all segments"},
                    "semantics": "resampled joint-command spacing; top-level speed_scale supplies the default, with optional per-waypoint overrides; no physical speed guarantee",
                    "resampling": "scale 1 preserves legacy sampling; other scales preserve significant turns within 0.001 rad per joint and bound adjacent command deltas by scaled nominal and native velocity limits",
                    "gripper": "scale below 1 ramps from measured opening then retains legacy final-goal dwell; during_motion scales the synchronized ramp limit; direct after_motion jaws compile from fresh measured opening after successful arrival, within the shared request cap; exact cached previews keep their rows and reject gripper_start_state_changed if the old first jaw step exceeds the bound",
                    "accounting": "25 Hz native actions and physics ticks unchanged; slower commands consume more native steps within the same 10 s request cap"},
                "frame_id": self.robot_description.frame_id, "tcp_config_id": self.robot_description.tcp_config_id, "robot_model_id": self.robot_description.robot_model_id,
                "observation_profile": self.observation_profile, "observation_profiles": [self.observation_profile],
                "modes": ["absolute"], "path_kinds": ["backend_free", "hold"],
                "max_waypoints": 8, "max_simultaneous_arms": 1 if feedback else 2,
                "dual_arm": not feedback, "standalone_gripper": True,
                **({"arm_queue": {"available": True, "max_stages_per_arm": 8,
                                  "checkpoint": "stops_whole_request"}} if not feedback else {}),
                "motion_cost_preview": {"available": not feedback and has_calibration(self.observation_profile),
                                        "max_candidates": 3, "max_waypoints": 1},
                "motion_safety_guard": {"enabled": bool(getattr(self, "motion_safety_guard_enabled", False)),
                    "policy": "joint-travel-admission-v1", "scope": "resampled segments before dispatch; no wrapping or automatic replanning"},
                "trajectory_preview": {"available": bool(getattr(self, "trajectory_preview_enabled", False)),
                    "scope": "single-segment candidate joint/FK timeline; robot-model near-approach only; no task-object truth"},
                "action_budget": {"native_step_limit": int(self.env.step_lim) if getattr(self.env, "step_lim", None) is not None else None,
                                  "source": "native_task_configuration"},
                **({"dual_arm_progression": {"available": True, "modes": ["paired", "independent"],
                                            "default": "paired"}} if not feedback else {}),
                "dual_arm_semantics": "unsupported in feedback mode" if feedback else
                    "paired default checks both endpoints at each waypoint barrier; independent advances each arm after its own measured arrival and starts its own after_motion jaw, with final held-endpoint recheck; both initial plans precede dispatch; one merged row per native step, one shared 10 s cap; no joint collision or held-object constraint guarantee",
                "waypoint_semantics": "sequential fixed joint endpoints with measured arrival and stall detection; no planner-path or linear Cartesian guarantee" if feedback else "sequential native plans with endpoint verification; no blending or linear Cartesian guarantee",
                "waypoint_failure_semantics": "prior waypoints may already have executed when a later plan fails; receipt retains partial motion",
                "reset": True, "native_evaluator": "privileged IPC only; never actor observation", "observer_video": True,
                "gripper_phases": ["after_motion"] if feedback else ["after_motion", "during_motion"], "gripper_after_motion": True, "orientation_modes": ["backend_free"],
                "gripper_semantics": {"goal_normalized": "0=closed, 1=open; latched through subsequent moves", "contact_feedback": "unavailable",
                    "during_motion": "unsupported in feedback mode: arrival duration is determined by measurements" if feedback else "linear ramp from latched goal (measured opening for gripper_speed_scale below 1) over start_fraction..end_fraction of final segment native steps; uniformly subdivide motion if needed for command rate limits; command completion does not prove measured opening or grasp"},
                "tool_geometry": {"source": "pinned ARX X5 URDF gripping-face geometry, not task object state",
                                  "link6_to_grasp_center_local_m": [GRASP_POINT_OFFSET_M, 0, 0],
                                  "grasp_center_reference": "distal_15_mm_flat_pad_center",
                                  "contact_selection": contact_capabilities(),
                                  "approach_axis_local": [1, 0, 0], "jaw_opening_axis_local": [0, 1, 0],
                                  "conversion": "p_grasp = p_link6 + R(quaternion_xyzw) @ offset. robot_action stages use kind='move' with a unique id and arm. position_m plus quaternion_xyzw targets link6; alternatively grasp_position_m plus angles_deg targets the selected grasp section. Both pose forms use the same public move stage; no separate EE tool or manual grasp offset is needed."},
                "limits_profile": "robodojo-native-v1", "native_control_hz": self.control_hz,
                "bounded_wait": {"max_native_steps": MAX_HOLD_NATIVE_STEPS, "native_control_hz": self.control_hz,
                                 "semantics": "hold both measured arm joint positions and last gripper goals; each step consumes one native action, not wall-clock sleep"},
                "physics_dt_s": float(self.env.dt), "native_physics_steps_per_action": self.native_step_ticks,
                "arm_max_step_rad": {name: values.tolist() for name, values in self.arm_step_limits.items()},
                "arm_joint_limits_rad": self.arm_joint_limits, "arm_joint_names": self.arm_joint_names,
                "gripper_max_step": self.gripper_step_limit, "motion_duration_limit_s": 10,
                "eef_gripper_dwell_step": self.eef_gripper_dwell_step,
                "joint_prefix": {"max_actions": 50, "dimension": 14, "timing": "one official native action per row"},
                "clock_policy": "physics advances only in the worker's bounded execution; paused during agent reasoning",
                "cancellation": "checked before dispatch and between native actions; native planning is not interruptible",
                "collision_scope": "native planned endpoint only; feedback target execution does not follow the collision-checked planner trajectory" if feedback else "native robot self-collision and configured static planner table; no task-object or other-arm collision proof",
                "motion_preview": {"available": has_calibration(self.observation_profile) and not feedback,
                                   "max_waypoints": 1, "execution_reference": "preview_plan_id",
                                   "semantics": "read-only native planning; exact cached resampled plan, single use, rejected after state changes; cached after_motion jaw rows are never rebased and can stop with gripper_start_state_changed after arm motion"},
                "unified_action": {
                    "available": not feedback,
                    # 与 robodojo.py::backend_execution_spec 及 robot_action_schema 对齐：非 feedback 模式补齐 preflight 与 execute_if_clean
                    "modes": ["preview", "preflight", "execute", "inspect", "direct", *([] if feedback else ["execute_if_clean"])],
                    "max_stages": 32, "max_stages_per_arm": 16, "max_native_steps": int(self.np.ceil(10*self.control_hz)),
                    "checkpoint_resume": "validate current measured state then retain exact cached suffix; never replan",
                    "planning": "complete stage graph, future starts from prior commanded endpoints without physics"},
                "versions": self.versions}

    def _snapshot_initial_process_score(self):
        if not hasattr(self.env, "get_score"):
            return None
        try:
            rm = getattr(self.env, "reward_manager", None)
            if rm is None or not callable(getattr(rm, "get_score", None)):
                return None
            init_reward = 0.0
            if callable(getattr(rm, "get_reward", None)):
                init_reward = float(rm.get_reward(final_check=False)[0])
            return float(rm.get_score([init_reward])[0])
        except Exception:
            return None

    def _extract_robodojo_support_surfaces(self):
        """Extract live RoboDojo tabletop support surface in ``env_origin`` frame when ``LayoutManager.table_info`` is present."""
        try:
            scene_mgr = getattr(getattr(self, "env", None), "scene_manager", None)
            layout_mgr = getattr(scene_mgr, "layout_manager", None)
            tinfo_list = getattr(layout_mgr, "table_info", None)
            info = tinfo_list[0] if (isinstance(tinfo_list, (list, tuple)) and tinfo_list and isinstance(tinfo_list[0], dict)) else None
            if not info:
                return ()
            raw_h = info.get("height")
            if not isinstance(raw_h, (int, float)) or not math.isfinite(float(raw_h)):
                return ()
            top_z = float(raw_h)
            tx, ty = 0.35, 0.0
            raw_pos = info.get("pos")
            if raw_pos is not None:
                try:
                    px, py = float(raw_pos[0]), float(raw_pos[1])
                    if math.isfinite(px) and math.isfinite(py):
                        tx, ty = px, py
                except Exception:
                    pass
            hx, hy = 0.60, 0.80
            raw_size = info.get("size")
            if raw_size is not None:
                try:
                    sx, sy = float(raw_size[0]), float(raw_size[1])
                    if math.isfinite(sx) and math.isfinite(sy) and sx > 0.05 and sy > 0.05:
                        hx, hy = max(0.15, 0.5 * sx), max(0.15, 0.5 * sy)
                except Exception:
                    pass
            return (
                SupportSurface3D(
                    surface_id="surf_main_table",
                    kind="horizontal",
                    origin_m=(tx, ty, top_z),
                    normal_world=(0.0, 0.0, 1.0),
                    axis_u_world=(1.0, 0.0, 0.0),
                    axis_v_world=(0.0, 1.0, 0.0),
                    polygon_uv_m=((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)),
                ),
            )
        except Exception:
            return ()

    def _initialize_evaluator(self):
        self._invalidate_step_capture_cache()
        # EvalEnv.reset already reset and initialized RewardManager. Register the
        # task predicates exactly where native run_eval would register them.
        self.env.run_reward()
        if hasattr(self.env, "get_score"):
            self.env.get_score()
        self.evaluator_actions = 0
        self.evaluator_failure = None
        if not getattr(self, "_prior_support_surfaces", None):
            self._prior_support_surfaces = self._extract_robodojo_support_surfaces()
        self._initial_process_score = self._snapshot_initial_process_score()
        self._last_process_score = self._initial_process_score
        self._observer_anchor_timeline = []
        self._record_observer_anchor(is_reset=True, read_live_score=False)

    def _compute_observer_anchor_key(
        self,
        *,
        is_reset=False,
        state_snapshot=None,
        process_score_override=None,
        read_live_score=True,
    ):
        """Compute canonical observer-only physical state-anchor signature for RoboDojo."""
        step_now = int(getattr(self, "control_step", 0))
        act_list = getattr(getattr(self, "env", None), "take_action_cnt", None)
        act_now = int(act_list[0]) if isinstance(act_list, (list, tuple)) and act_list else 0
        if is_reset or (step_now == 0 and act_now == 0 and process_score_override is None):
            return "ps:0|init"

        raw_init = getattr(self, "_initial_process_score", None)
        cur_score = (
            process_score_override
            if process_score_override is not None
            else (self._snapshot_initial_process_score() if read_live_score else None)
        )
        if cur_score is not None and math.isfinite(float(cur_score)):
            self._last_process_score = float(cur_score)
        if cur_score is None or not math.isfinite(float(cur_score)):
            ps_bucket = "0"
        else:
            init_s = (
                float(cur_score)
                if (raw_init is None or not math.isfinite(float(raw_init)))
                else float(raw_init)
            )
            if float(cur_score) < init_s - 1e-6:
                ps_bucket = "neg"
            else:
                delta_ratio = min(1.0, max(0.0, (float(cur_score) - init_s) / max(1.0, 100.0 - init_s)))
                ps_bucket = str(int(round(delta_ratio * 10.0)))

        st = state_snapshot
        if not isinstance(st, dict) and hasattr(getattr(self, "robot", None), "robot_list"):
            try:
                st = self.state()
            except Exception:
                st = None
        surfaces = getattr(self, "_prior_support_surfaces", None)
        if not surfaces:
            manifest_obj = getattr(self, "_scene_manifest", getattr(self, "scene_manifest", None))
            if manifest_obj is not None and not callable(manifest_obj):
                surfaces = manifest_obj
        arms = st.get("arms") if isinstance(st, dict) else None
        if isinstance(arms, dict) and arms:
            arm_names = sorted(arms.keys())
            g_parts = []
            zone_parts = []
            for arm_name in arm_names:
                arm_d = arms.get(arm_name) or {}
                grip_d = arm_d.get("gripper") or {}
                g_val = float(grip_d.get("command_normalized", grip_d.get("goal_normalized", 1.0)))
                g_parts.append("open" if g_val >= 0.65 else ("closed" if g_val <= 0.15 else "part"))
                pos = ((arm_d.get("ee_pose") or {}).get("position_m")) or None
                z_tok = _resolve_semantic_workspace_zone(pos, surfaces)
                prefix = f"{arm_name[0].upper()}:" if len(arm_names) > 1 else ""
                zone_parts.append(f"{prefix}{z_tok}")
            grip_str = "_".join(g_parts)
            zone_str = ".".join(zone_parts)
        else:
            grip_str = "na"
            zone_str = "z25:0,0,0"
        return f"ps:{ps_bucket}|grip:{grip_str}|zone:{zone_str}"

    def _record_observer_anchor(
        self,
        *,
        is_reset=False,
        state_snapshot=None,
        process_score_override=None,
        read_live_score=True,
        now=None,
    ):
        """Record deduplicated observer-only physical state anchor (`<= 256` transitions)."""
        timeline = getattr(self, "_observer_anchor_timeline", None)
        if not isinstance(timeline, list) or is_reset:
            timeline = []
            self._observer_anchor_timeline = timeline
        key = self._compute_observer_anchor_key(
            is_reset=is_reset,
            state_snapshot=state_snapshot,
            process_score_override=process_score_override,
            read_live_score=read_live_score,
        )
        if timeline and timeline[-1].get("anchor_key") == key:
            return
        entry = {
            "sim_step": int(getattr(self, "control_step", 0)),
            "wall_time_s": round(time.time() if now is None else float(now), 6),
            "anchor_key": key,
        }
        if len(timeline) >= MAX_OBSERVER_ANCHOR_TIMELINE_LEN:
            timeline[:] = [timeline[0], *timeline[-(MAX_OBSERVER_ANCHOR_TIMELINE_LEN - 2) :], entry]
        else:
            timeline.append(entry)

    def reset(self, seed=0, layout_id=0):
        self._invalidate_step_capture_cache()
        raise ValueError("native_reset_requires_fresh_worker_use_RobotBackend_reset")

    def episode_terminal(self):
        return episode_terminal(self.env)

    def fast_forward_slice(self, checkpoint_spec):
        from ni_rua.robot.backends.robodojo.native_replay import fast_forward_adapter
        self._invalidate_step_capture_cache()
        try:
            return fast_forward_adapter(self, checkpoint_spec)
        finally:
            self._invalidate_step_capture_cache()

    def _matrix(self, pose):
        from transforms3d.quaternions import quat2mat
        transform = self.np.eye(4)
        transform[:3, :3] = quat2mat(self.np.asarray(pose[3:]) / self.np.linalg.norm(pose[3:]))
        transform[:3, 3] = pose[:3]
        return transform

    def _camera_pose(self, camera_id):
        from ni_rua.robot.backends.robodojo.native_evaluator import host_array
        manager = self.env.camera_manager
        index = manager.camera_names[0].index(camera_id)
        camera = manager.cameras[0][index]
        position, quaternion = camera.get_world_pose(camera_axes="ros")
        transform = self._matrix(list(host_array(position)) + list(host_array(quaternion)))
        transform[:3, 3] -= self.env.env_origins[0].cpu().numpy()
        sample = {"T_world_camera": transform.tolist(), "source_kind": "simulator_camera_transform"}
        mount = manager.camera_config[camera_id].camera.get("mount_link")
        if mount:
            arm = "left" if "left" in camera_id else "right"
            robot = self.robot.get_robot_by_arm_name(arm + "_arm")
            link = str(mount).split("/")[-1]
            key = self.robot.robot_key[self.robot.robot_list.index(robot)]
            parents = {joint["child"]: joint["parent"] for joint in self.robot_model["joints"] if joint["type"] == "fixed"}
            while link not in key.body_names and link in parents:
                link = parents[link]
            sample.update(arm=arm, link_name=link,
                          T_world_link=self._matrix(self.robot.get_link_pose(robot, link, [0], is_relative=True)[0]).tolist(),
                          T_world_base=self._matrix(self.robot.get_link_pose(robot, self.robot_model["base_link"], [0], is_relative=True)[0]).tolist())
            calibration = getattr(self, "camera_calibration", None)
            if calibration is not None:
                # With Fabric enabled, native Camera.get_world_pose reads the unchanged
                # USD stage. The rendered mount follows measured robot link kinematics.
                mounted = self.np.asarray(sample["T_world_link"]) @ self.np.asarray(calibration["cameras"][camera_id]["T_link_camera"])
                sample.update(T_world_camera=mounted.tolist(), source_kind="robot_kinematics",
                              native_usd_pose_diagnostic={"T_world_camera": transform.tolist(),
                                  "translation_residual_m": float(self.np.linalg.norm(mounted[:3, 3] - transform[:3, 3])),
                                  "reason": "USD stage camera pose may be stale under Fabric; never used as dynamic optical pose"})
        return sample

    def _camera_calibration(self):
        from ni_rua.robot.backends.robodojo.native_evaluator import host_array
        manager, cameras = self.env.camera_manager, {}
        for index, camera_id in enumerate(manager.camera_names[0]):
            camera = manager.cameras[0][index]
            sample = self._camera_pose(camera_id)
            # Isaac 仅按方形像素渲染（与 RoboDojo get_camera_intrinsics 一致），竖直焦距须等于水平焦距。
            intrinsics = self.np.asarray(host_array(camera.get_intrinsics_matrix())).copy()
            intrinsics[1, 1] = intrinsics[0, 0]
            item = {"K": intrinsics.tolist(), "distortion": [0.0] * 5,
                    "distortion_model": "pinhole_no_distortion", "image_size": list(camera.get_resolution()),
                    "optical_axes": "+x right,+y down,+z forward", "calibration_source": "native rendered Camera pinhole parameters and optical child pose"}
            if "T_world_link" in sample:
                item.update(arm=sample["arm"], link_name=sample["link_name"], T_world_base=sample["T_world_base"],
                            T_link_camera=(self.np.linalg.inv(self.np.asarray(sample["T_world_link"])) @ self.np.asarray(sample["T_world_camera"])).tolist())
            else:
                item["T_world_camera"] = sample["T_world_camera"]
            cameras[camera_id] = item
        return {"profile_id": "robodojo-arx-x5-pinhole-v1", "source_kind": "simulator_configuration",
                "reference_frame_id": self.robot_description.frame_id, "cameras": cameras}

    def evaluate(self, final_check=True):
        """Trusted native task predicates; result is only exposed to the observer."""
        if self.evaluator_failure:
            raise RuntimeError(f"native evaluator unavailable: {self.evaluator_failure}")
        terminal = self.episode_terminal()
        reward = float(self.env.reward_manager.get_reward(final_check=final_check and not terminal["ended"])[0])
        task_success = terminal["success"] if terminal["ended"] else reward > 1 - 1e-3
        process_score = float(self.env.reward_manager.get_score([reward])[0]) if hasattr(self.env, "get_score") else None
        self._last_process_score = process_score
        # Native run_eval also excludes samples marked unstable after reset
        # (for example, when a support-arm demonstration finishes). Read the
        # live flags without rerunning stability checks or task predicates.
        native_validity = self._native_validity()
        valid_ep = bool(self.layout_acceptance["valid"] and self.layout_acceptance["stable"]
                        and native_validity["valid"])
        raw_init_score = getattr(self, "_initial_process_score", None)
        if process_score is None or not math.isfinite(float(process_score)):
            subgoal_summary = {
                "total_clauses": 0,
                "initial_unsatisfied_count": 0,
                "newly_satisfied_count": 0,
                "delta_process_ratio": 0.0,
                "all_initial_maintained": True,
                "workspace_bounds_ok": valid_ep,
            }
        else:
            init_score = (
                float(process_score)
                if (raw_init_score is None or not math.isfinite(float(raw_init_score)))
                else float(raw_init_score)
            )
            all_initial_maintained = bool(process_score >= init_score - 1e-6)
            delta_ratio = round(
                float(min(1.0, max(0.0, (process_score - init_score) / max(1.0, 100.0 - init_score)))),
                6,
            )
            init_unsat = max(0, int(round(100.0 - init_score)))
            newly_sat = (
                max(1, int(round(process_score - init_score)))
                if process_score > init_score + 1e-6
                else 0
            )
            subgoal_summary = {
                "total_clauses": 100,
                "initial_unsatisfied_count": init_unsat,
                "newly_satisfied_count": min(init_unsat, newly_sat) if init_unsat > 0 else newly_sat,
                "delta_process_ratio": delta_ratio,
                "all_initial_maintained": all_initial_maintained,
                "workspace_bounds_ok": valid_ep,
            }
        if not getattr(self, "_observer_anchor_timeline", None):
            self._record_observer_anchor(
                is_reset=(int(getattr(self, "control_step", 0)) == 0),
                process_score_override=process_score if int(getattr(self, "control_step", 0)) > 0 else None,
                read_live_score=False,
            )
        elif int(getattr(self, "control_step", 0)) > 0:
            self._record_observer_anchor(process_score_override=process_score, read_live_score=False)
        result = {"schema_version": "0.1", "evaluation_id": str(uuid.uuid4()), "task": self.task,
                  "seed": self.seed, "layout_id": self.layout_id, "episode_index": self.episode_index,
                  "task_success": task_success, "native_reward": reward, "native_process_score": process_score,
                  "subgoal_summary": subgoal_summary,
                  "observer_anchor_timeline": deepcopy(self._observer_anchor_timeline),
                  "normalized_score": 1.0 if task_success else (process_score / 100.0 if process_score is not None else 0.0),
                  "valid_episode": valid_ep,
                  "layout_acceptance": self.layout_acceptance,
                  "native_validity": native_validity,
                  "authority": "installed RoboDojo task.run_reward / RewardManager", "audience": "observer_only",
                  "final_check": bool(final_check and not terminal["ended"]), "evaluator_actions": self.evaluator_actions,
                  "success_authority": "locked_native_terminal" if terminal["ended"] else "native_final_check",
                  "episode_terminal": self.episode_terminal(),
                  "sim_step": self.control_step, "step_domain": "adapter_control_step", "versions": self.versions}
        directory = self.directory / "evaluations"
        directory.mkdir(exist_ok=True)
        path = directory / f"{result['evaluation_id']}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        return {**result, "evaluation_path": str(path)}

    def _native_validity(self):
        return native_validity(self.env)

    def record(self, enabled=True):
        self.recording = enabled
        if enabled:
            self.recorded_frames = []
            self.video_export = None
            self.video_job = None
            self.observe(video_only=True)
        return {"enabled": enabled, "sampling": "actual RGB every 50 adapter steps (5 Hz), plus observation boundaries"}

    def observer_snapshot(self):
        from ni_rua.robot.backends.robodojo.native_evaluator import host_array
        manager = self.env.scene_manager.layout_manager
        objects = []
        for kind in ("Rigid", "Articulation", "Garment"):
            for record in manager.get_layout_records(0, kind):
                position, quaternion = manager.get_instance_pose(inst_name=record["inst_name"], env_idx=0)
                item = {"instance_name": record["inst_name"], "kind": kind,
                        "position_m": self.np.asarray(host_array(position)).tolist(), "quaternion_wxyz": self.np.asarray(host_array(quaternion)).tolist()}
                obj = manager.get_scene_object(0, record["inst_name"])
                if hasattr(obj, "_rigid_prim_view"):
                    item["velocity_linear_m_s_angular_rad_s"] = self.np.asarray(host_array(obj._rigid_prim_view.get_velocities()))[0].tolist()
                objects.append(item)
        return {"audience": "observer_only", "source_kind": "simulator_hidden_scene_state", "frame_id": self.robot_description.frame_id,
                "sim_step": self.control_step, "step_domain": "adapter_control_step", "objects": objects}

    def prepare_video_job(self):
        """封存录制帧清单到 video_job.json，不在 Worker 内执行 ffmpeg 编码。"""
        from ni_rua.robot.backends.robodojo.video_encode import VIDEO_JOB_SCHEMA

        if getattr(self, "video_job", None) is not None:
            return self.video_job
        if self.recording:
            self.observe(video_only=True)
        self.recording = False
        if not self.recorded_frames:
            raise ValueError("no recorded frames; call record before execution")
        directory = self.directory / "videos" / str(uuid.uuid4())
        directory.mkdir(parents=True)
        cameras = list(self.recorded_frames[0]["cameras"])
        job = {
            "schema": VIDEO_JOB_SCHEMA,
            "audience": "observer_only",
            "data_origin": "robodojo_runtime",
            "output_dir": str(directory),
            "fps": 5.0,
            "cameras": cameras,
            "recorded_frames": list(self.recorded_frames),
        }
        job_path = directory / "video_job.json"
        job_path.write_text(json.dumps(job, indent=2))
        summary = {
            "schema": VIDEO_JOB_SCHEMA,
            "audience": "observer_only",
            "data_origin": "robodojo_runtime",
            "job_path": str(job_path),
            "output_dir": str(directory),
            "frame_count": len(self.recorded_frames),
            "cameras": [camera["camera_id"] for camera in cameras],
        }
        self.video_job = summary
        return summary

    def save_video(self):
        """保留同步导出语义：先封存作业清单，再调用独立编码模块完成 MP4 编码。"""
        from ni_rua.robot.backends.robodojo.video_encode import encode_video_job

        if getattr(self, "video_export", None) is not None:
            return self.video_export
        job_info = self.prepare_video_job()
        try:
            manifest = encode_video_job(job_info["job_path"])
        except Exception:
            # 编码失败时清除失败作业缓存，确保后续重试分配全新输出目录不与既有日志冲突。
            self.video_job = None
            raise
        self.video_export = manifest
        return manifest

    def _compiled_fk_spec(self):
        """缓存预解析的 URDF 关节链与夹爪胶囊段规格，保证单臂 FK 耗时 <0.1ms。"""
        model = getattr(self, "robot_model", None)
        if not isinstance(model, dict) or not model.get("joints"):
            return None
        cache_key = (id(model), model.get("source_sha256"))
        cached = getattr(self, "_fk_spec_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        np = self.np
        compiled_joints = []
        for joint in model["joints"]:
            kind = str(joint.get("type", "fixed"))
            origin = np.asarray(joint["T_parent_joint"], dtype=np.float64)
            axis = np.asarray(joint.get("axis", (1.0, 0.0, 0.0)), dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            unit_axis = axis / norm if norm > 1e-9 else None
            mimic = joint.get("mimic")
            compiled_joints.append((
                kind,
                str(joint["name"]),
                str(joint["parent"]),
                str(joint["child"]),
                origin,
                unit_axis,
                str(mimic["joint"]) if isinstance(mimic, dict) else None,
                float(mimic.get("multiplier", 1.0)) if isinstance(mimic, dict) else 1.0,
                float(mimic.get("offset", 0.0)) if isinstance(mimic, dict) else 0.0,
            ))
        mask_segment = None
        robot_model_id = getattr(getattr(self, "robot_description", None), "robot_model_id", None)
        try:
            from ni_rua.core.embodiment import default_embodiment
            mask_segment = default_embodiment(robot_model_id).gripper.mask_segment
        except Exception:
            mask_segment = None
        spec = (str(model.get("base_link", "base")), tuple(compiled_joints), mask_segment)
        self._fk_spec_cache = (cache_key, spec)
        return spec

    def _arm_base_transform(self, arm_name, robot, base_link):
        """解析机械臂基座在环境世界系中的 4x4 刚体变换并按臂与标定版本缓存。"""
        calibration = getattr(self, "camera_calibration", None)
        model = getattr(self, "robot_model", None)
        tf_key = (arm_name, id(calibration), id(model))
        cache = getattr(self, "_arm_base_transforms", None)
        if isinstance(cache, dict) and tf_key in cache:
            return cache[tf_key]
        np = self.np
        base_tf = None
        if isinstance(calibration, dict) and isinstance(calibration.get("cameras"), dict):
            for cam in calibration["cameras"].values():
                if isinstance(cam, dict) and cam.get("arm") == arm_name and cam.get("T_world_base") is not None:
                    base_tf = np.asarray(cam["T_world_base"], dtype=np.float64)
                    break
        if base_tf is None and hasattr(getattr(self, "robot", None), "get_link_pose"):
            try:
                base_tf = self._matrix(self.robot.get_link_pose(robot, base_link, [0], is_relative=True)[0])
            except Exception:
                base_tf = None
        if base_tf is None:
            if isinstance(model, dict) and model.get("T_world_base") is not None:
                base_tf = np.asarray(model["T_world_base"], dtype=np.float64)
        if base_tf is not None:
            if not isinstance(cache, dict):
                cache = {}
                self._arm_base_transforms = cache
            cache[tf_key] = base_tf
        return base_tf

    def _compute_arm_link_segments_m(self, arm_name, robot, joint_names, q_rad, gripper_joint_names, ee_pos):
        """纯矩阵正运动学计算单臂连杆与夹爪胶囊段（与 object_table.robot_segments 几何一致）。"""
        spec = self._compiled_fk_spec()
        if spec is None:
            return None
        base_link, compiled_joints, mask_segment = spec
        base_tf = self._arm_base_transform(arm_name, robot, base_link)
        if base_tf is None:
            return None
        np = self.np
        positions = {str(k): float(v) for k, v in zip(joint_names, q_rad)}
        for g_name, g_pos in zip(gripper_joint_names, ee_pos):
            positions.setdefault(str(g_name), float(g_pos))

        poses = {base_link: base_tf}
        for kind, name, parent, child, origin, unit_axis, mimic_joint, mimic_mult, mimic_offset in compiled_joints:
            parent_pose = poses.get(parent)
            if parent_pose is None:
                continue
            if kind == "fixed":
                poses[child] = parent_pose @ origin
                continue
            if kind not in ("revolute", "continuous", "prismatic") or unit_axis is None:
                continue
            if mimic_joint is not None:
                if mimic_joint not in positions:
                    continue
                val = positions[mimic_joint] * mimic_mult + mimic_offset
            else:
                if name not in positions:
                    continue
                val = positions[name]
            motion = np.eye(4, dtype=np.float64)
            if kind in ("revolute", "continuous"):
                c = math.cos(val)
                s = math.sin(val)
                t = 1.0 - c
                ux, uy, uz = float(unit_axis[0]), float(unit_axis[1]), float(unit_axis[2])
                motion[0, 0] = c + ux * ux * t
                motion[0, 1] = ux * uy * t - uz * s
                motion[0, 2] = ux * uz * t + uy * s
                motion[1, 0] = uy * ux * t + uz * s
                motion[1, 1] = c + uy * uy * t
                motion[1, 2] = uy * uz * t - ux * s
                motion[2, 0] = uz * ux * t - uy * s
                motion[2, 1] = uz * uy * t + ux * s
                motion[2, 2] = c + uz * uz * t
            else:
                motion[:3, 3] = unit_axis * val
            poses[child] = parent_pose @ origin @ motion

        segments = []
        seen = set()
        for _, _, parent, child, *_ in compiled_joints:
            p_pose, c_pose = poses.get(parent), poses.get(child)
            if p_pose is None or c_pose is None:
                continue
            p_pos, c_pos = p_pose[:3, 3], c_pose[:3, 3]
            if float(np.linalg.norm(p_pos - c_pos)) > 1e-4:
                key = (
                    round(float(p_pos[0]), 4), round(float(p_pos[1]), 4), round(float(p_pos[2]), 4),
                    round(float(c_pos[0]), 4), round(float(c_pos[1]), 4), round(float(c_pos[2]), 4),
                )
                if key not in seen:
                    seen.add(key)
                    segments.append([p_pos.tolist(), c_pos.tolist()])
        if mask_segment is not None and mask_segment.link in poses:
            pose = poses[mask_segment.link]
            reach = float(mask_segment.length_m) * np.asarray(mask_segment.axis_local, dtype=np.float64)
            origin_pt = pose[:3, 3]
            tip_pt = origin_pt + pose[:3, :3] @ reach
            key = (
                round(float(origin_pt[0]), 4), round(float(origin_pt[1]), 4), round(float(origin_pt[2]), 4),
                round(float(tip_pt[0]), 4), round(float(tip_pt[1]), 4), round(float(tip_pt[2]), 4),
            )
            if key not in seen:
                seen.add(key)
                segments.append([origin_pt.tolist(), tip_pt.tolist()])
        return segments

    def state(self):
        arms = {}
        for robot in self.robot.robot_list:
            if robot.type != "target":
                continue
            name = robot.arm_name.split("_")[0]
            key = self.robot.robot_key[self.robot.robot_list.index(robot)]
            pose = self.robot.get_real_endpose(robot, [0])[0].tolist()
            q_rad = self.robot.get_joint(robot, [0])[0].tolist()
            qdot_rad_s = key.data.joint_vel[0, robot.arm_joint_indices].cpu().tolist()
            ee_pos = self.robot.get_end_effector_real_val(robot, [0])[0].tolist()
            qxyzw = self.np.asarray(pose[4:7] + pose[3:4], dtype=float)
            norm = float(self.np.linalg.norm(qxyzw))
            if (not self.np.isfinite(pose).all() or not self.np.isfinite(q_rad).all()
                    or not self.np.isfinite(qdot_rad_s).all() or not self.np.isfinite(ee_pos).all()
                    or not self.np.isfinite(norm) or norm <= 1e-12):
                raise RuntimeError(f"simulator_nonfinite_robot_state:{name}")
            qxyzw = qxyzw / norm
            gripper_key = self.robot.process_name(robot.gripper_name)
            command = self.robot.control_manager.prev_control[0][gripper_key]["position"][0]
            lower, upper = robot.gripper_scale
            normalized = (command - lower) / (upper - lower) if robot.gripper_move["sign"] == 1 else (upper - command) / (upper - lower)
            joint_names = list(robot.arm_joints_name)
            gripper_joint_names = list(robot.gripper_joints_name)
            arm_entry = {"joint_names": joint_names, "q_rad": q_rad,
                "qdot_rad_s": qdot_rad_s, "source_kind": "measurement",
                "ee_pose": {"position_m": pose[:3], "quaternion_xyzw": qxyzw.tolist(), "frame_id": self.robot_description.frame_id,
                            "tcp_config_id": self.robot_description.tcp_config_id, "source_kind": "measurement"},
                "gripper": {"goal_normalized": self.goals[name], "goal_source_kind": "command",
                    "command_normalized": float(normalized), "command_source_kind": "command",
                    "joint_names": gripper_joint_names,
                    "position_m": ee_pos, "position_source_kind": "measurement",
                    "contact_feedback": None, "contact_feedback_reason": "no contact sensor exposed"}}
            link_segments = self._compute_arm_link_segments_m(
                name, robot, joint_names, q_rad, gripper_joint_names, ee_pos
            )
            if link_segments:
                arm_entry["link_segments_m"] = link_segments
            arms[name] = arm_entry
        return {"arms": arms, "frame_id": self.robot_description.frame_id, "tcp_config_id": self.robot_description.tcp_config_id,
                "sim_step": self.control_step, "step_domain": "adapter_control_step"}

    @staticmethod
    def _link_capture_file(source: Path, target: Path):
        """通过硬链接零拷贝复用同一仿真步已落盘的编码图像，跨设备时回退字节复制。"""
        try:
            os.link(source, target)
        except OSError:
            target.write_bytes(source.read_bytes())

    def _invalidate_step_capture_cache(self):
        """任何物理步进、重置或重放前立即失效同一步采集缓存，严禁跨步复用。"""
        self._step_capture_cache = None

    def _step_capture_key(self, legacy_png: bool):
        """构造严格的同一步采集缓存索引：(episode/env_generation, control_step, sim_time, camera_config)。"""
        env = getattr(self, "env", None)
        sim_obj = getattr(getattr(env, "sim", None), "sim", None)
        raw_sim_time = getattr(sim_obj, "current_time", None)
        sim_time_s = float(raw_sim_time) if isinstance(raw_sim_time, (int, float)) else None
        cam_mgr = getattr(env, "camera_manager", None)
        cam_names = None
        if cam_mgr is not None:
            names_list = getattr(cam_mgr, "camera_names", None)
            if isinstance(names_list, (list, tuple)) and names_list:
                cam_names = tuple(names_list[0])
        img_cfg = getattr(self, "image_settings", None)
        img_cfg_key = (
            tuple(sorted((k, v) for k, v in img_cfg.items() if isinstance(v, (str, int, float, bool, type(None)))))
            if isinstance(img_cfg, dict)
            else None
        )
        cal = getattr(self, "camera_calibration", None)
        cal_key = id(cal) if cal is not None else None
        episode_gen_key = (
            getattr(self, "episode_index", 0),
            getattr(self, "env_generation", 0),
            getattr(self, "seed", None),
            getattr(self, "layout_id", None),
        )
        camera_config_key = (
            getattr(self, "observation_profile", None),
            bool(legacy_png),
            img_cfg_key,
            cam_names,
            cal_key,
        )
        return (episode_gen_key, self.control_step, sim_time_s, camera_config_key)

    def _reusable_step_capture(self, legacy_png: bool):
        """判断当前暂停仿真步是否存在可复用的已渲染相机缓冲与图像文件。"""
        cache = getattr(self, "_step_capture_cache", None)
        if (
            cache is None
            or cache.get("cache_key") != self._step_capture_key(legacy_png)
            or cache.get("obs_source") is not self.obs
            or cache.get("get_obs_fn") != self.obs.get_obs
            or cache.get("env_source") is not getattr(self, "env", None)
        ):
            return None
        if not all(camera_path(item).is_file() for item in cache["cameras"]):
            return None
        return cache

    def _cache_step_capture(self, raw, cameras, legacy_png: bool):
        """记录当前暂停仿真步的渲染输出与已落盘相机元数据，供同一步后续观测与动作前 before=observe 复用。"""
        self._step_capture_cache = {
            "sim_step": self.control_step,
            "cache_key": self._step_capture_key(legacy_png),
            "legacy_png_ipc": legacy_png,
            "obs_source": self.obs,
            "get_obs_fn": self.obs.get_obs,
            "env_source": getattr(self, "env", None),
            "raw": raw,
            "cameras": [dict(item) for item in cameras],
        }

    def observe(self, *, video_only=False):
        from PIL import Image
        from ni_rua.core.observation_policy import actor_robot_state
        if video_only and self.recorded_frames and self.recorded_frames[-1]["sim_step"] == self.control_step:
            return None
        legacy_png = bool(getattr(self, "legacy_png_ipc", False))
        cached = self._reusable_step_capture(legacy_png)
        if cached is None:
            self.obs.render_for_capture()
            raw = self.obs.get_obs([0])[0]
        else:
            raw = cached["raw"]
        observation_id = "raw-" + str(uuid.uuid4())
        directory = self.directory / "observations" / observation_id
        directory.mkdir(parents=True)
        cameras = []
        cached_by_id = {item["camera_id"]: item for item in cached["cameras"]} if cached is not None else None
        for camera_id, values in raw["vision"].items():
            if cached_by_id is not None and camera_id in cached_by_id:
                source_cam = cached_by_id[camera_id]
                width, height = int(source_cam["width"]), int(source_cam["height"])
                if legacy_png:
                    path = directory / f"{camera_id}.png"
                    self._link_capture_file(camera_path(source_cam), path)
                    image_fields = {"png_path": str(path)}
                else:
                    path = directory / f"{camera_id}.jpg"
                    self._link_capture_file(camera_path(source_cam), path)
                    image_fields = {"rgb_path": str(path), "image_encoding": dict(source_cam["image_encoding"])}
            else:
                image = self.np.asarray(values["color"], dtype=self.np.uint8)
                height, width = int(image.shape[0]), int(image.shape[1])
                if legacy_png:
                    path = directory / f"{camera_id}.png"
                    Image.fromarray(image).save(path)
                    image_fields = {"png_path": str(path)}
                else:
                    path = directory / f"{camera_id}.jpg"
                    data, encoding = encode_image(Image.fromarray(image), self.image_settings, storage=True)
                    path.write_bytes(data)
                    image_fields = {"rgb_path": str(path), "image_encoding": encoding}
            cameras.append({"camera_id": camera_id, "frame_id": f"{observation_id}-{camera_id}", **image_fields,
                "width": width, "height": height, "pixel_transform": "identity",
                "capture_alignment": "physics paused; native zero-delay camera delivery fence", "delivered_to_actor": False})
            if allows_depth(self.observation_profile) and not video_only:
                if "depth" not in values:
                    raise ValueError("rgbd_profile_requires_native_depth:" + camera_id + ":fields=" + ",".join(sorted(values)))
                manager = self.env.camera_manager
                camera = manager.cameras[0][manager.camera_names[0].index(camera_id)]
                cameras[-1].update(save_depth_capture(directory / f"{camera_id}.depth.npz", values["depth"],
                                                      (height, width), camera.get_clipping_range()))
        # 仿真暂停且本次正式/录屏采集完成后即写入同一步缓存，供下一动作 before=observe 零重渲染复用
        self._cache_step_capture(raw, cameras, legacy_png)
        raw_state = self.state()
        observation = {"raw_observation_id": observation_id, "data_origin": "robodojo_runtime", "world_kind": "observed",
                "observation_profile": self.observation_profile, "robot_model_id": self.robot_description.robot_model_id, "cameras": cameras,
                "robot_state": actor_robot_state(raw_state, "rgb_proprio_v1") if self.observation_profile == "rgb_proprio_v1" else raw_state,
                "sim_step": self.control_step, "step_domain": "adapter_control_step",
                "control_dt_s": float(self.env.dt), "sim_time_s": float(self.env.sim.sim.current_time),
                "captured_at": datetime.now(timezone.utc).isoformat(), "instruction": raw.get("instruction"),
                "versions": self.versions}
        if self.camera_calibration is not None:
            observation.update(camera_calibration=self.camera_calibration, robot_model=self.robot_model,
                camera_pose_sample={"reference_frame_id": self.robot_description.frame_id, "sim_step": self.control_step,
                    "step_domain": "adapter_control_step", "cameras": {item["camera_id"]: {
                        **{key: value for key, value in self._camera_pose(item["camera_id"]).items()
                           if key != "native_usd_pose_diagnostic"}, "frame_id": item["frame_id"]} for item in cameras}})
        if not video_only:
            if not getattr(self, "_cache_next_observe", False):
                self._record_observer_anchor(
                    state_snapshot=raw_state,
                    process_score_override=getattr(
                        self, "_last_process_score", getattr(self, "_initial_process_score", None)
                    ),
                    read_live_score=False,
                )
            if getattr(self, "scene_truth", None) is not None:
                self.scene_truth.record(observation_id, self.control_step, observation["robot_state"], observation["sim_time_s"])
        if self.recording and (not self.recorded_frames or self.recorded_frames[-1]["sim_step"] != self.control_step):
            self.recorded_frames.append({"raw_observation_id": observation_id, "sim_step": self.control_step,
                                         "step_domain": observation["step_domain"], "sim_time_s": observation["sim_time_s"],
                                         "video_only": video_only, "cameras": cameras})
        return observation

    def _native_action(self, row):
        if self.env.end_flag[0]:
            return False
        layout = self.arm_layout
        left_slot = layout.slot("left")
        right_slot = layout.slot("right")
        left_jaw = row[left_slot.jaw:left_slot.jaw + 1] if left_slot.jaw is not None else []
        right_jaw = row[right_slot.jaw:right_slot.jaw + 1] if right_slot.jaw is not None else []
        action = {"left_arm_joint_state": row[left_slot.joints], "left_ee_joint_state": left_jaw,
                  "right_arm_joint_state": row[right_slot.joints], "right_ee_joint_state": right_jaw}
        # Count dispatched control commands locally; this does not inspect task
        # objects, evaluator success or the simulator's collision state.
        if hasattr(self, "native_actions_dispatched"):
            self.native_actions_dispatched += 1
        self._invalidate_step_capture_cache()
        self.env.take_action(action)
        self.goals = {
            "left": float(self.np.clip(row[left_slot.jaw], 0, 1)) if left_slot.jaw is not None else 1.0,
            "right": float(self.np.clip(row[right_slot.jaw], 0, 1)) if right_slot.jaw is not None else 1.0,
        }
        self.last_dispatched_goals = dict(self.goals)
        self.evaluator_actions = int(self.env.take_action_cnt[0])
        return True

    @property
    def arm_layout(self):
        from ni_rua.robot.motion.batch_scheduler import ArmLayout
        override = getattr(self, "_arm_layout_override", None)
        if isinstance(override, ArmLayout):
            return override
        return ArmLayout.x5_default()

    @arm_layout.setter
    def arm_layout(self, value):
        self._arm_layout_override = value

    def read_state(self):
        return self.state()

    def hold(self):
        return self._hold()

    def dispatch_row(self, row, *, command_phase="batch", **_kwargs):
        return self._native_action(row)

    def step_budget_remaining(self):
        limit = getattr(self, "native_action_budget_limit", None)
        if limit is None or not hasattr(getattr(self, "env", None), "take_action_cnt"):
            return None
        return max(0, int(limit) - int(self.env.take_action_cnt[0]))

    def settle_and_correct(self, *_args, **_kwargs):
        return True, None, None

    def _hold(self):
        # Native execution is synchronous: once it returns there are no queued
        # controls. Pausing the clock stops without spending hidden action steps.
        self.goals = dict(getattr(self, "last_dispatched_goals", getattr(self, "goals", {})))
        return {"clock": "paused", "actuator_target": "last_native_command_retained", "settling_steps": 0}

    def _hold_current_joint_targets(self):
        """Retain current measured joint targets without advancing simulator physics."""
        robot_obj = getattr(self, "robot", None)
        robot_list = getattr(robot_obj, "robot_list", None) or []
        if robot_list and hasattr(self, "state"):
            try:
                current = self.state()
                ctrl_mgr = getattr(robot_obj, "control_manager", None)
                if ctrl_mgr is not None and hasattr(ctrl_mgr, "prev_control") and ctrl_mgr.prev_control:
                    for r_item in robot_list:
                        if getattr(r_item, "type", None) != "target":
                            continue
                        side = r_item.arm_name.split("_")[0]
                        q_meas = ((current.get("arms") or {}).get(side) or {}).get("q_rad")
                        arm_key = robot_obj.process_name(r_item.arm_name) if hasattr(robot_obj, "process_name") else None
                        if arm_key and q_meas is not None and arm_key in ctrl_mgr.prev_control[0]:
                            ctrl_mgr.prev_control[0][arm_key]["position"] = [list(q_meas)]
            except Exception:
                pass
        return self._hold()

    def _held_row(self, state):
        layout = self.arm_layout
        out = [0.0] * layout.row_width
        for side in layout.arms:
            slot = layout.slot(side)
            layout.write_arm_q(out, side, state["arms"][side]["q_rad"])
            if slot.jaw is not None:
                out[slot.jaw] = float(self.last_dispatched_goals[side])
        return out

    def _resample_plan(self, positions, arm_name):
        # Pinned official EEF policy: per-joint total variation / declared step,
        # then sample the original polyline starting one interval after its start.
        travel = self.np.abs(self.np.diff(positions, axis=0)).sum(axis=0)
        steps = max(1, int(self.np.ceil(travel / self.arm_step_limits[arm_name]).max()))
        source = self.np.linspace(0, 1, len(positions))
        target = self.np.linspace(0, 1, steps + 1)[1:]
        return self.np.stack([self.np.interp(target, source, positions[:, joint])
                             for joint in range(positions.shape[1])], axis=1)

    def _speed_step_limits(self, arm_name, speed_scale):
        nominal = self.arm_step_limits[arm_name]
        # Older CPU fixtures expose only nominal limits. Never infer extra
        # velocity headroom when the native limit is unavailable.
        native = getattr(self, "arm_velocity_step_limits", {}).get(arm_name, nominal)
        return self.np.minimum(native, nominal * speed_scale)

    @staticmethod
    def _waypoint_speed_scale(action, waypoint_index=0):
        scales = action.get("waypoint_speed_scales")
        return float(scales[waypoint_index] if scales is not None else action.get("speed_scale", 1.))

    def _resample_action_plan(self, positions, arm_name, action, waypoint_index=0, *, start_q=None):
        scale = self._waypoint_speed_scale(action, waypoint_index)
        if scale == 1:
            return self._resample_plan(positions, arm_name)
        from ni_rua.robot.motion.motion_speed import bounded_resample
        # Include the measured-to-first-target interval in the same command
        # bound; native planners need not return a duplicate start knot.
        current = self.np.asarray(self.state()["arms"][arm_name]["q_rad"] if start_q is None else start_q)
        if not self.np.array_equal(current, positions[0]):
            positions = self.np.vstack([current, positions])
        return bounded_resample(positions, self._speed_step_limits(arm_name, scale))

    def _joint_replan_geometry(self, robot, planner, target):
        from ni_rua.robot.model.geometry import fk
        from ni_rua.robot.model.robot_model import urdf_manifest
        from ni_rua.robot.model.roboprobe_pose import quat_to_matrix
        np = self.np
        names = list(robot.arm_joints_name)
        robot_cfg_root = getattr(planner, "robot_cfg", None)
        if not isinstance(robot_cfg_root, dict) or not isinstance(robot_cfg_root.get("robot_cfg"), dict):
            raise ValueError("unsupported_joint_replan_geometry")
        config = robot_cfg_root["robot_cfg"].get("kinematics")
        if not isinstance(config, dict) or not config.get("urdf_path"):
            raise ValueError("unsupported_joint_replan_geometry")
        path = Path(config["urdf_path"])
        if not path.is_absolute():
            asset_root = config.get("asset_root_path")
            if not asset_root:
                raise ValueError("unsupported_joint_replan_geometry")
            path = Path(asset_root) / path
        cspace_names = getattr(planner, "cspace_joint_names", None)
        active_names = getattr(planner, "active_joints_name", None)
        tool_frames = getattr(planner, "tool_frames", None)
        frame_bias = getattr(planner, "frame_bias", None)
        allowed_urdf_paths = {(self.root / self.robot_binding.urdf_path).resolve()}
        if getattr(self, "directory", None) is not None:
            allowed_urdf_paths.add((Path(self.directory) / "planner_model" / self.robot_binding.urdf_path.name).resolve())
        if (cspace_names is None or active_names is None or tool_frames is None or frame_bias is None
                or len(names) != 6 or list(cspace_names) != names
                or list(active_names) != names or list(tool_frames) != ["link6"]
                or np.asarray(frame_bias).shape != (3,) or np.any(np.asarray(frame_bias) != 0)
                or path.resolve() not in allowed_urdf_paths
                or config.get("extra_links")):
            raise ValueError("unsupported_joint_replan_geometry")
        model = getattr(self, "_joint_replan_model", None)
        if model is None:
            model = urdf_manifest(path)
            self._joint_replan_model = model
            self._joint_replan_urdf_path = str(path.resolve())
        if config.get("base_link") != model["base_link"]:
            raise ValueError("joint_replan_base_link_mismatch")
        joints = {joint["name"]: joint for joint in model["joints"]}
        if any(name not in joints for name in names):
            raise ValueError("unsupported_joint_replan_geometry")
        joint_types = [joints[name]["type"] for name in names]
        # Remaining X5 joints are prismatic jaws. Their fixed common value cannot
        # affect either link6 or the equality of all links under revolute turns.
        other = [joint for joint in model["joints"] if joint["name"] not in names and joint["type"] != "fixed"]
        if any(joint["type"] != "prismatic" for joint in other):
            raise ValueError("unsupported_unplanned_joint")
        pose = np.asarray(robot.entity_origin_pose, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("invalid_robot_base_pose")
        base = np.eye(4)
        base[:3, :3], base[:3, 3] = quat_to_matrix(pose[3:]), pose[:3]
        quaternion = target["quaternion_xyzw"]
        rotation = quat_to_matrix(np.asarray(quaternion[3:] + quaternion[:3]))
        def transforms(q):
            return fk(model, {"joint_names": names + [joint["name"] for joint in other],
                              "q_rad": list(q) + [0.] * len(other), "source_kind": "estimate"})
        def world_link6(q):
            return base @ transforms(q)["link6"]
        def pose_error(q):
            world = world_link6(q)
            cosine = (np.trace(rotation.T @ world[:3, :3]) - 1) / 2
            return (float(np.linalg.norm(world[:3, 3] - target["position_m"])),
                    float(np.arccos(np.clip(cosine, -1, 1))))
        pose_error.world_link6 = world_link6
        try:
            from ni_rua.robot.model.kinematics import chain_from_manifest
            pose_error.chain = chain_from_manifest(
                model, joint_names=names, tip_link="link6", base_link=model.get("base_link", "base_link")
            )
            pose_error.T_world_base = base
        except (ValueError, OSError) as err:
            print(f"Analytical chain extraction skipped: {err}", file=sys.stderr)
        return joint_types, transforms, pose_error

    def _feedback_endpoint(self, robot, target, current, goal, position_tolerance_m, diagnostic):
        """Select a legal equivalent endpoint, independently checked against URDF FK.

        Feedback already commands an endpoint rather than following the native
        trajectory. This changes only that endpoint's revolute turn count; it
        neither wraps/clips arbitrary joints nor claims collision-free transit.
        Validation failures must reject the move, not dispatch a winding fallback.
        """
        from ni_rua.robot.motion.joint_replan import nearest_equivalent
        np = self.np
        planner = self.robot.planner[robot.robot_name]
        joint_types, transforms, pose_error = self._joint_replan_geometry(robot, planner, target)
        key = self.robot.robot_key[self.robot.robot_list.index(robot)]
        limits = key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
        goal, current = np.asarray(goal, dtype=float), np.asarray(current, dtype=float)
        equivalent, turns = nearest_equivalent(current, goal, limits, joint_types)
        diagnostic.update(original_goal_q_rad=goal.tolist(), selected_goal_q_rad=equivalent.tolist(),
                          turn_shifts=turns, original_endpoint_distance_rad=float(np.linalg.norm(goal - current)),
                          selected_endpoint_distance_rad=float(np.linalg.norm(equivalent - current)))
        old, new = transforms(goal), transforms(equivalent)
        if not old or old.keys() != new.keys():
            raise ValueError("invalid_fk_links")
        differences = []
        for name in old:
            first, second = np.asarray(old[name]), np.asarray(new[name])
            if first.shape != (4, 4) or second.shape != (4, 4) or not np.isfinite([first, second]).all():
                raise ValueError("invalid_fk_transform")
            differences.append(float(np.max(np.abs(first - second))))
        diagnostic["all_link_fk_max_abs_error"] = max(differences)
        if max(differences) > 1e-9:
            raise ValueError("endpoint_not_fk_equivalent")
        for name, q in (("original_pose", goal), ("selected_pose", equivalent)):
            error = np.asarray(pose_error(q), dtype=float)
            if error.shape != (2,) or not np.isfinite(error).all() or np.any(error < 0):
                raise ValueError("invalid_pose_error")
            diagnostic[name] = {"position_error_m": float(error[0]), "orientation_error_rad": float(error[1])}
            if error[0] > position_tolerance_m or error[1] > 0.1:
                raise ValueError("endpoint_pose_target_mismatch")
        model = getattr(self, "_joint_replan_model", None)
        if model is not None:
            diagnostic.update(robot_model_sha256=model["source_sha256"],
                              robot_model_urdf_path=self._joint_replan_urdf_path)
        diagnostic.update(validated=True, changed=bool(any(turns)), reason="validated_nearest_legal_endpoint")
        return equivalent

    def _segment_cache_key(self, robot, current, native_target, joint_replan_context):
        """生成单段运动规划的缓存键，确保相同起点、目标、动态障碍物与重规划参数直接复用已校验轨迹。"""
        replan_enabled = bool(getattr(self, "joint_replan_enabled", False) and joint_replan_context is not None)
        speed = round(float(joint_replan_context.get("speed_scale", 1.0)), 6) if replan_enabled else None
        pos_tol = round(float(min(0.005, joint_replan_context.get("position_tolerance_m", 0.005))), 7) if replan_enabled else None
        origin = getattr(robot, "entity_origin_pose", None)
        try:
            origin_key = tuple(round(float(x), 7) for x in self.np.asarray(origin, dtype=float).ravel())
        except (TypeError, ValueError):
            origin_key = id(origin)
        obstacles = getattr(self, "_dynamic_scene_obstacles", None) or []
        obs_key = tuple(sorted(
            (str(b.get("id", "")), tuple(b.get("min_m", ())), tuple(b.get("max_m", ())), float(b.get("margin_m", 0.0)))
            for b in obstacles if isinstance(b, dict)
        ))
        return (
            robot.robot_name,
            tuple(round(float(x), 7) for x in self.np.asarray(current, dtype=float).ravel()),
            tuple(round(float(x), 7) for x in native_target),
            origin_key,
            obs_key,
            replan_enabled,
            speed,
            pos_tol,
        )

    def _plan_segment(self, robot, target, planning_diagnostics=None, waypoint_index=None, *, joint_replan_context=None, start_q=None):
        quaternion = target["quaternion_xyzw"]
        native_target = target["position_m"] + quaternion[3:] + quaternion[:3]
        current = self.robot.get_joint(robot, [0])[0] if start_q is None else self.np.asarray(start_q, dtype=float)
        cache = getattr(self, "_segment_plan_cache", None)
        interrupted_fn = joint_replan_context.get("interrupted", lambda: False) if joint_replan_context else (lambda: False)
        cache_key = self._segment_cache_key(robot, current, native_target, joint_replan_context) if isinstance(cache, dict) else None
        if cache_key is not None and cache_key in cache and not interrupted_fn():
            cached_positions, cached_attempts, cached_diagnostics = cache[cache_key]
            if planning_diagnostics is not None:
                planning_diagnostics.extend(dict(deepcopy(item), waypoint_index=waypoint_index, cached=True) for item in cached_diagnostics)
            return cached_positions.copy(), cached_attempts
        diag_start = len(planning_diagnostics) if planning_diagnostics is not None else 0
        planned = self._plan_segment_impl(
            robot, target, native_target, current, planning_diagnostics,
            waypoint_index=waypoint_index, joint_replan_context=joint_replan_context)
        if cache_key is not None and planned is not None and not interrupted_fn():
            if len(cache) >= 128:
                cache.pop(next(iter(cache)))
            added_diag = deepcopy(planning_diagnostics[diag_start:]) if planning_diagnostics is not None else []
            cache[cache_key] = (planned[0].copy(), planned[1], added_diag)
        return planned

    def _plan_segment_impl(self, robot, target, native_target, current, planning_diagnostics=None, *, waypoint_index=None, joint_replan_context=None):
        planner = self.robot.planner[robot.robot_name]
        with ExitStack() as restore:
            def capture_stage(stage, path):
                owner = planner.motion_planner
                for name in path[:-1]: owner = getattr(owner, name, None)
                name = path[-1]
                native = getattr(owner, name, None)
                if not callable(native): return
                namespace = vars(owner)
                def capture(*args, **kwargs):
                    started, result, failure = time.monotonic(), None, None
                    try:
                        result = native(*args, **kwargs)
                        return result
                    except BaseException as error:
                        failure = type(error).__name__
                        raise
                    finally:
                        diagnostic = {"waypoint_index": waypoint_index, "stage": stage,
                                      "elapsed_wall_s": time.monotonic() - started,
                                      "returned_none": result is None if failure is None else None,
                                      "exception_type": failure, "status": None, "success": None}
                        try:
                            status, success = getattr(result, "status", None), getattr(result, "success", None)
                            if hasattr(success, "detach"): success = success.detach().cpu()
                            if hasattr(success, "tolist"): success = success.tolist()
                            values = {"status": None if status is None else str(status), "success": success}
                            json.dumps(values, allow_nan=False)
                            diagnostic.update(values)
                            from ni_rua.robot.motion.motion_failure import solver_snapshot
                            diagnostic.update(solver_snapshot(result, stage,
                                active_joint_names=getattr(planner.motion_planner, "joint_names", robot.arm_joints_name)))
                        except Exception as error:
                            diagnostic["diagnostic_error"] = type(error).__name__
                        planning_diagnostics.append(diagnostic)

                # This worker owns the planner on one Isaac thread. Preserve the
                # instance dictionary exactly, including an existing override.
                if name in namespace: restore.callback(namespace.__setitem__, name, namespace[name])
                else: restore.callback(namespace.pop, name, None)
                namespace[name] = capture
            if planning_diagnostics is not None:
                for stage, path in (("plan_pose", ("plan_pose",)), ("ik", ("ik_solver", "solve_pose")),
                                    ("trajopt", ("trajopt_solver", "solve_pose")),
                                    ("graph_seed", ("_get_graph_seed_trajectories",))):
                    try:
                        capture_stage(stage, path)
                    except Exception as error:
                        planning_diagnostics.append({"waypoint_index": waypoint_index, "stage": stage,
                                                     "diagnostic_error": type(error).__name__})
            result = planner.plan_path(current, native_target, robot.entity_origin_pose)
        key = self.robot.robot_key[self.robot.robot_list.index(robot)]
        arm_name = getattr(robot, "arm_name", None)
        side = arm_name.split("_")[0] if isinstance(arm_name, str) and arm_name else None
        cached_arm_limits = getattr(self, "arm_joint_limits", None)
        if side is not None and isinstance(cached_arm_limits, dict) and side in cached_arm_limits:
            limits = self.np.asarray(cached_arm_limits[side], dtype=float)
        else:
            limits = key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
        if result["status"] != "Success":
            if getattr(self, "joint_replan_enabled", False) and joint_replan_context is not None and planning_diagnostics:
                ik_candidates = [
                    d.get("candidate") for d in planning_diagnostics
                    if isinstance(d, dict) and d.get("stage") == "ik" and isinstance(d.get("candidate"), dict)
                    and d["candidate"].get("q_rad")
                ]
                if ik_candidates and not joint_replan_context.get("interrupted", lambda: False)():
                    cand = ik_candidates[-1]
                    ik_q = self.np.asarray(cand["q_rad"][-1], dtype=float)
                    if cand.get("solver_feasible") is True or (
                        cand.get("position_error_m", 1.0) <= 0.005 and cand.get("orientation_error_rad", 1.0) <= 0.05
                    ):
                        from ni_rua.robot.motion.joint_replan import nearest_equivalent, replan_from_ik_candidate
                        diagnostic = {"waypoint_index": waypoint_index, "stage": "joint_replan_from_ik",
                                      "selected": False, "attempted": False}
                        try:
                            joint_types, transforms, pose_error = self._joint_replan_geometry(robot, planner, target)
                            segment_speed = joint_replan_context.get("speed_scale", 1.)
                            pos_tol = min(0.005, joint_replan_context.get("position_tolerance_m", 0.005))
                            resample_fn = lambda value: self._resample_action_plan(
                                value, robot.arm_name.split("_")[0], {"speed_scale": segment_speed}, start_q=current)
                            rescued = replan_from_ik_candidate(
                                ik_q=ik_q, current=current, limits=limits,
                                joint_types=joint_types, transforms=transforms, pose_error=pose_error,
                                resample=resample_fn, plan_joint=planner.plan_joint,
                                deadline=joint_replan_context["deadline"],
                                diagnostic=diagnostic, clock=time.monotonic, position_tolerance_m=pos_tol)
                            if rescued is None and cand.get("feasible_q_rads"):
                                unwrapped_seeds = []
                                for raw_q in cand["feasible_q_rads"]:
                                    q_arr = self.np.asarray(raw_q, dtype=float)
                                    eq_q, _ = nearest_equivalent(current, q_arr, limits, joint_types)
                                    unwrapped_seeds.append(eq_q)
                                seeds = sorted(
                                    unwrapped_seeds,
                                    key=lambda q: (current[1] >= 0.05 and q[1] < -0.05, float(self.np.linalg.norm(q - current))),
                                )
                                for alt_q in seeds[:2]:
                                    if float(self.np.max(self.np.abs(alt_q - ik_q))) <= 1e-4:
                                        continue
                                    rescued = replan_from_ik_candidate(
                                        ik_q=alt_q, current=current, limits=limits,
                                        joint_types=joint_types, transforms=transforms, pose_error=pose_error,
                                        resample=resample_fn, plan_joint=planner.plan_joint,
                                        deadline=joint_replan_context["deadline"],
                                        diagnostic=diagnostic, clock=time.monotonic,
                                        position_tolerance_m=pos_tol, allow_zero_turns=True)
                                    if rescued is not None:
                                        break
                        except (ValueError, OSError, OverflowError) as error:
                            diagnostic.update(reason="geometry_validation_failed", validation_error=str(error))
                            rescued = None
                        planning_diagnostics.append(diagnostic)
                        if rescued is not None:
                            world_link6_fn = getattr(pose_error, "world_link6", None)
                            if callable(world_link6_fn):
                                from ni_rua.robot.motion.endpoint_ik_polish import polish_trajectory_endpoint
                                rescued = polish_trajectory_endpoint(
                                    rescued, limits=limits, target=target, pose_error=pose_error,
                                    world_link6=world_link6_fn)
                            return rescued, 1
            return None
        positions = self.np.asarray(result["position"], dtype=float)
        if positions.ndim != 2 or not len(positions) or positions.shape[1] != len(robot.arm_joints_name) or not self.np.isfinite(positions).all():
            raise ValueError("invalid native trajectory")
        if ((positions < limits[:, 0] - 1e-5) | (positions > limits[:, 1] + 1e-5)).any():
            raise ValueError("native trajectory exceeds joint limits")
        if getattr(self, "joint_replan_enabled", False) and joint_replan_context is not None:
            from ni_rua.robot.motion.joint_replan import select_joint_replan
            diagnostic = {"waypoint_index": waypoint_index, "stage": "joint_replan", "selected": False, "attempted": False}
            if planning_diagnostics is not None:
                planning_diagnostics.append(diagnostic)
            if joint_replan_context.get("interrupted", lambda: False)():
                diagnostic["reason"] = "action_interrupted_before_replan"
                return positions, 1
            try:
                joint_types, transforms, pose_error = self._joint_replan_geometry(robot, planner, target)
            except (ValueError, OSError, OverflowError) as error:
                diagnostic.update(reason="geometry_validation_failed", validation_error=str(error))
                return positions, 1
            model = getattr(self, "_joint_replan_model", None)
            if model is not None:
                diagnostic["robot_model_sha256"] = model["source_sha256"]
                diagnostic["robot_model_urdf_path"] = self._joint_replan_urdf_path
            # Compare candidate costs with the same rate and resampler that will
            # dispatch this segment, including per-waypoint speed overrides.
            segment_speed = joint_replan_context.get("speed_scale", 1.)
            diagnostic["speed_scale"] = segment_speed
            pos_tol = min(0.005, joint_replan_context.get("position_tolerance_m", 0.005))
            resample_fn = lambda value: self._resample_action_plan(
                value, robot.arm_name.split("_")[0], {"speed_scale": segment_speed}, start_q=current)
            positions = select_joint_replan(original=positions, current=current, limits=limits,
                joint_types=joint_types, transforms=transforms, pose_error=pose_error,
                resample=resample_fn, plan_joint=planner.plan_joint, deadline=joint_replan_context["deadline"],
                diagnostic=diagnostic, clock=time.monotonic, position_tolerance_m=pos_tol)
            if (not diagnostic.get("selected") and planning_diagnostics
                    and current[1] >= 0.05 and positions[-1, 1] < -0.05
                    and abs(float(positions[-1, 0] - current[0])) >= 1.8
                    and float(self.np.abs(self.np.diff(positions, axis=0)).sum()) >= 7.0):
                from ni_rua.robot.motion.joint_replan import nearest_equivalent, replan_from_ik_candidate
                ik_cands = [
                    d.get("candidate") for d in planning_diagnostics
                    if isinstance(d, dict) and d.get("stage") == "ik" and isinstance(d.get("candidate"), dict)
                    and d["candidate"].get("feasible_q_rads")
                ]
                if ik_cands:
                    unwrapped_normal = []
                    for raw_q in ik_cands[-1]["feasible_q_rads"]:
                        eq_q, _ = nearest_equivalent(current, self.np.asarray(raw_q, dtype=float), limits, joint_types)
                        if eq_q[1] >= 0.0 and abs(float(eq_q[0] - current[0])) < 1.8:
                            unwrapped_normal.append(eq_q)
                    normal_seeds = sorted(
                        unwrapped_normal,
                        key=lambda q: float(self.np.linalg.norm(q - current)),
                    )
                    if normal_seeds:
                        branch_diag = {"waypoint_index": waypoint_index, "stage": "joint_replan_from_ik",
                                       "selected": False, "attempted": False}
                        alt = replan_from_ik_candidate(
                            ik_q=normal_seeds[0], current=current, limits=limits,
                            joint_types=joint_types, transforms=transforms, pose_error=pose_error,
                            resample=resample_fn, plan_joint=planner.plan_joint,
                            deadline=joint_replan_context["deadline"],
                            diagnostic=branch_diag, clock=time.monotonic,
                            position_tolerance_m=pos_tol, allow_zero_turns=True)
                        if alt is not None:
                            old_rows = len(resample_fn(positions))
                            old_travel = float(self.np.abs(self.np.diff(positions, axis=0)).sum())
                            new_metrics = branch_diag.get("candidate") or {}
                            if (new_metrics.get("resampled_rows", old_rows) < old_rows
                                    and new_metrics.get("total_joint_travel_rad", old_travel) < old_travel - 1.0):
                                positions = alt
                            else:
                                branch_diag.update(selected=False, reason="no_strict_path_improvement")
                        planning_diagnostics.append(branch_diag)
            world_link6_fn = getattr(pose_error, "world_link6", None)
            if callable(world_link6_fn) and not joint_replan_context.get("interrupted", lambda: False)():
                from ni_rua.robot.motion.endpoint_ik_polish import polish_trajectory_endpoint
                polish_diag = {"waypoint_index": waypoint_index, "stage": "endpoint_ik_polish", "selected": False}
                positions = polish_trajectory_endpoint(
                    positions, limits=limits, target=target, pose_error=pose_error,
                    world_link6=world_link6_fn, diagnostic=polish_diag)
                if planning_diagnostics is not None and polish_diag.get("selected"):
                    planning_diagnostics.append(polish_diag)
        return positions, 1

    def _failure_feedback(self, action, arm, waypoint_index, diagnostics):
        from ni_rua.robot.motion.motion_failure import failure_feedback
        from ni_rua.robot.motion.planner_witness import capture_candidate_witness

        def witness(q_rad, joint_names, joint_derivatives=None):
            robot = self.robot.get_robot_by_arm_name(arm + "_arm")
            planner = self.robot.planner[robot.robot_name]
            options = {"joint_derivatives": joint_derivatives} if joint_derivatives is not None else {}
            return capture_candidate_witness(planner, q_rad, joint_names, **options)

        from ni_rua.robot.motion.planner_witness import SCOPE
        return failure_feedback(action, arm, waypoint_index, diagnostics, SCOPE, witness)

    @staticmethod
    def _preview_action_digest(action):
        # Identity, observation references and timeout may be refreshed by the
        # Harness. Every field affecting the commanded motion remains bound.
        motion = {key: action.get(key) for key in (
            "type", "mode", "frame_id", "tcp_config_id", "limits_profile", "path", "gripper_events")}
        motion.update({key: float(action.get(key, 1.)) for key in ("speed_scale", "gripper_speed_scale")})
        if "waypoint_speed_scales" in action:
            motion["waypoint_speed_scales"] = [float(scale) for scale in action["waypoint_speed_scales"]]
        return hashlib.sha256(json.dumps(motion, sort_keys=True, allow_nan=False).encode()).hexdigest()

    def _preview_state_binding(self, state=None):
        state = self.state() if state is None else state
        value = {"state": state, "last_dispatched_goals": self.last_dispatched_goals,
                 "sim_step": self.control_step, "native_action_count": int(self.env.take_action_cnt[0]),
                 "episode_ended": bool(self.env.end_flag[0])}
        return {"sim_step": self.control_step, "native_action_count": value["native_action_count"],
                "sha256": hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()}

    def _measured_gripper_goal(self, state, arm):
        gripper = state["arms"][arm].get("gripper", {})
        if gripper.get("position_source_kind") != "measurement":
            raise ValueError("slow_gripper_requires_measured_opening")
        robot = self.robot.get_robot_by_arm_name(arm + "_arm")
        names = list(robot.gripper_joints_name)
        base = names.index(robot.gripper_move["base"])
        value = float(gripper["position_m"][base])
        lower, upper = robot.gripper_scale
        normalized = ((value - lower) if robot.gripper_move["sign"] == 1 else (upper - value)) / (upper - lower)
        if not self.np.isfinite(normalized):
            raise ValueError("slow_gripper_requires_finite_measured_opening")
        return float(self.np.clip(normalized, 0., 1.))

    def _gripper_rows(self, action, state):
        row = self._held_row(state)
        steps = 0
        events = [event for event in action.get("gripper_events", []) if event["phase"] == "after_motion"]
        scale = action.get("gripper_speed_scale", 1.)
        initial = {}
        for event in events:
            index = 6 if event["arm"] == "left" else 13
            steps = max(steps, int(self.np.ceil(abs(event["goal_normalized"] - row[index]) / self.eef_gripper_dwell_step)))
            if scale < 1:
                initial[index] = self._measured_gripper_goal(state, event["arm"])
            row[index] = event["goal_normalized"]
        dwell = [list(row) for _ in range(max(1, steps))] if events else []
        if not initial:
            return dwell
        ramp_steps = max(int(self.np.ceil(abs(row[index] - value) / (self.eef_gripper_dwell_step * scale)))
                         for index, value in initial.items())
        ramp = []
        for step in range(1, ramp_steps + 1):
            command = list(row)
            for index, value in initial.items():
                command[index] = value + (row[index] - value) * step / ramp_steps
            ramp.append(command)
        return ramp + dwell

    def _gripper_start_change(self, action, rows):
        """Guard exact cached jaw rows; direct execution compiles at arrival."""
        scale = action.get("gripper_speed_scale", 1.)
        if scale == 1 or not rows:
            return None
        state = self.state()
        bound = self.eef_gripper_dwell_step * scale
        for event in action.get("gripper_events", []):
            if event["phase"] != "after_motion":
                continue
            arm = event["arm"]
            measured = self._measured_gripper_goal(state, arm)
            first = rows[0][6 if arm == "left" else 13]
            if abs(first - measured) > bound + 1e-12:
                return dict(arm=arm, measured_opening_normalized=measured,
                    first_goal_normalized=first, max_goal_step=bound,
                    recovery="submit a separate gripper request to ramp from the new measured opening")
        return None

    def _arrival_gripper_rows(self, action, held_row, *, state=None):
        """Compile jaws at admission, preserving every other actuator target.

        Call only after the relevant measured endpoint/dependency checks pass.
        This does not advance physics. The caller must admit the new row count
        against its remaining shared budget before dispatch. Exact preview
        execution deliberately does not use this helper.
        """
        state = self.state() if state is None else state
        rows = self._gripper_rows(action, state)
        events = [event for event in action.get("gripper_events", []) if event["phase"] == "after_motion"]
        indices = [6 if event["arm"] == "left" else 13 for event in events]
        result = []
        for row in rows:
            command = list(held_row)
            for index in indices:
                command[index] = row[index]
            result.append(command)
        scale = action.get("gripper_speed_scale", 1.)
        compilation = dict(mode="arrival_state", compiled_sim_step=self.control_step,
            gripper_speed_scale=scale, planned_steps=len(result),
            semantics="fresh jaw admission state; non-jaw actuator targets retained; no physics advanced")
        if scale < 1:
            compilation.update(max_goal_step=self.eef_gripper_dwell_step * scale,
                measured_opening_normalized={event["arm"]: self._measured_gripper_goal(state, event["arm"])
                                             for event in events})
        return result, compilation

    def _motion_segment(self, action, state, positions, arm, max_native_steps, *, last_waypoint=True):
        """Compile arm rows and a start-state estimate of after-motion jaws.

        Direct execution recompiles those jaws at arrival; exact previews keep
        these cached rows and guard their first step instead.
        """
        held = self._held_row(state)
        offset = 0 if arm == "left" else 7
        extra_rows = self._gripper_rows(action, state) if last_waypoint else []
        schedule, targets = None, None
        event = next((event for event in action.get("gripper_events", [])
                      if event["phase"] == "during_motion"), None) if last_waypoint else None
        if event is not None:
            from ni_rua.robot.motion.gripper_motion import synchronize
            scale = action.get("gripper_speed_scale", 1.)
            initial = self._measured_gripper_goal(state, arm) if scale < 1 else held[offset + 6]
            result = synchronize(positions, held[offset:offset + 6], initial, event,
                                 self.eef_gripper_dwell_step * scale, max_native_steps)
            if result is None:
                return None
            positions, targets, schedule = result
        if len(positions) + len(extra_rows) > max_native_steps:
            return None
        motion_rows = []
        for index, q in enumerate(positions):
            row = list(held)
            row[offset:offset + 6] = q.tolist()
            if targets is not None:
                row[offset + 6] = float(targets[index])
            motion_rows.append(row)
        for row in extra_rows:
            row[offset:offset + 6] = positions[-1].tolist()
        return positions, motion_rows, extra_rows, schedule

    def preview_batch(self, action):
        from ni_rua.robot.motion.batch_motion import preview_batch
        return preview_batch(self, action)

    def _is_dual_ee_action(self, action):
        path = action.get("path")
        points = path.get("waypoints") if isinstance(path, dict) else None
        return isinstance(points, list) and any(
            isinstance(waypoint, dict) and all(arm in waypoint for arm in ("left", "right"))
            for waypoint in points
        )

    def preview_motion(self, action):
        """Plan a single segment without observing/rendering or advancing physics.

        Cached rows are owned by this worker. A preview is consumed on the first
        execution attempt and may never silently fall back to another plan.
        """
        if self._is_dual_ee_action(action):
            raise ValueError("dual_arm_motion_preview_unsupported")
        if getattr(self, "motion_execution_mode", "resampled") == "feedback":
            raise ValueError("feedback_motion_preview_unsupported")
        if not has_calibration(self.observation_profile):
            raise ValueError("motion_preview_requires_calibrated_profile")
        if "preview_plan_id" in action:
            raise ValueError("motion_preview_cannot_reference_existing_plan")
        arm, target = validate_preview_action(action)
        segment_speed = self._waypoint_speed_scale(action)
        if self.env.end_flag[0]:
            raise ValueError("motion_preview_episode_ended")
        robot = self.robot.get_robot_by_arm_name(arm + "_arm")
        before = self.state()
        binding = self._preview_state_binding(before)
        started = time.monotonic()
        diagnostics = []
        options = {}
        if getattr(self, "joint_replan_enabled", False):
            options["joint_replan_context"] = {"deadline": started + action.get("timeout_s", 20),
                "speed_scale": segment_speed,
                "position_tolerance_m": action["path"].get("position_tolerance_m", 0.005)}
        plan = self._plan_segment(robot, target, diagnostics, 0, **options)
        if self._preview_state_binding() != binding:
            raise ValueError("motion_preview_state_changed_during_planning")
        result = {"status": "failed", "reason": "path_infeasible", "plan_id": None,
                  "jaw_execution_semantics": "exact cached after_motion rows; no arrival rebase; stale first jaw step stops before jaw dispatch",
                  "state_binding": binding, "before_state": before,
                  "speed_scale": action.get("speed_scale", 1.), "waypoint_speed_scales": [segment_speed],
                  "gripper_speed_scale": action.get("gripper_speed_scale", 1.),
                  "collision_scope": self.capabilities()["collision_scope"],
                  "physics_advanced": False, "executed_native_steps": 0,
                  "planning_elapsed_s": time.monotonic() - started}
        if plan is None:
            result["failure_feedback"] = self._failure_feedback(action, arm, 0, diagnostics)
            result["planner_failure_stage"] = result["failure_feedback"]["failure_stage"]
            result["failed_waypoint_index"] = 0
            return result
        positions = self._resample_action_plan(plan[0], arm, action)
        compiled = self._motion_segment(action, before, positions, arm, int(self.np.ceil(10 * self.control_hz)))
        if compiled is None:
            result["reason"] = "motion_duration_limit"
            return result
        positions, motion_rows, extra_rows, schedule = compiled
        if time.monotonic() - started > action.get("timeout_s", 20):
            result["reason"] = "planning_timeout"
            return result
        native_rows = motion_rows + extra_rows
        from ni_rua.robot.model.robot_model import urdf_manifest
        from ni_rua.robot.model.roboprobe_pose import quat_to_matrix
        from ni_rua.robot.model.geometry import array, fk, transform
        planner = self.robot.planner[robot.robot_name]
        config = planner.robot_cfg["robot_cfg"]["kinematics"]
        model = self.robot_model
        bases = {}
        geometry = {"available": False, "source_kind": "derived_from_public_proprioception_and_robot_model"}
        try:
            if model is None:
                model = urdf_manifest(self.root / self.robot_binding.urdf_path)
                from ni_rua.robot.embodiments.arx_x5.profile import (
                    ARX_X5,
                    apply_joint_limits_to_manifest,
                    arx_x5_planning_joint_limits_rad,
                )
                if self.robot_binding.robot.robot_model_id == ARX_X5.robot_model_id:
                    model = apply_joint_limits_to_manifest(model, arx_x5_planning_joint_limits_rad())
            for side, state in before["arms"].items():
                pose = state["ee_pose"]
                if (state.get("source_kind") != "measurement" or pose.get("source_kind") != "measurement"
                        or pose.get("frame_id") != action["frame_id"]
                        or pose.get("tcp_config_id") != action["tcp_config_id"]):
                    raise ValueError("preview_requires_public_measured_joint_and_ee_pose")
                names = list(state["joint_names"])
                values = array(state["q_rad"], (len(names),)).tolist()
                if not names or any(not isinstance(name, str) for name in names):
                    raise ValueError("preview_requires_named_arm_joints")
                gripper = state.get("gripper", {})
                finger_names = list(gripper.get("joint_names", []))
                if finger_names:
                    if gripper.get("position_source_kind") != "measurement":
                        raise ValueError("preview_requires_measured_finger_joints")
                    values += array(gripper["position_m"], (len(finger_names),)).tolist()
                    names += finger_names
                base_ee = fk({**model, "T_world_base": self.np.eye(4)},
                    {"joint_names": names, "q_rad": values, "source_kind": "measurement"})[robot.ee_link_name]
                quaternion = array(pose["quaternion_xyzw"], (4,))
                if abs(float(self.np.linalg.norm(quaternion)) - 1) > 1e-4:
                    raise ValueError("preview_requires_normalized_ee_quaternion")
                world_ee = self.np.eye(4)
                world_ee[:3, :3] = quat_to_matrix(quaternion[[3, 0, 1, 2]])
                world_ee[:3, 3] = array(pose["position_m"], (3,))
                bases[side] = transform(world_ee @ self.np.linalg.inv(base_ee)).tolist()
            if not bases or arm not in bases:
                raise ValueError("preview_requires_public_arm_geometry")
            geometry["available"] = True
        except (OSError, ValueError, TypeError, KeyError, AttributeError, ArithmeticError) as error:
            # A plan remains reusable even when public geometry is insufficient
            # for its advisory review. Never substitute simulator base/scene data.
            bases = {}
            geometry.update(reason="public_proprioception_or_robot_model_unavailable", error_type=type(error).__name__)
        plan_id = "plan-" + uuid.uuid4().hex
        cache = getattr(self, "_motion_previews", None)
        if cache is None:
            cache = self._motion_previews = {}
        # Bounded worker-local storage. Eviction rejects old references instead
        # of regenerating a plan. Reset starts a fresh worker and empty cache.
        while len(cache) >= 16:
            cache.pop(next(iter(cache)))
        cache[plan_id] = {"state_binding": binding, "action_digest": self._preview_action_digest(action),
                          "positions": positions.copy(), "motion_rows": deepcopy(motion_rows),
                          "gripper_rows": deepcopy(extra_rows), "gripper_motion": deepcopy(schedule)}
        result.update(status="planned", reason=None, plan_id=plan_id, robot_model=model, preview_geometry=geometry,
            planned_trace={"arm": arm, "waypoint_index": 0, "joint_names": list(robot.arm_joints_name),
                           "q_rad": positions.tolist(), "dt_s": 1 / self.control_hz,
                           "resampling": "legacy total variation" if segment_speed == 1 else "bounded significant-turn polyline; 0.001 rad simplification tolerance",
                           "speed_scale": segment_speed, "gripper_speed_scale": action.get("gripper_speed_scale", 1.),
                           "command_step_limits_rad": self._speed_step_limits(arm, segment_speed).tolist(),
                           "planned_motion_steps": len(motion_rows), "planned_gripper_steps": len(extra_rows)},
            native_rows=native_rows, planned_native_steps=len(native_rows),
            robot_collision_model={"spheres": config.get("collision_spheres", {}),
                "collision_sphere_buffer": config.get("collision_sphere_buffer", 0),
                "self_collision_buffer": config.get("self_collision_buffer", {}),
                "self_collision_ignore": config.get("self_collision_ignore", {}),
                "scope": "native configured sphere approximation; no attached task object"})
        if geometry["available"]:
            result["T_world_bases"] = bases
            result["T_world_bases_source_kind"] = geometry["source_kind"]
        if schedule is not None:
            result["planned_trace"]["gripper_motion"] = schedule
        from ni_rua.robot.model.robot_model import collision_mesh_bounds
        try:
            result["robot_collision_model"]["finger_bounds"] = collision_mesh_bounds(self.root / self.robot_binding.urdf_path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            result["robot_collision_model"]["finger_bounds"] = {}
            result["robot_collision_model"]["finger_bounds_unavailable"] = type(error).__name__
        return deepcopy(result)

    def _consume_motion_preview(self, action):
        plan_id = action.get("preview_plan_id")
        if not isinstance(plan_id, str) or not plan_id:
            raise ValueError("invalid_preview_plan_id")
        validate_preview_action(action)
        cached = getattr(self, "_motion_previews", {}).pop(plan_id, None)
        if cached is None:
            raise ValueError("preview_plan_unknown_expired_or_consumed")
        if cached["action_digest"] != self._preview_action_digest(action):
            raise ValueError("preview_plan_action_mismatch")
        if cached["state_binding"] != self._preview_state_binding():
            raise ValueError("preview_plan_stale_state")
        return cached

    def execute(self, action, progress, cancellation):
        feedback_mode = getattr(self, "motion_execution_mode", "resampled") == "feedback"
        batch_action = action.get("type") == "BatchAction"
        arm_queue = action.get("type") == "ArmQueueAction"
        dual_arm = self._is_dual_ee_action(action)
        unsupported = ("feedback_batch_unsupported" if feedback_mode and batch_action else
                       "arm_queue_preview_unsupported" if arm_queue and "preview_plan_id" in action else
                       "unsupported_capability:arm_queue" if arm_queue else
                       "dual_arm_motion_preview_unsupported" if dual_arm and "preview_plan_id" in action else
                       "unsupported_capability:dual_arm_motion" if dual_arm else
                       "feedback_action_speed_unsupported" if feedback_mode and (any(
                           action.get(key, 1.) != 1 for key in ("speed_scale", "gripper_speed_scale")) or
                           "waypoint_speed_scales" in action) else
                       "feedback_motion_preview_unsupported" if feedback_mode and "preview_plan_id" in action else
                       "feedback_during_motion_unsupported" if feedback_mode and any(
                           event.get("phase") == "during_motion" for event in action.get("gripper_events", [])) else None)
        if unsupported:
            return {"status": "rejected", "reason": unsupported,
                    "motion_execution_mode": "feedback" if feedback_mode else "resampled", "executed_steps": 0,
                    "executed_native_steps": 0, "completed_native_steps": 0, "executed_control_steps": 0,
                    "physics_advanced": False, "planned_trace": [], "dispatched_trace": [], "actual_trace": [],
                    "terminal_observation": None, "observation_unavailable_reason":
                        "feedback_rejected_before_dispatch" if feedback_mode else "retired_or_preview_rejected_before_dispatch",
                    "execution_interval": {"start_sim_step": self.control_step, "end_sim_step": self.control_step,
                                           "step_domain": "adapter_control_step"}}
        cached_preview = None
        cached_batch = None
        if batch_action:
            from ni_rua.robot.motion.batch_motion import consume_batch
            try:
                cached_batch = consume_batch(self, action)
            except ValueError as error:
                return {"status": "rejected", "reason": str(error), "batch_plan_id": action.get("batch_plan_id"),
                    "executed_steps": 0, "executed_native_steps": 0, "completed_native_steps": 0,
                    "executed_control_steps": 0, "physics_advanced": False,
                    "planned_trace": [], "dispatched_trace": [], "actual_trace": [],
                    "terminal_observation": None, "observation_unavailable_reason": "batch_rejected_before_dispatch",
                    "execution_interval": {"start_sim_step": self.control_step, "end_sim_step": self.control_step,
                                           "step_domain": "adapter_control_step"}}
        if "preview_plan_id" in action:
            try:
                cached_preview = self._consume_motion_preview(action)
            except ValueError as error:
                # All preview validation precedes observation and dispatch.
                # A known zero-motion rejection must not be turned into a lost
                # acknowledgement/unknown-physics state by the RPC boundary.
                return {"status": "rejected", "reason": str(error), "preview_plan_id": action["preview_plan_id"],
                        "executed_steps": 0, "executed_native_steps": 0, "completed_native_steps": 0,
                        "executed_control_steps": 0, "physics_advanced": False,
                        "planned_trace": [], "dispatched_trace": [], "actual_trace": [],
                        "terminal_observation": None, "observation_unavailable_reason": "preview_rejected_before_dispatch",
                        "execution_interval": {"start_sim_step": self.control_step, "end_sim_step": self.control_step,
                                               "step_domain": "adapter_control_step"}}
        layout = self.arm_layout
        joint_prefix = action.get("type") == "JointPrefixAction"
        if batch_action:
            dual_arm, arm_name, robot = True, "both", None
        elif joint_prefix:
            dual_arm = False
            rows = validate_joint_prefix(action)
            robot_obj = getattr(self, "robot", None)
            robot_list = getattr(robot_obj, "robot_list", None) or []
            robot_keys = getattr(robot_obj, "robot_key", None) or []
            for robot, asset in zip(robot_list, robot_keys):
                if getattr(robot, "type", None) != "target":
                    continue
                side = robot.arm_name.split("_")[0]
                j_slice = layout.joint_slice(side)
                limits = asset.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
                values = self.np.asarray(rows)[:, j_slice]
                if ((values < limits[:, 0] - 1e-5) | (values > limits[:, 1] + 1e-5)).any():
                    raise ValueError("joint_prefix_exceeds_live_joint_limits")
            arm_name, robot = None, None
        else:
            arm_name, _ = validate_action(action)
            dual_arm = False
            robot = self.robot.get_robot_by_arm_name(arm_name + "_arm") if arm_name else None
        before = self.observe()
        tracking_guards = {}
        chunk_tracking_guards = {}
        chunk_threshold_rad = float(getattr(self, "tracking_guard_threshold_rad", 0.5))
        chunk_consecutive_steps = int(getattr(self, "tracking_guard_consecutive_steps", 5))
        if joint_prefix:
            from ni_rua.robot.motion.tracking_guard import TrackingGuard
            chunk_tracking_guards = {
                side: TrackingGuard(threshold_rad=chunk_threshold_rad, consecutive_steps=chunk_consecutive_steps)
                for side in layout.arms
            }
        elif (robot is not None or dual_arm) and getattr(self, "tracking_guard_enabled", False):
            from ni_rua.robot.motion.tracking_guard import TrackingGuard
            tracking_guards = {side: TrackingGuard() for side in (layout.arms if dual_arm else (arm_name,))}
        motion_safety_enabled = bool(
            joint_prefix
            and getattr(self, "motion_safety_guard_enabled", False)
            and hasattr(getattr(self, "robot", None), "robot_list")
        )
        motion_safety_status = "pending" if motion_safety_enabled else "disabled"

        def _extract_measured_arm_q(state_obj, side):
            dof = layout.dof(side)
            if isinstance(state_obj, dict) and isinstance(state_obj.get("arms"), dict):
                arm_entry = state_obj["arms"].get(side)
                raw = arm_entry.get("q_rad") if isinstance(arm_entry, dict) else None
                if isinstance(raw, (list, tuple, self.np.ndarray)):
                    if len(raw) == dof:
                        return [float(v) for v in raw]
                    if len(raw) >= layout.row_width:
                        return layout.extract_arm_q(raw, side)
                return None
            if isinstance(state_obj, (list, tuple, self.np.ndarray)):
                if len(state_obj) >= layout.row_width:
                    return layout.extract_arm_q(state_obj, side)
                if len(state_obj) == dof:
                    return [float(v) for v in state_obj]
            return None
        start_step = self.control_step
        start_native_count = int(self.env.take_action_cnt[0])
        self.dispatch_log = []
        receipt = {"status": "failed", "reason": None, "before_state": before["robot_state"], "before_observation": before,
            "planned_trace": [], "dispatched_trace": [], "actual_trace": [], "executed_steps": 0, "waypoint_results": [],
            "trace_sampling": {"actual_every_native_actions": 1, "actual_boundary_samples": True},
            "collision_scope": "native policy joint targets; no planner collision proof" if joint_prefix else self.capabilities()["collision_scope"],
            "versions": self.versions}
        if not joint_prefix:
            receipt.update(speed_scale=action.get("speed_scale", 1.), gripper_speed_scale=action.get("gripper_speed_scale", 1.))
            if robot is not None:
                receipt["waypoint_speed_scales"] = [self._waypoint_speed_scale(action, index)
                    for index, _ in enumerate(action["path"]["waypoints"])]
        if not dual_arm and not joint_prefix:
            for event in action.get("gripper_events", []):
                if event["phase"] == "after_motion":
                    receipt.setdefault("gripper_execution", {})[event["arm"]] = {
                        "phase": "after_motion", "planned_steps": None, "completed_steps": 0,
                        "started": False, "command_complete": False, "dispatch_attempted_steps": 0,
                        "execution_uncertain": False,
                        "semantics": "completed command rows; does not prove grasp or retention"}
        if feedback_mode:
            receipt["motion_execution_mode"] = "feedback"
        deadline = time.monotonic() + action.get("timeout_s", 20)
        segments, planning_diagnostics = [], []
        from ni_rua.robot.motion.execution_evidence import ExecutionEvidence
        from ni_rua.robot.backends.robodojo.progress_async import (
            AsyncWorkerProgressEmitter,
            capture_progress_snapshot,
            materialize_progress_observation,
        )
        evidence = ExecutionEvidence(receipt, segments)
        progress_emitter = AsyncWorkerProgressEmitter(progress)

        def sample():
            evidence.sample(self.control_step, self.state())

        def interrupted(phase):
            if self.env.end_flag[0]:
                receipt.update(status="stopped", reason="episode_ended")
                receipt["stop_confirmation"] = self._hold()
                return True
            if cancellation.is_set() or time.monotonic() > deadline:
                receipt.update(status="stopped" if cancellation.is_set() else "failed",
                               reason="cancelled" if cancellation.is_set() else phase + "_timeout")
                receipt["stop_confirmation"] = self._hold()
                return True
            return False

        def dispatch(row, waypoint_index=None, *, command_phase="motion", arm_context=None):
            if interrupted("execution"):
                return False
            attempted = evidence.attempted(command_phase, arm_context)
            try:
                self._native_action(row)
            except Exception:
                evidence.failed(attempted)
                raise
            evidence.completed(command_phase, arm_context)
            sample()
            if command_phase == "joint_prefix" and chunk_tracking_guards:
                if interrupted("execution"):
                    return False
                latest_state = receipt["actual_trace"][-1]["state"]
                for side, guard in chunk_tracking_guards.items():
                    measured_q = _extract_measured_arm_q(latest_state, side)
                    if measured_q is None:
                        continue
                    divergence = guard.observe(layout.extract_arm_q(row, side), measured_q)
                    if divergence is not None:
                        failure = {"arm": side, **divergence}
                        stop_conf = self._hold_current_joint_targets()
                        receipt.update(
                            status="stopped",
                            reason="joint_tracking_divergence",
                            failed_arm=side,
                            tracking_guard=failure,
                            stop_confirmation=stop_conf,
                            policy_chunk_guard={
                                "motion_safety_enabled": motion_safety_enabled,
                                "motion_safety_status": motion_safety_status,
                                "tracking_guard_enabled": True,
                                "threshold_rad": guard.threshold_rad,
                                "consecutive_steps": guard.consecutive_steps,
                                "triggered": True,
                                "triggered_arm": side,
                                "divergence": divergence,
                            },
                        )
                        return False
            elif tracking_guards:
                if interrupted("execution"):
                    return False
                for side, guard in tracking_guards.items():
                    measured = receipt["actual_trace"][-1]["state"]["arms"][side]["q_rad"]
                    divergence = guard.observe(layout.extract_arm_q(row, side), measured)
                    if divergence is not None:
                        receipt.update(status="failed", reason="tracking_divergence", failed_waypoint_index=waypoint_index,
                                       tracking_guard={"arm": side, **divergence})
                        if arm_context is not None:
                            receipt["failed_waypoint_index"] = arm_context[side]["waypoint_index"]
                            if arm_context[side].get("stage_id") is not None:
                                receipt["failed_stage_id"] = arm_context[side]["stage_id"]
                        if dual_arm:
                            receipt["failed_arm"] = side
                        receipt["stop_confirmation"] = self._hold()
                        return False
            if receipt["executed_steps"] == 1 or receipt["executed_steps"] % 5 == 0:
                exec_steps = receipt["executed_steps"]
                ep_terminal = self.episode_terminal()
                mandatory_progress = (
                    exec_steps == 1
                    or "hold_native_steps" in action
                    or bool(isinstance(ep_terminal, dict) and ep_terminal.get("ended"))
                )
                base_payload = {
                    "phase": "executing",
                    "waypoint_index": waypoint_index,
                    **({"arm_context": deepcopy(arm_context)} if arm_context is not None else {}),
                    "executed_steps": exec_steps,
                    "sim_step": self.control_step,
                    "episode_terminal": ep_terminal,
                }
                # 常规运动期 5 Hz 中间帧将图像编码落盘与发包移出物理主线程（Latest-Frame-Wins）；
                # 首帧关键帧、有界等待采样及测试覆盖 observe 时保持同步递交以确保即时取消与精确采样语义
                can_async_snapshot = (
                    not mandatory_progress
                    and "observe" not in self.__dict__
                    and hasattr(self, "obs")
                    and hasattr(self, "env")
                )
                if can_async_snapshot:
                    snapshot = capture_progress_snapshot(self)
                    progress_emitter.submit(
                        lambda snap=snapshot, payload=base_payload: {
                            **payload,
                            "observation": materialize_progress_observation(self, snap),
                        },
                        mandatory=False,
                    )
                else:
                    self._cache_next_observe = True
                    try:
                        progress_obs = self.observe()
                    finally:
                        self._cache_next_observe = False
                    progress({**base_payload, "observation": progress_obs})
            return not interrupted("execution")

        def gripper_rows(state):
            return self._gripper_rows(action, state)

        sample()
        try:
            if interrupted("planning"):
                pass
            elif joint_prefix:
                admitted_chunk = True
                if motion_safety_enabled:
                    from ni_rua.robot.motion.motion_safety import JOINT_TRAVEL_FIELDS, admit_motion, extract_joint_travel_options
                    before_for_safety = deepcopy(before.get("robot_state") or {})
                    arms_for_safety = before_for_safety.setdefault("arms", {})
                    compiled_chunk = {}
                    for side in layout.arms:
                        q0 = _extract_measured_arm_q(before_for_safety, side)
                        if q0 is None:
                            continue
                        arm_entry = arms_for_safety.setdefault(side, {})
                        arm_entry.setdefault("q_rad", q0)
                        if not arm_entry.get("joint_names") and not getattr(self, "arm_joint_names", {}).get(side):
                            get_arm = getattr(getattr(self, "robot", None), "get_robot_by_arm_name", None)
                            if callable(get_arm):
                                try:
                                    arm_entry["joint_names"] = list(get_arm(side + "_arm").arm_joints_name)
                                except Exception:
                                    arm_entry["joint_names"] = [f"joint{i + 1}" for i in range(layout.dof(side))]
                            else:
                                arm_entry["joint_names"] = [f"joint{i + 1}" for i in range(layout.dof(side))]
                        compiled_chunk[side] = [layout.extract_arm_q(r, side) for r in rows]
                    if compiled_chunk:
                        travel_opts = (
                            extract_joint_travel_options(action)
                            if any(k in action for k in JOINT_TRAVEL_FIELDS)
                            else {}
                        )
                        raw_admit = admit_motion(
                            self,
                            before_for_safety,
                            compiled_chunk,
                            receipt,
                            native_steps=len(rows),
                            request_remaining=int(self.np.ceil(10 * self.control_hz)),
                            **travel_opts,
                        )
                        if isinstance(raw_admit, dict):
                            admitted_chunk = raw_admit.get("status") in ("ok", "pass")
                            decision = raw_admit
                        else:
                            admitted_chunk = bool(raw_admit)
                            decision = receipt.get("motion_safety") or (
                                (receipt.get("motion_safety_checks") or [{}])[-1]
                            )
                        motion_safety_status = (
                            str(decision.get("status", "pass" if admitted_chunk else "reject"))
                            if isinstance(decision, dict)
                            else ("pass" if admitted_chunk else "reject")
                        )
                        if not admitted_chunk:
                            rej_reason = (
                                (decision.get("reason") if isinstance(decision, dict) and decision.get("reason") else None)
                                or receipt.get("reason")
                                or "motion_safety_rejected"
                            )
                            stop_conf = self._hold_current_joint_targets()
                            receipt.update(
                                status="rejected",
                                reason=rej_reason,
                                physics_advanced=False,
                                stop_confirmation=stop_conf,
                                motion_safety=decision,
                                policy_chunk_guard={
                                    "motion_safety_enabled": True,
                                    "motion_safety_status": motion_safety_status,
                                    "tracking_guard_enabled": True,
                                    "threshold_rad": chunk_threshold_rad,
                                    "consecutive_steps": chunk_consecutive_steps,
                                    "triggered": False,
                                },
                            )
                    else:
                        motion_safety_status = "unavailable"
                if admitted_chunk:
                    segments.append({"action_space": "native_joint", "actions": rows, "dt_s": 1 / self.control_hz,
                                     "policy_provenance": action["policy_provenance"]})
                    progress({"phase": "started", "planned_steps": len(rows), "sim_step": self.control_step})
                    for row in rows:
                        if not dispatch(row, command_phase="joint_prefix"):
                            break
                    else:
                        receipt.update(status="completed", reason=None)
                    receipt.setdefault(
                        "policy_chunk_guard",
                        {
                            "motion_safety_enabled": motion_safety_enabled,
                            "motion_safety_status": motion_safety_status,
                            "tracking_guard_enabled": True,
                            "threshold_rad": chunk_threshold_rad,
                            "consecutive_steps": chunk_consecutive_steps,
                            "triggered": False,
                        },
                    )
            elif batch_action:
                from ni_rua.robot.motion.batch_scheduler import BatchScheduler
                BatchScheduler(self).execute(action, cached_batch, receipt, segments, progress, interrupted, dispatch)
            elif robot is None:
                if "hold_native_steps" in action:
                    held = self._held_row(before["robot_state"])
                    rows = [list(held) for _ in range(action["hold_native_steps"])]
                else:
                    rows = gripper_rows(before["robot_state"])
                if len(rows) > int(self.np.ceil(10 * self.control_hz)):
                    raise ValueError("motion_duration_limit")
                segments.append({"action_space": "native_joint", "actions": rows, "dt_s": 1 / self.control_hz,
                                 "gripper_speed_scale": action.get("gripper_speed_scale", 1.), "planned_gripper_steps": len(rows)})
                for jaw in receipt.get("gripper_execution", {}).values():
                    jaw["planned_steps"] = len(rows)
                progress({"phase": "started", "planned_steps": len(rows), "sim_step": self.control_step})
                from ni_rua.robot.motion.motion_safety import admit_jaw_budget
                if admit_jaw_budget(self, before["robot_state"], ("left", "right"), receipt,
                        native_steps=len(rows), request_remaining=int(self.np.ceil(10*self.control_hz))):
                    for row in rows:
                        if not dispatch(row, command_phase="hold" if "hold_native_steps" in action else "gripper"):
                            break
                    else:
                        receipt.update(status="completed", reason=None)
            else:
                for waypoint_index, waypoint in enumerate(action["path"]["waypoints"]):
                    target = waypoint[arm_name]
                    segment_speed = self._waypoint_speed_scale(action, waypoint_index)
                    if interrupted("planning"):
                        break
                    progress({"phase": "planning", "waypoint_index": waypoint_index, "sim_step": self.control_step})
                    plan_options = {}
                    path = action["path"]
                    if (not feedback_mode and getattr(self, "joint_replan_enabled", False) and path.get("kind") == "backend_free"
                            and path.get("blend_radius_m", 0) == 0 and path.get("orientation", "backend_free") == "backend_free"
                            and not any(path.get(key) for key in ("constraints", "path_constraints", "constraint_pose"))):
                        plan_options["joint_replan_context"] = {"deadline": deadline,
                            "speed_scale": segment_speed,
                            "position_tolerance_m": path.get("position_tolerance_m", 0.005),
                            "interrupted": lambda: interrupted("planning")}
                    plan = ((cached_preview["positions"], 1) if cached_preview is not None else
                            self._plan_segment(robot, target, planning_diagnostics, waypoint_index, **plan_options))
                    if interrupted("planning"):
                        break
                    if plan is None:
                        receipt.update(reason="path_infeasible", failed_waypoint_index=waypoint_index)
                        receipt["failure_feedback"] = self._failure_feedback(action, arm_name, waypoint_index,
                                                                              planning_diagnostics)
                        receipt["planner_failure_stage"] = receipt["failure_feedback"]["failure_stage"]
                        break
                    if feedback_mode:
                        from ni_rua.robot.motion.feedback_motion import ArrivalMonitor, pose_error
                        current = self.state()
                        # Select the nearest legal revolute equivalent once, then
                        # keep it fixed. Preserve the native plan as provenance.
                        endpoint_diagnostic = {"waypoint_index": waypoint_index,
                            "stage": "feedback_endpoint", "validated": False}
                        planning_diagnostics.append(endpoint_diagnostic)
                        try:
                            endpoint = self._feedback_endpoint(robot, target, current["arms"][arm_name]["q_rad"],
                                plan[0][-1], action["path"].get("position_tolerance_m", 0.005), endpoint_diagnostic)
                        except (ValueError, OSError, OverflowError) as error:
                            endpoint_diagnostic.update(reason="endpoint_validation_failed", validation_error=str(error))
                            receipt.update(reason="feedback_endpoint_invalid", failed_waypoint_index=waypoint_index)
                            break
                        row = self._held_row(current)
                        offset = 0 if arm_name == "left" else 7
                        row[offset:offset + 6] = endpoint.tolist()
                        monitor = ArrivalMonitor(target, endpoint, current["arms"][arm_name],
                                                 action["path"].get("position_tolerance_m", 0.005),
                                                 action["path"].get("orientation_tolerance_rad", 0.1))
                        segment = {"arm": arm_name, "waypoint_index": waypoint_index,
                            "joint_names": list(robot.arm_joints_name), "q_rad": [endpoint.tolist()],
                            "speed_scale": segment_speed,
                            "dt_s": 1 / self.control_hz, "execution_mode": "feedback",
                            "resampling": "none: repeat a fixed endpoint until measured arrival; not the original planner path",
                            "reference_resampled_steps": max(1, int(self.np.ceil(
                                self.np.abs(self.np.diff(plan[0], axis=0)).sum(axis=0) / self.arm_step_limits[arm_name]).max())),
                            "reference_steps_semantics": "diagnostic only; no dense trajectory is dispatched",
                            "feedback_endpoint": endpoint_diagnostic,
                            "feedback_controller": monitor.settings(), "feedback_samples": [],
                            "executed_motion_steps": 0}
                        segments.append(segment)
                        progress({"phase": "started", "waypoint_index": waypoint_index,
                                  "execution_mode": "feedback", "sim_step": self.control_step,
                                  "max_native_steps": int(self.np.ceil(10 * self.control_hz)) - receipt["executed_steps"]})
                        arrived = False
                        while receipt["executed_steps"] < int(self.np.ceil(10 * self.control_hz)):
                            completed_before = receipt["executed_steps"]
                            keep_running = dispatch(row, waypoint_index)
                            completed = receipt["executed_steps"] - completed_before
                            segment["executed_motion_steps"] += completed
                            if completed:
                                outcome, measured = monitor.observe(receipt["actual_trace"][-1]["state"]["arms"][arm_name])
                                segment["feedback_samples"].append(measured)
                            # A completed native step can simultaneously end the
                            # episode. Keep its sample, but terminal/cancel wins.
                            if not keep_running:
                                break
                            receipt.update(position_error_m=measured["position_error_m"],
                                           orientation_error_rad=measured["orientation_error_rad"])
                            if outcome == "arrived":
                                arrived = True
                                segment["feedback_outcome"] = "arrived"
                                break
                            if outcome == "stalled":
                                receipt.update(reason="feedback_stalled", failed_waypoint_index=waypoint_index)
                                segment["feedback_outcome"] = "stalled"
                                break
                        else:
                            receipt.update(reason="motion_duration_limit", failed_waypoint_index=waypoint_index)
                        if not arrived:
                            segment.setdefault("feedback_outcome", receipt.get("reason") or "interrupted")
                            break
                        last_waypoint = waypoint_index == len(action["path"]["waypoints"]) - 1
                        extra_rows = self._gripper_rows(action, self.state()) if last_waypoint else []
                        if last_waypoint:
                            for jaw in receipt.get("gripper_execution", {}).values():
                                jaw["planned_steps"] = len(extra_rows)
                        if receipt["executed_steps"] + len(extra_rows) > int(self.np.ceil(10 * self.control_hz)):
                            receipt.update(reason="motion_duration_limit", failed_waypoint_index=waypoint_index)
                            break
                        # Preserve the chosen arm endpoint during the unchanged
                        # after_motion jaw dwell. Never release on failed arrival.
                        for grip_row in extra_rows:
                            grip_row[offset:offset + 6] = endpoint.tolist()
                            if not dispatch(grip_row, waypoint_index, command_phase="gripper"):
                                break
                        else:
                            actual = self.state()["arms"][arm_name]["ee_pose"]
                            position_error, quaternion_error = pose_error(actual, target)
                            receipt["waypoint_results"].append({"waypoint_index": waypoint_index,
                                "speed_scale": segment_speed,
                                "position_error_m": position_error, "orientation_error_rad": quaternion_error,
                                "sim_step": self.control_step})
                            receipt.update(position_error_m=position_error, orientation_error_rad=quaternion_error)
                            if position_error > action["path"].get("position_tolerance_m", 0.005) or quaternion_error > action["path"].get("orientation_tolerance_rad", 0.1):
                                receipt.update(reason="tracking_error", failed_waypoint_index=waypoint_index)
                                break
                            continue
                        break
                    positions = cached_preview["positions"] if cached_preview is not None else self._resample_action_plan(plan[0], arm_name, action, waypoint_index)
                    last_waypoint = waypoint_index == len(action["path"]["waypoints"]) - 1
                    remaining = int(self.np.ceil(10 * self.control_hz)) - receipt["executed_steps"]
                    compiled = ((positions, deepcopy(cached_preview["motion_rows"]),
                                 deepcopy(cached_preview["gripper_rows"]), deepcopy(cached_preview["gripper_motion"]))
                                if cached_preview is not None else
                                self._motion_segment(action, self.state(), positions, arm_name, remaining,
                                                     last_waypoint=last_waypoint))
                    if compiled is None or len(compiled[1]) + len(compiled[2]) > remaining:
                        receipt.update(reason="motion_duration_limit", failed_waypoint_index=waypoint_index)
                        break
                    positions, motion_rows, extra_rows, schedule = compiled
                    from ni_rua.robot.motion.motion_safety import admit_motion
                    if not admit_motion(self, self.state(), {arm_name: positions}, receipt,
                            native_steps=len(motion_rows)+len(extra_rows), request_remaining=remaining,
                            waypoint_index=waypoint_index):
                        break
                    if last_waypoint:
                        for jaw in receipt.get("gripper_execution", {}).values():
                            jaw["planned_steps"] = len(extra_rows)
                    segments.append({"arm": arm_name, "waypoint_index": waypoint_index,
                        "joint_names": list(robot.arm_joints_name), "q_rad": positions.tolist(), "dt_s": 1 / self.control_hz,
                        "resampling": "legacy total variation; 10 s cap" if segment_speed == 1 else "bounded significant-turn polyline; 0.001 rad simplification tolerance; 10 s cap",
                        "speed_scale": segment_speed, "gripper_speed_scale": action.get("gripper_speed_scale", 1.),
                        "command_step_limits_rad": self._speed_step_limits(arm_name, segment_speed).tolist(),
                        "planned_motion_steps": len(motion_rows), "planned_gripper_steps": len(extra_rows)})
                    if schedule is not None:
                        segments[-1]["gripper_motion"] = schedule
                    progress({"phase": "started", "waypoint_index": waypoint_index, "speed_scale": segment_speed,
                              "planned_steps": len(positions) + len(extra_rows), "sim_step": self.control_step})
                    for row in motion_rows:
                        if not dispatch(row, waypoint_index):
                            break
                    else:
                        def checked_endpoint(phase):
                            from ni_rua.robot.motion.feedback_motion import pose_error
                            position_error, quaternion_error = pose_error(self.state()["arms"][arm_name]["ee_pose"], target)
                            result = {"waypoint_index": waypoint_index, "position_error_m": position_error,
                                      "orientation_error_rad": quaternion_error, "sim_step": self.control_step,
                                      "speed_scale": segment_speed, "phase": phase}
                            receipt.update(position_error_m=position_error, orientation_error_rad=quaternion_error,
                                endpoint_result_waypoint_index=waypoint_index, endpoint_result_sim_step=self.control_step,
                                endpoint_result_phase=phase)
                            valid = position_error <= path.get("position_tolerance_m", .005) and quaternion_error <= path.get("orientation_tolerance_rad", .1)
                            if not valid:
                                receipt.update(reason="tracking_error", failed_waypoint_index=waypoint_index,
                                               failed_arm=arm_name, failed_phase=phase)
                                receipt["stop_confirmation"] = self._hold()
                            return valid, result

                        # The jaw must not close or release at an unverified
                        # endpoint. A failed approach returns feedback first.
                        arrived, arrival_result = checked_endpoint("before_gripper" if extra_rows else "motion_complete")
                        receipt.setdefault("motion_arrival_results", []).append(arrival_result)
                        if not arrived:
                            receipt["waypoint_results"].append(arrival_result)
                            break
                        # Direct jaws use the actual arrival opening. Explicit
                        # previews retain exact rows and their stale-start guard.
                        if extra_rows and cached_preview is None:
                            initial_steps = len(extra_rows)
                            extra_rows, compilation = self._arrival_gripper_rows(action, motion_rows[-1])
                            segments[-1].update(initial_gripper_steps_estimate=initial_steps,
                                planned_gripper_steps=len(extra_rows), gripper_actions=extra_rows,
                                gripper_compilation=compilation)
                            for jaw in receipt.get("gripper_execution", {}).values():
                                jaw["planned_steps"] = len(extra_rows)
                            if receipt["executed_steps"] + len(extra_rows) > int(self.np.ceil(10 * self.control_hz)):
                                receipt.update(reason="motion_duration_limit", failed_waypoint_index=waypoint_index,
                                    failed_arm=arm_name, failed_phase="before_gripper")
                                receipt["stop_confirmation"] = self._hold()
                                break
                        elif cached_preview is not None:
                            changed = self._gripper_start_change(action, extra_rows)
                            if changed is not None:
                                receipt.update(reason="gripper_start_state_changed", failed_waypoint_index=waypoint_index,
                                               gripper_start_state=changed, failed_phase="before_gripper")
                                receipt["stop_confirmation"] = self._hold()
                                break
                        from ni_rua.robot.motion.motion_safety import admit_jaw_budget
                        if not admit_jaw_budget(self,self.state(),[arm_name],receipt,native_steps=len(extra_rows),
                                request_remaining=int(self.np.ceil(10*self.control_hz))-receipt['executed_steps'],
                                waypoint_index=waypoint_index):
                            break
                        for grip_row in extra_rows:
                            if not dispatch(grip_row, waypoint_index, command_phase="gripper"):
                                break
                        else:
                            valid, final_result = checked_endpoint("after_gripper") if extra_rows else (True, arrival_result)
                            receipt["waypoint_results"].append(final_result)
                            if not valid:
                                break
                            continue
                    break
                else:
                    receipt.update(status="completed", reason=None)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            receipt.update(status="failed", reason=f"backend_error: {type(error).__name__}: {error}")
            receipt["stop_confirmation"] = self._hold()
            native_now = int(self.env.take_action_cnt[0])
            stage_uncertain = any(
                isinstance(st, dict) and st.get("execution_uncertain")
                for st in (receipt.get("stage_results") or {}).values()
            )
            if (
                native_now != self.evaluator_actions
                or native_now != start_native_count + int(receipt.get("executed_steps", 0))
                or stage_uncertain
                or "simulator_nonfinite_robot_state" in str(error)
            ):
                receipt["status"] = "unknown"
                receipt["execution_uncertain"] = True
                self.evaluator_failure = f"native_action_failed: {type(error).__name__}: {error}"
        if cached_preview is not None:
            receipt["preview_plan_id"] = action["preview_plan_id"]
            receipt["preview_state_binding"] = cached_preview["state_binding"]
            receipt["preview_execution_semantics"] = "cached native rows; no replanning, resampling or arrival jaw rebase"
        evidence.finish(start_control_step=start_step, control_step=self.control_step,
            start_native_count=start_native_count, native_count=int(self.env.take_action_cnt[0]),
            episode_terminal=self.episode_terminal(), dispatched_trace=self.dispatch_log)
        self.dispatch_log = None
        if int(self.env.take_action_cnt[0]) > start_native_count or self.control_step > start_step:
            self._last_process_score = self._snapshot_initial_process_score()
        progress_emitter.finish(drop_pending_intermediate=True)
        terminal_sample_captured = False
        try:
            sample()
            terminal_sample_captured = True
            receipt["terminal_observation"] = self.observe()
        except Exception as error:
            receipt.update(terminal_observation=None, terminal_observation_error=str(error))
            if not terminal_sample_captured:
                receipt["trace_sampling"].update(actual_boundary_samples=False,
                    terminal_state_sample_error=str(error))
            try:
                self._record_observer_anchor(
                    process_score_override=getattr(
                        self, "_last_process_score", getattr(self, "_initial_process_score", None)
                    ),
                    read_live_score=False,
                )
            except Exception:
                pass
        try:
            episode_directory = getattr(self, "directory", None)
            if episode_directory is not None:
                directory = episode_directory / "development-diagnostics"
                directory.mkdir(exist_ok=True)
                private = {"audience": "observer_only", "action_id": action.get("action_id"),
                           "planning_diagnostics": planning_diagnostics}
                if self.observation_profile == "rgb_proprio_v1":
                    private["receipt"] = receipt
                else:
                    private.update(observation_profile=self.observation_profile,
                                   joint_replan_enabled=bool(getattr(self, "joint_replan_enabled", False)),
                                   status=receipt["status"], reason=receipt["reason"],
                                   executed_native_steps=receipt["executed_native_steps"])
                (directory / f"action-{uuid.uuid4().hex}.json").write_text(json.dumps(private, allow_nan=False))
        except Exception as error:
            try:
                print(f"Private development diagnostic write failed: {error}", file=sys.stderr)
            except Exception:
                pass
        if self.observation_profile == "rgb_proprio_v1":
            from ni_rua.core.observation_policy import actor_robot_state
            try:
                receipt["before_state"] = actor_robot_state(receipt["before_state"], "rgb_proprio_v1")
            except (ValueError, KeyError, TypeError) as err:
                receipt["before_state"] = None
                receipt["trace_projection_error"] = str(err)
            for item in receipt["actual_trace"]:
                try:
                    item["state"] = actor_robot_state(item["state"], "rgb_proprio_v1")
                except (ValueError, KeyError, TypeError) as err:
                    item["state"] = None
                    item["state_projection_error"] = str(err)
                    receipt.setdefault("trace_projection_error", str(err))
        return receipt

    def _supports_fast_app_exit(self):
        """判断 self.app 是否为真实 Isaac SimulationApp 且未强制要求逐扩展慢卸载。"""
        if os.environ.get("NI_RUA_ROBODOJO_FULL_APP_UNLOAD") == "1":
            return False
        app = getattr(self, "app", None)
        if app is None:
            return False
        # 真实 SimulationApp 在实例字典中持有 `_app`，避免误命中 unittest.mock.Mock 惰性属性
        raw_kit_app = vars(app).get("_app") if hasattr(app, "__dict__") else None
        if raw_kit_app is None:
            return False
        context = getattr(app, "context", None)
        return context is not None and callable(getattr(context, "close_stage", None))

    def _fast_close_simulation_app(self):
        """对真实 Isaac SimulationApp 停 Replicator 并关 Stage，跳过 69s 逐扩展卸载（随后 protocol.py 发完 ACK 即 os._exit(0)）。"""
        if not self._supports_fast_app_exit():
            return False
        app = self.app
        try:
            import omni.replicator.core as rep

            if rep.orchestrator.get_status() not in (
                rep.orchestrator.Status.STOPPED,
                rep.orchestrator.Status.STOPPING,
            ):
                rep.orchestrator.stop()
            rep.orchestrator.set_capture_on_play(False)
        except Exception:
            pass
        context = app.context
        can_close = getattr(context, "can_close_stage", None)
        if not callable(can_close) or can_close():
            context.close_stage()
        try:
            app._exiting = True
        except Exception:
            pass
        return True

    def close(self, progress=None):
        progress = progress or (lambda value: None)
        try:
            self.env.close()
            progress({"phase": "environment_closed"})
        finally:
            fast_exit = self._supports_fast_app_exit()
            try:
                progress({
                    "phase": "application_close_started",
                    "fast_shutdown": True if fast_exit else getattr(self.app, "config", {}).get("fast_shutdown"),
                })
            finally:
                if not self._fast_close_simulation_app():
                    self.app.close()
            progress({"phase": "application_closed"})


def main():
    global protocol_output
    # Native Kit writes directly to fd 1; give it the log fd and retain a clean IPC fd.
    protocol_output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    parser = argparse.ArgumentParser()
    parser.add_argument("--robodojo-root", required=True)
    parser.add_argument("--robot-model-id", default="arx-x5")
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--task", default="stack_bowls")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layout-id", type=int, default=0)
    parser.add_argument("--observation-profile", choices=ACTOR_PROFILES, default=ACTOR_PROFILE)
    parser.add_argument("--tracking-guard", action="store_true")
    parser.add_argument("--joint-replan", action="store_true")
    parser.add_argument("--motion-safety-guard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--trajectory-preview", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--motion-execution-mode", choices=("resampled", "feedback"), default="resampled")
    parser.add_argument("--scene-truth-log", default=None, help="analysis only: append simulator truth to this JSONL path")
    arguments = parser.parse_args()
    serve_worker(RoboDojoAdapter, arguments, emit)


if __name__ == "__main__":
    main()
