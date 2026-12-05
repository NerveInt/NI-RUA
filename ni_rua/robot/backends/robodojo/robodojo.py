"""Configure RoboDojo operations above the independently owned worker transport."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import uuid

from ...model.arx_contract import FRAME_ID, TCP_CONFIG_ID, validate_joint_prefix, validate_preview_action
from ...model.arx_contract import validate_action as validate_arx_action
from ....core.observation_policy import ACTOR_PROFILES
from .robot_process import RobotProcess, WIRE_PREFIX
from ...model.embodiments import arx_x5_profile, get_robodojo_robot
from ...motion.arx_actions import compile_action
from ...motion.batch_scheduler import ArmLayout

_UNSET = object()


def validate_action(action):
    """Compatibility entry for native command validation, without starting a worker."""
    if action.get("type") == "BatchAction":
        from ...motion.batch_contract import validate_batch_action
        validate_batch_action(action)
        return "both", None
    if action.get("type") == "ArmQueueAction":
        raise ValueError("unsupported_capability:arm_queue")
    return validate_arx_action(action)


class RobotBackend(RobotProcess):
    """One long-lived JSONL worker, with independently deliverable cancellation."""

    validate_action = staticmethod(validate_action)
    compile_action = staticmethod(compile_action)
    robot_binding = get_robodojo_robot()

    def __init__(self, robodojo_root=None, python=None,
                 gpu_id=None, task=None, run_dir="runs/robot", seed=None, layout_id=None,
                 observation_profile=None, tracking_guard=_UNSET, joint_replan=_UNSET, *,
                 motion_execution_mode=_UNSET, config=None):
        from ....core.config import Config, motion_thresholds
        config = config if config is not None else Config.load()
        if config.backend.environment != "robodojo":
            raise ValueError(f"unsupported_robodojo_environment: {config.backend.environment}")
        self.robot_binding = get_robodojo_robot(config.backend.robot_model_id)
        gpu_id = config.run.gpu if gpu_id is None else gpu_id
        task = config.run.task if task is None else task
        seed = config.run.seed if seed is None else seed
        layout_id = config.run.layout_id if layout_id is None else layout_id
        observation_profile = config.features.observation_profile if observation_profile is None else observation_profile
        tracking_guard = config.features.tracking_guard if tracking_guard is _UNSET else tracking_guard
        joint_replan = config.features.joint_replan if joint_replan is _UNSET else joint_replan
        if type(tracking_guard) is not bool:
            raise ValueError("invalid_tracking_guard")
        self.tracking_guard = tracking_guard
        if type(joint_replan) is not bool:
            raise ValueError("invalid_joint_replan")
        self.joint_replan = joint_replan
        self.motion_safety_guard = config.features.motion_safety_guard
        self.trajectory_preview = config.features.trajectory_preview
        motion_execution_mode = (config.features.motion_execution_mode
                                 if motion_execution_mode is _UNSET else motion_execution_mode)
        if type(motion_execution_mode) is not str or motion_execution_mode not in ('resampled', 'feedback'):
            raise ValueError("invalid_motion_execution_mode")
        self.motion_execution_mode = motion_execution_mode
        self.root = str(Path(robodojo_root if robodojo_root is not None else config.backend.root).expanduser())
        self.python = str(Path(python if python is not None else config.backend.python).expanduser())
        self.gpu_id = gpu_id
        self.task, self.seed, self.layout_id = task, seed, layout_id
        if observation_profile not in ACTOR_PROFILES:
            raise ValueError("unsupported observation profile")
        self.observation_profile = observation_profile
        from ....core.storage.images import image_settings
        self.image_settings = image_settings(config.images.to_dict())
        self.motion_thresholds = motion_thresholds(config.features)
        self.scene_truth_log = bool(getattr(getattr(config, "analysis", None), "scene_truth_log", False))
        super().__init__(run_dir)

    def embodiment_profile(self):
        """The run's ``EmbodimentProfile`` (pure, parent-side, no worker): ``arx_x5_profile`` of this backend's
        RoboDojo binding, its resolved ``motion_thresholds`` (from ``config.features``; the same values the worker
        receives as ``NI_RUA_MOTION_THRESHOLDS``) and ``motion_execution_mode``. Read once by ``Harness.__init__``."""
        return arx_x5_profile(binding=self.robot_binding, thresholds=getattr(self, "motion_thresholds", None),
                              motion_execution_mode=getattr(self, "motion_execution_mode", "resampled"))

    def embodiment_spec(self):
        """Return ``EmbodimentSpec`` for RoboDojo's ARX-X5 binding overlaid with ``embodiment_profile()``."""
        from ..driver_protocol import overlay_profile_onto_spec
        from ...embodiments.arx_x5.profile import arx_x5_spec
        return overlay_profile_onto_spec(arx_x5_spec(), self.embodiment_profile())

    def controller_capabilities(self):
        """Return ``ControllerCapabilities`` for RoboDojo's 250 Hz joint/resampled trajectory driver."""
        from ....core.specs.controller_spec import ControllerCapabilities
        return ControllerCapabilities(
            control_mode="joint_position",
            execution_semantics="cached_trajectory_replay" if self.motion_execution_mode == "resampled" else "direct_joint_servo",
            supports_variable_stiffness=False,
            nominal_translational_kp_n_per_m=None,
            max_step_pos_delta_m=None,
            max_step_ori_delta_rad=None,
            has_gravity_sag=False,
            native_action_hz=250.0,
        )

    def backend_execution_spec(self):
        """Return ``BackendExecutionSpec`` for RoboDojo."""
        from ....core.specs.run_contract import BackendExecutionSpec, IkCapabilitySpec
        prof = self.embodiment_profile()
        supports = set(prof.supports)
        modes = (
            "preview",
            "preflight",
            "execute",
            *(["execute_if_clean"] if ("execute_if_clean" in supports and self.motion_execution_mode != "feedback") else []),
            "direct",
            *(["reach"] if "reach" in supports else []),
        )
        return BackendExecutionSpec(
            environment_id="robodojo",
            display_name="RoboDojo",
            controller=self.controller_capabilities(),
            ik_capabilities=IkCapabilitySpec(
                solver_kind="analytic_6r_plus_pinocchio",
                supports_jaw_symmetry=True,
                supports_approach_tilt=True,
                reach_pose_forms=frozenset({"cartesian_quat", "grasp_angles"}) if "reach" in modes else frozenset(),
            ),
            supported_modes=modes,
            implemented_batch_fields=frozenset({
                "mode", "image_delivery", "camera_id", "detail", "plan_update",
                *(["auto_execute_if_clean"] if "execute_if_clean" in modes else []),
                "observation_id", "action_id", "plan_id", "source_plan_id",
                "start_from_stage_id", "stage_overrides", "skip_failed_stage",
                "expected_cursor", "expected_revision", "trajectory_ref", "path_kind",
                "stages", "checkpoint_after_gripper", "allow_jaw_symmetry", "allow_approach_tilt",
                "grip_guard_preset", "min_aperture_m", "max_aperture_m",
                "carry_slip_guard", "carry_slip_scope", "slip_consecutive_steps", "visual_guard",
                "joint_travel_preset", "max_joint_travel_rad", "max_backtracking_rad",
                "tolerance_preset", "position_tolerance_m", "orientation_tolerance_rad",
                "max_upward_dz_m", "max_downward_dz_m", "stall_guard_preset", "max_tracking_divergence_m",
                "clearance_preset", "clearance_height_m", "target_exemption_preset", "target_exemption_radius_m",
                "settle", "speed_preset", "speed_scale", "gripper_speed_preset", "gripper_speed_scale",
                "review_proxies", "obstacles", "obstacle_object_ids", "obstacle_policy", "ignore_obstacle_ids",
                "held_object", "held_objects", "contact_entity_id", "initial_contact", "placement_contact",
                "timeout_s",
            }),
            implemented_stage_fields=frozenset({
                "id", "kind", "arm", "depends_on", "reason", "position_m", "quaternion_xyzw",
                "grasp_position_m", "angles_deg", "via_grasp_poses", "contact_region", "contact_depth_m",
                "goal_normalized", "gripper_goal_normalized", "gripper_motion", "checkpoint_after_gripper",
                "allow_jaw_symmetry", "allow_approach_tilt", "clearance_preset", "clearance_height_m",
                "grip_guard_preset", "min_aperture_m", "max_aperture_m",
                "carry_slip_guard", "carry_slip_scope", "slip_consecutive_steps",
                "joint_travel_preset", "max_joint_travel_rad", "max_backtracking_rad",
                "tolerance_preset", "position_tolerance_m", "orientation_tolerance_rad",
                "max_upward_dz_m", "max_downward_dz_m", "stall_guard_preset", "max_tracking_divergence_m",
                "settle_steps", "speed_preset", "speed_scale", "gripper_speed_preset", "gripper_speed_scale",
            }),
            emitted_receipt_fields=frozenset({
                "status", "reason", "batch_status", "action_id",
                "batch_plan_id", "batch_cursor", "batch_revision",
                "completed_stage_ids", "failed_stage_id", "failed_arm", "pending_stage_ids",
                "physics_advanced", "executed_steps", "executed_native_steps",
                "completed_native_steps", "executed_control_steps", "wall_clock_duration_s",
                "execution_interval", "before_state", "before_observation", "terminal_observation",
                "result_observation_id", "stop_confirmed", "stop_confirmation",
                "checkpoint_reason", "checkpoint_reason_code", "actual_trace_ref",
                "planned_trace", "dispatched_trace", "actual_trace", "episode_terminal",
                "stage_results", "arm_results", "waypoint_results", "gripper_execution", "grip_facts",
                "grasp_contact_feedback", "contact_stopped", "contact_block_summary",
                "vertical_compliance_accepted", "endpoint_residual_m", "first_divergence",
                "in_hand_tracking_error", "wait",
            }),
        )

    def scene_manifest(self):
        """Return ``SceneArenaManifest`` for RoboDojo."""
        from ....core.specs.scene_spec import SceneArenaManifest, SupportSurface3D
        prof = self.embodiment_profile()
        return SceneArenaManifest(
            environment_id="robodojo",
            display_name="RoboDojo",
            planning_frame_id=prof.frame_id,
            workspace_min_m=(-1.0, -1.2, 0.0),
            workspace_max_m=(1.4, 1.2, 1.8),
            prior_support_surfaces=(
                SupportSurface3D(
                    surface_id="surf_main_table",
                    kind="horizontal",
                    origin_m=(0.35, 0.0, 0.75),
                    normal_world=(0.0, 0.0, 1.0),
                    axis_u_world=(1.0, 0.0, 0.0),
                    axis_v_world=(0.0, 1.0, 0.0),
                    polygon_uv_m=((-0.6, -0.8), (0.6, -0.8), (0.6, 0.8), (-0.6, 0.8)),
                ),
            ),
            cameras={cid: {"camera_id": cid} for cid in prof.cameras},
            clock="simulated_steps",
            control_hz=float(prof.control_hz),
            step_domain="robodojo_native_action",
            per_request_step_limit=prof.per_request_step_limit,
            episode_horizon_steps=None,
        )

    @property
    def arm_layout(self) -> ArmLayout:
        """Command-row ``ArmLayout`` derived from this backend's ``EmbodimentProfile``."""
        return ArmLayout.from_profile(self.embodiment_profile())

    def start(self):
        if self.process is not None:
            return self.capabilities
        self.run_dir.mkdir(parents=True, exist_ok=True)
        from ....core.config import DEFAULT_SUBPROCESS_THREAD_ENV
        environment = os.environ.copy()
        for key, value in DEFAULT_SUBPROCESS_THREAD_ENV.items():
            environment.setdefault(key, value)
        project = str(Path(__file__).resolve().parents[4])
        environment.update(CUDA_VISIBLE_DEVICES=str(self.gpu_id), ROBODOJO_RENDER_GPU=str(self.gpu_id),
                           NI_RUA_IMAGE_SETTINGS=json.dumps(self.image_settings),
                           NI_RUA_MOTION_THRESHOLDS=json.dumps(self.motion_thresholds),
                           ACCEPT_EULA="Y", OMNI_KIT_ACCEPT_EULA="YES",
                           PYTHONDONTWRITEBYTECODE="1",
                           PYTHONPATH=os.pathsep.join((project, self.root, str(Path(self.root) / "XPolicyLab"), environment.get("PYTHONPATH", ""))))
        command = [self.python, "-u", "-m", "ni_rua.robot.backends.robodojo.robot_worker", "--robodojo-root", self.root,
                                        "--robot-model-id", self.robot_binding.robot.robot_model_id,
                                        "--gpu", str(self.gpu_id), "--task", self.task, "--run-dir", str(self.run_dir),
                                        "--seed", str(self.seed), "--layout-id", str(self.layout_id),
                                        "--observation-profile", self.observation_profile,
                                        "--motion-execution-mode", self.motion_execution_mode,
                                        "--motion-safety-guard" if self.motion_safety_guard else "--no-motion-safety-guard",
                                        "--trajectory-preview" if self.trajectory_preview else "--no-trajectory-preview",
                                        *(["--tracking-guard"] if getattr(self, "tracking_guard", False) else []),
                                        *(["--joint-replan"] if getattr(self, "joint_replan", False) else [])]
        if getattr(self, "scene_truth_log", False):
            from .scene_truth import truth_path
            command += ["--scene-truth-log", str(truth_path(self.run_dir))]
        try:
            return self.start_process(command, cwd=self.root, environment=environment)
        except RuntimeError as error:
            message = str(error)
            # A simulator CUDA fault during bootstrap precedes any action; restart once on a fresh worker.
            # Allocation failures are left to the queue's delayed OOM retry.
            if (not message.startswith("bootstrap_failed") or "CUDA error" not in message
                    or "out of memory" in message.lower() or getattr(self, "bootstrap_retries", 0) >= 1):
                raise
            cleanup = self.close()
            if cleanup.get("process_exit_confirmed") is not True:
                raise
            self.process, self.failure, self.capabilities = None, None, None
            self.bootstrap_retries = getattr(self, "bootstrap_retries", 0) + 1
            (self.run_dir / "bootstrap-retry.json").write_text(json.dumps(
                dict(attempt=self.bootstrap_retries + 1, previous_error=message[:500])) + "\n")
            return self.start_process(command, cwd=self.root, environment=environment)

    def observe(self):
        with self.operation_lock:
            return self._request("observe")

    def validate_reset(self, seed=0, layout_id=0):
        """Read-only preflight; a refusal leaves the current worker and world intact."""
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in (seed, layout_id)):
            raise ValueError("seed and layout_id must be nonnegative integers")
        layout = Path(self.root) / "Assets" / self.robot_binding.layout_directory / str(seed) / f"{self.task}_{layout_id}.json"
        try:
            layout.read_bytes()
        except OSError as error:
            raise ValueError(f"reset_layout_unavailable: seed={seed}, layout_id={layout_id}") from error
        return layout

    def reset(self, seed=0, layout_id=0):
        with self.operation_lock:
            self.validate_reset(seed, layout_id)
            before = self._request("observe")["robot_state"]
            cleanup = self.close()
            if (cleanup.get("process_exit_confirmed") is not True
                    or cleanup.get("reader_exit_confirmed", True) is not True):
                raise RuntimeError("reset_requires_previous_worker_exit")
            self.process, self.failure, self.capabilities = None, None, None
            self.seed, self.layout_id = seed, layout_id
            self.start()
            observation = self._request("observe")
            return {"reset_id": str(uuid.uuid4()), "episode_index": 0, "seed": seed, "layout_id": layout_id,
                    "before_state": before, "robot_state": observation["robot_state"], "observation": observation,
                    "clock": "paused", "reset_strategy": "fresh_worker_official_eval_reset"}

    def evaluate(self, final_check=True):
        """Privileged native judgment. Harness must never publish it to actor tools."""
        with self.operation_lock:
            return self._request("evaluate", {"final_check": bool(final_check)})

    def observer_snapshot(self):
        """Hidden native scene state for independent observer audits only."""
        with self.operation_lock:
            return self._request("observer_snapshot")

    def record(self, enabled=True):
        """Observer recording at 5 Hz simulation time; physics remains worker-owned."""
        with self.operation_lock:
            return self._request("record", {"enabled": bool(enabled)})

    def save_video(self):
        with self.operation_lock:
            return self._request("save_video")

    def prepare_video_job(self):
        """封存录制帧清单到 video_job.json，供独立进程异步编码 MP4。"""
        with self.operation_lock:
            return self._request("prepare_video_job")

    def execute(self, action, progress_callback=None, cancel_flag=None):
        if action.get("type") == "JointPrefixAction":
            validate_joint_prefix(action)
        else:
            validate_action(action)
        with self.operation_lock:
            return self._request("execute", action, timeout=action.get("timeout_s", 20) + 60,
                                 progress=progress_callback, cancel=cancel_flag)

    def preview_motion(self, action):
        """Plan without advancing physics; the returned plan can be executed once."""
        validate_preview_action(action)
        if "preview_plan_id" in action:
            raise ValueError("motion_preview_cannot_reference_existing_plan")
        with self.operation_lock:
            return self._request("preview_motion", action, timeout=action.get("timeout_s", 20) + 60)

    def preview_batch(self, action):
        from ...motion.batch_contract import validate_batch_action
        validate_batch_action(action, profile=self.embodiment_profile())
        with self.operation_lock:
            return self._request("preview_batch", action, timeout=action.get("timeout_s", 120) + 60)

    def execute_joint_prefix(self, action, progress_callback=None, cancel_flag=None):
        validate_joint_prefix(action)
        return self.execute(action, progress_callback, cancel_flag)

    def fast_forward_slice(self, checkpoint_spec, timeout=180.0):
        with self.operation_lock:
            return self._request("fast_forward_slice", checkpoint_spec, timeout=timeout)


RoboDojoBackend = RobotBackend
