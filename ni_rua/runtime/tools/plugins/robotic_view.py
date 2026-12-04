"""Optional, read-only inverse wrist-camera pose calculation.

The plugin receives one owner-bound callback. It cannot execute, observe, select
an obstacle-free view or read arbitrary artifacts. Target coordinates are the
caller's hypotheses, not estimated object truth.

On an arm with at least 6 joints the requested camera pose is converted in
closed form (``checks.ik`` 'not_checked'). On an arm with fewer joints (the
5-joint SO-101) an arbitrary camera pose is generally unreachable, so the view
is solved in joint space over the formal robot model and the reachable TCP pose
is returned with its residuals (``checks.ik``: status, eye position, optical
axis and image roll errors, and the tolerances of the status).
"""
from copy import deepcopy
from functools import partial
import itertools
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ....core.action_validation import finite_vector
from ....core.contracts import IDENTITY
from ....robot.model.embodiments import ARX_X5, ARX_X5_PROFILE, EmbodimentProfile
from ....robot.model.geometry import array, project, transform
from ....robot.model.kinematics import _extract_origin_4x4, fk_manifest
from ....core.observation_policy import actor_robot_state, has_calibration, reject_privileged, require_actor_observation
from ....robot.model.roboprobe_pose import quat_to_matrix
from ....core.tool_output import ToolOutput
from ..registry import ToolSpec, validator_for

#: Arms with at least this many joints get the closed-form camera pose; fewer are solved in joint space.
FULL_POSE_ARM_DOF = 6
#: Weight of the image-up residual against the eye and aim residuals in the joint-space view solve (all three are
#: points at the requested eye-target distance, m). It ranks image roll below eye position and aim: roll moves the
#: solution only within the poses that keep the eye and aim (a wrist camera looking along the roll axis can turn freely
#: there), and a 90 deg roll error at 0.2 m weighs like about 3 mm of eye error elsewhere.
IMAGE_ROLL_RESIDUAL_WEIGHT = 0.01


def _object(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


def _vector(length, description=None):
    value = dict(type='array', items={'type': 'number'}, minItems=length, maxItems=length)
    if description:
        value['description'] = description
    return value


def _build_input_schema(profile=None):
    if profile is None or profile.tcp_config_id == ARX_X5.tcp_config_id:
        tcp_label = 'native link6'
        tcp_short = 'link6'
        frame_label = 'native env_origin'
    else:
        tcp_label = profile.tcp_link
        tcp_short = profile.tcp_link
        frame_label = profile.frame_id
    return _object({
        'observation_id': dict(type='string', minLength=1, maxLength=200,
            description='Current idle formal observation ID, 1–200 characters; historical or in-motion observations are rejected.'),
        'camera_id': dict(type='string', minLength=1, maxLength=100,
            description=f'Existing calibrated wrist camera ID, 1–100 characters, rigidly attached to {tcp_label} through a disclosed fixed-joint chain. Fixed head cameras are unsupported.'),
        'eye_position_m': _vector(3, f'Exactly three finite numbers [x,y,z]: caller-selected desired camera optical center in metres in the observation calibration reference frame ({frame_label}). This is not the {tcp_short} position.'),
        'target_position_m': _vector(3, 'Exactly three finite numbers [x,y,z]: caller-estimated or hypothesized look-at point in the SAME reference frame/metres. Must differ from eye_position_m by at least 1e-6 m. No object location is inferred.'),
        'up_vector': _vector(3, 'Exactly three finite numbers: nonzero desired image-up direction in the SAME reference frame; magnitude is ignored. Its angle to the view axis must have sine greater than 1e-6. Choose explicitly; no default or automatic roll is selected.')})


_NONNEG = {'type': 'number', 'minimum': 0}


def _reduced_dof(profile):
    """True when an arm of ``profile`` has fewer than ``FULL_POSE_ARM_DOF`` joints (False without joint lists)."""
    if not isinstance(profile, EmbodimentProfile):
        return False
    arm_dofs = [len(joints) for joints in profile.arm_joint_names.values()]
    return bool(arm_dofs) and min(arm_dofs) < FULL_POSE_ARM_DOF


def _ik_check_schema(profile):
    if not _reduced_dof(profile):
        return {'const': 'not_checked'}
    return _object({
        'status': {'enum': ['solved', 'unsolved']},
        'eye_position_error_m': dict(_NONNEG),
        'optical_axis_error_deg': {'type': ['number', 'null'], 'minimum': 0, 'maximum': 180},
        'image_roll_error_deg': {'type': ['number', 'null'], 'minimum': -180, 'maximum': 180},
        'tolerances': _object({'eye_position_m': dict(_NONNEG), 'optical_axis_deg': dict(_NONNEG)})})


def _build_output_schema(profile=None):
    arms = list(profile.arms) if profile is not None else ['left', 'right']
    tcp_id = profile.tcp_config_id if profile is not None else 'arx-x5-link6-v1'
    move = _object({'id': {'const': 'view'}, 'kind': {'const': 'move'},
        'arm': {'enum': arms}, 'position_m': _vector(3), 'quaternion_xyzw': _vector(4)})
    return _object({
        'status': {'const': 'calculated'}, 'observation_id': {'type': 'string'}, 'camera_id': {'type': 'string'},
        'frame_id': {'type': 'string'}, 'tcp_config_id': {'const': tcp_id},
        'robot_action_preview': _object({'tool': {'const': 'robot_action'}, 'arguments': _object({
            'mode': {'const': 'preview'}, 'observation_id': {'type': 'string'},
            'stages': dict(type='array', items=move, minItems=1, maxItems=1)})}),
        'checks': _object({'ik': _ik_check_schema(profile), 'collision': {'const': 'not_checked'},
            'visibility': {'const': 'unknown'}, 'retention': {'const': 'unknown'}})})


INPUT_SCHEMA = _build_input_schema()
_MOVE = _object({'id': {'const': 'view'}, 'kind': {'const': 'move'},
    'arm': {'enum': ['left', 'right']}, 'position_m': _vector(3), 'quaternion_xyzw': _vector(4)})
OUTPUT_SCHEMA = _build_output_schema()

# Default TCP config ID (ARX-X5 link6); overridden per EmbodimentProfile when provided.
TCP_CONFIG_ID = ARX_X5.tcp_config_id


def _embodiment_supports_robotic_view(profile):
    if not isinstance(profile, EmbodimentProfile):
        return True
    return bool(profile.wrist_cameras)


def _unavailable(availability, arguments, *, profile=None):
    if not has_calibration(availability.observation_profile):
        return 'robotic_view_requires_permitted_calibration'
    eff_profile = profile if profile is not None else getattr(availability, 'embodiment', None)
    caps = availability.capabilities or {}
    if isinstance(eff_profile, EmbodimentProfile):
        if not _embodiment_supports_robotic_view(eff_profile):
            return (
                'robotic_view_requires_arx_x5_link6_wrist_camera'
                if eff_profile.robot_model_id == ARX_X5.robot_model_id
                else 'robotic_view_requires_wrist_camera'
            )
        expected_tcp = eff_profile.tcp_config_id
        if caps.get('tcp_config_id') not in (None, expected_tcp):
            return (
                'robotic_view_requires_arx_x5_link6_wrist_camera'
                if eff_profile.robot_model_id == ARX_X5.robot_model_id
                else 'robotic_view_tcp_config_mismatch'
            )
    else:
        expected_tcp = TCP_CONFIG_ID
        if caps.get('tcp_config_id') not in (None, expected_tcp):
            return 'robotic_view_requires_arx_x5_link6_wrist_camera'
    return None


def make_robotic_view_tool(read, *, profile=None):
    """Expose a narrow read callback, never a robot/Store/general tool dispatcher."""
    if not callable(read):
        raise TypeError('robotic_view_reader_required')

    def handle(context, arguments, correlation):
        return read(arguments, correlation)

    tcp_link = profile.tcp_link if isinstance(profile, EmbodimentProfile) else 'link6'
    if _reduced_dof(profile):
        description = (
            f'Calculate a reachable wrist-camera view from your chosen eye position, target point and image-up '
            f'direction, using the current formal camera calibration and robot model. Optical axes are '
            f'right/down/forward. This arm has fewer than {FULL_POSE_ARM_DOF} joints, so the joints are solved to put '
            'the optical centre at eye_position_m with the optical axis through target_position_m; the image up '
            'direction follows up_vector only as far as the joints allow. Returns the reached '
            f'{tcp_link} position and quaternion_xyzw inside suggested robot_action preview arguments, and '
            'checks.ik: solved or unsolved against checks.ik.tolerances, with the achieved errors (unsolved returns '
            'the closest view found). This tool does not call preview or execute. Review a separate robot_action '
            'preview before choosing to move. Prefer an otherwise free wrist for a useful complementary view; do not '
            'disturb a holding arm merely for a picture. Choose eye/target coordinates from permitted evidence, '
            'optionally using existing geometry_query; this tool does not infer target depth or select a viewpoint. '
            'No new image, model call, obstacle avoidance, visibility, contact, retention or task-success check is '
            'performed. A calculated pose is not proof of a safe or useful view. Camera motion uses the existing '
            'action path and consumes its normal budget if you execute it. The suggested preview is grounded in this '
            'observation and may become stale after another action.'
        )
    else:
        description = (
            f'Calculate a wrist-camera look-at pose from your chosen eye position, target point and image-up direction, '
            f'using the current formal camera-to-{tcp_link} calibration. Optical axes are right/down/forward. '
            f'Returns a {tcp_link} position and quaternion_xyzw inside suggested robot_action preview arguments; '
            'this tool does not call preview or execute. Review a separate robot_action preview before choosing to move. '
            'Prefer an otherwise free wrist for a useful complementary view; do not disturb a holding arm merely for a picture. '
            'Choose eye/target coordinates from permitted evidence, optionally using existing geometry_query; '
            'this tool does not infer target depth or select a viewpoint. No new image, model call, IK, obstacle avoidance, '
            'visibility, contact, retention or task-success check is performed. A calculated pose is not proof of a safe '
            'or useful view. Camera motion uses the existing action path and consumes its normal budget if you execute it. '
            'The suggested preview is grounded in this observation and may become stale after another action.'
        )
    in_schema = deepcopy(INPUT_SCHEMA) if profile is None else _build_input_schema(profile)
    out_schema = deepcopy(OUTPUT_SCHEMA) if profile is None else _build_output_schema(profile)
    unavail = _unavailable if profile is None else partial(_unavailable, profile=profile)
    definition = dict(type='function', name='robotic_view', description=description, inputSchema=in_schema)
    # Built without a profile (the gateway configures plugins before the robot exists), the registry re-renders it
    # for the run's embodiment (ToolSpec.for_embodiment), so the definition and output schema match that robot.
    rebind = partial(_for_embodiment, read) if profile is None else None
    return ToolSpec(definition, handle, roles=frozenset({'actor', 'program'}), effect='read',
        unavailable=unavail, api_version='1.0', output_schemas={'robotic_view': out_schema}, for_embodiment=rebind)


def _for_embodiment(read, profile):
    return make_robotic_view_tool(read, profile=profile)


def _unit(vector, name):
    vector = array(vector, (3,))
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        raise ValueError('robotic_view_zero_' + name)
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def _solve_pose(mount, eye, target, up):
    """Return desired TCP-link and camera transforms. No model or world-state inference."""
    mount = transform(mount)
    for name, value in [('eye_position_m', eye), ('target_position_m', target), ('up_vector', up)]:
        finite_vector(value, 3, name)
    eye, target = array(eye, (3,)), array(target, (3,))
    with np.errstate(over='ignore', invalid='ignore'):
        delta = target - eye
        distance = np.linalg.norm(delta)
    if not np.isfinite(distance) or distance < 1e-6:
        raise ValueError('robotic_view_target_distance_invalid')
    forward = _unit(delta, 'view_axis')
    right = np.cross(forward, _unit(up, 'up_vector'))
    if float(np.linalg.norm(right)) <= 1e-6:
        raise ValueError('robotic_view_up_parallel_to_view_axis')
    right = _unit(right, 'right_axis')
    down = np.cross(forward, right)
    desired_camera = np.eye(4)
    desired_camera[:3, :3] = np.column_stack((right, down, forward))
    desired_camera[:3, 3] = eye
    with np.errstate(over='ignore', invalid='ignore'):
        desired_link = desired_camera @ np.linalg.inv(mount)
    return transform(desired_link), transform(desired_camera)


def _image_roll_error_deg(camera, up):
    """Signed angle (deg, right-handed about the optical axis +z) from ``up`` projected into the image plane to the
    camera's image-up direction (-y); None when ``up`` lies along the optical axis (no image direction to compare)."""
    axis, image_up = camera[:3, 2], -camera[:3, 1]
    up = np.asarray(up, dtype=np.float64) / float(np.linalg.norm(up))
    projected = up - float(up @ axis) * axis
    norm = float(np.linalg.norm(projected))
    if norm <= 1e-6:
        return None
    projected = projected / norm
    return math.degrees(math.atan2(float(np.cross(projected, image_up) @ axis), float(projected @ image_up)))


def _view_errors(camera, eye, target, up):
    """``(eye_position_error_m, optical_axis_error_deg, image_roll_error_deg)`` of a reached camera pose (4x4):
    distance from ``eye``; angle between the optical axis and the reached-eye-to-``target`` direction (None when the
    camera sits on the target); ``_image_roll_error_deg``."""
    eye_error = float(np.linalg.norm(camera[:3, 3] - eye))
    ray = target - camera[:3, 3]
    reach = float(np.linalg.norm(ray))
    axis_error = None if reach <= 1e-9 else math.degrees(
        math.acos(float(np.clip(camera[:3, 2] @ ray / reach, -1.0, 1.0))))
    return eye_error, axis_error, _image_roll_error_deg(camera, up)


def _solve_reduced_dof_view(model, arm_joints, q_measured, camera_link, T_link_camera, T_frame_base, tcp_link,
                            eye, target, up, tolerance, requested_down):
    """Joint-space view for an arm with fewer than ``FULL_POSE_ARM_DOF`` joints, over the formal robot ``model``.

    Least squares within the model joint ``limits`` (rad) of three 3-vectors in metres at the requested eye-target
    distance d: the optical centre minus ``eye``, the point d along the optical axis minus ``target`` (equal weights:
    both are positions), and ``IMAGE_ROLL_RESIDUAL_WEIGHT`` times d times the camera +y minus ``requested_down``
    (the requested camera +y from ``_solve_pose``, unit vector). The residual has local minima, so it starts from
    ``q_measured`` (clipped to the limits), the limits' midpoint, and every combination of the quarter points of the
    inner joints' ranges (all but the first and last joint; 2**3 for 5 joints) with the first joint turned toward the
    eye about the arm base +z (the base yaw of a serial arm). A start is solved when ``eye_position_error_m <= tolerance.position_m``
    and ``optical_axis_error_deg <= degrees(tolerance.orientation_rad)``; among solved ones the smallest absolute
    image roll error wins (the image roll is the free outcome of the arm), then the least joint travel from
    ``q_measured``; with none solved, the smallest residual. Returns ``q_rad``, the reached ``camera`` and ``tcp``
    (4x4 in the observation frame), ``status`` and the three ``_view_errors``."""
    by_name = {joint.get('name'): joint for joint in model['joints']}
    lower, upper = [], []
    for name in arm_joints:
        limits = (by_name.get(name) or {}).get('limits')
        if not isinstance(limits, dict) or not {'lower', 'upper'} <= set(limits):
            raise ValueError('robotic_view_robot_model_missing_joint_limits:' + str(name))
        lower.append(float(limits['lower']))
        upper.append(float(limits['upper']))
    lower, upper = np.array(lower), np.array(upper)
    eye, target, down = array(eye, (3,)), array(target, (3,)), array(requested_down, (3,))
    distance = float(np.linalg.norm(target - eye))
    seed = np.clip(np.asarray(q_measured, dtype=np.float64), lower, upper)
    middle = (lower + upper) / 2.0
    eye_base = np.linalg.inv(T_frame_base) @ np.r_[eye, 1.0]
    toward_eye = math.atan2(float(eye_base[1]), float(eye_base[0]))
    starts = [seed, middle]
    inner = range(1, len(arm_joints) - 1)
    for corner in itertools.product((0.25, 0.75), repeat=len(inner)):
        start = middle.copy()
        start[0] = toward_eye
        for index, fraction in zip(inner, corner):
            start[index] = lower[index] + fraction * (upper[index] - lower[index])
        starts.append(np.clip(start, lower, upper))

    def poses(q):
        return fk_manifest(model, dict(zip(arm_joints, map(float, q))), T_world_base=T_frame_base,
                           require_source_kind=False)

    def residual(q):
        camera = poses(q)[camera_link] @ T_link_camera
        return np.concatenate((camera[:3, 3] - eye, camera[:3, 3] + distance * camera[:3, 2] - target,
                               IMAGE_ROLL_RESIDUAL_WEIGHT * distance * (camera[:3, 1] - down)))

    position_tolerance, axis_tolerance = float(tolerance.position_m), math.degrees(float(tolerance.orientation_rad))
    best = None
    for start in starts:
        q = np.clip(least_squares(residual, start, bounds=(lower, upper), method='trf').x, lower, upper)
        link_poses = poses(q)
        camera = link_poses[camera_link] @ T_link_camera
        errors = _view_errors(camera, eye, target, up)
        solved = errors[0] <= position_tolerance and errors[1] is not None and errors[1] <= axis_tolerance
        travel = float(np.max(np.abs(q - seed)))
        key = ((0, abs(errors[2]) if errors[2] is not None else 180.0, travel) if solved
               else (1, float(np.sum(residual(q) ** 2)), travel))
        if best is None or key < best[0]:
            best = (key, dict(q_rad=q, camera=camera, tcp=link_poses[tcp_link],
                              status='solved' if solved else 'unsolved', errors=errors))
    return best[1]


def _joint_origin(joint):
    """Parent-to-joint 4x4 of a robot-model joint (``T_parent_joint``, or a URDF ``origin``); a joint with neither
    raises instead of being read as the identity."""
    if 'T_parent_joint' in joint:
        return transform(joint.get('T_parent_joint'))
    if isinstance(joint.get('origin'), dict):
        return transform(_extract_origin_4x4(joint))
    raise ValueError('robotic_view_robot_model_joint_without_origin')


def _fixed_ancestors(by_child, link, start):
    """``({ancestor: T_ancestor_link @ start}, stopped_at_movable)`` for ``link`` and every link above it reached
    through fixed joints only, nearest first; ``start`` is the transform carried from ``link`` (4x4)."""
    found, current, seen = {link: start}, start, {link}
    while link in by_child:
        joint = by_child[link]
        if joint.get('type') != 'fixed':
            return found, True
        current = _joint_origin(joint) @ current
        link = joint.get('parent')
        if not isinstance(link, str):
            raise ValueError('robotic_view_invalid_mount_parent')
        if link in seen:
            raise ValueError('robotic_view_no_fixed_link6_mount_chain')
        seen.add(link)
        found[link] = current
    return found, False


def _link6_optical_mount(model, calibration, *, tcp_link='link6'):
    """TCP-to-optical transform ``T_tcp_camera`` (4x4, m) through the nearest link that both
    ``calibration['link_name']`` and ``tcp_link`` reach through fixed joints only (the camera link may sit above,
    below or beside the TCP link: SO-101 ``gripper_link`` is the parent of ``gripper_frame_link``). No movable joint is
    evaluated: a chain that needs one raises ``robotic_view_mount_chain_is_movable``."""
    link = calibration.get('link_name')
    if not isinstance(link, str) or not link:
        raise ValueError('robotic_view_missing_mount_link')
    joints = model.get('joints')
    if not isinstance(joints, list):
        raise ValueError('robotic_view_missing_robot_model_joints')
    by_child = {}
    for joint in joints:
        child = joint.get('child')
        if not isinstance(child, str) or child in by_child:
            raise ValueError('robotic_view_ambiguous_robot_model_chain')
        by_child[child] = joint
    camera_up, camera_movable = _fixed_ancestors(by_child, link, transform(calibration.get('T_link_camera')).copy())
    tcp_up, tcp_movable = _fixed_ancestors(by_child, tcp_link, np.eye(4))
    common = next((name for name in camera_up if name in tcp_up), None)
    if common is None:
        raise ValueError('robotic_view_mount_chain_is_movable' if camera_movable or tcp_movable
                         else 'robotic_view_no_fixed_link6_mount_chain')
    if common == tcp_link:
        return transform(camera_up[common])
    with np.errstate(over='ignore', invalid='ignore'):
        return transform(np.linalg.inv(tcp_up[common]) @ camera_up[common])


def _identity(bundle, identity):
    if any(bundle.get(k) != identity[k] for k in IDENTITY):
        raise ValueError('robotic_view_outside_current_episode')


def _require_current(harness, identifier):
    if not harness.accepting or harness.active_action or not harness.latest or harness.latest.get('observation_id') != identifier:
        raise ValueError('robotic_view_requires_current_idle_observation')
    _identity(harness.latest, harness.identity)


def read_robotic_view(harness, arguments, correlation):
    """Trusted owner adapter. Read only permitted current calibration/proprio."""
    profile = getattr(harness, 'embodiment', None)
    eff_profile = profile if isinstance(profile, EmbodimentProfile) else ARX_X5_PROFILE
    in_schema = INPUT_SCHEMA if eff_profile.tcp_config_id == TCP_CONFIG_ID else _build_input_schema(eff_profile)
    validator_for(in_schema).validate(arguments)
    if not has_calibration(harness.observation_profile):
        raise ValueError('robotic_view_requires_permitted_calibration')
    if not _embodiment_supports_robotic_view(eff_profile):
        raise ValueError('robotic_view_requires_arx_x5_link6_wrist_camera')
    identifier, camera_id = arguments['observation_id'], arguments['camera_id']
    _require_current(harness, identifier)
    bundle = harness.store.read('observation', identifier)
    if bundle.get('observation_id') != identifier or bundle.get('world_kind') != 'observed':
        raise ValueError('robotic_view_requires_formal_observation')
    _identity(bundle, harness.identity)
    require_actor_observation(bundle, harness.observation_profile)
    frame = next((f for f in bundle.get('cameras', []) if f.get('camera_id') == camera_id), None)
    if frame is None:
        raise ValueError('robotic_view_unknown_camera')
    references = [bundle.get('robot_state_ref'), bundle.get('robot_model_ref'),
                  frame.get('calibration_ref'), frame.get('pose_sample_ref')]
    if any(not reference for reference in references):
        raise ValueError('robotic_view_missing_formal_calibration_input')
    for reference in references:
        harness.store.resolve_artifact(reference, allowed_scopes=('actor',))
    camera = harness.geometry.camera(harness.identity, identifier, camera_id)
    if camera['observation'] != bundle:
        raise ValueError('robotic_view_scene_observation_mismatch')
    calibration, state = camera['calibration'], camera['state']
    actor_robot_state(state, harness.observation_profile, arms=eff_profile.arms)
    arm = calibration.get('arm')
    if arm not in eff_profile.arms:
        raise ValueError('robotic_view_requires_wrist_link6_mount')
    pose = state.get('arms', {}).get(arm, {}).get('ee_pose', {})
    frame_id = camera['reference_frame_id']
    caps = harness.capabilities or {}
    expected_tcp = eff_profile.tcp_config_id
    if (pose.get('source_kind') != 'measurement' or pose.get('frame_id') != frame_id
            or pose.get('tcp_config_id') != expected_tcp
            or caps.get('frame_id') != frame_id or caps.get('tcp_config_id') != expected_tcp):
        raise ValueError('robotic_view_requires_measured_native_link6_frame')
    model = harness.scene.resolve_json(bundle['robot_model_ref'])
    mount = _link6_optical_mount(model, calibration, tcp_link=eff_profile.tcp_link)
    measured_link = np.eye(4)
    measured_link[:3, 3] = array(pose.get('position_m'), (3,))
    xyzw = array(pose.get('quaternion_xyzw'), (4,))
    if abs(float(np.linalg.norm(xyzw)) - 1.) > 1e-4:
        raise ValueError('robotic_view_requires_normalized_measured_quaternion')
    measured_link[:3, :3] = quat_to_matrix(np.r_[xyzw[3], xyzw[:3]])
    # Prevent a camera on another link/arm from being interpreted as this EE.
    if not np.allclose(measured_link @ mount, camera['T'], rtol=0, atol=1e-4):
        raise ValueError('robotic_view_camera_native_link6_mismatch')
    desired_link, desired_camera = _solve_pose(mount, arguments['eye_position_m'],
                                               arguments['target_position_m'], arguments['up_vector'])
    ik_check = 'not_checked'
    if _reduced_dof(eff_profile):
        desired_link, desired_camera, ik_check = _reduced_dof_view(eff_profile, arm, state, model, calibration,
                                                                  camera['T'], arguments, desired_camera)
    if ik_check == 'not_checked' or ik_check['status'] == 'solved':
        pixels, depths, _ = project({**camera, 'T': desired_camera}, [arguments['target_position_m']])
        if not np.isfinite(pixels).all() or not np.isfinite(depths).all() or depths[0] <= 0:
            raise ValueError('robotic_view_invalid_target_projection')
    _q = Rotation.from_matrix(desired_link[:3, :3]).as_quat()
    quaternion = (-_q if float(_q[3]) < 0.0 else _q).tolist()
    stage = dict(id='view', kind='move', arm=arm, position_m=desired_link[:3, 3].tolist(), quaternion_xyzw=quaternion)
    result = dict(status='calculated', observation_id=identifier, camera_id=camera_id,
        frame_id=frame_id, tcp_config_id=pose['tcp_config_id'],
        robot_action_preview=dict(tool='robot_action', arguments=dict(mode='preview', observation_id=identifier, stages=[stage])),
        checks=dict(ik=ik_check, collision='not_checked', visibility='unknown', retention='unknown'))
    _require_current(harness, identifier)
    reject_privileged(result, harness.observation_profile)
    return ToolOutput(result, kind='robotic_view', projection='owner_record').response()


def _reduced_dof_view(profile, arm, state, model, calibration, T_frame_camera, arguments, requested_camera):
    """``(reached TCP 4x4, reached camera 4x4, checks.ik)`` of ``_solve_reduced_dof_view`` for ``arm``: the measured
    arm joints (by name) seed it, and the observation frame's arm base is the measured camera pose ``T_frame_camera``
    times the inverse of the model's base-to-camera FK at those joints (the frame the camera geometry used)."""
    arm_joints = list(profile.arm_joint_names.get(arm) or ())
    arm_state = (state.get('arms') or {}).get(arm) or {}
    names, values = arm_state.get('joint_names'), arm_state.get('q_rad')
    measured = dict(zip(names, values)) if isinstance(names, list) and isinstance(values, list) \
        and len(names) == len(values) else {}
    if not arm_joints or not all(name in measured for name in arm_joints):
        raise ValueError('robotic_view_requires_measured_arm_joints')
    q_measured = [float(measured[name]) for name in arm_joints]
    link, tcp_link = calibration['link_name'], profile.tcp_link
    T_link_camera = transform(calibration['T_link_camera'])
    base_poses = fk_manifest(model, dict(zip(arm_joints, q_measured)), T_world_base=np.eye(4),
                             require_source_kind=False)
    if link not in base_poses or tcp_link not in base_poses:
        raise ValueError('robotic_view_camera_link_not_in_robot_model')
    with np.errstate(over='ignore', invalid='ignore'):
        T_frame_base = transform(np.asarray(T_frame_camera) @ np.linalg.inv(base_poses[link] @ T_link_camera))
    tolerance = profile.default_tolerance
    view = _solve_reduced_dof_view(model, arm_joints, q_measured, link, T_link_camera, T_frame_base, tcp_link,
                                   arguments['eye_position_m'], arguments['target_position_m'],
                                   arguments['up_vector'], tolerance, requested_camera[:3, 1])
    eye_error, axis_error, roll_error = view['errors']
    ik_check = dict(status=view['status'], eye_position_error_m=round(eye_error, 4),
                    optical_axis_error_deg=None if axis_error is None else round(axis_error, 2),
                    image_roll_error_deg=None if roll_error is None else round(roll_error, 2),
                    tolerances=dict(eye_position_m=float(tolerance.position_m),
                                    optical_axis_deg=round(math.degrees(float(tolerance.orientation_rad)), 2)))
    return transform(view['tcp']), transform(view['camera']), ik_check
