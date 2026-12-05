"""Static registrations; a new ToolSpec requires no dispatcher edits."""
from copy import deepcopy
from functools import partial

from ...perception.depth.depth_runtime import DEPTH_KINDS, DEPTH_TOOLS, GEOMETRY_KINDS as DEPTH_MEASUREMENT_KINDS
from ...core.observation_policy import DEVELOPMENT_TOOLS, allows_depth, has_calibration
from . import handlers
from .definitions import public_definitions
from .output_contracts import CONTRACTS, ENVELOPE, UNCONSTRAINED
from .registry import ToolRegistry, ToolSpec

# 几何/深度副作用四分法：纯读 vs 写测量（depth_runtime._measure_locked）、改目标表、重锚轨迹
_DEPTH_TARGET_WRITE_KINDS = frozenset({'register_target', 'refresh_target', 'forget_target'})
_GEOMETRY_REANCHOR_KINDS = frozenset({'reanchor_tracks'})
_DEPTH_WRITE_KINDS = DEPTH_MEASUREMENT_KINDS | _DEPTH_TARGET_WRITE_KINDS
_GEOMETRY_WRITE_KINDS = _DEPTH_WRITE_KINDS | _GEOMETRY_REANCHOR_KINDS


# Retired tool names remain valid disabled_tools entries so archived configurations still launch.
CONFIG_TOOL_NAMES = frozenset({
    'depth_move', 'grasp_memory', 'grasp_plan', 'manipulation_run', 'operation_verify', 'robot_execute_ee',
    'robot_execute_plan', 'robot_execute_queue', 'robot_gripper', 'robot_inspect_trajectory',
    'robot_move_dual_grasp', 'robot_move_ee', 'robot_move_grasp', 'robot_preview_cost', 'robot_preview_motion',
    'scene_capabilities', 'scene_job_status', 'scene_query', 'scene_snapshot', 'scene_update', 'skill_run',
})


def unavailable(name, runtime, args):
    profile = runtime.observation_profile
    if name in DEVELOPMENT_TOOLS | {'robot_contact_overlay', 'robot_action'} and not has_calibration(profile):
        # A backend whose action poses come from its own proprioceptive frame
        # (not image geometry) may declare that robot_action needs no camera
        # calibration. Absent declaration keeps the historical gate (ARX X5).
        unified = (runtime.capabilities or {}).get('unified_action', {})
        if not (name == 'robot_action' and isinstance(unified, dict)
                and unified.get('requires_camera_calibration') is False):
            return 'tool_unavailable_without_permitted_calibration'
    depth_query = name == 'depth_query'
    if not depth_query and name == 'geometry_query':
        leaves = handlers.expand_geometry_requests(args.get('request'), strict=False)
        depth_query = bool(leaves) and any(
            isinstance(leaf, dict) and isinstance(leaf.get('kind'), str) and leaf.get('kind') in DEPTH_KINDS
            for leaf in leaves
        )
    if name in DEPTH_TOOLS or depth_query:
        if not allows_depth(profile):
            return 'depth_not_enabled_for_run'
        if depth_query and 'depth_query' in runtime.disabled_tools:
            return 'tool_disabled_by_config:depth_query'
    if name == 'robot_action':
        capability = (runtime.capabilities or {}).get('unified_action', {})
        if capability.get('available') is False or runtime.features.motion_execution_mode != 'resampled':
            return 'unified_action_unavailable_for_backend'
    if name == 'robot_wait' and not runtime.enable_wait:
        return 'bounded_wait_not_enabled_for_run'
    if name == 'vision_compare' and not runtime.vision_compare:
        return 'vision_compare_not_enabled_for_run'
    if name in {'vision_review', 'operation_verify'} and not runtime.visual_review:
        return 'visual_review_not_enabled_for_run'
    if name == 'vision_review' and args.get('evidence_mode') == 'operation' and 'operation_verify' in runtime.disabled_tools:
        return 'tool_disabled_by_config:operation_verify'
    if name == 'robot_policy_step' and not runtime.policy:
        return 'policy_not_enabled_for_run'
    if name in {'program_run', 'program_status'} and not runtime.programs:
        return 'program_runner_not_started'
    return None


def action_effect(args):
    mode = args.get('mode', 'execute_if_clean')
    if mode in ('preview', 'preflight') and args.get('auto_execute_if_clean'):
        return 'physical'
    # reach: IK queries from the measured joints; no plan record, no motion (unified_actions._reach).
    return {
        'preview': 'plan',
        'preflight': 'plan',
        'inspect': 'read',
        'reach': 'read',
        'execute': 'physical',
        'direct': 'physical',
        'execute_if_clean': 'physical',
    }[mode]


def memory_effect(args):
    request = args.get('request', {})
    if request.get('kind') in {'help', 'query'}:
        return 'read'
    return 'shared_memory' if request.get('scope') == 'shared' else 'record'


def plan_effect(args):
    return 'read' if args.get('operation') == 'read' else 'record'


def geometry_effect(args):
    request = args.get('request', {})
    if not isinstance(request, dict):
        raise TypeError('geometry_request_must_be_object')
    leaves = handlers.expand_geometry_requests(request, strict=False)
    if leaves is None:
        return 'record'
    for leaf in leaves:
        kind = leaf.get('kind') if isinstance(leaf, dict) else None
        if isinstance(kind, str) and kind in _GEOMETRY_WRITE_KINDS:
            return 'record'
    return 'read'


def pose_plan_effect(args):
    """pose_plan 仅 grasp 分支写入回合槽 POSE_SKILL_GRASPS_SLOT，其余为纯读。"""
    request = args.get('request')
    return 'record' if isinstance(request, dict) and request.get('kind') == 'grasp' else 'read'


# 按请求判定的 ToolSpec.parallel 分类器：True 表示不修改任何 Harness/世界/回合状态，可与其他只读调用并发。
def geometry_parallel(args):
    request = args.get('request')
    if not isinstance(request, dict):
        return False
    leaves = handlers.expand_geometry_requests(request, strict=False)
    if leaves is None:
        return False
    for leaf in leaves:
        if not isinstance(leaf, dict):
            return False
        kind = leaf.get('kind')
        if kind is not None and not isinstance(kind, str):
            return False
        if kind in _GEOMETRY_WRITE_KINDS:
            return False
    return True


def depth_parallel(args):
    # target_status / skill_help / help 为纯读；写测量与改目标表的深度子项必须串行。
    request = args.get('request')
    if not isinstance(request, dict):
        return False
    kind = request.get('kind')
    if kind is not None and not isinstance(kind, str):
        return False
    return kind not in _DEPTH_WRITE_KINDS


def pose_plan_parallel(args):
    # grasp 会写入回合槽，必须串行；targets 与 place（只读回合槽）允许并发。
    request = args.get('request')
    return isinstance(request, dict) and request.get('kind') in {'targets', 'place'}


def plan_parallel(args):
    return args.get('operation') == 'read'


def memory_parallel(args):
    request = args.get('request')
    return isinstance(request, dict) and request.get('kind') in {'help', 'query'}


def output_schemas(name):
    # Field contracts describe typed results; they are not a second robot/job
    # state machine. Owners still validate observations, plans and receipts.
    if name in UNCONSTRAINED:
        return dict(data=dict(description='Compatibility: ' + UNCONSTRAINED[name] + '; only JSON serialization is required.'))
    if name in CONTRACTS:
        return deepcopy(CONTRACTS[name])
    return dict(data=deepcopy(ENVELOPE))


_ERGONOMIC_GEOMETRY_KINDS = frozenset({
    'solve_grasp_pose',
    'placement_candidates',
    'plan_interaction_waypoints',
    'wrist_inspect_pose',
})


def _standalone_placement_candidates(
    runtime,
    *,
    target_surface_or_object_id: str,
    held_dims_m=(0.05, 0.05, 0.05),
    observation_id: str | None = None,
    profile=None,
    contract=None,
    arm: str | None = None,
    max_candidates: int = 5,
) -> dict:
    import math
    import numpy as np
    from ..actions.contract_builders import build_embodiment_spec_from_profile
    from ..actions.unified_actions import (
        _is_verified_surface_id,
        _lookup_observation_affordances,
        ergonomic_solve_grasp_pose,
    )

    entities, surfaces, obstacle_rows = _lookup_observation_affordances(runtime, observation_id)
    tid = str(target_surface_or_object_id or '').strip()
    if tid.startswith('surf_') and not _is_verified_surface_id(tid, set(surfaces)):
        raise ValueError(f'unverified_support_surface_id:{tid}')

    emb_spec = (
        contract.embodiment
        if contract is not None
        else build_embodiment_spec_from_profile(profile, robot=getattr(runtime, 'robot', None))
    )
    arm_id = arm or (profile.arms[0] if profile is not None and profile.arms else 'right')
    dims = [float(v) for v in (held_dims_m or (0.05, 0.05, 0.05))]
    r_held = 0.5 * max(dims[0], dims[1])
    candidates = []

    if tid in surfaces:
        surf = surfaces[tid]
        cen = np.asarray(surf.get('centroid_m') or (0.25, 0.0, float(surf.get('z_m', 0.0))), dtype=np.float64).reshape(3)
        n_world = np.asarray(surf.get('normal_world') or (0.0, 0.0, 1.0), dtype=np.float64).reshape(3)
        n_world = n_world / max(float(np.linalg.norm(n_world)), 1e-12)
        offsets_xy = [(0.0, 0.0), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.06), (0.06, 0.06), (-0.06, -0.06)]
        for dx, dy in offsets_xy:
            pt = np.asarray([float(cen[0] + dx), float(cen[1] + dy), float(cen[2])], dtype=np.float64)
            blocked = False
            for obs in obstacle_rows:
                oc = obs.get('centre_m')
                if obs.get('held') or not (isinstance(oc, (list, tuple)) and len(oc) == 3):
                    continue
                r_obs = 0.5 * max(float(obs.get('length_m') or 0.05), float(obs.get('width_m') or 0.05))
                if math.hypot(float(pt[0] - oc[0]), float(pt[1] - oc[1])) < (r_obs + r_held + 0.01):
                    blocked = True
                    break
            if blocked:
                continue
            solved = ergonomic_solve_grasp_pose(
                embodiment_spec=emb_spec,
                contact_point_m=pt,
                approach_axis_world=(-n_world).tolist(),
                arm=arm_id,
            )
            candidates.append({
                'surface_id': tid,
                'target_point_m': [round(float(v), 4) for v in pt],
                'surface_normal_world': [round(float(v), 4) for v in n_world],
                'ik_ok': bool(solved.get('ok', True)),
                'clearance_ok': True,
            })
            if len(candidates) >= int(max_candidates):
                break
        return {'ok': bool(candidates), 'surface_id': tid, 'candidates': candidates}

    if tid in entities:
        ent = entities[tid]
        cen = np.asarray(ent.get('centre_m') or (0.25, 0.0, 0.05), dtype=np.float64).reshape(3)
        top_z = float(ent.get('top_z') if isinstance(ent.get('top_z'), (int, float)) else cen[2] + 0.02)
        w_ent = float(ent.get('width_m') or 0.08)
        l_ent = float(ent.get('length_m') or 0.08)
        r_rim_inner = 0.5 * min(w_ent, l_ent) - 0.006
        sigma_rim = 0.003
        r_finger = 0.008
        r_cav = r_rim_inner - (3.0 * sigma_rim + r_finger)
        min_req_r = max(0.015, 0.5 * r_held)
        cav_ok = bool(
            ent.get('cavity_aabb_m') is not None
            or (math.isfinite(r_cav) and math.isfinite(min_req_r) and r_cav >= min_req_r)
        )
        z_place = float(ent.get('bottom_z', cen[2] - 0.02)) + 0.01 if cav_ok else top_z
        pt = np.asarray([float(cen[0]), float(cen[1]), float(z_place)], dtype=np.float64)
        solved = ergonomic_solve_grasp_pose(embodiment_spec=emb_spec, contact_point_m=pt, arm=arm_id)
        candidates.append({
            'target_id': tid,
            'target_point_m': [round(float(v), 4) for v in pt],
            'surface_normal_world': [0.0, 0.0, 1.0],
            'cavity_safe': cav_ok,
            'r_cavity_m': round(float(max(0.0, r_cav)), 4),
            'ik_ok': bool(solved.get('ok', True)),
        })
        return {'ok': True, 'target_id': tid, 'candidates': candidates[: int(max_candidates)]}

    raise ValueError(f'unknown_placement_target:{tid}')


def _execute_ergonomic_geometry_leaf(runtime, req: dict) -> dict:
    from ...core.tool_errors import ToolInputError
    from ..actions.contract_builders import build_embodiment_spec_from_profile
    from ..actions.inspection import embodiment_of
    from ..actions.unified_actions import (
        _is_verified_surface_id,
        _resolve_obs_artifact_dict,
        ergonomic_plan_interaction_waypoints,
        ergonomic_solve_grasp_pose,
        ergonomic_solve_wrist_look_at,
        wrist_look_at_inputs,
    )

    profile = embodiment_of(runtime)
    contract = getattr(runtime, 'resolved_contract', None)
    emb_spec = (
        contract.embodiment
        if contract is not None
        else build_embodiment_spec_from_profile(profile, robot=getattr(runtime, 'robot', None))
    )
    obs_id = req.get('observation_id')
    if not obs_id and isinstance(getattr(runtime, 'latest', None), dict):
        obs_id = runtime.latest.get('observation_id')
    arm = req.get('arm') or (profile.arms[0] if profile.arms else 'right')
    kind = req['kind']

    seed_q = None
    t_world_base = None
    latest_doc = getattr(runtime, 'latest', None)
    if isinstance(latest_doc, dict):
        rs = _resolve_obs_artifact_dict(runtime, latest_doc, 'robot_state', 'robot_state_ref')
        if isinstance(rs, dict) and isinstance(rs.get('arms'), dict):
            arm_st = rs['arms'].get(arm)
            if isinstance(arm_st, dict) and isinstance(arm_st.get('q_rad'), (list, tuple)) and arm_st['q_rad']:
                seed_q = list(arm_st['q_rad'])
        rm = _resolve_obs_artifact_dict(runtime, latest_doc, 'robot_model', 'robot_model_ref')
        if isinstance(rm, dict):
            tb_map = rm.get('T_world_bases')
            if isinstance(tb_map, dict) and arm in tb_map:
                t_world_base = tb_map[arm]
            elif rm.get('T_world_base') is not None:
                t_world_base = rm['T_world_base']
    if seed_q is not None:
        try:
            chain_dof = len(emb_spec.chain(arm).arm_joint_names)
            if len(seed_q) != chain_dof:
                seed_q = None
        except Exception:
            seed_q = None

    try:
        if kind == 'solve_grasp_pose':
            value = ergonomic_solve_grasp_pose(
                embodiment_spec=emb_spec,
                contact_point_m=req['contact_point_m'],
                approach_axis_world=req.get('approach_axis_world', (0.0, 0.0, -1.0)),
                closing_axis_world=req.get('closing_axis_world'),
                cradle_plane_normal=req.get('cradle_plane_normal'),
                arm=arm,
                contact_region=req.get('contact_region', 'pad_center'),
                contact_depth_m=req.get('contact_depth_m'),
                seed_q_rad=seed_q,
                T_world_base=t_world_base,
                object_width_m=req.get('object_width_m'),
                allow_symmetry=bool(req.get('allow_symmetry', True)),
                allow_tilt=bool(req.get('allow_tilt', True)),
            )
        elif kind == 'placement_candidates':
            tid = str(req['target_surface_or_object_id']).strip()
            if tid.startswith('surf_') and not _is_verified_surface_id(tid):
                raise ToolInputError(
                    'unverified_support_surface_id',
                    field_path='/request/target_surface_or_object_id',
                    actual=tid,
                    suggestion='Use only verified anonymized support surface IDs ("table", "surf_1", ...) from object_table.',
                )
            try:
                from ...perception.external.scene3d import compute_placement_candidates
                value = compute_placement_candidates(
                    runtime_or_cloud=runtime,
                    target_surface_or_object_id=tid,
                    held_dims_m=tuple(req.get('held_dims_m') or (0.05, 0.05, 0.05)),
                    observation_id=obs_id,
                    profile=profile,
                    contract=contract,
                    arm=arm,
                    max_candidates=int(req.get('max_candidates', 5)),
                )
            except ImportError:
                value = _standalone_placement_candidates(
                    runtime,
                    target_surface_or_object_id=tid,
                    held_dims_m=tuple(req.get('held_dims_m') or (0.05, 0.05, 0.05)),
                    observation_id=obs_id,
                    profile=profile,
                    contract=contract,
                    arm=arm,
                    max_candidates=int(req.get('max_candidates', 5)),
                )
        elif kind == 'plan_interaction_waypoints':
            ctrl_caps = contract.backend.controller if contract is not None else None
            impl_fields = contract.backend.implemented_stage_fields if contract is not None else None
            var_stiff = (
                bool(ctrl_caps.supports_variable_stiffness)
                if ctrl_caps is not None
                else None
            )
            value = ergonomic_plan_interaction_waypoints(
                embodiment_spec=emb_spec,
                interaction_kind=req['interaction_kind'],
                start_point_m=req['start_point_m'],
                end_point_m=req.get('end_point_m'),
                direction_world=req.get('direction_world'),
                stroke_m=float(req.get('stroke_m', 0.10)),
                support_normal_world=req.get('support_normal_world', (0.0, 0.0, 1.0)),
                hinge_axis_world=req.get('hinge_axis_world'),
                hinge_pivot_m=req.get('hinge_pivot_m'),
                arc_angle_rad=req.get('arc_angle_rad'),
                approach_axis_world=req.get('approach_axis_world'),
                closing_axis_world=req.get('closing_axis_world'),
                controller_capabilities=ctrl_caps,
                implemented_stage_fields=impl_fields,
                arm=arm,
                seed_q_rad=seed_q,
                T_world_base=t_world_base,
                grasp_handle=bool(req.get('grasp_handle', False)),
                max_guarded_substeps=int(req.get('max_guarded_substeps', 6)),
                supports_variable_stiffness=var_stiff,
            )
        elif kind == 'wrist_inspect_pose':
            look_inputs = wrist_look_at_inputs(runtime, arm=arm, profile=profile, emb_spec=emb_spec,
                                               observation_id=obs_id, camera_id=req.get('camera_id'))
            value = dict(camera_id=look_inputs['camera_id'], **ergonomic_solve_wrist_look_at(
                embodiment_spec=emb_spec,
                target_point_m=req['target_point_m'],
                camera_mount=look_inputs['camera_mount'],
                standoff_m=float(req.get('standoff_m', 0.18)),
                seed_q_rad=look_inputs['seed_q_rad'],
                T_world_base=look_inputs['T_world_base'],
                arm=arm,
            ))
        else:
            raise ValueError(f'unsupported_ergonomic_geometry_kind:{kind}')
    except ToolInputError:
        raise
    except ValueError as exc:
        raise ToolInputError(
            str(exc),
            field_path='/request',
            actual=req,
            suggestion='Check triad axes, approach manifold feasibility, or target surface/entity ID.',
        ) from exc

    return {
        'schema_version': '0.1',
        **runtime.identity,
        'world_kind': 'internal',
        'query_type': kind,
        'observation_ids': [obs_id] if obs_id else [],
        'status': 'supported',
        'frame_id': profile.frame_id,
        'unit': 'm',
        'value': value,
        'assumptions': [],
    }


def _dispatch_geometry_query(context, args, correlation):
    from ...core.tool_output import ToolOutput
    from .context import runtime_port

    req = args.get('request') if isinstance(args, dict) else None
    if isinstance(req, dict):
        kind = req.get('kind')
        if kind in _ERGONOMIC_GEOMETRY_KINDS:
            runtime = runtime_port(context)
            return ToolOutput(_execute_ergonomic_geometry_leaf(runtime, req), projection='owner_record').response()
        if handlers.is_geometry_batch_request(req):
            leaves = handlers.expand_geometry_requests(req, strict=False) or []
            if any(isinstance(leaf, dict) and leaf.get('kind') in _ERGONOMIC_GEOMETRY_KINDS for leaf in leaves):
                runtime = runtime_port(context)
                handlers._admit_geometry_batch(runtime, req)
                results = []
                obs_ids = []
                for item in req.get('queries') or ():
                    sub_req = handlers.normalize_geometry_batch_item(req, item)
                    if sub_req.get('kind') in _ERGONOMIC_GEOMETRY_KINDS:
                        sub_data = _execute_ergonomic_geometry_leaf(runtime, sub_req)
                    else:
                        sub_resp = handlers.geometry_query(context, {'request': sub_req}, correlation)
                        sub_data = sub_resp.data if isinstance(sub_resp.data, dict) else {}
                    for oid in sub_data.get('observation_ids') or ():
                        if oid not in obs_ids:
                            obs_ids.append(oid)
                    results.append({
                        k: sub_data[k]
                        for k in ('query_type', 'status', 'reason', 'value', 'assumptions')
                        if k in sub_data
                    })
                from ..actions.inspection import embodiment_of
                batch_out = {
                    'schema_version': '0.1',
                    **runtime.identity,
                    'world_kind': 'internal',
                    'query_type': 'batch',
                    'observation_ids': obs_ids,
                    'status': 'supported',
                    'frame_id': embodiment_of(runtime).frame_id,
                    'unit': 'm',
                    'value': {'results': results},
                    'assumptions': [],
                }
                return ToolOutput(batch_out, projection='owner_record').response()
    return handlers.geometry_query(context, args, correlation)


def catalog_profile_of(config):
    """How the run's tool descriptions state the input contract: ``config.features.tool_catalog_profile``
    (``full_v1`` for a runtime without a config object, which also has none of the other feature settings; every
    Harness holds a Config, so this is never the production default). A layered profile refers the actor to a reference file in its working directory;
    an agent NI-RUA does not run (``agent.backend`` ``"external"``) has no such directory, so it gets ``compact_v1``,
    which describes every field in the tool description itself."""
    from .catalog_guide import LAYERS
    profile = getattr(getattr(config, 'features', None), 'tool_catalog_profile', 'full_v1')
    if profile in LAYERS and getattr(getattr(config, 'agent', None), 'backend', None) == 'external':
        return 'compact_v1'
    return profile


def create_registry(extra_specs=(), *, runtime=None):
    from ...perception.external.vggt_height import mode as vggt_height_mode
    from ...perception.external.object_table import enabled as object_table_enabled
    from ...perception.external.reanchor_tracks import enabled as reanchor_tracks_enabled
    from ...perception.external.scene3d import enabled as scene3d_enabled
    from ...perception.external.obs3d import flags as obs3d_flags, action_overlay as obs3d_action_overlay
    from ...perception.external.pose_skill import enabled as pose_skill_enabled
    selected, object_table, scene3d = vggt_height_mode(runtime), object_table_enabled(runtime), scene3d_enabled(runtime)
    reanchor_tracks = reanchor_tracks_enabled(runtime)
    observe3d = obs3d_flags(runtime)
    if any(observe3d):
        observe3d = (*observe3d, obs3d_action_overlay(runtime))
    pose_skill = pose_skill_enabled(runtime)
    # The run's embodiment (Harness sets it before creating the registry; None = the default robot, ARX-X5): every
    # published definition, including the robot_action schema dispatch validates against, is rendered from it.
    from ...core.embodiment import EmbodimentProfile
    profile = getattr(runtime, 'embodiment', None)
    profile = profile if isinstance(profile, EmbodimentProfile) else None
    contract = getattr(runtime, 'resolved_contract', None)
    agent = getattr(getattr(runtime, 'config', None), 'agent', None)
    allow_shell = True
    if contract is not None:
        allow_shell = bool(contract.supervision.allow_shell)
    elif getattr(agent, 'backend', None) == 'opencode':
        allow_shell = bool(getattr(getattr(agent, 'opencode', None), 'allow_shell', False))
    # The run's delivery mode (config.agent.context_delivery; 'delta' without a config): a description claims that
    # summary replies leave out unchanged static metadata only where the Harness does that.
    delivery = 'full' if getattr(agent, 'context_delivery', None) == 'full' else 'delta'
    catalog_profile = catalog_profile_of(getattr(runtime, 'config', None))
    obs_prof = getattr(runtime, 'observation_profile', None) or getattr(
        getattr(getattr(runtime, 'config', None), 'features', None), 'observation_profile', None
    )
    depth_promoted = bool(
        (obs_prof is not None and allows_depth(obs_prof))
        or (contract is not None and contract.perception.allows_depth)
    )
    definitions = {item['name']: item for item in (public_definitions(profile=profile, contract=contract,
                                                                      vggt_height=selected or False,
                                                                      object_table=object_table, scene3d=scene3d,
                                                                      observe3d=observe3d, pose_skill=pose_skill,
                                                                      reanchor_tracks=reanchor_tracks,
                                                                      context_delivery=delivery,
                                                                      catalog_profile=catalog_profile,
                                                                      allow_shell=allow_shell,
                                                                      allows_depth_override=depth_promoted,
                                                                      strip_schema_descriptions=False)
                   if (selected or object_table or scene3d or any(observe3d) or reanchor_tracks)
                   else public_definitions(profile=profile, contract=contract, pose_skill=pose_skill,
                                           context_delivery=delivery, catalog_profile=catalog_profile,
                                           allow_shell=allow_shell,
                                           allows_depth_override=depth_promoted,
                                           strip_schema_descriptions=False))}
    effects = dict(robot_action=action_effect, robot_wait='physical', robot_policy_step='physical',
        program_run='physical', task_plan=plan_effect, operation_memory=memory_effect,
        history_annotate_action='record', depth_query=geometry_effect, geometry_query=geometry_effect,
        pose_plan=pose_plan_effect)
    parallel = dict(geometry_query=geometry_parallel, depth_query=depth_parallel,
        task_plan=plan_parallel, operation_memory=memory_parallel, pose_plan=pose_plan_parallel,
        robot_information=True, robot_contact_overlay=True, robot_action_status=True, robot_capabilities=True,
        history_list_actions=True, history_view_observation=True, history_read_trace=True, program_status=True,
        vision_compare=True)
    specs = []
    for name, definition in definitions.items():
        roles = {'actor', 'program', 'trusted_legacy'}
        if name in {'program_run', 'program_status', 'robot_policy_step'}:
            roles.remove('program')
        legacy_schema = None
        if name == 'task_plan':
            # These trusted adapters already provide their historical field diagnostics.
            legacy_schema = {'type': 'object'}
        from ..actions.stage_defaults import prepare_stage_defaults_for_validation
        tool_handler = _dispatch_geometry_query if name == 'geometry_query' else getattr(handlers, name)
        specs.append(ToolSpec(definition, tool_handler, frozenset(roles),
            effects.get(name, 'read'), partial(unavailable, name), legacy_schema,
            api_version='1.1' if name == 'robot_action' else '1.0',
            output_schemas=output_schemas(name), parallel=parallel.get(name, False),
            normalize_for_validation=prepare_stage_defaults_for_validation if name == 'robot_action' else None))
    if profile is not None:
        extra_specs = [spec.for_embodiment(profile) if spec.for_embodiment is not None else spec
                       for spec in extra_specs]
    return ToolRegistry([*specs, *extra_specs])
