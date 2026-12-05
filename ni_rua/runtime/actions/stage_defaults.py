"""robot_action 批次级 ``stage_defaults``：在编译前把批次默认旋钮显式写入各阶段（P1-4b 输出节食）。

继承规则全部公开、无隐藏状态：
- 只继承 ``STAGE_DEFAULT_GROUPS`` 列出的旋钮，且只写入该阶段 kind 的 Schema 声明了的字段（observe 永不继承）。
- 一个分组是一个原子旋钮：阶段只要显式设置了组内任一字段，该组的默认值整体不继承，
  因此单阶段显式字段永远优先，不会出现默认分量覆盖阶段预设分量的情况。
- 夹爪组（gripper_speed、grip）只写入真正指挥夹爪的阶段：gripper / grasp_at / place_at，
  或带 ``gripper_goal_normalized`` 的 move。
- 展开发生在 Schema 校验与编译之前；展开后的阶段再次按同一 Schema 校验，并写入计划的 ``source_stages``，
  回执与续跑看到的就是实际生效的阶段参数。优先级：阶段显式字段 > stage_defaults > 批次级旧默认字段。
"""

from copy import deepcopy

# (组名, 组内字段, 是否仅限指挥夹爪的阶段)
STAGE_DEFAULT_GROUPS = (
    ('arm', ('arm',), False),
    ('speed', ('speed_scale', 'speed_preset'), False),
    ('gripper_speed', ('gripper_speed_scale', 'gripper_speed_preset'), True),
    ('tolerance', ('tolerance_preset', 'position_tolerance_m', 'orientation_tolerance_rad', 'approach_tolerance_rad',
                   'roll_tolerance_rad', 'max_upward_dz_m', 'max_downward_dz_m'), False),
    ('stall_guard', ('stall_guard_preset', 'max_tracking_divergence_m'), False),
    ('grip', ('grip_guard_preset', 'min_aperture_m', 'max_aperture_m'), True),
    ('joint_travel', ('joint_travel_preset', 'max_joint_travel_rad', 'max_backtracking_rad'), False),
    ('compliance', ('compliance_preset',), False),
)
_JAW_KINDS = frozenset({'gripper', 'grasp_at', 'place_at'})
_SKIP_KINDS = frozenset({'observe'})


def stage_defaults_schema(stage_schemas, stage_field_help, arms):
    """``robot_action.stage_defaults`` 的 Schema：字段定义与说明直接取自同一份阶段 Schema（同源生成）。"""
    properties = {}
    for _, fields, _ in STAGE_DEFAULT_GROUPS:
        for field in fields:
            source = next((schema['properties'][field] for kind, schema in stage_schemas.items()
                           if kind not in _SKIP_KINDS and field in schema['properties']), None)
            if source is None:
                continue
            properties[field] = {k: deepcopy(v) for k, v in source.items() if k != 'description'}
            properties[field]['description'] = (
                f'Batch default for stage field {field} (same physical meaning, units and bounds as stage {field}).'
            )
    properties['arm']['description'] = (
        'Batch default arm for move/gripper/template stages that omit arm (one of ' + ', '.join(arms)
        + '); never applied to observe stages, whose arm changes the checkpoint barrier.')
    groups = '; '.join(name + ' {' + ', '.join(f for f in fields if f in properties) + '}'
                       + (' (jaw stages only)' if jaw else '')
                       for name, fields, jaw in STAGE_DEFAULT_GROUPS if any(f in properties for f in fields))
    exclusions = []
    if 'speed_scale' in properties and 'speed_preset' in properties:
        exclusions.append({'not': {'required': ['speed_scale', 'speed_preset']}})
    if 'gripper_speed_scale' in properties and 'gripper_speed_preset' in properties:
        exclusions.append({'not': {'required': ['gripper_speed_scale', 'gripper_speed_preset']}})
    schema = dict(
        type='object', additionalProperties=False, minProperties=1, properties=properties,
        description=(
            'Preview/preflight/execute_if_clean/direct/inline execute with stages: optional batch defaults copied into '
            'every move/gripper/template stage before compilation, so repeated per-stage knobs are written once '
            '(observe stages never inherit). Fields keep the stage meaning and units (m, rad, dimensionless scales). '
            'Each group is one knob: a stage that sets ANY field of a group inherits nothing from that group, so an '
            'explicit stage field always wins and never mixes with default components. Groups: ' + groups + '. A '
            'field is copied only into stage kinds that admit it; jaw groups only into gripper/grasp_at/place_at '
            'stages and moves with gripper_goal_normalized. Precedence: stage field > stage_defaults > the older '
            'batch-level default fields. The expanded stages are what the plan records and replays. Default: none. '
            'Example: {"stage_defaults":{"arm":"' + arms[0] + '","speed_preset":"slow","tolerance_preset":"normal",'
            '"stall_guard_preset":"contact_stop"},"stages":[{"id":"descend","kind":"move",...},'
            '{"id":"close","kind":"gripper","goal_normalized":0}]}.'))
    if exclusions:
        schema['allOf'] = exclusions
    return schema


def _commands_jaw(stage):
    return stage.get('kind') in _JAW_KINDS or 'gripper_goal_normalized' in stage


def expand_stage_defaults(stages, defaults, stage_schemas):
    """把 ``defaults`` 按组规则写入 ``stages`` 的副本并返回；不修改入参。"""
    expanded = []
    for stage in stages:
        stage = dict(stage)
        schema = stage_schemas.get(stage.get('kind'))
        if schema is not None and stage['kind'] not in _SKIP_KINDS:
            for _, fields, jaw in STAGE_DEFAULT_GROUPS:
                if any(field in stage for field in fields) or (jaw and not _commands_jaw(stage)):
                    continue
                stage.update({field: deepcopy(defaults[field]) for field in fields
                              if field in defaults and field in schema['properties']})
        expanded.append(stage)
    return expanded


def prepare_stage_defaults_for_validation(arguments):
    """Schema 校验前把 ``stage_defaults.arm`` 补齐到缺 ``arm`` 的非 observe 阶段副本上，同时保留 ``stage_defaults`` 接受完整校验。"""
    if not isinstance(arguments, dict):
        return arguments
    defaults = arguments.get('stage_defaults')
    stages = arguments.get('stages')
    if not isinstance(defaults, dict) or not isinstance(defaults.get('arm'), str) or not isinstance(stages, list):
        return arguments
    default_arm = defaults['arm']
    filled = [
        ({**stage, 'arm': default_arm}
         if isinstance(stage, dict) and stage.get('kind') not in _SKIP_KINDS and 'arm' not in stage
         else stage)
        for stage in stages
    ]
    return {**arguments, 'stages': filled}


def apply_stage_defaults(args, stage_schemas):
    """弹出 ``args['stage_defaults']`` 并展开到 ``args['stages']``；无 stages 时显式报错而非静默忽略。"""
    defaults = args.pop('stage_defaults', None)
    if defaults is None:
        return args
    if args.get('mode') == 'reach':
        raise ValueError('stage_defaults_not_supported_in_reach_mode')
    if not isinstance(args.get('stages'), list):
        raise ValueError('stage_defaults_requires_inline_stages')
    return dict(args, stages=expand_stage_defaults(args['stages'], defaults, stage_schemas))
