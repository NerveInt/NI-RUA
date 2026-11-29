"""Resolved motion, contact, gripper, travel, and recovery thresholds (pure leaf in ``ni_rua.core.config``).

Zero reverse-imports or filesystem reads into ``ni_rua.robot``: each embodiment supplies its own
intrinsic ``default_motion_thresholds`` via ``EmbodimentSpec`` / ``base_thresholds``, while
``_DEFAULT_MOTION_THRESHOLDS`` provides a pure code-level neutral fallback for standalone callers.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

from ..embodiment import FrozenDict

MOTION_THRESHOLD_BOUNDS: dict[str, tuple[type, float | int, float | int]] = {
    'tight_position_tolerance_m': (float, 0.001, 0.05),
    'default_position_tolerance_m': (float, 0.001, 0.05),
    'relaxed_position_tolerance_m': (float, 0.001, 0.05),
    'compliant_position_tolerance_m': (float, 0.001, 0.05),
    'coarse_position_tolerance_m': (float, 0.001, 0.05),
    'max_position_tolerance_m': (float, 0.005, 0.2),
    'tight_orientation_tolerance_rad': (float, 0.005, 3.14159265),
    'orientation_tolerance_rad': (float, 0.005, 3.14159265),
    'relaxed_orientation_tolerance_rad': (float, 0.005, 3.14159265),
    'coarse_orientation_tolerance_rad': (float, 0.005, 3.14159265),
    'max_orientation_tolerance_rad': (float, 0.05, 3.14159265),
    'contact_divergence_threshold_m': (float, 0.0005, 0.05),
    'stall_guard_strict_divergence_m': (float, 0.002, 0.15),
    'stall_guard_contact_stop_divergence_m': (float, 0.002, 0.15),
    'stall_guard_compliant_divergence_m': (float, 0.002, 0.15),
    'stall_guard_min_divergence_m': (float, 0.001, 0.05),
    'stall_guard_max_divergence_m': (float, 0.01, 0.30),
    'stall_guard_step_velocity_threshold_m': (float, 0.0001, 0.02),
    'stall_guard_consecutive_steps': (int, 1, 20),
    'max_gripper_aperture_m': (float, 0.01, 0.20),
    'grip_empty_threshold_mm': (float, 0.0, 40.0),
    'grip_thin_threshold_mm': (float, 0.0, 40.0),
    'grip_holding_threshold_mm': (float, 0.1, 40.0),
    'grip_solid_threshold_mm': (float, 0.1, 40.0),
    'grip_non_empty_min_aperture_m': (float, 0.0, 0.20),
    'grip_thin_min_aperture_m': (float, 0.0, 0.20),
    'grip_rigid_min_aperture_m': (float, 0.0, 0.20),
    'grip_wide_min_aperture_m': (float, 0.0, 0.20),
    'joint_travel_standard_max_rad': (float, 0.5, 20.0),
    'joint_travel_standard_backtracking_rad': (float, 0.2, 20.0),
    'joint_travel_extended_max_rad': (float, 0.5, 20.0),
    'joint_travel_extended_backtracking_rad': (float, 0.2, 20.0),
    'segment_start_joint_drift_rad': (float, 0.001, 3.14159265),
    'resume_max_joint_drift_rad': (float, 0.0001, 1.0),
    'resume_max_ee_drift_m': (float, 0.0001, 0.1),
    'resume_max_orientation_drift_rad': (float, 0.0001, 1.0),
    'resume_max_jaw_drift_normalized': (float, 0.0001, 1.0),
    'batch_plan_cache_size': (int, 1, 256),
    'hotspot_xy_radius_m': (float, 0.005, 0.20),
    'hotspot_z_radius_m': (float, 0.005, 0.20),
    'ledger_max_recent_outcomes': (int, 1, 20),
    'ledger_max_hotspots': (int, 1, 32),
    'target_exemption_radius_m': (float, 0.0, 0.15),
    'clearance_height_m': (float, 0.0, 0.25),
}

MOTION_THRESHOLD_FIELDS = tuple(MOTION_THRESHOLD_BOUNDS)

_NEUTRAL_MOTION_THRESHOLDS: FrozenDict = FrozenDict(
    tight_position_tolerance_m=0.003,
    default_position_tolerance_m=0.01,
    relaxed_position_tolerance_m=0.015,
    compliant_position_tolerance_m=0.015,
    coarse_position_tolerance_m=0.025,
    max_position_tolerance_m=0.1,
    tight_orientation_tolerance_rad=0.05,
    orientation_tolerance_rad=0.15,
    relaxed_orientation_tolerance_rad=0.2,
    coarse_orientation_tolerance_rad=0.35,
    max_orientation_tolerance_rad=3.14159265,
    contact_divergence_threshold_m=0.004,
    stall_guard_strict_divergence_m=0.01,
    stall_guard_contact_stop_divergence_m=0.02,
    stall_guard_compliant_divergence_m=0.02,
    stall_guard_min_divergence_m=0.005,
    stall_guard_max_divergence_m=0.15,
    stall_guard_step_velocity_threshold_m=0.0015,
    stall_guard_consecutive_steps=2,
    max_gripper_aperture_m=0.088,
    grip_empty_threshold_mm=0.5,
    grip_thin_threshold_mm=1.5,
    grip_holding_threshold_mm=3.0,
    grip_solid_threshold_mm=3.5,
    grip_non_empty_min_aperture_m=0.0015,
    grip_thin_min_aperture_m=0.0005,
    grip_rigid_min_aperture_m=0.002,
    grip_wide_min_aperture_m=0.003,
    joint_travel_standard_max_rad=math.pi,
    joint_travel_standard_backtracking_rad=0.5 * math.pi,
    joint_travel_extended_max_rad=1.5 * math.pi,
    joint_travel_extended_backtracking_rad=math.pi,
    segment_start_joint_drift_rad=0.1,
    resume_max_joint_drift_rad=0.1,
    resume_max_ee_drift_m=0.015,
    resume_max_orientation_drift_rad=0.1,
    resume_max_jaw_drift_normalized=0.1,
    batch_plan_cache_size=16,
    hotspot_xy_radius_m=0.025,
    hotspot_z_radius_m=0.045,
    ledger_max_recent_outcomes=3,
    ledger_max_hotspots=6,
    target_exemption_radius_m=0.055,
    clearance_height_m=0.13,
)

_DEFAULT_MOTION_THRESHOLDS = _NEUTRAL_MOTION_THRESHOLDS


def _restore_threshold_map(mapping: dict, overrides: dict) -> ThresholdMap:
    return ThresholdMap(mapping, overrides=overrides)


class ThresholdMap(FrozenDict):
    """Immutable dict + attribute mapping of resolved embodiment motion thresholds."""

    __slots__ = ('_overrides',)

    def __init__(self, mapping=(), *, overrides=()):
        super().__init__(mapping)
        object.__setattr__(self, '_overrides', FrozenDict(overrides))

    @property
    def overrides(self) -> FrozenDict:
        """Explicit caller/config threshold overrides without base embodiment defaults."""
        return object.__getattribute__(self, '_overrides')

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f'{type(self).__name__!r} object has no attribute {name!r}') from None

    def __setattr__(self, name: str, value) -> None:
        raise TypeError('embodiment_thresholds_are_immutable')

    def __reduce__(self):
        return _restore_threshold_map, (dict(self), dict(self._overrides))


def _apply_mapping(target: dict, mapping: Mapping) -> None:
    for name in MOTION_THRESHOLD_FIELDS:
        if name in mapping and mapping[name] is not None:
            expected_type = MOTION_THRESHOLD_BOUNDS[name][0]
            val = mapping[name]
            target[name] = int(val) if expected_type is int else float(val)


def motion_thresholds(source=None, *, base_thresholds: Mapping | tuple | None = None) -> dict:
    """Resolve motion, contact, gripper, travel, and recovery thresholds without cross-embodiment bleed."""
    result = dict(_NEUTRAL_MOTION_THRESHOLDS)
    has_explicit_base = base_thresholds is not None
    if base_thresholds is not None:
        _apply_mapping(result, dict(base_thresholds))

    if source is None:
        return result

    default_pairs = getattr(source, 'default_motion_thresholds', None)
    if default_pairs is not None and not has_explicit_base:
        _apply_mapping(result, dict(default_pairs))
        has_explicit_base = True
    emb_spec = getattr(source, 'embodiment_spec', None)
    if emb_spec is not None and getattr(emb_spec, 'default_motion_thresholds', None) is not None and not has_explicit_base:
        _apply_mapping(result, dict(emb_spec.default_motion_thresholds))
        has_explicit_base = True

    if isinstance(source, ThresholdMap):
        if has_explicit_base:
            _apply_mapping(result, source.overrides)
        else:
            _apply_mapping(result, source)
        return result

    if isinstance(source, dict):
        nested_feat = source.get('features')
        if isinstance(nested_feat, dict):
            _apply_mapping(result, nested_feat)
        nested_emb = source.get('embodiment')
        if isinstance(nested_emb, dict) and isinstance(nested_emb.get('thresholds'), dict):
            _apply_mapping(result, nested_emb['thresholds'])
        _apply_mapping(result, source)
        return result

    cfg = getattr(source, 'config', source)
    emb = getattr(cfg, 'embodiment', None)
    if emb is not None:
        raw_thresh = getattr(emb, 'thresholds', None)
        if isinstance(raw_thresh, ThresholdMap):
            _apply_mapping(result, raw_thresh.overrides if has_explicit_base else raw_thresh)
        elif isinstance(raw_thresh, dict):
            _apply_mapping(result, raw_thresh)
    elif isinstance(getattr(source, 'thresholds', None), ThresholdMap):
        raw_thresh = source.thresholds
        _apply_mapping(result, raw_thresh.overrides if has_explicit_base else raw_thresh)
    elif isinstance(getattr(source, 'thresholds', None), dict):
        _apply_mapping(result, source.thresholds)

    feat = getattr(cfg, 'features', None)
    for candidate in (feat, source):
        if candidate is None or isinstance(candidate, dict):
            continue
        bound = getattr(candidate, '__dict__', {}).get('_embodiment_thresholds')
        if isinstance(bound, ThresholdMap):
            _apply_mapping(result, bound.overrides if has_explicit_base else bound)
        elif isinstance(bound, dict):
            _apply_mapping(result, bound)

    explicit_dict = getattr(source, 'motion_thresholds', None)
    if isinstance(explicit_dict, dict):
        _apply_mapping(result, explicit_dict)

    if not has_explicit_base:
        for target in (feat, source):
            if target is None or isinstance(target, dict) or hasattr(target, 'to_dict'):
                continue
            for name in MOTION_THRESHOLD_FIELDS:
                val = getattr(target, name, None)
                if val is not None and type(val) in (int, float):
                    result[name] = val
    else:
        for target in (feat, source):
            if target is None or isinstance(target, dict) or hasattr(target, 'to_dict'):
                continue
            bound = getattr(target, '__dict__', {}).get('_embodiment_thresholds')
            if isinstance(bound, ThresholdMap):
                continue
            for name in MOTION_THRESHOLD_FIELDS:
                val = getattr(target, name, None)
                if val is not None and type(val) in (int, float):
                    result[name] = val
    return result
