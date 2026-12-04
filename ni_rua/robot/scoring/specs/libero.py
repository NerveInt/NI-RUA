"""Declarative, BDDL-driven unbiased outcome decomposition specs for LIBERO (observer-only).

Zero task-name hardcoding — derives every clause, state-prerequisite gate, and
single-DoF articulation spec directly from official LIBERO ``parsed_problem``,
``_eval_predicate``, ``object_states_dict``, and ``ArticulatedObject`` properties.

Covers all 130 official LIBERO tasks (``libero_goal``, ``libero_spatial``,
``libero_object``, ``libero_10``, ``libero_90``) as well as LIBERO-Plus /
LIBERO-PRO / custom BDDL tasks under the 4 Outcome-Scoring Axioms with ZERO
trajectory, reach, grasp, lift, or distance process guidance:

1. **Compositional Multi-Goal** (``len(goal_clauses) >= 2``, ``multi_goal_discrete``):
   - Evaluates verbatim BDDL goal conjuncts via ``domain._eval_predicate``.
   - **Empty-Container-Close Loophole Closure**: whenever a goal contains BOTH
     an initially-False ``(Close C)`` (container starts open) AND one or more
     ``(In obj R)`` clauses targeting ``C`` (``R == C`` or ``parent(R) == C``),
     gates ``Close(C)`` on ``all(paired In clauses) and Close(C)`` so slamming
     an empty drawer/microwave shut strictly scores ``0.0`` while preserving
     100% official necessity consistency (``task_success => all clauses True``).
   - Leaves independent clauses (e.g. ``Close(drawer)`` + ``On(bowl, cabinet_top)``)
     ungated so no artificial ordering constraint is imposed.
2. **Closed-Container State-Prerequisite** (``len(goal_clauses) == 1``, ``multi_goal_discrete``):
   - If the sole goal is ``(In obj dst_region)`` where ``dst_region`` belongs to an
     articulated container whose official ``is_open()`` is ``False`` at reset,
     emits 2 physically necessary, 100% necessity-consistent clauses:
       1. ``prerequisite_open:<container>``: ``is_open(container) or In(obj, dst_region)``
       2. ``in:<obj>:<dst_region>``: ``In(obj, dst_region)``
     (Using ``is_open or In`` guarantees that re-closing the container after
     placing the object inside still satisfies necessity consistency.)
   - Symmetrically, if the sole goal moves ``src`` out of an initially-closed
     articulated container ``src_region`` (``(In src src_region)`` in ``initial_state``
     with ``not is_open(src_region)`` and ``dst != src_region``), emits:
       1. ``prerequisite_open_source:<container>``: ``is_open(container) or (not In(src, src_region))``
       2. verbatim goal clause.
3. **Low-Weight Single-DoF Articulation** (``len(goal_clauses) == 1``, ``articulation_low_weight``):
   - For unary ``Open`` / ``Close`` / ``Turnon`` / ``Turnoff`` goals on an
     articulated fixture exposing official ``object_properties["articulation"]``
     ranges and MuJoCo joint ``qpos``, constructs an ``ArticulationProgressSpec``
     (``deadzone=0.15, low_weight=0.25``) measuring normalized joint displacement
     from reset ``q_init`` to the exact official LIBERO threshold.
   - Controlled globally by ``NI_RUA_ARTICULATION_PROGRESS``.
4. **Atomic Single-Goal Tasks** (``atomic_binary``):
   - All remaining single-clause tasks (e.g. ``On(bowl, plate)``, ``In(soup, basket)``,
     ``push_the_plate``) receive clean binary 0/1 scoring (strictly ``0.0`` on failure),
     preserving maximum agent autonomy and zero trajectory bias.

Observer-only shadow telemetry: every spec additionally carries a ``process_telemetry`` probe
(``specs/libero_telemetry.py``). It is NOT a goal clause and does NOT participate in any score —
it only records near-miss / lift / departure diagnostics for atomic single-clause ``On``/``In``
tasks (``applicable=False`` with a reason for all other tasks) into ``subgoal_summary``'s
``process_telemetry`` sub-dict, so the zero-process-guidance axioms above are unchanged.

Pure Python 3.10+ stdlib (Gate 0B compliant).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any

from ..contracts import (
    ArticulationProgressSpec,
    OutcomeClause,
    TaskOutcomeSpec,
)
from .libero_telemetry import FailedProcessTelemetry, build_libero_process_telemetry

MALFORMED_BDDL_NOTE = "malformed_or_unavailable_bddl"

_ARTICULATION_OPPOSITE: dict[str, tuple[str, str]] = {
    "open": ("default_open_ranges", "default_close_ranges"),
    "close": ("default_close_ranges", "default_open_ranges"),
    "turnon": ("default_turnon_ranges", "default_turnoff_ranges"),
    "turnoff": ("default_turnoff_ranges", "default_turnon_ranges"),
}


def unwrap_libero_domain(env: Any) -> Any:
    """Return the underlying LIBERO ``BDDLBaseDomain`` from a wrapper or raw domain."""
    if env is None:
        return None
    inner = getattr(env, "env", None)
    if inner is not None and hasattr(inner, "parsed_problem"):
        return inner
    return env


def _sim_forward_preserving_warmstart(env: Any, sim_override: Any = None) -> None:
    """Call ``sim.forward()`` without clobbering MuJoCo ``qacc_warmstart``."""
    domain = unwrap_libero_domain(env)
    sim = sim_override or getattr(domain, "sim", None) or getattr(env, "sim", None)
    if sim is None or not callable(getattr(sim, "forward", None)):
        return
    sim_data = getattr(sim, "data", None)
    raw_ws = getattr(sim_data, "qacc_warmstart", None)
    qacc_ws = raw_ws.copy() if (raw_ws is not None and hasattr(raw_ws, "copy")) else None
    try:
        sim.forward()
    finally:
        if qacc_ws is not None and sim_data is not None:
            try:
                sim_data.qacc_warmstart[:] = qacc_ws
            except Exception:
                pass


def extract_bddl_clauses(raw_state_list: Any) -> list[tuple[str, ...]] | None:
    """Normalize a BDDL ``goal_state`` / ``initial_state`` list into atomic string tuples.

    Returns ``None`` on empty, nested, or malformed clause structures.
    """
    if not isinstance(raw_state_list, (list, tuple)) or len(raw_state_list) == 0:
        return None
    clauses: list[Any] | tuple[Any, ...] = raw_state_list
    if isinstance(clauses[0], str) and clauses[0].lower() == "and":
        clauses = clauses[1:]
    elif (
        len(clauses) == 1
        and isinstance(clauses[0], (list, tuple))
        and len(clauses[0]) >= 2
        and isinstance(clauses[0][0], str)
        and clauses[0][0].lower() == "and"
    ):
        clauses = clauses[0][1:]
    if len(clauses) == 0:
        return None

    normalized: list[tuple[str, ...]] = []
    for item in clauses:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            return None
        if any(not isinstance(tok, str) or not tok.strip() for tok in item):
            return None
        normalized.append(tuple(str(tok) for tok in item))
    return normalized


def _eval_domain_predicate(env: Any, clause: tuple[str, ...]) -> bool | None:
    """Safely call ``domain._eval_predicate(list(clause))``; returns ``None`` if invalid."""
    domain = unwrap_libero_domain(env)
    eval_fn = getattr(domain, "_eval_predicate", None)
    if not callable(eval_fn):
        return None
    vis_snapshot: tuple[dict[str, Any], dict[str, Any]] | None = None
    if len(clause) >= 2 and clause[0].lower() in ("turnon", "turnoff"):
        get_object = getattr(domain, "get_object", None)
        if callable(get_object):
            try:
                target_obj = get_object(clause[1])
                props = getattr(target_obj, "object_properties", None)
                if not isinstance(props, dict):
                    parent_name = _entity_parent_name(domain, clause[1])
                    if parent_name:
                        target_obj = get_object(parent_name)
                        props = getattr(target_obj, "object_properties", None)
                if isinstance(props, dict) and isinstance(props.get("vis_site_names"), dict):
                    vis_snapshot = (props, copy.deepcopy(props["vis_site_names"]))
            except Exception:
                vis_snapshot = None
    try:
        val = eval_fn(list(clause))
    except Exception:
        return None
    finally:
        if vis_snapshot is not None:
            props_ref, saved_vis = vis_snapshot
            try:
                cur_vis = props_ref.get("vis_site_names")
                if isinstance(cur_vis, dict):
                    cur_vis.clear()
                    cur_vis.update(saved_vis)
                else:
                    props_ref["vis_site_names"] = saved_vis
            except Exception:
                pass
    if val is None:
        return None
    return bool(val)


def _entity_parent_name(domain: Any, entity_name: str) -> str | None:
    """Resolve ``parent_name`` for a ``SiteObjectState`` / ``SiteObject`` if present."""
    states = getattr(domain, "object_states_dict", None)
    if isinstance(states, dict) and entity_name in states:
        parent = getattr(states[entity_name], "parent_name", None)
        if isinstance(parent, str) and parent:
            return parent
    sites = getattr(domain, "object_sites_dict", None)
    if isinstance(sites, dict) and entity_name in sites:
        parent = getattr(sites[entity_name], "parent_name", None)
        if isinstance(parent, str) and parent:
            return parent
    return None


def _region_belongs_to_container(domain: Any, region_name: str, container_name: str) -> bool:
    """Return True iff BDDL region ``region_name`` is ``container_name`` or a child site of it."""
    if region_name != container_name and region_name.endswith("_side"):
        return False
    if region_name == container_name:
        return True
    parent = _entity_parent_name(domain, region_name)
    if parent == container_name:
        return True
    # Fallback name-prefix check for lightweight mock domains without object_states_dict:
    # e.g., `microwave_1_heating_region` or `microwave_1_region` under `microwave_1`.
    if region_name.startswith(f"{container_name}_"):
        suffix = region_name[len(container_name) + 1 :]
        if suffix and not suffix.endswith("_side") and suffix != "top_side":
            return True
    return False


def _resolve_articulated_handle(
    domain: Any,
    entity_name: str,
) -> tuple[str, Any, Any, list[str], dict[str, Any]] | None:
    """Resolve ``(handle_name, obj_state, art_obj, joints, art_props)`` for an articulated entity.

    For a drawer site (e.g. ``wooden_cabinet_1_top_region``), returns the site's own
    ``SiteObjectState`` and its single drawer joint so sibling drawers are never mixed.
    For a child site without its own joints (e.g. ``microwave_1_heating_region``),
    falls back to its parent ``ObjectState`` ONLY when the parent is a single-joint
    articulated container (e.g. ``microwave_1``) so cabinet exterior sites like
    ``top_side`` are never mistaken for a container door.
    """
    if domain is None:
        return None
    states = getattr(domain, "object_states_dict", None)
    if not isinstance(states, dict):
        return None
    get_object = getattr(domain, "get_object", None)
    if not callable(get_object):
        return None
    sites_dict = getattr(domain, "object_sites_dict", None)
    if not isinstance(sites_dict, dict):
        sites_dict = {}

    def _extract_props(obj: Any) -> dict[str, Any] | None:
        props = getattr(obj, "object_properties", None)
        if isinstance(props, dict):
            art = props.get("articulation")
            if isinstance(art, dict):
                return art
        return None

    state = states.get(entity_name)
    if state is None:
        return None

    # Case 1: SiteObjectState with its own joint list (e.g. wooden_cabinet_1_top_region)
    if getattr(state, "object_state_type", None) == "site":
        site_obj = sites_dict.get(entity_name)
        site_joints = list(getattr(site_obj, "joints", None) or [])
        parent_name = getattr(state, "parent_name", None)
        parent_obj = get_object(parent_name) if parent_name else None
        art_props = _extract_props(parent_obj) if parent_obj is not None else None
        if site_joints and art_props is not None:
            return (entity_name, state, parent_obj, site_joints, art_props)
        # Child site with no own joints (e.g. microwave_1_heating_region -> microwave_1)
        if (
            parent_name
            and parent_name in states
            and parent_obj is not None
            and art_props is not None
            and not entity_name.endswith("_side")
        ):
            parent_joints = list(getattr(parent_obj, "joints", None) or [])
            if len(parent_joints) == 1:
                return (parent_name, states[parent_name], parent_obj, parent_joints, art_props)
        return None

    # Case 2: Direct ObjectState (e.g. microwave_1, flat_stove_1)
    obj = get_object(entity_name)
    if obj is None:
        return None
    obj_joints = list(getattr(obj, "joints", None) or [])
    art_props = _extract_props(obj)
    if obj_joints and art_props is not None:
        return (entity_name, state, obj, obj_joints, art_props)
    return None


def _read_joint_qpos_scalar(domain: Any, joint_names: list[str]) -> float | None:
    """Read the scalar ``qpos`` for the first valid articulated joint in ``joint_names``."""
    sim = getattr(domain, "sim", None)
    if sim is None:
        return None
    model = getattr(sim, "model", None)
    data = getattr(sim, "data", None)
    if model is None or data is None:
        return None
    get_addr = getattr(model, "get_joint_qpos_addr", None)
    qpos_arr = getattr(data, "qpos", None)
    if not callable(get_addr) or qpos_arr is None:
        return None
    for jname in joint_names:
        try:
            addr = get_addr(jname)
            if isinstance(addr, (tuple, list)):
                if len(addr) < 2 or int(addr[1]) - int(addr[0]) != 1:
                    continue
                val = float(qpos_arr[int(addr[0])])
            else:
                val = float(qpos_arr[int(addr)])
            if math.isfinite(val):
                return val
        except Exception:
            continue
    return None


def _build_articulation_spec(
    domain: Any,
    predicate: str,
    target_name: str,
) -> ArticulationProgressSpec | None:
    """Build a bounded low-weight ``ArticulationProgressSpec`` from official LIBERO joint ranges."""
    pred_low = predicate.lower()
    range_keys = _ARTICULATION_OPPOSITE.get(pred_low)
    if range_keys is None:
        return None
    handle = _resolve_articulated_handle(domain, target_name)
    if handle is None:
        return None
    handle_name, _state, _art_obj, joints, art_props = handle
    if len(joints) != 1:
        return None
    goal_key, opp_key = range_keys
    raw_goal = art_props.get(goal_key)
    raw_opp = art_props.get(opp_key)
    if (
        not isinstance(raw_goal, (list, tuple))
        or len(raw_goal) < 2
        or not isinstance(raw_opp, (list, tuple))
        or len(raw_opp) < 2
    ):
        return None
    try:
        goal_lo, goal_hi = float(min(raw_goal)), float(max(raw_goal))
        opp_lo, opp_hi = float(min(raw_opp)), float(max(raw_opp))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(goal_lo) and math.isfinite(goal_hi) and math.isfinite(opp_lo) and math.isfinite(opp_hi)):
        return None

    # Determine direction and exact official LIBERO boundary threshold.
    if goal_hi <= opp_lo + 1e-12:
        # Negative-direction predicate (e.g. WoodenCabinet.open, Microwave.open, FlatStove.turnoff):
        # satisfied when qpos < goal_hi (exact LIBERO threshold).
        direction = -1
        q_target = goal_hi
        default_origin = opp_lo
    elif goal_lo >= opp_hi - 1e-12:
        # Positive-direction predicate (e.g. FlatStove.turnon, WoodenCabinet.close, Microwave.close):
        # satisfied when qpos >(=) goal_lo (exact LIBERO threshold).
        direction = +1
        q_target = goal_lo
        default_origin = opp_hi
    else:
        return None

    q_init = _read_joint_qpos_scalar(domain, joints)
    if q_init is None:
        return None

    # Anchor q_origin at reset q_init when on the unsatisfied side of q_target so progress
    # scales smoothly across the full physical travel from reset to the official threshold.
    if direction == -1:
        q_origin = q_init if q_init > q_target + 1e-8 else max(default_origin, q_target)
        denom = q_origin - q_target
    else:
        q_origin = q_init if q_init < q_target - 1e-8 else min(default_origin, q_target)
        denom = q_target - q_origin

    if denom <= 1e-8:
        # Already at or past goal threshold at reset -> constant 1.0 (delta_q == 0.0).
        def _const_one(_env: Any) -> float:
            return 1.0

        return ArticulationProgressSpec(
            name=f"{pred_low}:{handle_name}",
            read_ratio_fn=_const_one,
            deadzone=0.15,
            low_weight=0.25,
        )

    frozen_joints = list(joints)

    def _read_ratio(live_env: Any) -> float:
        live_domain = unwrap_libero_domain(live_env)
        q_now = _read_joint_qpos_scalar(live_domain, frozen_joints)
        if q_now is None:
            return 0.0
        raw = (q_origin - q_now) / denom if direction == -1 else (q_now - q_origin) / denom
        return float(max(0.0, min(1.0, raw)))

    return ArticulationProgressSpec(
        name=f"{pred_low}:{handle_name}",
        read_ratio_fn=_read_ratio,
        deadzone=0.15,
        low_weight=0.25,
    )


def _check_container_open(live_env: Any, container_name: str) -> bool:
    """Safely evaluate official ``object_states_dict[container_name].is_open()``."""
    domain = unwrap_libero_domain(live_env)
    states = getattr(domain, "object_states_dict", None)
    if not isinstance(states, dict) or container_name not in states:
        return False
    is_open_fn = getattr(states[container_name], "is_open", None)
    if not callable(is_open_fn):
        return False
    try:
        return bool(is_open_fn())
    except Exception:
        return False


def _has_open_close_articulation(domain: Any, entity_name: str) -> str | None:
    """Return articulated container state name if ``entity_name`` has valid open/close ranges."""
    handle = _resolve_articulated_handle(domain, entity_name)
    if handle is None:
        return None
    handle_name, state, _art_obj, _joints, art_props = handle
    if not callable(getattr(state, "is_open", None)):
        return None
    open_rng = art_props.get("default_open_ranges")
    close_rng = art_props.get("default_close_ranges")
    if (
        isinstance(open_rng, (list, tuple))
        and len(open_rng) >= 2
        and isinstance(close_rng, (list, tuple))
        and len(close_rng) >= 2
    ):
        return handle_name
    return None


def _make_predicate_check(clause: tuple[str, ...]):
    frozen = tuple(clause)

    def _check(live_env: Any) -> bool:
        val = _eval_domain_predicate(live_env, frozen)
        return bool(val) if val is not None else False

    return _check


def _clause_label(clause: tuple[str, ...]) -> str:
    return ":".join(tok.lower() if idx == 0 else tok for idx, tok in enumerate(clause))


def get_libero_task_outcome_spec(
    env: Any,
    *,
    task_name: str = "",
    sim_override: Any = None,
) -> TaskOutcomeSpec:
    """Build an observer-only unbiased ``TaskOutcomeSpec`` from live LIBERO BDDL state.

    MUST be called at reset (after initial state is loaded) so closed-container
    prerequisites, empty-container-close loophole gates, and articulation origins
    are derived strictly from the reset configuration.

    The returned spec also carries an observer-only ``process_telemetry`` probe (shadow
    diagnostics only; never a goal clause and never scored).
    """
    spec = _build_libero_task_outcome_spec(env, task_name=task_name, sim_override=sim_override)
    if spec.notes == MALFORMED_BDDL_NOTE or not spec.goal_clauses:
        return spec
    domain = unwrap_libero_domain(env)
    try:
        parsed = getattr(domain, "parsed_problem", None) or {}
        probe = build_libero_process_telemetry(
            domain,
            goal_clauses=extract_bddl_clauses(parsed.get("goal_state", [])) or [],
            initial_clauses=extract_bddl_clauses(parsed.get("initial_state", [])) or [],
            single_atomic=(len(spec.goal_clauses) == 1 and spec.articulation_spec is None),
            eval_predicate=_eval_domain_predicate,
            unwrap_domain=unwrap_libero_domain,
        )
    except Exception as exc:  # telemetry selection must never affect the scored spec
        probe = FailedProcessTelemetry(type(exc).__name__)
    return dataclasses.replace(spec, process_telemetry=probe)


def _build_libero_task_outcome_spec(
    env: Any,
    *,
    task_name: str = "",
    sim_override: Any = None,
) -> TaskOutcomeSpec:
    name = str(task_name or "unknown_libero_task")
    domain = unwrap_libero_domain(env)
    if domain is None:
        return TaskOutcomeSpec(task_name=name, goal_clauses=(), notes=MALFORMED_BDDL_NOTE)

    _sim_forward_preserving_warmstart(env, sim_override=sim_override)

    parsed_problem = getattr(domain, "parsed_problem", None)
    eval_fn = getattr(domain, "_eval_predicate", None)
    if not isinstance(parsed_problem, dict) or not callable(eval_fn):
        return TaskOutcomeSpec(task_name=name, goal_clauses=(), notes=MALFORMED_BDDL_NOTE)

    raw_clauses = extract_bddl_clauses(parsed_problem.get("goal_state", []))
    if raw_clauses is None:
        return TaskOutcomeSpec(task_name=name, goal_clauses=(), notes=MALFORMED_BDDL_NOTE)

    # Validate every goal clause evaluates cleanly against domain._eval_predicate.
    init_vals: list[bool] = []
    for clause in raw_clauses:
        val = _eval_domain_predicate(env, clause)
        if val is None:
            return TaskOutcomeSpec(task_name=name, goal_clauses=(), notes=MALFORMED_BDDL_NOTE)
        init_vals.append(bool(val))

    # ------------------------------------------------------------------ Case 1
    # Compositional Multi-Goal (len(goal_clauses) >= 2)
    if len(raw_clauses) >= 2:
        in_clauses: list[tuple[str, ...]] = [
            c for c in raw_clauses if c[0].lower() == "in" and len(c) >= 3
        ]
        outcome_clauses: list[OutcomeClause] = []
        gated_notes: list[str] = []

        for clause, init_ok in zip(raw_clauses, init_vals):
            pred = clause[0].lower()
            label = _clause_label(clause)

            # Loophole closure: if (Close C) starts False (container is OPEN at reset)
            # AND the same goal requires placing object(s) (In obj R) inside C, gate
            # Close(C) on all paired In(obj, R) clauses so slamming an empty container
            # shut scores strictly 0.0 while preserving 100% official necessity.
            if pred == "close" and not init_ok and len(clause) >= 2:
                container = clause[1]
                paired_in = [
                    ic for ic in in_clauses if _region_belongs_to_container(domain, ic[2], container)
                ]
                if paired_in:
                    frozen_close = tuple(clause)
                    frozen_paired = tuple(tuple(ic) for ic in paired_in)

                    def _gated_close(
                        live_env: Any,
                        _close: tuple[str, ...] = frozen_close,
                        _ins: tuple[tuple[str, ...], ...] = frozen_paired,
                    ) -> bool:
                        for ic in _ins:
                            if not bool(_eval_domain_predicate(live_env, ic)):
                                return False
                        return bool(_eval_domain_predicate(live_env, _close))

                    outcome_clauses.append(OutcomeClause(f"{label}[gated_on_in]", _gated_close))
                    gated_notes.append(f"close_gated({container})")
                    continue

            outcome_clauses.append(OutcomeClause(label, _make_predicate_check(clause)))

        note = "Verbatim LIBERO multi-clause BDDL decomposition"
        if gated_notes:
            note += f" with {', '.join(gated_notes)}"
        return TaskOutcomeSpec(
            task_name=name,
            goal_clauses=tuple(outcome_clauses),
            maintenance_guards=(),
            articulation_spec=None,
            notes=note,
        )

    # ------------------------------------------------------------------ Single-clause analysis
    sole_clause = raw_clauses[0]
    sole_pred = sole_clause[0].lower()
    sole_label = _clause_label(sole_clause)
    sole_init_ok = init_vals[0]
    sole_check = _make_predicate_check(sole_clause)

    # ------------------------------------------------------------------ Case 2A
    # Single-clause In(obj, dst) where dst is an initially-CLOSED articulated container
    # (e.g. libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl)
    if sole_pred == "in" and len(sole_clause) >= 3 and not sole_init_ok:
        dst_region = sole_clause[2]
        container_name = _has_open_close_articulation(domain, dst_region)
        if container_name is not None and not _check_container_open(env, container_name):
            frozen_container = str(container_name)
            frozen_goal = tuple(sole_clause)

            def _prereq_open_or_in(
                live_env: Any,
                _c: str = frozen_container,
                _g: tuple[str, ...] = frozen_goal,
            ) -> bool:
                # `is_open OR In`: 100% necessity-consistent even if the agent
                # voluntarily re-closes the drawer/microwave after placing the object inside.
                return _check_container_open(live_env, _c) or bool(_eval_domain_predicate(live_env, _g))

            return TaskOutcomeSpec(
                task_name=name,
                goal_clauses=(
                    OutcomeClause(f"prerequisite_open:{frozen_container}", _prereq_open_or_in),
                    OutcomeClause(sole_label, sole_check),
                ),
                maintenance_guards=(),
                articulation_spec=None,
                notes=(
                    f"LIBERO closed-container prerequisite decomposition: "
                    f"open({frozen_container}) -> {sole_label}"
                ),
            )

    # ------------------------------------------------------------------ Case 2B
    # Single-clause On/In(src, dst) where src starts inside an initially-CLOSED articulated container
    if sole_pred in ("on", "in") and len(sole_clause) >= 3 and not sole_init_ok:
        src_obj, dst_target = sole_clause[1], sole_clause[2]
        init_clauses = extract_bddl_clauses(parsed_problem.get("initial_state", [])) or []
        for ic in init_clauses:
            if ic[0].lower() == "in" and len(ic) >= 3 and ic[1] == src_obj and ic[2] != dst_target:
                src_region = ic[2]
                container_name = _has_open_close_articulation(domain, src_region)
                if (
                    container_name is not None
                    and not _check_container_open(env, container_name)
                    and bool(_eval_domain_predicate(env, ic))
                ):
                    frozen_container = str(container_name)
                    frozen_init_in = tuple(ic)
                    frozen_goal = tuple(sole_clause)

                    def _prereq_open_src_or_extracted(
                        live_env: Any,
                        _c: str = frozen_container,
                        _in_src: tuple[str, ...] = frozen_init_in,
                        _g: tuple[str, ...] = frozen_goal,
                    ) -> bool:
                        return (
                            _check_container_open(live_env, _c)
                            or (_eval_domain_predicate(live_env, _in_src) is False)
                            or bool(_eval_domain_predicate(live_env, _g))
                        )

                    return TaskOutcomeSpec(
                        task_name=name,
                        goal_clauses=(
                            OutcomeClause(
                                f"prerequisite_open_source:{frozen_container}",
                                _prereq_open_src_or_extracted,
                            ),
                            OutcomeClause(sole_label, sole_check),
                        ),
                        maintenance_guards=(),
                        articulation_spec=None,
                        notes=(
                            f"LIBERO closed-source-container prerequisite decomposition: "
                            f"open({frozen_container}) -> {sole_label}"
                        ),
                    )

    # ------------------------------------------------------------------ Case 3
    # Single-clause Single-DoF Articulation (Open / Close / Turnon / Turnoff)
    if sole_pred in _ARTICULATION_OPPOSITE and len(sole_clause) >= 2:
        art_spec = _build_articulation_spec(domain, sole_pred, sole_clause[1])
        if art_spec is not None:
            return TaskOutcomeSpec(
                task_name=name,
                goal_clauses=(OutcomeClause(sole_label, sole_check),),
                maintenance_guards=(),
                articulation_spec=art_spec,
                notes=f"Verbatim LIBERO single-DoF articulation spec ({sole_label}).",
            )

    # ------------------------------------------------------------------ Case 4
    # Atomic Single-Goal Task: clean binary 0/1 (zero trajectory/process bias)
    return TaskOutcomeSpec(
        task_name=name,
        goal_clauses=(OutcomeClause(sole_label, sole_check),),
        maintenance_guards=(),
        articulation_spec=None,
        notes=f"Atomic single-goal LIBERO task ({sole_label}); strictly 0.0 on failure.",
    )


__all__ = [
    "MALFORMED_BDDL_NOTE",
    "extract_bddl_clauses",
    "get_libero_task_outcome_spec",
    "unwrap_libero_domain",
]
