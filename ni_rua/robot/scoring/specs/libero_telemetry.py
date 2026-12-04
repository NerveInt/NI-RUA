"""Observer-only shadow process telemetry for single-clause LIBERO pick-and-place tasks.

Records — but NEVER scores — whether a failed episode ended as a *goal-entity near miss*: the
target object rests, unheld and static, supported exclusively by the goal entity, while the
official LIBERO predicate is still False (typically because the official ``On(obj, obj2)``
check requires xy alignment ``< 0.03 m``). Alongside, it records trajectory diagnostics used to
decide offline whether such a signal would be useful:

* ``D_*``  — banked lift event: target ever ``>= 0.03 m`` above its reset height while touched
  only by the robot (and at least by the gripper);
* ``C_*``  — first / fraction of sparse samples at which the near-miss condition held;
* ``B_official_departed`` / ``B2_*`` — audit-only "left the initial support" variants.

Contract (enforced by ``OutcomeDecompositionScorer``): telemetry is attached to the report after
scoring, never becomes a goal clause, never changes ``scoring_mode`` / clause masks / rewards,
and only READS simulator state (no ``sim.forward()``, no writes). Every hook runs inside an
exception guard; failures surface as ``{"applicable": False, "error": <type>}``.

Only atomic single-clause ``On``/``In`` goals whose goal entity resolves to a simulated body are
applicable; everything else receives ``NotApplicableProcessTelemetry`` with a reason.

Pure Python 3.10+ stdlib (Gate 0B compliant).
"""
from __future__ import annotations

import math
from typing import Any

from ..contracts import (
    PROCESS_TELEMETRY_VERSION,
    NotApplicableProcessTelemetry,
    ProcessTelemetryProbe,
    process_telemetry_error,
)

# Value the near-miss would receive IF a future reward were enabled (shadow only; never applied).
SHADOW_NEAR_MISS_PARTIAL = 0.025
# Target linear speed (m/s) below which it counts as resting.
STATIC_LIN_SPEED_MPS = 0.01
# Height gain (m) above the reset height that counts as a lift while held only by the robot.
LIFT_MIN_DZ_M = 0.03
# LIBERO/robosuite naming: gripper links vs. remaining robot links (arm, base, mount).
_GRIPPER_PREFIXES = ("gripper0_",)
_ROBOT_PREFIXES = ("robot0_", "mount0_")
_GRIPPER_ENTITY = "robot:gripper"
_ARM_ENTITY = "robot:arm"
_ROBOT_ENTITIES = frozenset({_GRIPPER_ENTITY, _ARM_ENTITY})


def _vec3(raw: Any) -> tuple[float, float, float]:
    return (float(raw[0]), float(raw[1]), float(raw[2]))


def _up_axis(quat_wxyz: Any) -> tuple[float, float, float]:
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    return (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y))


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _xy_dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _r(val: float | None, nd: int = 5) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), nd)


def _mat_row(mat: Any, row: int) -> tuple[float, float, float]:
    try:
        return _vec3(mat[row])
    except (TypeError, IndexError):
        flat = [float(v) for v in mat]
        return (flat[3 * row], flat[3 * row + 1], flat[3 * row + 2])


class FailedProcessTelemetry(ProcessTelemetryProbe):
    """Probe used when telemetry selection itself raised; always reports the error type."""

    def __init__(self, error: str) -> None:
        self.error = str(error)

    def finalize(
        self,
        env: Any,
        *,
        task_success: bool,
        scoring_mode: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return process_telemetry_error(self.error)


class LiberoNearMissTelemetry(ProcessTelemetryProbe):
    """Per-episode shadow telemetry for an atomic ``(On|In target dst)`` LIBERO goal."""

    def __init__(
        self,
        *,
        goal_clause: tuple[str, ...],
        target: str,
        goal_entity: str,
        site_region: str | None,
        init_support_clauses: tuple[tuple[str, ...], ...],
        eval_predicate: Any,
        unwrap_domain: Any,
    ) -> None:
        self.goal_clause = tuple(goal_clause)
        self.predicate = str(goal_clause[0]).lower()
        self.target = str(target)
        self.goal_entity = str(goal_entity)
        # z-band (official ``under`` height window) only applies to ``On(obj, site)`` goals.
        self.site_region = site_region if self.predicate == "on" else None
        self.init_support_clauses = tuple(init_support_clauses)
        self._eval_predicate = eval_predicate
        self._unwrap = unwrap_domain
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self._ready = False
        self._entity_of_body: list[str] = []
        self._target_bid = -1
        self._goal_bid = -1
        self._qvel_lin: tuple[int, int] | None = None
        self._p0: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._up0: tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._g0: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._gup0: tuple[float, float, float] = (0.0, 0.0, 1.0)
        self._init_support: frozenset[str] = frozenset()
        self._n_samples = 0
        self._d_ever = False
        self._d_max = 0.0
        self._d_first: int | None = None
        self._c_first: int | None = None
        self._c_after_first_true = 0
        self._c_after_first_total = 0
        self._b2_first: int | None = None

    def _domain_sim(self, env: Any) -> tuple[Any, Any]:
        domain = self._unwrap(env)
        sim = getattr(domain, "sim", None)
        if domain is None or sim is None:
            raise RuntimeError("libero_sim_unavailable")
        return domain, sim

    def on_reset(self, env: Any) -> None:
        self._reset_state()
        domain, sim = self._domain_sim(env)
        model = sim.model
        name_of_obj_body = {int(bid): str(name) for name, bid in dict(domain.obj_body_id).items()}
        parent = model.body_parentid
        entity: list[str] = []
        for bid in range(int(model.nbody)):
            bname = model.body_id2name(bid) or ""
            if bname.startswith(_GRIPPER_PREFIXES):
                entity.append(_GRIPPER_ENTITY)
                continue
            if bname.startswith(_ROBOT_PREFIXES):
                entity.append(_ARM_ENTITY)
                continue
            root = bid
            while root != 0 and int(parent[root]) != 0:
                root = int(parent[root])
            entity.append(name_of_obj_body.get(root) or model.body_id2name(root) or f"body{root}")
        self._entity_of_body = entity
        self._target_bid = int(domain.obj_body_id[self.target])
        self._goal_bid = int(domain.obj_body_id[self.goal_entity])
        joints = list(getattr(domain.objects_dict[self.target], "joints", None) or [])
        addr = model.get_joint_qvel_addr(joints[-1])
        start = int(addr[0]) if isinstance(addr, (tuple, list)) else int(addr)
        self._qvel_lin = (start, start + 3)
        data = sim.data
        self._p0 = _vec3(data.body_xpos[self._target_bid])
        self._up0 = _up_axis(data.body_xquat[self._target_bid])
        self._g0 = _vec3(data.body_xpos[self._goal_bid])
        self._gup0 = _up_axis(data.body_xquat[self._goal_bid])
        self._init_support = frozenset(self._contacts(sim) - _ROBOT_ENTITIES)
        self._ready = True

    # ----------------------------------------------------------- primitives
    def _contacts(self, sim: Any) -> set[str]:
        """Entities in contact with the target object (robot links collapsed to gripper/arm)."""
        data, model = sim.data, sim.model
        ncon = int(data.ncon)
        ent = self._entity_of_body
        tgt = self.target
        out: set[str] = set()
        if ncon <= 0:
            return out
        geom_body = model.geom_bodyid
        try:
            g1s = data.contact.geom1[:ncon].tolist()
            g2s = data.contact.geom2[:ncon].tolist()
        except (AttributeError, TypeError):
            g1s = [int(data.contact[i].geom1) for i in range(ncon)]
            g2s = [int(data.contact[i].geom2) for i in range(ncon)]
        for g1, g2 in zip(g1s, g2s):
            e1 = ent[int(geom_body[g1])]
            e2 = ent[int(geom_body[g2])]
            if e1 == tgt and e2 != tgt:
                out.add(e2)
            elif e2 == tgt and e1 != tgt:
                out.add(e1)
        return out

    def _lin_speed(self, sim: Any) -> float:
        lo, hi = self._qvel_lin  # type: ignore[misc]
        v = sim.data.qvel[lo:hi]
        return math.sqrt(sum(float(x) * float(x) for x in v))

    def _z_band(self, sim: Any, pos: tuple[float, float, float], domain: Any) -> bool:
        """Official ``SiteObject.under`` height window (xy relaxed) for ``On(obj, site)`` goals."""
        if self.site_region is None:
            return True
        data = sim.data
        sp = _vec3(data.get_site_xpos(self.site_region))
        row = _mat_row(data.get_site_xmat(self.site_region), 2)
        dz = row[0] * (pos[0] - sp[0]) + row[1] * (pos[1] - sp[1]) + row[2] * (pos[2] - sp[2])
        size_z = float(domain.object_sites_dict[self.site_region].size[2])
        return (size_z - 0.005) < dz < (size_z + 0.10)

    def _official(self, env: Any, clause: tuple[str, ...]) -> bool | None:
        return self._eval_predicate(env, clause)

    def _near_miss(
        self,
        env: Any,
        sim: Any,
        domain: Any,
        contacts: set[str],
        speed: float,
        pos: tuple[float, float, float],
        *,
        lazy_official: bool = False,
    ) -> tuple[bool, dict[str, bool], bool | None]:
        """Return ``(near_miss, conditions, official)``.

        With ``lazy_official`` (per-step sampling) the comparatively expensive official LIBERO
        predicate is only evaluated when every geometric condition already holds; ``official`` is
        then ``None`` when skipped.
        """
        non_robot = contacts - _ROBOT_ENTITIES
        cond = {
            "goal_contact": self.goal_entity in contacts,
            "exclusive_support": non_robot <= {self.goal_entity},
            "no_robot_contact": not (contacts & _ROBOT_ENTITIES),
            "static": speed < STATIC_LIN_SPEED_MPS,
        }
        cond["z_band"] = self._z_band(sim, pos, domain) if (all(cond.values()) or not lazy_official) else False
        if lazy_official and not all(cond.values()):
            return False, cond, None
        official = self._official(env, self.goal_clause) is True
        return (not official) and all(cond.values()), cond, official

    def _contact_departed(self, contacts: set[str], speed: float) -> bool:
        non_robot = contacts - _ROBOT_ENTITIES
        return (
            bool(non_robot)
            and not (contacts & _ROBOT_ENTITIES)
            and speed < STATIC_LIN_SPEED_MPS
            and not (non_robot & self._init_support)
        )

    # ---------------------------------------------------------------- hooks
    def sample(self, env: Any, *, step: int) -> None:
        if not self._ready:
            return
        domain, sim = self._domain_sim(env)
        contacts = self._contacts(sim)
        speed = self._lin_speed(sim)
        pos = _vec3(sim.data.body_xpos[self._target_bid])
        self._n_samples += 1

        dz = pos[2] - self._p0[2]
        if contacts and contacts <= _ROBOT_ENTITIES:
            self._d_max = max(self._d_max, dz)
            if dz >= LIFT_MIN_DZ_M and _GRIPPER_ENTITY in contacts and not self._d_ever:
                self._d_ever = True
                self._d_first = int(step)

        c_now, _cond, _official = self._near_miss(env, sim, domain, contacts, speed, pos, lazy_official=True)
        if c_now and self._c_first is None:
            self._c_first = int(step)
        if self._c_first is not None:
            self._c_after_first_total += 1
            self._c_after_first_true += int(c_now)

        if self._b2_first is None and self._contact_departed(contacts, speed):
            self._b2_first = int(step)

    def finalize(
        self,
        env: Any,
        *,
        task_success: bool,
        scoring_mode: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if scoring_mode != "atomic_binary":
            return NotApplicableProcessTelemetry(f"scoring_mode:{scoring_mode}").finalize(
                env, task_success=task_success, scoring_mode=scoring_mode
            )
        if not self._ready:
            raise RuntimeError("telemetry_not_reset")
        domain, sim = self._domain_sim(env)
        data = sim.data
        ctx = dict(context or {})
        contacts = self._contacts(sim)
        speed = self._lin_speed(sim)
        pos = _vec3(data.body_xpos[self._target_bid])
        up = _up_axis(data.body_xquat[self._target_bid])
        gpos = _vec3(data.body_xpos[self._goal_bid])
        gup = _up_axis(data.body_xquat[self._goal_bid])
        c_now, cond, official = self._near_miss(env, sim, domain, contacts, speed, pos)

        b_official: bool | None = None
        if self.init_support_clauses:
            vals = [self._official(env, c) for c in self.init_support_clauses]
            b_official = None if any(v is None for v in vals) else not any(vals)

        has_grip = _GRIPPER_ENTITY in contacts
        has_arm = _ARM_ENTITY in contacts
        robot_contact = "gripper+arm" if (has_grip and has_arm) else "gripper" if has_grip else "arm" if has_arm else "none"
        near_miss = bool(c_now and not task_success)
        frac = (
            self._c_after_first_true / float(self._c_after_first_total) if self._c_after_first_total > 0 else None
        )
        return {
            "version": PROCESS_TELEMETRY_VERSION,
            "applicable": True,
            "target_object": self.target,
            "goal_entity": self.goal_entity,
            "goal_predicate": self.predicate,
            "init_support_entities": sorted(self._init_support),
            "terminal_reason": ctx.get("terminal_reason"),
            "settle_applied": ctx.get("settle_applied"),
            "native_action_count": ctx.get("native_action_count"),
            "official_goal": bool(official),
            "obj_contacts": sorted(contacts),
            "robot_contact": robot_contact,
            "obj_lin_speed_mps": _r(speed),
            "obj_tilt_cos_vs_reset": _r(_dot(up, self._up0)),
            "obj_dz_from_reset_m": _r(pos[2] - self._p0[2]),
            "obj_xy_disp_from_reset_m": _r(_xy_dist(pos, self._p0)),
            "goal_entity_xy_disp_from_reset_m": _r(_xy_dist(gpos, self._g0)),
            "goal_entity_tilt_cos_vs_reset": _r(_dot(gup, self._gup0)),
            "C_near_miss": near_miss,
            "C_conditions": {k: bool(v) for k, v in cond.items()},
            "C_ever_true": self._c_first is not None,
            "C_first_true_step": self._c_first,
            "C_true_steps_frac_after_first": _r(frac, 4),
            "D_ever_lifted": bool(self._d_ever),
            "D_max_lift_m": _r(self._d_max),
            "D_first_lift_step": self._d_first,
            "B_official_departed": b_official,
            "B2_contact_departed": bool(self._contact_departed(contacts, speed)),
            "B2_first_true_step": self._b2_first,
            "n_samples": int(self._n_samples),
            "shadow_partial": SHADOW_NEAR_MISS_PARTIAL if near_miss else 0.0,
        }


def build_libero_process_telemetry(
    domain: Any,
    *,
    goal_clauses: list[tuple[str, ...]],
    initial_clauses: list[tuple[str, ...]],
    single_atomic: bool,
    eval_predicate: Any,
    unwrap_domain: Any,
) -> ProcessTelemetryProbe:
    """Select the telemetry probe for a LIBERO task from its BDDL goal (no task-name hardcoding)."""
    if not single_atomic or len(goal_clauses) != 1:
        return NotApplicableProcessTelemetry("not_atomic_single_clause")
    clause = tuple(goal_clauses[0])
    pred = clause[0].lower()
    if pred not in ("on", "in") or len(clause) < 3:
        return NotApplicableProcessTelemetry(f"predicate:{pred}")
    target, dst = clause[1], clause[2]
    objects = getattr(domain, "objects_dict", None) or {}
    body_ids = getattr(domain, "obj_body_id", None) or {}
    if target not in objects or target not in body_ids or not list(getattr(objects[target], "joints", None) or []):
        return NotApplicableProcessTelemetry("target_not_movable_object")
    sites = getattr(domain, "object_sites_dict", None) or {}
    site_region: str | None = None
    if dst in sites:
        site_region = dst
        goal_entity = getattr(sites[dst], "parent_name", None)
    else:
        goal_entity = dst
    if not goal_entity or goal_entity not in body_ids or goal_entity == target:
        return NotApplicableProcessTelemetry("goal_entity_unresolved")
    init_support = tuple(
        tuple(c)
        for c in initial_clauses
        if len(c) >= 3 and c[0].lower() in ("on", "in") and c[1] == target
    )
    return LiberoNearMissTelemetry(
        goal_clause=clause,
        target=target,
        goal_entity=str(goal_entity),
        site_region=site_region,
        init_support_clauses=init_support,
        eval_predicate=eval_predicate,
        unwrap_domain=unwrap_domain,
    )


__all__ = [
    "FailedProcessTelemetry",
    "LIFT_MIN_DZ_M",
    "LiberoNearMissTelemetry",
    "SHADOW_NEAR_MISS_PARTIAL",
    "STATIC_LIN_SPEED_MPS",
    "build_libero_process_telemetry",
]
