"""Immutable ResolvedRunContract, canonical SHA-256 digesting, and sandbox wire serializer.

Pure Python 3.10+ leaf contract module in ``ni_rua.core.specs``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import dataclasses
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal

from .controller_spec import ControllerCapabilities
from .embodiment_spec import EmbodimentSpec
from .scene_spec import SceneArenaManifest

SANDBOX_CONTRACT_FILENAME = "_embodiment_contract.json"
SANDBOX_CONTRACT_SCHEMA_VERSION = 1

InteractionRegime = Literal[
    "tabletop_prehensile",
    "articulated_manipulation",
    "non_prehensile_pushing",
    "long_horizon_mobile",
]
ActionRunMode = Literal[
    "preview",
    "preflight",
    "execute",
    "execute_if_clean",
    "direct",
    "reach",
]

_VALID_INTERACTION_REGIMES = frozenset({
    "tabletop_prehensile",
    "articulated_manipulation",
    "non_prehensile_pushing",
    "long_horizon_mobile",
})
_VALID_ACTION_MODES = frozenset({
    "preview",
    "preflight",
    "execute",
    "execute_if_clean",
    "direct",
    "reach",
})
_VALID_SOLVER_KINDS = frozenset({
    "pinocchio_pink_dls",
    "curobo_batch",
    "analytic_6r_plus_pinocchio",
})
_DEFAULT_EVIDENCE_MODES = frozenset({
    "preview",
    "preflight",
    "reach",
    "execute_if_clean",
    "direct",
})


def _to_jsonable(value: Any) -> Any:
    """Recursively normalize frozen contract structures into deterministic JSON primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non_finite_float_in_contract")
        return 0.0 if value == 0.0 else value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _to_jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (frozenset, set)):
        return sorted(_to_jsonable(item) for item in value)
    if isinstance(value, (tuple, list)):
        return [_to_jsonable(item) for item in value]
    raise TypeError(f"unsupported_contract_json_type:{type(value).__name__}")


def serialize_canonical_json(payload: Mapping[str, Any]) -> str:
    """Deterministic canonical JSON serializer (``sort_keys=True, separators=(',', ':'), allow_nan=False``)."""
    cleaned = _to_jsonable(payload)
    return json.dumps(
        cleaned,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def compute_contract_sha256(payload: Mapping[str, Any]) -> str:
    """Compute 64-hex SHA-256 of ``payload`` after stripping ``'contract_sha256'``."""
    if not isinstance(payload, Mapping):
        raise ValueError("contract_payload_must_be_mapping")
    stripped = {str(k): v for k, v in payload.items() if k != "contract_sha256"}
    canonical_bytes = serialize_canonical_json(stripped).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


def canonical_sort_tool_schemas(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return deterministically name-sorted, canonicalized tool definition dicts."""
    normalized: list[dict[str, Any]] = []
    for item in tools:
        if not isinstance(item, Mapping):
            raise ValueError("tool_definition_must_be_mapping")
        cleaned = _to_jsonable(item)
        normalized.append(json.loads(serialize_canonical_json(cleaned)))
    normalized.sort(key=lambda entry: str(entry.get("name", "")))
    return normalized


def compute_tools_sha256(tools: Sequence[Mapping[str, Any]]) -> str:
    """Compute deterministic 64-hex SHA-256 of canonical-sorted published tool schemas."""
    sorted_tools = canonical_sort_tool_schemas(tools)
    canonical_bytes = serialize_canonical_json({"tools": sorted_tools}).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


@dataclass(frozen=True)
class PerceptionContractView:
    """Read-only perception capabilities derived from ``SceneArenaManifest``."""

    allows_depth: bool
    wrist_cameras: Mapping[str, str]
    cameras: tuple[str, ...]


@dataclass(frozen=True)
class IkCapabilitySpec:
    """Inverse-kinematics solver and pose-form capability contract."""

    solver_kind: Literal["pinocchio_pink_dls", "curobo_batch", "analytic_6r_plus_pinocchio"]
    supports_jaw_symmetry: bool
    supports_approach_tilt: bool
    reach_pose_forms: frozenset[str]

    def __post_init__(self) -> None:
        if self.solver_kind not in _VALID_SOLVER_KINDS:
            raise ValueError(f"invalid_ik_solver_kind:{self.solver_kind}")
        if not isinstance(self.reach_pose_forms, frozenset):
            object.__setattr__(self, "reach_pose_forms", frozenset(self.reach_pose_forms))


@dataclass(frozen=True)
class BackendExecutionSpec:
    """Backend execution modes, field implementation sets, and receipt emission contract."""

    environment_id: str
    display_name: str
    controller: ControllerCapabilities
    ik_capabilities: IkCapabilitySpec
    supported_modes: tuple[ActionRunMode, ...]
    implemented_batch_fields: frozenset[str]
    implemented_stage_fields: frozenset[str]
    emitted_receipt_fields: frozenset[str]

    def __post_init__(self) -> None:
        if not isinstance(self.environment_id, str) or not self.environment_id:
            raise ValueError("invalid_environment_id")
        if not isinstance(self.display_name, str) or not self.display_name:
            raise ValueError("invalid_display_name")
        if not self.supported_modes:
            raise ValueError("supported_modes_must_not_be_empty")
        if any(mode not in _VALID_ACTION_MODES for mode in self.supported_modes):
            raise ValueError(f"invalid_supported_modes:{self.supported_modes}")
        if len(set(self.supported_modes)) != len(self.supported_modes):
            raise ValueError("duplicate_supported_modes")
        for attr in ("implemented_batch_fields", "implemented_stage_fields", "emitted_receipt_fields"):
            val = getattr(self, attr)
            if not isinstance(val, frozenset):
                object.__setattr__(self, attr, frozenset(val))


@dataclass(frozen=True)
class TaskSupervisionSpec:
    """Runtime supervision, progress metric, and exploratory-contact policy contract."""

    interaction_regime: InteractionRegime = "tabletop_prehensile"
    require_task_plan: bool = True
    progress_metric: Literal["native_steps", "physical_action_count"] = "native_steps"
    evidence_producing_modes: frozenset[str] = _DEFAULT_EVIDENCE_MODES
    exploratory_contact_exempt: bool = True
    allow_shell: bool = False

    def __post_init__(self) -> None:
        if self.interaction_regime not in _VALID_INTERACTION_REGIMES:
            raise ValueError(f"invalid_interaction_regime:{self.interaction_regime}")
        if self.progress_metric not in ("native_steps", "physical_action_count"):
            raise ValueError(f"invalid_progress_metric:{self.progress_metric}")
        if not isinstance(self.evidence_producing_modes, frozenset):
            object.__setattr__(self, "evidence_producing_modes", frozenset(self.evidence_producing_modes))


@dataclass(frozen=True)
class ResolvedRunContract:
    """Single immutable capability & geometry truth negotiated once at Workbench/Harness startup."""

    schema_version: int
    embodiment: EmbodimentSpec
    backend: BackendExecutionSpec
    scene: SceneArenaManifest
    supervision: TaskSupervisionSpec
    contract_sha256: str
    tools_sha256: str = ""

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version < 1:
            raise ValueError("invalid_schema_version")
        if not isinstance(self.tools_sha256, str) or (
            self.tools_sha256 != ""
            and (
                len(self.tools_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in self.tools_sha256)
            )
        ):
            raise ValueError("invalid_tools_sha256")
        if (
            not isinstance(self.contract_sha256, str)
            or len(self.contract_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in self.contract_sha256)
        ):
            raise ValueError("invalid_contract_sha256")
        expected = compute_contract_sha256(self._canonical_payload_without_hash())
        if self.contract_sha256 != expected:
            raise ValueError(
                f"contract_sha256_mismatch: got={self.contract_sha256} expected={expected}"
            )

    @property
    def perception(self) -> PerceptionContractView:
        """Read-only perception capabilities derived from ``scene.cameras``."""
        allows_depth = any(
            isinstance(meta, Mapping) and bool(meta.get("has_metric_depth") or meta.get("allows_depth"))
            for meta in self.scene.cameras.values()
        )
        wrist_map: dict[str, str] = {}
        for cid, meta in self.scene.cameras.items():
            if not isinstance(meta, Mapping):
                continue
            arm = meta.get("arm")
            if isinstance(arm, str) and arm:
                wrist_map[arm] = str(cid)
            elif meta.get("mount") == "wrist" or "wrist" in str(cid):
                default_arm = self.embodiment.arm_ids[0] if self.embodiment.arm_ids else "arm0"
                wrist_map.setdefault(default_arm, str(cid))
        return PerceptionContractView(
            allows_depth=allows_depth,
            wrist_cameras=wrist_map,
            cameras=tuple(self.scene.cameras.keys()),
        )

    def with_tools_sha256(self, tools_or_sha256: str | Sequence[Mapping[str, Any]]) -> ResolvedRunContract:
        """Return a new frozen ``ResolvedRunContract`` stamped with immutable ``tools_sha256``."""
        digest_tools = (
            tools_or_sha256
            if isinstance(tools_or_sha256, str)
            else compute_tools_sha256(tools_or_sha256)
        )
        if not isinstance(digest_tools, str) or (
            digest_tools != ""
            and (len(digest_tools) != 64 or any(ch not in "0123456789abcdef" for ch in digest_tools))
        ):
            raise ValueError("invalid_tools_sha256")
        if self.tools_sha256 and self.tools_sha256 != digest_tools:
            raise ValueError(
                f"immutable_tools_sha256_mutation_blocked: existing={self.tools_sha256} new={digest_tools}"
            )
        if self.tools_sha256 == digest_tools:
            return self
        draft = {
            "schema_version": self.schema_version,
            "embodiment": _to_jsonable(self.embodiment),
            "backend": _to_jsonable(self.backend),
            "scene": _to_jsonable(self.scene),
            "supervision": _to_jsonable(self.supervision),
            **({"tools_sha256": digest_tools} if digest_tools else {}),
        }
        return ResolvedRunContract(
            schema_version=self.schema_version,
            embodiment=self.embodiment,
            backend=self.backend,
            scene=self.scene,
            supervision=self.supervision,
            contract_sha256=compute_contract_sha256(draft),
            tools_sha256=digest_tools,
        )

    def _canonical_payload_without_hash(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "embodiment": _to_jsonable(self.embodiment),
            "backend": _to_jsonable(self.backend),
            "scene": _to_jsonable(self.scene),
            "supervision": _to_jsonable(self.supervision),
        }
        if self.tools_sha256:
            payload["tools_sha256"] = self.tools_sha256
        return payload

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return canonical full run contract dict including self-excluding ``contract_sha256``."""
        payload = self._canonical_payload_without_hash()
        payload["contract_sha256"] = self.contract_sha256
        return payload

    def _sandbox_payload_without_hash(self) -> dict[str, Any]:
        chains_payload: dict[str, Any] = {}
        for chain in self.embodiment.chains:
            if chain.end_effector is None:
                continue
            ee = chain.end_effector
            tb = ee.tool_basis
            cs = ee.contact_sections
            contact_dict = (
                None
                if cs is None
                else {
                    "default_region": cs.default_region,
                    "presets_m": cs.presets_dict(),
                    "min_depth_m": cs.min_depth_m,
                    "max_depth_m": cs.max_depth_m,
                    "fingertip_protrusion_beyond_pad_m": cs.fingertip_protrusion_beyond_pad_m,
                }
            )
            chain_entry: dict[str, Any] = {
                "dof": chain.dof,
                "arm_joint_names": list(chain.arm_joint_names),
                "continuous_roll_joint_indices": list(chain.continuous_roll_joint_indices),
                "tcp_link": tb.tcp_link,
                "tcp_config_id": tb.tcp_config_id,
                "approach_axis_local": list(tb.approach_axis_local),
                "closing_axis_local": list(tb.closing_axis_local),
                "lateral_axis_local": list(tb.lateral_axis_local),
                "top_down_quat_wxyz": list(tb.top_down_quat_wxyz()),
                "rotational_symmetry_order": tb.rotational_symmetry_order,
                "grasp_point_offset_m": tb.grasp_point_offset_m,
                "ee_kind": ee.kind,
                "grasp_reference_mode": ee.grasp_reference_mode,
                "empty_close_aperture_m": ee.empty_close_aperture_m,
                "full_open_aperture_m": ee.full_open_aperture_m,
                "contact_sections": contact_dict,
            }
            if ee.jaw_grasp_cad is not None:
                chain_entry["jaw_grasp_cad"] = _to_jsonable(ee.jaw_grasp_cad)
            chains_payload[chain.chain_id] = chain_entry

        return {
            "schema_version": self.schema_version,
            "robot_model_id": self.embodiment.robot_model_id,
            "planning_frame_id": self.scene.planning_frame_id,
            "arm_ids": list(self.embodiment.arm_ids),
            "max_simultaneous_chains": self.embodiment.max_simultaneous_chains,
            "chains": chains_payload,
        }

    @property
    def sandbox_contract_sha256(self) -> str:
        """Deterministic 64-hex SHA-256 of the ``_embodiment_contract.json`` wire payload."""
        return compute_contract_sha256(self._sandbox_payload_without_hash())

    def to_sandbox_contract_dict(self) -> dict[str, Any]:
        """Build the frozen ``_embodiment_contract.json`` dict with self-verifying ``contract_sha256``."""
        base = self._sandbox_payload_without_hash()
        digest = compute_contract_sha256(base)
        return {
            "schema_version": base["schema_version"],
            "contract_sha256": digest,
            "robot_model_id": base["robot_model_id"],
            "planning_frame_id": base["planning_frame_id"],
            "arm_ids": base["arm_ids"],
            "max_simultaneous_chains": base["max_simultaneous_chains"],
            "chains": _to_jsonable(base["chains"]),
        }

    def to_sandbox_contract_json(self) -> str:
        """Serialize ``to_sandbox_contract_dict()`` deterministically for ``_embodiment_contract.json``."""
        return serialize_canonical_json(self.to_sandbox_contract_dict())


def load_sandbox_contract_dict(path: str | Path) -> dict[str, Any]:
    """Load ``_embodiment_contract.json`` from ``path`` and verify its self-excluding ``contract_sha256``."""
    target = Path(path)
    raw_text = target.read_text(encoding="utf-8")

    def _reject_non_finite(token: str) -> None:
        raise ValueError(f"non_finite_constant_in_sandbox_contract:{token}")

    parsed = json.loads(raw_text, parse_constant=_reject_non_finite)
    if not isinstance(parsed, dict):
        raise ValueError("sandbox_contract_must_be_json_object")
    claimed_sha = parsed.get("contract_sha256")
    if (
        not isinstance(claimed_sha, str)
        or len(claimed_sha) != 64
        or any(ch not in "0123456789abcdef" for ch in claimed_sha)
    ):
        raise ValueError("missing_or_invalid_sandbox_contract_sha256")
    computed_sha = compute_contract_sha256(parsed)
    if computed_sha != claimed_sha:
        raise ValueError(
            f"sandbox_contract_sha256_mismatch: file_claimed={claimed_sha} computed={computed_sha}"
        )
    if parsed.get("schema_version") != SANDBOX_CONTRACT_SCHEMA_VERSION:
        raise ValueError(f"unsupported_sandbox_contract_schema_version:{parsed.get('schema_version')}")
    return parsed


def resolve_run_contract(
    *,
    embodiment: EmbodimentSpec,
    backend: BackendExecutionSpec,
    scene: SceneArenaManifest,
    supervision: TaskSupervisionSpec | None = None,
    schema_version: int = SANDBOX_CONTRACT_SCHEMA_VERSION,
    tools_sha256: str = "",
) -> ResolvedRunContract:
    """Validate cross-layer invariants and stamp canonical ``contract_sha256``."""
    if backend.environment_id != scene.environment_id:
        raise ValueError(
            f"environment_id_mismatch: backend={backend.environment_id} scene={scene.environment_id}"
        )
    if not backend.ik_capabilities.reach_pose_forms <= embodiment.pose_input_forms:
        extra = sorted(backend.ik_capabilities.reach_pose_forms - embodiment.pose_input_forms)
        raise ValueError(f"reach_pose_forms_not_supported_by_embodiment:{extra}")
    if "reach" in backend.supported_modes and not backend.ik_capabilities.reach_pose_forms:
        raise ValueError("reach_mode_enabled_without_reach_pose_forms")

    sup = supervision if supervision is not None else TaskSupervisionSpec()
    if scene.clock == "real_time" and sup.progress_metric == "native_steps":
        sup = dataclasses.replace(sup, progress_metric="physical_action_count")
    narrowed_evidence = sup.evidence_producing_modes & frozenset(backend.supported_modes)
    if narrowed_evidence != sup.evidence_producing_modes:
        sup = dataclasses.replace(sup, evidence_producing_modes=narrowed_evidence)

    draft_payload: dict[str, Any] = {
        "schema_version": schema_version,
        "embodiment": _to_jsonable(embodiment),
        "backend": _to_jsonable(backend),
        "scene": _to_jsonable(scene),
        "supervision": _to_jsonable(sup),
    }
    if tools_sha256:
        draft_payload["tools_sha256"] = tools_sha256
    digest = compute_contract_sha256(draft_payload)
    return ResolvedRunContract(
        schema_version=schema_version,
        embodiment=embodiment,
        backend=backend,
        scene=scene,
        supervision=sup,
        contract_sha256=digest,
        tools_sha256=tools_sha256,
    )
