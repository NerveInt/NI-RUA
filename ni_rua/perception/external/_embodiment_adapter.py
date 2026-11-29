"""Contract-driven embodiment adapter for 3D perception, overlays, and sandbox staging.

Bridges ``ResolvedRunContract`` / ``EmbodimentSpec`` / ``EndEffectorSpec`` / ``ToolFrameBasis``
(``ni_rua.core.specs``), ``runtime.spatial_proxy`` (duck-typed protocol when attached), and
``EmbodimentProfile`` without hardcoding any robot model identifier or arm name tuple.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from ...core.specs.embodiment_spec import (
    ContactSectionSpec,
    EmbodimentSpec,
    EndEffectorKind,
    EndEffectorSpec,
    KinematicChainSpec as SpecChain,
    ToolFrameBasis,
)
from ...core.specs.run_contract import (
    SANDBOX_CONTRACT_FILENAME,
    SANDBOX_CONTRACT_SCHEMA_VERSION,
    compute_contract_sha256,
    load_sandbox_contract_dict,
    serialize_canonical_json,
)

_HELD_OBJECT_KEY_RE = re.compile(r"^held_[^_]+_(.+)$")


def _is_finite_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def extract_spatial_proxy(runtime: Any) -> Any | None:
    """Return ``runtime.spatial_proxy`` if attached, else None."""
    return getattr(runtime, "spatial_proxy", None) if runtime is not None else None


def extract_run_contract(runtime: Any) -> Any | None:
    """Return ``runtime.resolved_contract`` (or ``runtime.run_contract``) if attached, else None."""
    if hasattr(runtime, "to_sandbox_contract_dict") and hasattr(runtime, "embodiment"):
        return runtime
    if runtime is None:
        return None
    return getattr(runtime, "resolved_contract", None) or getattr(runtime, "run_contract", None)


def extract_embodiment_spec(runtime_or_spec: Any) -> EmbodimentSpec | None:
    """Resolve ``EmbodimentSpec`` from a runtime, ``ResolvedRunContract``, or direct ``EmbodimentSpec``."""
    if isinstance(runtime_or_spec, EmbodimentSpec):
        return runtime_or_spec
    contract = extract_run_contract(runtime_or_spec)
    if contract is not None and isinstance(getattr(contract, "embodiment", None), EmbodimentSpec):
        return contract.embodiment
    spec = getattr(runtime_or_spec, "embodiment_spec", None)
    if isinstance(spec, EmbodimentSpec):
        return spec
    proxy = extract_spatial_proxy(runtime_or_spec)
    if proxy is not None and isinstance(getattr(proxy, "embodiment_spec", None), EmbodimentSpec):
        return proxy.embodiment_spec
    return None


def infer_end_effector_kind_from_gripper(gripper: Any) -> EndEffectorKind:
    """Infer ``EndEffectorKind`` purely from structural ``GripperProfile`` fields (zero robot-ID checks)."""
    if gripper is None:
        return "parallel_jaw_symmetric"
    grasp_ref = str(getattr(gripper, "grasp_reference", "") or "")
    if grasp_ref == "jaw_fingertip_midpoint" or getattr(gripper, "jaw_grasp", None) is not None:
        return "rotary_linkage_jaw"
    reading = str(getattr(gripper, "aperture_reading", "") or "").lower()
    source = str(getattr(gripper, "full_open_source", "") or "").lower()
    if "abs(" in reading or "0..-" in source or "-0." in source or "opposite" in reading:
        return "parallel_jaw_opposite_sign"
    return "parallel_jaw_symmetric"


def tool_basis_from_profile_or_spec(
    source: Any,
    arm: str | None = None,
) -> ToolFrameBasis:
    """Extract or synthesize ``ToolFrameBasis`` from ``EmbodimentSpec``, ``ToolFrameBasis``, or ``EmbodimentProfile``."""
    if isinstance(source, ToolFrameBasis):
        return source
    if isinstance(source, EndEffectorSpec):
        return source.tool_basis
    spec = extract_embodiment_spec(source)
    if spec is not None:
        if arm:
            try:
                chain = spec.chain(arm)
                if chain.end_effector is not None:
                    return chain.end_effector.tool_basis
            except KeyError:
                pass
        for chain in spec.chains:
            if chain.end_effector is not None:
                return chain.end_effector.tool_basis

    from . import embodiment_of
    from ...core.embodiment import EmbodimentProfile

    profile = source if isinstance(source, EmbodimentProfile) else embodiment_of(source)
    tcp_link = str(profile.tcp_link)
    tcp_config_id = str(profile.tcp_config_id)
    if arm and getattr(profile, "kinematic_groups", None) and arm in profile.kinematic_groups:
        grp = profile.kinematic_groups[arm]
        tcp_link = str(grp.tip_link)
        tcp_config_id = str(grp.tcp_config_id)
    if arm and getattr(profile, "end_effectors", None) and arm in profile.end_effectors:
        ee = profile.end_effectors[arm]
        approach = tuple(float(v) for v in ee.approach_axis_local)
        closing_raw = tuple(float(v) for v in ee.jaw_opening_axis_local)
        grasp_ref = str(ee.grasp_reference)
        offset = float(ee.grasp_reference_offset_m or 0.0)
    else:
        gripper = profile.gripper
        approach = tuple(float(v) for v in gripper.approach_axis_local)
        closing_raw = tuple(float(v) for v in gripper.jaw_opening_axis_local)
        grasp_ref = str(gripper.grasp_reference)
        offset = float(gripper.grasp_reference_offset_m or 0.0)
    sym_order = 1 if grasp_ref == "jaw_fingertip_midpoint" else 2
    return ToolFrameBasis(
        tcp_link=tcp_link,
        tcp_config_id=tcp_config_id,
        approach_axis_local=approach,  # type: ignore[arg-type]
        closing_axis_local=closing_raw,  # type: ignore[arg-type]
        rotational_symmetry_order=sym_order,
        grasp_point_offset_m=offset if grasp_ref == "tcp_offset" else 0.0,
    )


def end_effector_kind_for_arm(
    source: Any,
    arm: str | None = None,
) -> EndEffectorKind:
    """Resolve ``EndEffectorKind`` for ``arm`` from ``EmbodimentSpec``, ``EndEffectorSpec``, or ``EmbodimentProfile``."""
    if isinstance(source, EndEffectorSpec):
        return source.kind
    if isinstance(source, str) and source in (
        "parallel_jaw_symmetric",
        "parallel_jaw_opposite_sign",
        "rotary_linkage_jaw",
        "suction_cup",
        "dexterous_hand",
    ):
        return source  # type: ignore[return-value]
    spec = extract_embodiment_spec(source)
    if spec is not None:
        if arm:
            try:
                chain = spec.chain(arm)
                if chain.end_effector is not None:
                    return chain.end_effector.kind
            except KeyError:
                pass
        for chain in spec.chains:
            if chain.end_effector is not None:
                return chain.end_effector.kind
    from ...core.embodiment import EmbodimentProfile

    if isinstance(source, EmbodimentProfile):
        ees = getattr(source, "end_effectors", None)
        if arm and isinstance(ees, dict) and arm in ees:
            return infer_end_effector_kind_from_gripper(ees[arm])
        return infer_end_effector_kind_from_gripper(source.gripper)
    gripper = getattr(source, "gripper", None)
    if gripper is not None:
        return infer_end_effector_kind_from_gripper(gripper)
    return infer_end_effector_kind_from_gripper(source)


def measure_gripper_aperture_m(
    grip_or_arm_state: Any,
    *,
    source: Any = None,
    arm: str | None = None,
) -> float | None:
    """Compute physical jaw aperture in metres across all ``EndEffectorKind`` variants.

    - Delegates to ``runtime.spatial_proxy.measure_aperture_m`` when available.
    - ``parallel_jaw_opposite_sign`` (e.g. ``[+0.04, -0.04]``): ``pos[0] - pos[1]`` (``0.08 m``).
    - ``parallel_jaw_symmetric`` (e.g. ``[+0.044, +0.044]``): ``fsum(pos[:2])`` (``0.088 m``),
      with automatic opposite-sign fallback if ``source is None`` and ``pos[0] > 1e-4 and pos[1] < -1e-4``.
    - ``rotary_linkage_jaw``: reads ``measured_aperture_m`` when present, else computes CAD fingertip opening
      from measured ``q_rad`` jaw angle when ``arm_state`` and ``profile`` are provided.
    """
    if not isinstance(grip_or_arm_state, dict):
        return None
    proxy = extract_spatial_proxy(source)
    if proxy is not None and hasattr(proxy, "measure_aperture_m"):
        try:
            arm_state = grip_or_arm_state if "gripper" in grip_or_arm_state else {"gripper": grip_or_arm_state}
            val = proxy.measure_aperture_m(arm, arm_state) if arm is not None else proxy.measure_aperture_m(arm_state)
            if _is_finite_num(val):
                return float(val)
        except Exception:
            pass

    is_arm_state = "gripper" in grip_or_arm_state or "q_rad" in grip_or_arm_state
    gripper = grip_or_arm_state.get("gripper") if is_arm_state else grip_or_arm_state
    if isinstance(gripper, dict) and _is_finite_num(gripper.get("measured_aperture_m")):
        return float(gripper["measured_aperture_m"])

    ee_spec: EndEffectorSpec | None = None
    spec = extract_embodiment_spec(source)
    if isinstance(source, EndEffectorSpec):
        ee_spec = source
    elif spec is not None:
        if arm:
            try:
                ee_spec = spec.chain(arm).end_effector
            except KeyError:
                ee_spec = None
        if ee_spec is None:
            for ch in spec.chains:
                if ch.end_effector is not None:
                    ee_spec = ch.end_effector
                    break

    kind = ee_spec.kind if ee_spec is not None else (
        end_effector_kind_for_arm(source, arm=arm) if source is not None else None
    )

    positions = gripper.get("position_m") if isinstance(gripper, dict) else None
    if isinstance(positions, (list, tuple)) and len(positions) >= 1 and all(_is_finite_num(v) for v in positions):
        if len(positions) >= 2:
            p0, p1 = float(positions[0]), float(positions[1])
            if kind == "parallel_jaw_opposite_sign":
                return p0 - p1
            if kind is None and p0 > 1e-4 and p1 < -1e-4:
                return p0 - p1
            return math.fsum((p0, p1))
        return float(positions[0])

    if kind == "rotary_linkage_jaw" and is_arm_state:
        names = grip_or_arm_state.get("joint_names")
        q_rad = grip_or_arm_state.get("q_rad")
        jaw_name = None
        if ee_spec is not None and ee_spec.actuator_joint_names:
            jaw_name = ee_spec.actuator_joint_names[0]
        else:
            jaw_map = getattr(source, "jaw_joint_names", None)
            if isinstance(jaw_map, dict) and arm in jaw_map and jaw_map[arm]:
                jaw_name = jaw_map[arm][0]
        if jaw_name and isinstance(names, list) and isinstance(q_rad, list) and jaw_name in names:
            idx = names.index(jaw_name)
            if idx < len(q_rad) and _is_finite_num(q_rad[idx]):
                import importlib

                slug = str(getattr(source, "robot_model_id", "") or "").strip().replace("-", "_")
                if slug:
                    cad = importlib.import_module(f"ni_rua.robot.model.{slug}_gripper_geometry")
                    return float(cad.opening_width_m(float(q_rad[idx])))
    return None


def strip_held_object_prefix(key_or_support: str, arm_ids: tuple[str, ...] | list[str] = ()) -> str | None:
    """Extract underlying object ID from ``"held_<arm_id>_<object_id>"`` across arbitrary ``arm_ids``."""
    text = str(key_or_support or "")
    if not text.startswith("held_"):
        return None
    for arm_id in arm_ids:
        prefix = f"held_{arm_id}_"
        if text.startswith(prefix) and len(text) > len(prefix):
            return text[len(prefix):]
    m = _HELD_OBJECT_KEY_RE.match(text)
    if m:
        return m.group(1)
    return None


def packaged_robot_info_dir(profile_or_spec: Any) -> Path | None:
    """Locate ``ni_rua/robot/model/robot_information_data/<slug>`` from ``robot_model_id`` / ``urdf_package_dir``."""
    spec = extract_embodiment_spec(profile_or_spec)
    if spec is not None and spec.urdf_package_dir:
        pkg_dir = Path(spec.urdf_package_dir)
        if pkg_dir.is_dir():
            return pkg_dir
    robot_model_id = getattr(profile_or_spec, "robot_model_id", None)
    if not robot_model_id:
        return None
    slug = str(robot_model_id).strip().replace("-", "_")
    from ...robot.model import embodiments

    candidate = Path(embodiments.__file__).with_name("robot_information_data") / slug
    return candidate if candidate.is_dir() else None


def load_packaged_native_model_info(profile_or_spec: Any) -> tuple[Path, str] | None:
    """Return ``(archive_zip_path, urdf_member_name)`` if packaged ``physical.json`` declares ``geometry.native_model``."""
    pkg_dir = packaged_robot_info_dir(profile_or_spec)
    if pkg_dir is None:
        return None
    phys_path = pkg_dir / "physical.json"
    if not phys_path.is_file():
        return None
    try:
        facts = json.loads(phys_path.read_text(encoding="utf-8"))
        native = (facts.get("geometry") or {}).get("native_model") or {}
        res_id = native.get("resource_id")
        member = native.get("assembly_member")
        if res_id and member:
            archive = pkg_dir / f"{res_id}.zip"
            if archive.is_file():
                return archive, str(member)
    except Exception:
        return None
    return None


def build_sandbox_contract_dict(source: Any = None) -> dict[str, Any]:
    """Build canonical v1 ``_embodiment_contract.json`` dict (passing ``load_sandbox_contract_dict``) from
    ``ResolvedRunContract``, ``EmbodimentSpec``, ``EmbodimentProfile``, runtime, or ``None``."""
    run_contract = extract_run_contract(source)
    if run_contract is not None and hasattr(run_contract, "to_sandbox_contract_dict"):
        return run_contract.to_sandbox_contract_dict()

    spec = extract_embodiment_spec(source)
    if spec is not None:
        planning_frame = str(getattr(source, "frame_id", None) or getattr(source, "planning_frame_id", None) or "world")
        chains_payload: dict[str, Any] = {}
        for chain in spec.chains:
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
            entry: dict[str, Any] = {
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
                entry["jaw_grasp_cad"] = dict(ee.jaw_grasp_cad)
            chains_payload[chain.chain_id] = entry
        base = {
            "schema_version": SANDBOX_CONTRACT_SCHEMA_VERSION,
            "robot_model_id": spec.robot_model_id,
            "planning_frame_id": planning_frame,
            "arm_ids": list(spec.arm_ids),
            "max_simultaneous_chains": spec.max_simultaneous_chains,
            "chains": chains_payload,
        }
        digest = compute_contract_sha256(base)
        return {"contract_sha256": digest, **base}

    from . import embodiment_of
    from ...core.embodiment import EmbodimentProfile
    import importlib

    prof = source if isinstance(source, EmbodimentProfile) else embodiment_of(source)
    slug = str(prof.robot_model_id).strip().replace("-", "_")
    max_depth_default = 0.0625
    if slug:
        try:
            gc_mod = importlib.import_module(f"ni_rua.robot.embodiments.{slug}.grasp_contact")
            max_depth_default = float(getattr(gc_mod, "MAX_CONTACT_DEPTH_M", max_depth_default))
        except Exception:
            pass

    chains_payload = {}
    ees_map = getattr(prof, "end_effectors", None)
    for arm in prof.arms:
        tb = tool_basis_from_profile_or_spec(prof, arm=arm)
        grip = ees_map[arm] if (isinstance(ees_map, dict) and arm in ees_map) else prof.gripper
        ee_kind = infer_end_effector_kind_from_gripper(grip)
        grasp_mode = "asymmetric_fixed_jaw" if grip.grasp_reference == "jaw_fingertip_midpoint" else "tcp_offset"
        j_names = list(prof.arm_joint_names[arm])
        contact_dict = None
        if grip.contact_sections is not None:
            presets = {str(k): float(v) for k, v in grip.contact_sections.items()}
            min_d = min(float(min(presets.values())), -float(grip.fingertip_beyond_reference_m))
            max_d = max(float(max(presets.values())), max_depth_default)
            contact_dict = {
                "default_region": "pad_center" if "pad_center" in presets else next(iter(presets)),
                "presets_m": presets,
                "min_depth_m": min_d,
                "max_depth_m": max_d,
                "fingertip_protrusion_beyond_pad_m": max(0.0, float(grip.fingertip_beyond_reference_m)),
            }
        entry = {
            "dof": len(j_names),
            "arm_joint_names": j_names,
            "continuous_roll_joint_indices": [],
            "tcp_link": tb.tcp_link,
            "tcp_config_id": tb.tcp_config_id,
            "approach_axis_local": list(tb.approach_axis_local),
            "closing_axis_local": list(tb.closing_axis_local),
            "lateral_axis_local": list(tb.lateral_axis_local),
            "top_down_quat_wxyz": list(tb.top_down_quat_wxyz()),
            "rotational_symmetry_order": tb.rotational_symmetry_order,
            "grasp_point_offset_m": tb.grasp_point_offset_m,
            "ee_kind": ee_kind,
            "grasp_reference_mode": grasp_mode,
            "empty_close_aperture_m": grip.empty_close_aperture_m,
            "full_open_aperture_m": grip.full_open_aperture_m,
            "contact_sections": contact_dict,
        }
        if grip.jaw_grasp is not None:
            jg = grip.jaw_grasp
            entry["jaw_grasp_cad"] = {
                "fixed_face_x_m": jg.fixed_face_x_m,
                "min_grasp_depth_m": jg.min_grasp_depth_m,
                "max_grasp_depth_m": jg.max_grasp_depth_m,
                "tcp_plane_gap_m": jg.tcp_plane_gap_m,
                "max_gap_m": jg.max_gap_m,
            }
        chains_payload[str(arm)] = entry

    base = {
        "schema_version": SANDBOX_CONTRACT_SCHEMA_VERSION,
        "robot_model_id": str(prof.robot_model_id),
        "planning_frame_id": str(prof.frame_id),
        "arm_ids": list(prof.arms),
        "max_simultaneous_chains": int(prof.max_simultaneous_arms),
        "chains": chains_payload,
    }
    digest = compute_contract_sha256(base)
    return {
        "schema_version": base["schema_version"],
        "contract_sha256": digest,
        "robot_model_id": base["robot_model_id"],
        "planning_frame_id": base["planning_frame_id"],
        "arm_ids": base["arm_ids"],
        "max_simultaneous_chains": base["max_simultaneous_chains"],
        "chains": base["chains"],
    }


__all__ = [
    "SANDBOX_CONTRACT_FILENAME",
    "build_sandbox_contract_dict",
    "end_effector_kind_for_arm",
    "extract_embodiment_spec",
    "extract_run_contract",
    "extract_spatial_proxy",
    "infer_end_effector_kind_from_gripper",
    "load_packaged_native_model_info",
    "load_sandbox_contract_dict",
    "measure_gripper_aperture_m",
    "packaged_robot_info_dir",
    "serialize_canonical_json",
    "strip_held_object_prefix",
    "tool_basis_from_profile_or_spec",
]
