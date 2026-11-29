"""Pluggable end-effector grasp-reference and aperture geometry hooks (``GraspReferenceHook``).

Scopes rotary/asymmetric CAD hooks by ``tcp_config_id`` so multiple ``jaw_fingertip_midpoint`` /
``asymmetric_fixed_jaw`` embodiments coexist without global registry collisions.
NumPy is imported lazily at call time so embodiment profile metadata modules stay NumPy-free at import.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class GraspReferenceHook(Protocol):
    """Protocol locating an end-effector's grasp centre and jaw normal from a measured TCP pose."""

    def locate(
        self,
        gripper: Any,
        origin: np.ndarray,
        rotation: np.ndarray,
        jaw_rad: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None] | None:
        ...

    def aperture_m(self, gripper: Any, jaw_rad: float) -> float | None:
        ...


class TcpOffsetGraspReference:
    """Rigid TCP-offset grasp reference (e.g., pad centre at ``grasp_reference_offset_m`` along ``approach_axis_local``)."""

    def locate(
        self,
        gripper: Any,
        origin: np.ndarray,
        rotation: np.ndarray,
        jaw_rad: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None] | None:
        import numpy as np

        approach = rotation @ np.asarray(gripper.approach_axis_local, dtype=float)
        normal = rotation @ np.asarray(gripper.jaw_opening_axis_local, dtype=float)
        return origin + float(gripper.grasp_reference_offset_m) * approach, normal, None

    def aperture_m(self, gripper: Any, jaw_rad: float) -> float | None:
        return None


_GRASP_REFERENCE_HOOKS: dict[str, GraspReferenceHook] = {
    "tcp_offset": TcpOffsetGraspReference(),
}
_TCP_GRASP_REFERENCE_HOOKS: dict[str, GraspReferenceHook] = {}
_LEGACY_KIND_FALLBACK_HOOKS: dict[str, tuple[str, GraspReferenceHook]] = {}
_PACKAGED_TCP_FACTORIES: dict[str, Callable[[], tuple[Any, str | None]]] = {}
_BUILTINS_BOOTSTRAPPED = False


def register_grasp_reference(kind: str, hook: GraspReferenceHook) -> None:
    """Register a generic ``GraspReferenceHook`` implementation for ``GripperProfile.grasp_reference == kind``."""
    if not isinstance(kind, str) or not kind:
        raise ValueError("invalid_grasp_reference_kind")
    _GRASP_REFERENCE_HOOKS[kind] = hook


def register_tcp_grasp_reference(
    tcp_config_id: str,
    hook: GraspReferenceHook,
    *,
    legacy_kind: str | None = None,
) -> None:
    """Register a CAD-specific ``GraspReferenceHook`` scoped to ``tcp_config_id`` (no global collision!)."""
    if not isinstance(tcp_config_id, str) or not tcp_config_id:
        raise ValueError("invalid_tcp_config_id")
    _TCP_GRASP_REFERENCE_HOOKS[tcp_config_id] = hook
    if isinstance(legacy_kind, str) and legacy_kind:
        existing = _LEGACY_KIND_FALLBACK_HOOKS.get(legacy_kind)
        if existing is None or existing[0] == tcp_config_id:
            _LEGACY_KIND_FALLBACK_HOOKS[legacy_kind] = (tcp_config_id, hook)


def register_packaged_tcp(tcp_config_id: str, factory: Callable[[], tuple[Any, str | None]]) -> None:
    """Register a fallback ``(gripper_spec, jaw_joint_name_or_None)`` factory for ``GeometryTools(profile=None)``."""
    if not isinstance(tcp_config_id, str) or not tcp_config_id:
        raise ValueError("invalid_tcp_config_id")
    _PACKAGED_TCP_FACTORIES[tcp_config_id] = factory


def _ensure_builtin_embodiments() -> None:
    global _BUILTINS_BOOTSTRAPPED
    if _BUILTINS_BOOTSTRAPPED:
        return
    _BUILTINS_BOOTSTRAPPED = True
    from ..embodiments import arx_x5, libero_franka_panda, so101  # noqa: F401


def _resolve_hook(gripper: Any, tcp_config_id: str | None = None) -> GraspReferenceHook | None:
    explicit_tcp = tcp_config_id or getattr(gripper, "tcp_config_id", None)
    if isinstance(explicit_tcp, str) and explicit_tcp:
        hook = _TCP_GRASP_REFERENCE_HOOKS.get(explicit_tcp)
        if hook is None:
            _ensure_builtin_embodiments()
            hook = _TCP_GRASP_REFERENCE_HOOKS.get(explicit_tcp)
        if hook is not None:
            return hook
    kind = getattr(gripper, "grasp_reference", None)
    if not isinstance(kind, str):
        return None
    hook = _GRASP_REFERENCE_HOOKS.get(kind)
    if hook is not None:
        return hook
    _ensure_builtin_embodiments()
    hook = _GRASP_REFERENCE_HOOKS.get(kind)
    if hook is not None:
        return hook
    legacy_entry = _LEGACY_KIND_FALLBACK_HOOKS.get(kind)
    if legacy_entry is not None:
        owner_tcp, owner_hook = legacy_entry
        if explicit_tcp is None or explicit_tcp == owner_tcp:
            return owner_hook
    return None


def locate_grasp_reference(
    gripper: Any,
    origin: np.ndarray,
    rotation: np.ndarray,
    jaw_rad: float | None = None,
    *,
    tcp_config_id: str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any] | None] | None:
    """Locate ``(grasp_position_m, jaw_normal_unit, tips)`` via the scoped or generic ``GraspReferenceHook``."""
    import numpy as np

    origin_arr = np.asarray(origin, dtype=float)
    rot_arr = np.asarray(rotation, dtype=float)
    hook = _resolve_hook(gripper, tcp_config_id=tcp_config_id)
    if hook is None:
        return None
    return hook.locate(gripper, origin_arr, rot_arr, jaw_rad=jaw_rad)


def packaged_gripper_references() -> dict[str, tuple[Any, str | None]]:
    """Return ``{tcp_config_id: (gripper_spec, jaw_joint_name_or_None)}`` for packaged embodiments."""
    _ensure_builtin_embodiments()
    return {tcp_id: factory() for tcp_id, factory in _PACKAGED_TCP_FACTORIES.items()}


__all__ = [
    "GraspReferenceHook",
    "TcpOffsetGraspReference",
    "locate_grasp_reference",
    "packaged_gripper_references",
    "register_grasp_reference",
    "register_packaged_tcp",
    "register_tcp_grasp_reference",
]
