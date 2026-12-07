"""Universal LRU-cached Pinocchio + Pink + Coal engine for arbitrary ``EmbodimentSpec`` URDFs.

Host-side kinematics, batched IK (with symmetry & approach-tilt candidates and finite-roll branch
selection), Coal swept-volume collision checking, and perspective-exact silhouette + Z-buffer
rasterization across ``arx-x5`` (``X5A.urdf``), ``libero-franka-panda`` (``panda.urdf``),
``so101`` (``so101_new_calib_camera.urdf``), and any custom ``EmbodimentSpec``.

Heavy C++ bindings (``pinocchio``, ``coal``, ``pink``) are imported lazily at call time so module
imports remain safe in minimal Python environments.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import functools
import math
from pathlib import Path
import struct
from typing import Any
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from ...core.pose_math import se3_inverse, so3_geodesic_angle_rad
from ...core.specs.embodiment_spec import EmbodimentSpec, KinematicChainSpec, quat_wxyz_to_rotmat, rotmat_to_quat_wxyz

_DATA_ROOT = Path(__file__).resolve().parent / "robot_information_data"


def _normalize_urdf_xml(xml_bytes: bytes) -> str:
    """Normalize minimal URDFs (missing ``<inertia>`` or ``effort``/``velocity``) for ``pinocchio``."""
    root = ET.fromstring(xml_bytes)
    for inertial in root.findall(".//link/inertial"):
        if inertial.find("inertia") is None:
            ET.SubElement(
                inertial,
                "inertia",
                ixx="0",
                ixy="0",
                ixz="0",
                iyy="0",
                iyz="0",
                izz="0",
            )
    for limit in root.findall(".//joint/limit"):
        if "effort" not in limit.attrib:
            limit.set("effort", "0")
        if "velocity" not in limit.attrib:
            limit.set("velocity", "0")
    return ET.tostring(root, encoding="unicode")


def _parse_stl_vertices(data: bytes) -> np.ndarray:
    """Parse binary or ASCII STL bytes into ``(N, 3)`` ``float64`` vertices."""
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if count and len(data) == 84 + 50 * count:
            rec = np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<u2")])
            return np.frombuffer(data, dtype=rec, count=count, offset=84)["vertices"].reshape(-1, 3).astype(np.float64)
    verts = [
        line.split()[1:4]
        for line in data.decode("ascii", "ignore").splitlines()
        if line.strip().startswith("vertex")
    ]
    if not verts or len(verts) % 3 != 0:
        raise ValueError("unreadable_stl_mesh")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3)


def _oriented_hull_mesh(verts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a compact outward-oriented convex hull ``(hull_pts, tris_int32, outward_normals)``."""
    extreme_idx: list[int] = []
    for ax in range(3):
        extreme_idx.append(int(np.argmin(verts[:, ax])))
        extreme_idx.append(int(np.argmax(verts[:, ax])))
    q_ijk = np.rint(verts * 500.0).astype(np.int64)
    keys = (q_ijk[:, 0] << 40) ^ (q_ijk[:, 1] << 20) ^ q_ijk[:, 2]
    _, uniq_idx = np.unique(keys, return_index=True)
    keep = np.unique(np.concatenate([uniq_idx, np.asarray(extreme_idx, dtype=np.int64)]))
    v_sub = verts[keep]
    hull = ConvexHull(v_sub)
    hull_pts = np.ascontiguousarray(v_sub[hull.vertices], dtype=np.float64)
    remap = np.empty(len(v_sub), dtype=np.int32)
    remap[hull.vertices] = np.arange(len(hull.vertices), dtype=np.int32)
    tris = np.ascontiguousarray(remap[hull.simplices], dtype=np.int32)

    centroid = hull_pts.mean(axis=0)
    v0 = hull_pts[tris[:, 0]]
    v1 = hull_pts[tris[:, 1]]
    v2 = hull_pts[tris[:, 2]]
    raw_n = np.cross(v1 - v0, v2 - v0)
    flip = np.einsum("ij,ij->i", raw_n, v0 - centroid) < 0.0
    if np.any(flip):
        tris[flip, 1], tris[flip, 2] = tris[flip, 2].copy(), tris[flip, 1].copy()
        raw_n[flip] = -raw_n[flip]
    norms = np.linalg.norm(raw_n, axis=1, keepdims=True)
    unit_n = raw_n / np.maximum(norms, 1e-12)
    return hull_pts, tris, unit_n


@dataclass(frozen=True)
class LinkMeshPart:
    """Compact link-frame convex hull part for collision & silhouette rendering."""

    link_name: str
    vertices_link_m: np.ndarray      # (V, 3)
    triangles: np.ndarray            # (F, 3) int32 outward-wound
    normals_link: np.ndarray         # (F, 3) unit outward normals
    aabb_min_link_m: np.ndarray      # (3,)
    aabb_max_link_m: np.ndarray      # (3,)


def _resolve_package_zip_and_member(spec: EmbodimentSpec) -> tuple[Path, str]:
    pkg_dir = Path(spec.urdf_package_dir)
    if not pkg_dir.is_absolute():
        pkg_dir = _DATA_ROOT / pkg_dir
    zip_path = pkg_dir / "geometry_model.zip"
    if not zip_path.is_file():
        raise FileNotFoundError(f"missing_urdf_geometry_archive:{zip_path}")
    return zip_path, spec.urdf_archive_member


def _read_archive_member_case_insensitive(archive: zipfile.ZipFile, filename: str) -> bytes:
    cleaned = filename.lstrip("./")
    if cleaned.startswith("package://"):
        cleaned = cleaned.split("/", 3)[-1]
    names = archive.namelist()
    if cleaned in names:
        return archive.read(cleaned)
    lower_map = {n.lower(): n for n in names}
    if cleaned.lower() in lower_map:
        return archive.read(lower_map[cleaned.lower()])
    base = Path(cleaned).name.lower()
    for n in names:
        if Path(n).name.lower() == base:
            return archive.read(n)
    raise KeyError(f"mesh_not_found_in_archive:{filename}")


@functools.lru_cache(maxsize=16)
def load_urdf_bundle(
    robot_model_id: str,
    urdf_package_dir: str,
    urdf_archive_member: str,
) -> tuple[str, dict[str, Any], tuple[LinkMeshPart, ...]]:
    """Load and cache ``(normalized_urdf_xml, urdf_manifest_dict, link_mesh_parts)`` from ``geometry_model.zip``."""
    from .robot_model import urdf_manifest

    pkg_dir = Path(urdf_package_dir) if Path(urdf_package_dir).is_absolute() else (_DATA_ROOT / urdf_package_dir)
    zip_path = pkg_dir / "geometry_model.zip"
    with zipfile.ZipFile(zip_path) as archive:
        urdf_bytes = _read_archive_member_case_insensitive(archive, urdf_archive_member)
        norm_xml = _normalize_urdf_xml(urdf_bytes)
        import tempfile

        tmp_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else None
        with tempfile.TemporaryDirectory(dir=tmp_base) as tmp_dir:
            tmp_urdf = Path(tmp_dir) / Path(urdf_archive_member).name
            tmp_urdf.write_bytes(urdf_bytes)
            manifest = urdf_manifest(tmp_urdf)
        root = ET.fromstring(urdf_bytes)

        parts: list[LinkMeshPart] = []
        for link_el in root.findall("link"):
            link_name = str(link_el.get("name") or "")
            if not link_name:
                continue
            elems = link_el.findall("collision") or link_el.findall("visual")
            for col_el in elems:
                orig_el = col_el.find("origin")
                rot_l = (
                    Rotation.from_euler(
                        "xyz",
                        [float(v) for v in orig_el.get("rpy", "0 0 0").split()],
                        degrees=False,
                    ).as_matrix()
                    if orig_el is not None
                    else np.eye(3, dtype=np.float64)
                )
                pos_l = (
                    np.array([float(v) for v in orig_el.get("xyz", "0 0 0").split()], dtype=np.float64)
                    if orig_el is not None
                    else np.zeros(3, dtype=np.float64)
                )
                mesh_el = col_el.find("geometry/mesh")
                if mesh_el is not None:
                    fname = str(mesh_el.attrib["filename"])
                    scale = np.array([float(v) for v in mesh_el.get("scale", "1 1 1").split()], dtype=np.float64)
                    raw_verts = _parse_stl_vertices(_read_archive_member_case_insensitive(archive, fname)) * scale
                    verts_link = raw_verts @ rot_l.T + pos_l
                else:
                    box_el = col_el.find("geometry/box")
                    if box_el is None:
                        continue
                    sx, sy, sz = (0.5 * float(v) for v in box_el.attrib["size"].split())
                    corners = np.array(
                        [[dx, dy, dz] for dx in (-sx, sx) for dy in (-sy, sy) for dz in (-sz, sz)],
                        dtype=np.float64,
                    )
                    verts_link = corners @ rot_l.T + pos_l

                if len(verts_link) < 4:
                    continue
                try:
                    hull_pts, tris, unit_n = _oriented_hull_mesh(verts_link)
                except Exception:
                    continue
                parts.append(
                    LinkMeshPart(
                        link_name=link_name,
                        vertices_link_m=hull_pts,
                        triangles=tris,
                        normals_link=unit_n,
                        aabb_min_link_m=hull_pts.min(axis=0),
                        aabb_max_link_m=hull_pts.max(axis=0),
                    )
                )
    return norm_xml, manifest, tuple(parts)


class UniversalPinocchioModel:
    """Host-side kinematics, IK, Coal collision, and silhouette engine for one ``EmbodimentSpec``."""

    def __init__(self, spec: EmbodimentSpec) -> None:
        self.spec = spec
        self._xml, self._manifest, self._mesh_parts = load_urdf_bundle(
            spec.robot_model_id,
            spec.urdf_package_dir,
            spec.urdf_archive_member,
        )
        self._pin_cache: tuple[Any, dict[str, list[int]], dict[str, list[int]]] | None = None
        self._coal_cache: tuple[Any, tuple[str, ...], tuple[tuple[int, int], ...]] | None = None

    @property
    def manifest(self) -> dict[str, Any]:
        return self._manifest

    @property
    def mesh_parts(self) -> tuple[LinkMeshPart, ...]:
        return self._mesh_parts

    def _ensure_pinocchio(self) -> tuple[Any, dict[str, list[int]], dict[str, list[int]]]:
        if self._pin_cache is not None:
            return self._pin_cache
        import pinocchio as pin

        model = pin.buildModelFromXML(self._xml)
        arm_idx_q: dict[str, list[int]] = {}
        ee_idx_q: dict[str, list[int]] = {}
        for chain in self.spec.chains:
            arm_idx_q[chain.chain_id] = [
                int(model.joints[model.getJointId(j_name)].idx_q)
                for j_name in chain.arm_joint_names
                if model.existJointName(j_name)
            ]
            # 将 EmbodimentSpec 单源真实物理限位同步到 Pinocchio 模型，避免读取 URDF 原始 ±10 rad 假限位
            for idx_j, j_name in enumerate(chain.arm_joint_names):
                if model.existJointName(j_name):
                    q_idx = int(model.joints[model.getJointId(j_name)].idx_q)
                    model.lowerPositionLimit[q_idx] = float(chain.joint_lower_rad[idx_j])
                    model.upperPositionLimit[q_idx] = float(chain.joint_upper_rad[idx_j])
            if chain.end_effector is not None:
                ee_idx_q[chain.chain_id] = [
                    int(model.joints[model.getJointId(j_name)].idx_q)
                    for j_name in chain.end_effector.actuator_joint_names
                    if model.existJointName(j_name)
                ]
            else:
                ee_idx_q[chain.chain_id] = []
        self._pin_cache = (model, arm_idx_q, ee_idx_q)
        return self._pin_cache

    def fk_links(
        self,
        chain_id: str,
        q_arm_rad: Sequence[float] | np.ndarray,
        *,
        ee_joint_pos: Sequence[float] | np.ndarray | None = None,
        T_world_base: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Compute ``{link_name: 4x4 T_world_link}`` using Pinocchio (or pure-NumPy ``kinematics.fk_links`` fallback)."""
        chain = self.spec.chain(chain_id)
        q_arm = np.asarray(q_arm_rad, dtype=np.float64).reshape(-1)
        if q_arm.size != chain.dof or not np.isfinite(q_arm).all():
            raise ValueError(f"invalid_q_arm_rad_for_{chain_id}:expected_{chain.dof}")
        T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)

        try:
            import pinocchio as pin

            model, arm_idx_q, ee_idx_q = self._ensure_pinocchio()
            if len(arm_idx_q[chain_id]) == chain.dof:
                data = model.createData()
                q_full = pin.neutral(model)
                for idx_q, val in zip(arm_idx_q[chain_id], q_arm):
                    q_full[idx_q] = float(val)
                if ee_joint_pos is not None and ee_idx_q[chain_id]:
                    ee_arr = np.asarray(ee_joint_pos, dtype=np.float64).reshape(-1)
                    for idx_q, val in zip(ee_idx_q[chain_id], ee_arr):
                        q_full[idx_q] = float(val)
                elif chain.end_effector is not None and chain.end_effector.actuator_open_rad_or_m and ee_idx_q[chain_id]:
                    for idx_q, val in zip(ee_idx_q[chain_id], chain.end_effector.actuator_open_rad_or_m):
                        q_full[idx_q] = float(val)
                pin.forwardKinematics(model, data, q_full)
                pin.updateFramePlacements(model, data)
                poses: dict[str, np.ndarray] = {}
                for fid, frame in enumerate(model.frames):
                    if frame.type in (pin.FrameType.BODY, pin.FrameType.FIXED_JOINT, pin.FrameType.OP_FRAME):
                        poses[str(frame.name)] = T_wb @ data.oMf[fid].homogeneous
                return poses
        except ImportError:
            pass

        from .kinematics import fk_links as _manifest_fk_links

        joint_map = {j["name"]: 0.0 for j in self._manifest["joints"] if j["type"] != "fixed" and "mimic" not in j}
        for name, val in zip(chain.arm_joint_names, q_arm):
            joint_map[name] = float(val)
        if ee_joint_pos is not None and chain.end_effector is not None:
            ee_arr = np.asarray(ee_joint_pos, dtype=np.float64).reshape(-1)
            for name, val in zip(chain.end_effector.actuator_joint_names, ee_arr):
                joint_map[name] = float(val)
        return _manifest_fk_links(self._manifest, joint_map, T_world_base=T_wb)

    def fk_tcp(
        self,
        chain_id: str,
        q_arm_rad: Sequence[float] | np.ndarray,
        *,
        T_world_base: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute ``4x4 T_world_tcp`` of ``chain_id``."""
        chain = self.spec.chain(chain_id)
        if chain.end_effector is None:
            raise ValueError(f"chain_has_no_end_effector:{chain_id}")
        tcp_link = chain.end_effector.tool_basis.tcp_link
        poses = self.fk_links(chain_id, q_arm_rad, T_world_base=T_world_base)
        if tcp_link not in poses:
            raise KeyError(f"tcp_link_not_found_in_urdf:{tcp_link}")
        return poses[tcp_link]

    def _select_nearest_valid_branch(
        self,
        chain: KinematicChainSpec,
        q_sol: np.ndarray,
        q_ref: np.ndarray,
        margin: float,
    ) -> np.ndarray:
        """Select nearest 2*pi branch strictly inside ``[lower + margin, upper - margin]``."""
        out = q_sol.copy()
        for idx in range(chain.dof):
            lo = float(chain.joint_lower_rad[idx]) + margin
            hi = float(chain.joint_upper_rad[idx]) - margin
            if lo > hi:
                lo, hi = float(chain.joint_lower_rad[idx]), float(chain.joint_upper_rad[idx])
            base_val = float(out[idx])
            ref_val = float(q_ref[idx])
            k_center = round((ref_val - base_val) / (2.0 * math.pi))
            best_val = base_val
            best_dist = abs(base_val - ref_val) if (lo - 1e-9 <= base_val <= hi + 1e-9) else math.inf
            for dk in (-2, -1, 0, 1, 2):
                cand = base_val + (k_center + dk) * (2.0 * math.pi)
                if lo - 1e-9 <= cand <= hi + 1e-9:
                    dist = abs(cand - ref_val)
                    if dist < best_dist:
                        best_dist = dist
                        best_val = float(np.clip(cand, lo, hi))
            out[idx] = best_val
        return out

    def solve_ik(
        self,
        chain_id: str,
        target_T_world_tcp: np.ndarray,
        q_seed_rad: Sequence[float] | np.ndarray,
        *,
        T_world_base: np.ndarray | None = None,
        position_tolerance_m: float = 1e-4,
        orientation_tolerance_rad: float = 1e-3,
        joint_limit_margin_rad: float = 0.02,
        restarts: int = 8,
        allow_symmetry: bool = False,
        tilt_candidates_deg: Sequence[float] = (0.0,),
        contact_depth_m: float = 0.0,
    ) -> dict[str, Any]:
        """Solve posture-regularized IK in ``T_world_base`` with optional jaw-symmetry & approach-tilt search."""
        from .kinematics import IKOptions, IKTarget, chain_from_manifest, solve_ik as _solve_dls_ik

        chain_spec = self.spec.chain(chain_id)
        if chain_spec.end_effector is None:
            raise ValueError(f"chain_has_no_end_effector:{chain_id}")
        tb = chain_spec.end_effector.tool_basis
        seed = np.asarray(q_seed_rad, dtype=np.float64).reshape(-1)
        if seed.size != chain_spec.dof or not np.isfinite(seed).all():
            raise ValueError(f"invalid_q_seed_rad_for_{chain_id}")

        T_wb = np.eye(4, dtype=np.float64) if T_world_base is None else np.asarray(T_world_base, dtype=np.float64)
        T_bw = se3_inverse(T_wb)
        T_goal_world = np.asarray(target_T_world_tcp, dtype=np.float64).reshape(4, 4)

        margin = max(0.0, float(joint_limit_margin_rad))
        shrunk_limits: dict[str, tuple[float, float]] = {}
        for idx, name in enumerate(chain_spec.arm_joint_names):
            lo = float(chain_spec.joint_lower_rad[idx])
            hi = float(chain_spec.joint_upper_rad[idx])
            if hi - lo > 2.0 * margin + 1e-4:
                shrunk_limits[name] = (lo + margin, hi - margin)
            else:
                shrunk_limits[name] = (lo, hi)

        base_link = str(self._manifest["base_link"])
        kin_chain = chain_from_manifest(
            self._manifest,
            joint_names=chain_spec.arm_joint_names,
            tip_link=tb.tcp_link,
            base_link=base_link,
            joint_limits=shrunk_limits,
        )

        ori_free = float(orientation_tolerance_rad) >= math.pi - 1e-4
        options = IKOptions(
            tasks=("pose", "posture"),
            position_weight=1.0,
            orientation_weight=0.0 if ori_free else (0.3 if chain_spec.dof < 6 else 0.5),
            posture_weight=1e-3,
            max_iterations=200,
            position_tolerance_m=float(position_tolerance_m),
            orientation_tolerance_rad=float(orientation_tolerance_rad),
            restarts=max(0, int(restarts)),
            damping="adaptive_lm",
        )

        # Build candidate world TCP poses: non-commuting q_0 * q_tilt * q_sym pivoting strictly at p_contact!
        p_tcp_0 = T_goal_world[:3, 3]
        q_0 = rotmat_to_quat_wxyz(T_goal_world[:3, :3])
        p_contact = tb.contact_point_from_tcp_pose(p_tcp_0, q_0, contact_depth_m=contact_depth_m)
        sym_quats = tb.symmetry_quats_local_wxyz() if allow_symmetry else (tb.symmetry_quats_local_wxyz()[0],)
        tilts = tuple(float(t) for t in tilt_candidates_deg) if tilt_candidates_deg else (0.0,)

        best_entry: dict[str, Any] | None = None
        best_score: tuple[bool, float, float, float] | None = None

        for tilt_deg in tilts:
            for sym_idx, q_sym in enumerate(sym_quats):
                if abs(tilt_deg) <= 1e-12 and sym_idx == 0:
                    T_cand_world = T_goal_world
                else:
                    p_cand, q_cand = tb.compose_candidate_pose(
                        p_contact,
                        q_0,
                        tilt_deg=tilt_deg,
                        symmetry_quat_local_wxyz=q_sym,
                        contact_depth_m=contact_depth_m,
                    )
                    T_cand_world = np.eye(4, dtype=np.float64)
                    T_cand_world[:3, :3] = quat_wxyz_to_rotmat(q_cand)
                    T_cand_world[:3, 3] = p_cand

                T_base_tip = T_bw @ T_cand_world
                res = _solve_dls_ik(kin_chain, IKTarget(T_base_tip=T_base_tip, posture_rad=seed), seed, options).as_dict()
                q_sol = self._select_nearest_valid_branch(
                    chain_spec,
                    np.asarray(res["q_rad"], dtype=np.float64),
                    seed,
                    margin,
                )
                T_ach_world = self.fk_tcp(chain_id, q_sol, T_world_base=T_wb)
                pos_err = float(np.linalg.norm(T_ach_world[:3, 3] - T_cand_world[:3, 3]))
                ori_err = 0.0 if ori_free else so3_geodesic_angle_rad(T_ach_world[:3, :3], T_cand_world[:3, :3])
                converged = (pos_err <= float(position_tolerance_m)) and (ori_free or ori_err <= float(orientation_tolerance_rad))
                travel = float(np.max(np.abs(q_sol - seed)))
                score = (not converged, abs(tilt_deg), travel, pos_err + 0.25 * ori_err)

                entry = {
                    "q_rad": [float(v) for v in q_sol],
                    "converged": bool(converged),
                    "iterations": int(res.get("iterations", 0)),
                    "position_error_m": pos_err,
                    "orientation_error_rad": ori_err,
                    "selected_symmetry_index": sym_idx,
                    "selected_tilt_deg": float(tilt_deg),
                    "T_target_world": T_cand_world,
                    "T_achieved_world": T_ach_world,
                }
                if best_score is None or score < best_score:
                    best_score = score
                    best_entry = entry
                if converged and abs(tilt_deg) <= 1e-12 and travel < 0.35:
                    return entry

        assert best_entry is not None
        return best_entry

    def _ensure_coal(self) -> tuple[list[tuple[str, Any]], set[tuple[str, str]]]:
        """Build Coal ``Convex`` shapes per link and resting-contact exclusion set."""
        import coal

        if self._coal_cache is not None:
            return self._coal_cache  # type: ignore[return-value]

        link_shapes: list[tuple[str, Any]] = []
        for part in self._mesh_parts:
            tri_vec = coal.StdVec_Triangle()
            tri_vec.extend(coal.Triangle(int(a), int(b), int(c)) for a, b, c in part.triangles)
            pts_vec = coal.StdVec_Vec3s()
            pts_vec.extend(part.vertices_link_m)
            link_shapes.append((part.link_name, coal.Convex(pts_vec, tri_vec)))

        parent_child_pairs: set[tuple[str, str]] = set()
        for j in self._manifest["joints"]:
            pa, ch = str(j["parent"]), str(j["child"])
            parent_child_pairs.add((pa, ch) if pa < ch else (ch, pa))

        # Exclude co-moving gripper links and neutral home-pose adjacent contacts
        ee_excl: set[str] = set()
        for ch_spec in self.spec.chains:
            if ch_spec.end_effector is not None:
                ee_excl.update(ch_spec.end_effector.gripper_exclusion_links)
            poses_home = self.fk_links(ch_spec.chain_id, ch_spec.home_q_rad)
            req = coal.CollisionRequest()
            for i in range(len(link_shapes)):
                la, sa = link_shapes[i]
                if la not in poses_home:
                    continue
                Ta = coal.Transform3s(poses_home[la][:3, :3], poses_home[la][:3, 3])
                for k in range(i + 1, len(link_shapes)):
                    lb, sb = link_shapes[k]
                    if la == lb or lb not in poses_home:
                        continue
                    res = coal.CollisionResult()
                    coal.collide(sa, Ta, sb, coal.Transform3s(poses_home[lb][:3, :3], poses_home[lb][:3, 3]), req, res)
                    if res.isCollision():
                        parent_child_pairs.add((la, lb) if la < lb else (lb, la))

        for a in ee_excl:
            for b in ee_excl:
                if a != b:
                    parent_child_pairs.add((a, b) if a < b else (b, a))

        self._coal_cache = (link_shapes, parent_child_pairs)  # type: ignore[assignment]
        return link_shapes, parent_child_pairs

    def check_swept_path_collision(
        self,
        chain_id: str,
        q_trajectory_rad: Sequence[Sequence[float]] | np.ndarray,
        *,
        ee_joint_pos: Sequence[float] | np.ndarray | None = None,
        T_world_base: np.ndarray | None = None,
        support_surfaces: Sequence[Any] | None = None,
        obstacles: Sequence[Mapping[str, Any]] | None = None,
        held_object: Mapping[str, Any] | None = None,
        max_step_rad: float = 0.08,
    ) -> dict[str, Any]:
        """Check densified joint trajectory against self-collision, support planes, and 3D OBB obstacles via Coal."""
        import coal

        chain = self.spec.chain(chain_id)
        traj = np.asarray(q_trajectory_rad, dtype=np.float64)
        if traj.ndim == 1:
            traj = traj.reshape(1, -1)
        if traj.ndim != 2 or traj.shape[1] != chain.dof or len(traj) == 0:
            raise ValueError("invalid_q_trajectory_rad")

        # Densify trajectory so maximum joint step <= max_step_rad
        samples: list[np.ndarray] = [traj[0]]
        for idx in range(1, len(traj)):
            dq = traj[idx] - traj[idx - 1]
            span = float(np.max(np.abs(dq)))
            n_sub = max(1, int(math.ceil(span / max(float(max_step_rad), 1e-3))))
            for s in range(1, n_sub + 1):
                samples.append(traj[idx - 1] + (s / float(n_sub)) * dq)

        link_shapes, excluded_pairs = self._ensure_coal()
        base_link = str(self._manifest["base_link"])
        ee_excl = set(chain.end_effector.gripper_exclusion_links) if chain.end_effector is not None else set()

        obs_geoms: list[tuple[str, Any, Any]] = []
        for obs in obstacles or ():
            obs_id = str(obs.get("id") or obs.get("entity_id") or "obstacle")
            margin_m = float(obs.get("margin_m", 0.0) or 0.0)
            if "min_m" in obs and "max_m" in obs:
                lo_m = np.asarray(obs["min_m"], dtype=np.float64)
                hi_m = np.asarray(obs["max_m"], dtype=np.float64)
                center = 0.5 * (lo_m + hi_m)
                ext = np.maximum(hi_m - lo_m, 1e-4) + 2.0 * margin_m
            else:
                ext = np.asarray(
                    obs.get("extents_xyz_m") or obs.get("dimensions_m") or [0.05, 0.05, 0.05],
                    dtype=np.float64,
                ) + 2.0 * margin_m
                center = np.asarray(
                    obs.get("center_world_m") or obs.get("position_m") or obs.get("centre_m"),
                    dtype=np.float64,
                )
            rot = np.asarray(obs.get("rotation_world") or np.eye(3), dtype=np.float64).reshape(3, 3)
            box = coal.Box(max(float(ext[0]), 1e-4), max(float(ext[1]), 1e-4), max(float(ext[2]), 1e-4))
            obs_geoms.append((obs_id, box, coal.Transform3s(rot, center)))

        surf_planes: list[tuple[str, Any, Any]] = []
        for surf in support_surfaces or ():
            sid = str(getattr(surf, "surface_id", None) or (surf.get("surface_id") if isinstance(surf, Mapping) else "support"))
            n_w = np.asarray(getattr(surf, "normal_world", None) or surf["normal_world"], dtype=np.float64)
            n_w = n_w / max(float(np.linalg.norm(n_w)), 1e-12)
            o_w = np.asarray(getattr(surf, "origin_m", None) or surf["origin_m"], dtype=np.float64)
            offset = float(np.dot(n_w, o_w))
            surf_planes.append((sid, coal.Halfspace(n_w, offset), coal.Transform3s()))

        held_box_tcp: tuple[Any, np.ndarray] | None = None
        if held_object is not None and chain.end_effector is not None:
            h_ext = np.asarray(held_object.get("extents_xyz_m") or held_object.get("dimensions_m") or [0.04, 0.04, 0.04], dtype=np.float64)
            T_tcp_obj = np.eye(4, dtype=np.float64)
            if "offset_tcp_m" in held_object:
                T_tcp_obj[:3, 3] = np.asarray(held_object["offset_tcp_m"], dtype=np.float64)
            else:
                tb = chain.end_effector.tool_basis
                T_tcp_obj[:3, 3] = float(tb.grasp_point_offset_m) * np.asarray(tb.approach_axis_local, dtype=np.float64)
            held_box_tcp = (
                coal.Box(max(float(h_ext[0]), 1e-4), max(float(h_ext[1]), 1e-4), max(float(h_ext[2]), 1e-4)),
                T_tcp_obj,
            )

        req = coal.CollisionRequest()
        collisions: list[dict[str, Any]] = []
        allowed_links = set(chain.collision_links)

        for sample_idx, q_s in enumerate(samples):
            poses = self.fk_links(chain_id, q_s, ee_joint_pos=ee_joint_pos, T_world_base=T_world_base)
            active_shapes: list[tuple[str, Any, Any]] = []
            for lname, shape in link_shapes:
                if lname in allowed_links and lname in poses:
                    T_l = poses[lname]
                    active_shapes.append((lname, shape, coal.Transform3s(T_l[:3, :3], T_l[:3, 3])))

            # Self-collision
            for i in range(len(active_shapes)):
                la, sa, Ta = active_shapes[i]
                for k in range(i + 1, len(active_shapes)):
                    lb, sb, Tb = active_shapes[k]
                    if la == lb:
                        continue
                    pkey = (la, lb) if la < lb else (lb, la)
                    if pkey in excluded_pairs:
                        continue
                    res = coal.CollisionResult()
                    coal.collide(sa, Ta, sb, Tb, req, res)
                    if res.isCollision():
                        collisions.append({"kind": "self", "sample_index": sample_idx, "link_a": la, "link_b": lb})
                        return {"status": "collision", "clear": False, "sample_count": len(samples), "collisions": collisions}

            # Support planes (skipping base_link)
            for la, sa, Ta in active_shapes:
                if la == base_link:
                    continue
                for sid, hs, Ths in surf_planes:
                    res = coal.CollisionResult()
                    coal.collide(sa, Ta, hs, Ths, req, res)
                    if res.isCollision():
                        collisions.append({"kind": "support_surface", "sample_index": sample_idx, "link": la, "surface_id": sid})
                        return {"status": "collision", "clear": False, "sample_count": len(samples), "collisions": collisions}

            # Obstacles
            for la, sa, Ta in active_shapes:
                for oid, obox, To in obs_geoms:
                    res = coal.CollisionResult()
                    coal.collide(sa, Ta, obox, To, req, res)
                    if res.isCollision():
                        collisions.append({"kind": "obstacle", "sample_index": sample_idx, "link": la, "obstacle_id": oid})
                        return {"status": "collision", "clear": False, "sample_count": len(samples), "collisions": collisions}

            # Held object vs non-gripper links, support planes, and obstacles
            if held_box_tcp is not None and chain.end_effector is not None:
                tcp_link = chain.end_effector.tool_basis.tcp_link
                if tcp_link in poses:
                    hbox, T_tcp_obj = held_box_tcp
                    T_w_obj = poses[tcp_link] @ T_tcp_obj
                    Th = coal.Transform3s(T_w_obj[:3, :3], T_w_obj[:3, 3])
                    for la, sa, Ta in active_shapes:
                        if la in ee_excl:
                            continue
                        res = coal.CollisionResult()
                        coal.collide(hbox, Th, sa, Ta, req, res)
                        if res.isCollision():
                            collisions.append({"kind": "held_self", "sample_index": sample_idx, "link": la})
                            return {"status": "collision", "clear": False, "sample_count": len(samples), "collisions": collisions}
                    for oid, obox, To in obs_geoms:
                        res = coal.CollisionResult()
                        coal.collide(hbox, Th, obox, To, req, res)
                        if res.isCollision():
                            collisions.append({"kind": "held_obstacle", "sample_index": sample_idx, "obstacle_id": oid})
                            return {"status": "collision", "clear": False, "sample_count": len(samples), "collisions": collisions}

        return {"status": "clear", "clear": True, "sample_count": len(samples), "collisions": []}

    def render_silhouette_and_depth(
        self,
        camera_K: np.ndarray,
        T_world_camera: np.ndarray,
        image_hw: tuple[int, int],
        chain_q_rad: Mapping[str, Sequence[float] | np.ndarray],
        *,
        ee_raw_joint_pos: Mapping[str, Sequence[float] | np.ndarray] | None = None,
        T_world_bases: Mapping[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render perspective-exact ``(mask_bool, depth_z_m)`` of all active chains in OpenCV pinhole coordinates.

        ``T_world_camera`` is ``(4, 4)`` with optical ``+X`` right, ``+Y`` down, ``+Z`` forward.
        ``depth_z_m`` has exact ray-plane intersection camera ``Z`` (``m``) inside ``mask_bool``, and ``np.nan`` outside.
        """
        H, W = int(image_hw[0]), int(image_hw[1])
        if H <= 0 or W <= 0:
            raise ValueError("invalid_image_hw")
        K = np.asarray(camera_K, dtype=np.float64).reshape(3, 3)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        T_wc = np.asarray(T_world_camera, dtype=np.float64).reshape(4, 4)
        T_cw = se3_inverse(T_wc)
        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]

        tri_pts_2d: list[np.ndarray] = []
        tri_z_mean: list[float] = []
        tri_plane_n: list[np.ndarray] = []
        tri_plane_d: list[float] = []

        for chain_id, q_vals in chain_q_rad.items():
            ee_q = (ee_raw_joint_pos or {}).get(chain_id)
            T_wb = (T_world_bases or {}).get(chain_id)
            poses = self.fk_links(chain_id, q_vals, ee_joint_pos=ee_q, T_world_base=T_wb)
            allowed = set(self.spec.chain(chain_id).collision_links)
            for part in self._mesh_parts:
                if part.link_name not in allowed or part.link_name not in poses:
                    continue
                T_wl = poses[part.link_name]
                T_cl = T_cw @ T_wl
                R_cl, t_cl = T_cl[:3, :3], T_cl[:3, 3]
                verts_cam = part.vertices_link_m @ R_cl.T + t_cl
                if float(verts_cam[:, 2].max()) <= 0.015:
                    continue
                normals_cam = part.normals_link @ R_cl.T
                v0 = verts_cam[part.triangles[:, 0]]
                v1 = verts_cam[part.triangles[:, 1]]
                v2 = verts_cam[part.triangles[:, 2]]
                # Keep triangles completely in front of near plane and facing camera
                in_front = (v0[:, 2] > 0.015) & (v1[:, 2] > 0.015) & (v2[:, 2] > 0.015)
                front_facing = np.einsum("ij,ij->i", normals_cam, v0) < 0.0
                keep = in_front & front_facing
                if not np.any(keep):
                    continue
                kv0, kv1, kv2 = v0[keep], v1[keep], v2[keep]
                kn = normals_cam[keep]

                def _proj(pts: np.ndarray) -> np.ndarray:
                    inv_z = 1.0 / pts[:, 2]
                    u = fx * pts[:, 0] * inv_z + cx
                    v = fy * pts[:, 1] * inv_z + cy
                    return np.stack([u, v], axis=1)

                p0_2d = _proj(kv0)
                p1_2d = _proj(kv1)
                p2_2d = _proj(kv2)
                tris_uv = np.stack([p0_2d, p1_2d, p2_2d], axis=1)  # (K, 3, 2)
                u_min = tris_uv[:, :, 0].min(axis=1)
                u_max = tris_uv[:, :, 0].max(axis=1)
                v_min = tris_uv[:, :, 1].min(axis=1)
                v_max = tris_uv[:, :, 1].max(axis=1)
                on_screen = (u_max >= 0.0) & (u_min < W) & (v_max >= 0.0) & (v_min < H)
                if not np.any(on_screen):
                    continue
                tris_uv = tris_uv[on_screen]
                z_means = (kv0[on_screen, 2] + kv1[on_screen, 2] + kv2[on_screen, 2]) / 3.0
                kn_vis = kn[on_screen]
                kd_vis = np.einsum("ij,ij->i", kn_vis, kv0[on_screen])
                for idx_t in range(len(tris_uv)):
                    tri_pts_2d.append(np.rint(tris_uv[idx_t]).astype(np.int32))
                    tri_z_mean.append(float(z_means[idx_t]))
                    tri_plane_n.append(kn_vis[idx_t])
                    tri_plane_d.append(float(kd_vis[idx_t]))

        mask = np.zeros((H, W), dtype=bool)
        depth = np.full((H, W), np.nan, dtype=np.float64)
        if not tri_pts_2d:
            return mask, depth

        order = np.argsort(-np.asarray(tri_z_mean, dtype=np.float64))
        tri_id_buf = np.zeros((H, W), dtype=np.int32)
        for rank_idx in order:
            cv2.fillConvexPoly(tri_id_buf, tri_pts_2d[int(rank_idx)], int(rank_idx) + 1)

        ys, xs = np.nonzero(tri_id_buf > 0)
        if len(ys) == 0:
            return mask, depth
        tids = tri_id_buf[ys, xs] - 1
        plane_n_arr = np.asarray(tri_plane_n, dtype=np.float64)[tids]
        plane_d_arr = np.asarray(tri_plane_d, dtype=np.float64)[tids]
        z_mean_arr = np.asarray(tri_z_mean, dtype=np.float64)[tids]
        x_ray = (xs.astype(np.float64) - cx) / fx
        y_ray = (ys.astype(np.float64) - cy) / fy
        denom = plane_n_arr[:, 0] * x_ray + plane_n_arr[:, 1] * y_ray + plane_n_arr[:, 2]
        valid_ray = np.abs(denom) > 1e-6
        z_pix = np.where(valid_ray, plane_d_arr / np.where(valid_ray, denom, 1.0), z_mean_arr)
        z_pix = np.where(z_pix > 0.01, z_pix, z_mean_arr)

        mask[ys, xs] = True
        depth[ys, xs] = z_pix
        return mask, depth


@functools.lru_cache(maxsize=16)
def _cached_universal_model_by_id(robot_model_id: str) -> UniversalPinocchioModel:
    from ...core.embodiment import get_embodiment_spec

    return UniversalPinocchioModel(get_embodiment_spec(robot_model_id))


def get_universal_pinocchio_model(spec_or_id: EmbodimentSpec | str) -> UniversalPinocchioModel:
    """Return an LRU-cached ``UniversalPinocchioModel`` for ``spec_or_id``."""
    if isinstance(spec_or_id, str):
        return _cached_universal_model_by_id(spec_or_id)
    from ...core.embodiment import registered_robot_model_ids, get_embodiment_spec

    if spec_or_id.robot_model_id in registered_robot_model_ids():
        if get_embodiment_spec(spec_or_id.robot_model_id) == spec_or_id:
            return _cached_universal_model_by_id(spec_or_id.robot_model_id)
    return UniversalPinocchioModel(spec_or_id)


__all__ = [
    "LinkMeshPart",
    "UniversalPinocchioModel",
    "get_universal_pinocchio_model",
    "load_urdf_bundle",
]
