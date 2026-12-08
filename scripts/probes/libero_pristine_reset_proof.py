"""Prove that a reused (pooled) LIBERO worker resets to exactly the state of a freshly built environment.

Run with the LIBERO simulator interpreter (``libero``/``robosuite``/``mujoco`` importable, ``MUJOCO_GL`` set):

    python scripts/probes/libero_pristine_reset_proof.py --tasks libero_spatial:0 libero_90:20 --jobs 4

For every task it starts one process per scenario. A scenario is a sequence of previous episodes opened in the same
``LiberoAdapter`` (the first by the constructor, the rest by ``open_episode`` as the pooled daemon does), each optionally
disturbed (arm moved, jaw closed, free objects displaced, every articulated object joint -- stove knob, drawer, door --
driven to its other extreme and stepped), followed by the target episode. Scenarios: ``noop`` / ``reused_same`` /
``reused_other`` (same BDDL, soft reset), ``switch_same_suite`` / ``switch_other_suite`` / ``switch_aba`` (another task
in between: hard reset in a used process), ``after_perturbed`` (previous episode had a perturbation), ``after_resolution``
(previous episode at another camera resolution), ``pert_after_reuse`` / ``pert_after_pert`` (perturbed target after a
reused episode). Targets without a perturbation are compared with ``fresh``, perturbed ones with ``fresh_pert``;
``fresh2`` / ``fresh_pert2`` are independent fresh processes that show the baselines are deterministic (model arrays
that differ between ``fresh`` and ``fresh2`` are excluded for that task and reported).

Each process records MuJoCo's full integration state (``mj_getState(mjSTATE_INTEGRATION)``: time, qpos, qvel, act,
ctrl, qacc_warmstart, mocap, userdata, plugin state, applied forces, eq_active), robosuite's gripper command and arm
controller goals, LIBERO's visualisation-site flags and every numeric array of ``mjModel`` (plus ``opt``/``vis``/
``stat``) right after the reset, the integration state after every native step of a fixed action sequence driven through
the worker's action API (``execute``) and its raw ``osc_pose_7d`` policy path, the model again at the end, and the
native step count of each action. Every variant must be bit-identical to its baseline; exit status 1 otherwise. Starts
at most ``--jobs`` simulators.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

API_SEQ = [  # (kind, offset from the start TCP position rounded to 1 cm, gripper goal)
    ("move", (0.05, 0.03, -0.06), None),
    ("gripper", None, 0.0),
    ("move", (0.0, -0.05, 0.04), 0.6),
    ("gripper", None, 1.0),
    ("move", (-0.04, 0.02, -0.02), None),
]
DISTURB_SEQ = [("move", (0.08, -0.06, -0.12), None), ("gripper", None, 0.0), ("move", (-0.05, 0.08, -0.05), None)]
DEFAULT_TASKS = [
    "libero_spatial:0", "libero_spatial:4", "libero_spatial:7",
    "libero_object:0", "libero_object:3", "libero_object:8",
    "libero_goal:0", "libero_goal:5", "libero_goal:7",
    "libero_10:2", "libero_10:3", "libero_10:9",
    # libero_90: stove (KITCHEN_SCENE3/8), drawers (KITCHEN_SCENE1/4), microwave (KITCHEN_SCENE6/7), living room, study
    "libero_90:20", "libero_90:19", "libero_90:39", "libero_90:6", "libero_90:23", "libero_90:33", "libero_90:35",
    "libero_90:47", "libero_90:65", "libero_90:75", "libero_90:86",
]
SUITE_SIZE = {"libero_90": 90}
OTHER_SUITE_PARTNER = {  # a task from another suite, preferably a stateful scene
    "libero_spatial": "libero_90:20", "libero_object": "libero_10:9", "libero_goal": "libero_90:35",
    "libero_10": "libero_goal:7", "libero_90": "libero_object:3",
}
PERT_A = {
    "robot_init_qpos_delta": [0.05, -0.04, 0.03, 0.04, -0.03, 0.05, -0.04],
    "camera_orbit": {"camera": "agentview", "yaw_deg": 8.0, "pitch_deg": 4.0, "distance_scale": 1.08},
    "lighting": {"ambient_scale": 0.6, "diffuse_scale": 1.4, "pos_delta": [0.2, -0.1, 0.1]},
}
PERT_B = {
    "robot_init_qpos_delta": [-0.06, 0.05, -0.02, -0.05, 0.04, -0.03, 0.06],
    "camera_orbit": {"camera": "agentview", "yaw_deg": -12.0, "pitch_deg": -3.0, "distance_scale": 0.93},
    "lighting": {"ambient_scale": 1.5, "diffuse_scale": 0.5, "pos_delta": [-0.3, 0.2, -0.1]},
}
OTHER_RESOLUTION = 256
SMALL_ARRAY = 65536  # model arrays up to this many elements are stored verbatim (larger ones as a digest only)


def _same_suite_partner(task: str) -> str:
    suite, tid = task.split(":")
    return f"{suite}:{(int(tid) + 1) % SUITE_SIZE.get(suite, 10)}"


def _ep(task, layout, res=128, pert=None, disturb=True):
    return {"task": task, "layout": layout, "res": res, "pert": pert, "disturb": disturb}


# name -> (baseline scenario, builder(task, layout) -> list of previous episodes, target perturbation)
SCENARIOS = {
    "fresh": (None, lambda t, l: [], None),
    "fresh2": ("fresh", lambda t, l: [], None),
    "noop": ("fresh", lambda t, l: [_ep(t, l, disturb=False)], None),
    "reused_same": ("fresh", lambda t, l: [_ep(t, l)], None),
    "reused_other": ("fresh", lambda t, l: [_ep(t, l + 1)], None),
    "switch_same_suite": ("fresh", lambda t, l: [_ep(_same_suite_partner(t), l)], None),
    "switch_other_suite": ("fresh", lambda t, l: [_ep(OTHER_SUITE_PARTNER[t.split(":")[0]], l)], None),
    "switch_aba": ("fresh", lambda t, l: [_ep(t, l), _ep(_same_suite_partner(t), l)], None),
    "after_perturbed": ("fresh", lambda t, l: [_ep(t, l, pert=PERT_A)], None),
    "after_resolution": ("fresh", lambda t, l: [_ep(t, l, res=OTHER_RESOLUTION)], None),
    "fresh_pert": (None, lambda t, l: [], PERT_A),
    "fresh_pert2": ("fresh_pert", lambda t, l: [], PERT_A),
    "pert_after_reuse": ("fresh_pert", lambda t, l: [_ep(t, l)], PERT_A),
    "pert_after_pert": ("fresh_pert", lambda t, l: [_ep(t, l, pert=PERT_B)], PERT_A),
}
CONTROLS = {"fresh2", "fresh_pert2"}


def _state_layout(adapter) -> list[list]:
    import mujoco

    m = adapter.sim.model._model
    layout = []
    for flag in ("TIME", "QPOS", "QVEL", "ACT", "WARMSTART", "CTRL", "QFRC_APPLIED", "XFRC_APPLIED", "EQ_ACTIVE",
                 "MOCAP_POS", "MOCAP_QUAT", "USERDATA", "PLUGIN"):
        size = mujoco.mj_stateSize(m, getattr(mujoco.mjtState, f"mjSTATE_{flag}"))
        if size:
            layout.append([flag.lower(), int(size)])
    assert sum(s for _, s in layout) == mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION)
    ctrl = adapter.robot.controller
    layout.append(["gripper_current_action", int(np.size(adapter.robot.gripper.current_action))])
    layout.append(["jaw_goal", 1])
    for name in ("goal_pos", "goal_ori", "initial_joint"):
        if getattr(ctrl, name, None) is not None:
            layout.append([f"controller.{name}", int(np.size(getattr(ctrl, name)))])
    return layout


def _state(adapter) -> np.ndarray:
    import mujoco

    m, d = adapter.sim.model._model, adapter.sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    buf = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, buf, spec)
    ctrl = adapter.robot.controller
    extra = [np.ravel(adapter.robot.gripper.current_action), [float(adapter.jaw_goal)]]
    for name in ("goal_pos", "goal_ori", "initial_joint"):
        if getattr(ctrl, name, None) is not None:
            extra.append(np.ravel(np.asarray(getattr(ctrl, name), dtype=np.float64)))
    return np.concatenate([buf, *[np.asarray(e, dtype=np.float64) for e in extra]])


def _walk_struct(obj, prefix: str, out: dict, depth: int = 0) -> None:
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            val = getattr(obj, name)
        except Exception:
            continue
        key = f"{prefix}.{name}"
        if isinstance(val, np.ndarray):
            out[key] = val
        elif isinstance(val, (bool, int, float, np.integer, np.floating)):
            out[key] = np.asarray([val])
        elif depth < 2 and not callable(val) and type(val).__module__.startswith("mujoco"):
            _walk_struct(val, key, out, depth + 1)


def _model_arrays(adapter) -> dict[str, np.ndarray]:
    """Every numeric array (and size scalar) of ``mjModel`` plus its ``opt``/``vis``/``stat`` structs."""
    m = adapter.sim.model._model
    out: dict[str, np.ndarray] = {}
    for name in dir(m):
        if name.startswith("_"):
            continue
        try:
            val = getattr(m, name)
        except Exception:
            continue
        if isinstance(val, np.ndarray):
            out[name] = val
        elif isinstance(val, bytes):
            out[name] = np.frombuffer(val, dtype=np.uint8)
        elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
            out[name] = np.asarray([val])
    for sname in ("opt", "vis", "stat"):
        _walk_struct(getattr(m, sname), sname, out)
    return out


def _model_record(adapter, keep_small: bool) -> dict:
    rec = {}
    for name, arr in _model_arrays(adapter).items():
        a = np.ascontiguousarray(arr)
        entry = {"dtype": str(a.dtype), "shape": list(a.shape), "sha256": hashlib.sha256(a.tobytes()).hexdigest()}
        if keep_small and a.size <= SMALL_ARRAY:
            entry["value"] = a.copy()
        rec[name] = entry
    return rec


def _object_names(adapter) -> dict[str, list[str]]:
    import mujoco

    m = adapter.sim.model._model
    names = {}
    for prefix, obj, count in (("body", mujoco.mjtObj.mjOBJ_BODY, m.nbody), ("geom", mujoco.mjtObj.mjOBJ_GEOM, m.ngeom),
                               ("site", mujoco.mjtObj.mjOBJ_SITE, m.nsite), ("cam", mujoco.mjtObj.mjOBJ_CAMERA, m.ncam),
                               ("light", mujoco.mjtObj.mjOBJ_LIGHT, m.nlight), ("jnt", mujoco.mjtObj.mjOBJ_JOINT, m.njnt),
                               ("mat", mujoco.mjtObj.mjOBJ_MATERIAL, m.nmat),
                               ("actuator", mujoco.mjtObj.mjOBJ_ACTUATOR, m.nu)):
        names[prefix] = [mujoco.mj_id2name(m, obj, i) or f"#{i}" for i in range(count)]
    qpos_names, dof_names = [""] * m.nq, [""] * m.nv
    nq_of = {0: 7, 1: 4, 2: 1, 3: 1}
    nv_of = {0: 6, 1: 3, 2: 1, 3: 1}
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        for k in range(nq_of[t]):
            qpos_names[int(m.jnt_qposadr[j]) + k] = f"{names['jnt'][j]}[{k}]"
        for k in range(nv_of[t]):
            dof_names[int(m.jnt_dofadr[j]) + k] = f"{names['jnt'][j]}[{k}]"
    names["qpos"], names["dof"] = qpos_names, dof_names
    return names


def _vis_flags(adapter) -> dict[str, list]:
    """LIBERO's Python-side visualisation flags (e.g. the stove burner) that ``set_visualization`` writes into
    ``model.site_rgba`` on every step, with the site's current alpha."""
    env = adapter.env.env
    m = adapter.sim.model
    out = {}
    for oname in getattr(env, "visualization_sites_list", None) or []:
        try:
            props = env.get_object(oname).object_properties.get("vis_site_names", {})
        except Exception:
            continue
        for key, (site, visible) in props.items():
            try:
                alpha = float(m.site_rgba[m.site_name2id(site)][3])
            except Exception:
                alpha = None
            out[f"{oname}.{key}"] = [site, bool(visible), alpha]
    return out


def _run_api(adapter, seq, tag) -> list[list]:
    from ni_rua.robot.backends.libero import contract

    caps = adapter.capabilities()
    arm = adapter.robot_state()["arms"]["arm0"]
    base = np.round(np.asarray(arm["ee_pose"]["position_m"], dtype=np.float64), 2)
    quat = list(arm["ee_pose"]["quaternion_xyzw"])
    ident = {"run_id": "proof", "episode_id": tag, "env_instance_id": "i", "env_generation": 1}
    counts = []
    for i, (kind, offset, grip) in enumerate(seq):
        args = {"arm": "arm0", "action_id": f"{tag}_{i}", "observation_id": f"o_{tag}_{i}"}
        if kind == "move":
            args.update(position_m=[float(v) for v in base + np.asarray(offset)], quaternion_xyzw=quat)
            if grip is not None:
                args["gripper_goal_normalized"] = grip
        else:
            args["goal_normalized"] = grip
        before = adapter.native_actions_dispatched
        receipt = adapter.execute(contract.compile_action(kind, args, ident, caps))
        counts.append([kind, receipt.get("status"), int(adapter.native_actions_dispatched - before)])
    return counts


def _disturb(adapter) -> dict:
    """Leave the episode far from its initial state: arm moved, jaw closed, free objects displaced and every
    articulated object joint (stove knob, drawer, microwave door, ...) driven to its other extreme and stepped."""
    import mujoco

    _run_api(adapter, DISTURB_SEQ, "disturb")
    for _ in range(60):
        adapter.env.step(np.array([0.3, 0.0, -0.3, 0.0, 0.0, 0.0, -1.0]))
    m, d = adapter.sim.model._model, adapter.sim.data
    rng = np.random.RandomState(7)
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == 0:
            a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            d.qpos[a:a + 2] += rng.uniform(-0.04, 0.04, 2)
            d.qpos[a + 2] += 0.02
            d.qvel[v:v + 6] = rng.uniform(-0.2, 0.2, 6)
    moved = []
    for j in range(m.njnt):
        jtype = int(m.jnt_type[j])
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"#{j}"
        if jtype not in (2, 3) or name.startswith(("robot0_", "gripper0_")):
            continue
        a, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        cur = float(d.qpos[a])
        if bool(m.jnt_limited[j]):
            lo, hi = (float(x) for x in m.jnt_range[j])
            target = hi if abs(hi - cur) >= abs(cur - lo) else lo
        else:
            target = cur + (1.0 if jtype == 3 else 0.1)
        d.qpos[a] = target
        d.qvel[v] = 0.0
        moved.append([name, cur, target, a])
    vis_before = _vis_flags(adapter)
    adapter.sim.forward()
    for _ in range(15):
        adapter.env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    for row in moved:
        row[3] = float(d.qpos[row[3]])  # [joint, qpos before, qpos set, qpos after stepping]
    return {"articulated": moved, "vis_before": vis_before, "vis_after": _vis_flags(adapter)}


def child(out: str, spec: dict) -> None:
    from ni_rua.robot.backends.libero.worker import LiberoAdapter, _parse_args

    run_dir = out + ".run"

    def args(ep: dict):
        argv = ["--task", ep["task"], "--seed", str(spec["seed"]), "--layout-id", str(ep["layout"]), "--run-dir",
                run_dir, "--camera-resolution", str(ep["res"])]
        if ep.get("pert"):
            argv += ["--perturbation-json", json.dumps(ep["pert"])]
        return _parse_args(argv)

    episodes = list(spec["prev"]) + [dict(spec["target"], disturb=False)]
    t0 = time.perf_counter()
    adapter = LiberoAdapter(args(episodes[0]))
    build_s = time.perf_counter() - t0
    reset_s = None
    prev_info = []
    for i, ep in enumerate(episodes):
        if i > 0:
            t1 = time.perf_counter()
            adapter.open_episode(args(ep))
            reset_s = time.perf_counter() - t1
        if i < len(episodes) - 1:
            info = {"task": ep["task"], "layout": ep["layout"], "res": ep["res"], "pert": bool(ep.get("pert"))}
            if ep["disturb"]:
                info.update(_disturb(adapter))
            prev_info.append(info)
    start = _state(adapter)
    layout = _state_layout(adapter)
    model_start = _model_record(adapter, keep_small=True)
    vis_start = _vis_flags(adapter)
    names = _object_names(adapter)
    traj: list[np.ndarray] = []
    step = adapter.env.step

    def recording_step(action):
        res = step(action)
        traj.append(_state(adapter))
        return res

    adapter.env.step = recording_step
    counts = _run_api(adapter, API_SEQ, "proof")
    rng = np.random.RandomState(1234)
    raw = np.concatenate([rng.uniform(-0.6, 0.6, (240, 6)), np.sign(rng.uniform(-1, 1, (240, 1)))], axis=1)
    adapter.step_raw_policy_chunk(raw)
    model_end = _model_record(adapter, keep_small=False)
    with open(out, "wb") as fh:
        pickle.dump({"start": start, "traj": np.asarray(traj), "counts": counts, "build_s": build_s,
                     "open_episode_s": reset_s, "layout": layout, "model_start": model_start, "model_end": model_end,
                     "vis_start": vis_start, "names": names, "prev": prev_info, "vis_end": _vis_flags(adapter)}, fh)


def _leaf_diffs(layout, names, a: np.ndarray, b: np.ndarray, top: int = 4) -> list[dict]:
    diffs, off = [], 0
    for leaf, size in layout:
        x, y = a[off:off + size], b[off:off + size]
        off += size
        if x.tobytes() == y.tobytes():
            continue
        dev = np.abs(x - y)
        entry = {"leaf": leaf, "max_abs": float(np.max(dev)), "n_diff": int(np.count_nonzero(x != y))}
        label = names.get("qpos") if leaf == "qpos" else names.get("dof") if leaf in ("qvel", "warmstart",
                                                                                    "qfrc_applied") else None
        if label is not None and len(label) == size:
            worst = np.argsort(-dev)[:top]
            entry["worst"] = [[label[i], float(dev[i])] for i in worst if dev[i] > 0 or x[i] != y[i]]
        diffs.append(entry)
    return diffs


def _row_names(array_name: str, names: dict) -> list[str] | None:
    for prefix in ("body", "geom", "site", "cam", "light", "jnt", "mat", "actuator"):
        if array_name.startswith(prefix + "_"):
            return names.get(prefix)
    return None


def _model_diffs(ma: dict, mb: dict, names: dict, exclude: set[str]) -> list[dict]:
    diffs = []
    for name in sorted(set(ma) | set(mb)):
        if name in exclude:
            continue
        ea, eb = ma.get(name), mb.get(name)
        if ea is None or eb is None:
            diffs.append({"array": name, "missing_in": "baseline" if ea is None else "variant"})
            continue
        if ea["sha256"] == eb["sha256"] and ea["shape"] == eb["shape"] and ea["dtype"] == eb["dtype"]:
            continue
        entry = {"array": name, "shape": [ea["shape"], eb["shape"]]}
        va, vb = ea.get("value"), eb.get("value")
        if va is not None and vb is not None and va.shape == vb.shape and va.dtype.kind in "fiub":
            dev = np.abs(va.astype(np.float64) - vb.astype(np.float64))
            entry["max_abs"] = float(np.max(dev)) if dev.size else 0.0
            entry["n_diff"] = int(np.count_nonzero(va != vb))
            rows = _row_names(name, names)
            if rows is not None and va.ndim >= 1 and va.shape[0] == len(rows):
                bad = np.nonzero((va != vb).reshape(va.shape[0], -1).any(axis=1))[0]
                entry["rows"] = [rows[i] for i in bad[:6]]
        diffs.append(entry)
    return diffs


def _compare(a: dict, b: dict, exclude: set[str]) -> dict:
    ta, tb = a["traj"], b["traj"]
    n = min(len(ta), len(tb))
    first = next((i for i in range(n) if ta[i].tobytes() != tb[i].tobytes()), None)
    if first is None and len(ta) != len(tb):
        first = n
    same_shape = a["start"].shape == b["start"].shape
    start_diff = _leaf_diffs(a["layout"], a["names"], a["start"], b["start"]) if same_shape else ["shape"]
    traj_diff = (_leaf_diffs(a["layout"], a["names"], ta[first], tb[first])
                 if first is not None and first < n else [])
    model_start = _model_diffs(a["model_start"], b["model_start"], a["names"], exclude)
    model_end = _model_diffs(a["model_end"], b["model_end"], a["names"], exclude)
    return {
        "start_identical": not start_diff,
        "start_max_abs": float(np.max(np.abs(a["start"] - b["start"]))) if same_shape else None,
        "start_diff": start_diff,
        "model_identical": not model_start,
        "model_diff": model_start,
        "model_end_identical": not model_end,
        "model_end_diff": [d["array"] for d in model_end],
        "vis_identical": a["vis_start"] == b["vis_start"],
        "vis": [a["vis_start"], b["vis_start"]] if a["vis_start"] != b["vis_start"] else None,
        "traj_identical": first is None,
        "first_divergent_step": first,
        "first_divergent_diff": traj_diff,
        "steps": [len(ta), len(tb)],
        "native_counts": [[c[2] for c in a["counts"]], [c[2] for c in b["counts"]]],
        "counts_identical": a["counts"] == b["counts"],
    }


def _fmt_diff(cmp: dict) -> str:
    parts = []
    for d in cmp["start_diff"]:
        if isinstance(d, dict):
            parts.append(f"data.{d['leaf']} max_abs={d['max_abs']:.3g} n={d['n_diff']}"
                         + (f" worst={d['worst'][:2]}" if d.get("worst") else ""))
    for d in cmp["model_diff"]:
        parts.append(f"model.{d['array']} max_abs={d.get('max_abs', '?')} n={d.get('n_diff', '?')}"
                     + (f" rows={d['rows']}" if d.get("rows") else ""))
    if cmp["model_end_diff"]:
        parts.append(f"model_end={cmp['model_end_diff']}")
    if not cmp["vis_identical"]:
        parts.append(f"vis_flags baseline={cmp['vis'][0]} variant={cmp['vis'][1]}")
    if cmp["first_divergent_step"] is not None:
        parts.append(f"first divergent native step {cmp['first_divergent_step']}: "
                     + ", ".join(f"{d['leaf']}({d['max_abs']:.3g})" for d in cmp["first_divergent_diff"]))
    return "; ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--child", nargs=2, metavar=("OUT", "SPEC_JSON"), help=argparse.SUPPRESS)
    ns = ap.parse_args()
    if ns.child:
        child(ns.child[0], json.loads(ns.child[1]))
        return 0

    t_wall = time.perf_counter()
    out_dir = Path(ns.out_dir or tempfile.mkdtemp(prefix="libero_pristine_reset_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p)
    scens = list(dict.fromkeys(
        [b for s in ns.scenarios for b in (SCENARIOS[s][0],) if b] + list(ns.scenarios)))
    scens = [s for s in SCENARIOS if s in scens]

    def pkl(task, scen):
        return out_dir / f"{task.replace(':', '_')}_{scen}.pkl"

    jobs = []
    for task in ns.tasks:
        for scen in scens:
            _, build, pert = SCENARIOS[scen]
            spec = {"seed": ns.seed, "prev": build(task, ns.layout), "target": _ep(task, ns.layout, pert=pert)}
            jobs.append((task, scen, str(pkl(task, scen)), spec))
    errors: dict[tuple[str, str], str] = {}

    def run(job):
        task, scen, out, spec = job
        proc = subprocess.run([sys.executable, __file__, "--child", out, json.dumps(spec)],
                              env=env, cwd=str(out_dir), capture_output=True, text=True)
        if proc.returncode != 0 or not Path(out).exists():
            errors[(task, scen)] = proc.stderr[-3000:]

    with ThreadPoolExecutor(max_workers=max(1, ns.jobs)) as pool:
        list(pool.map(run, jobs))

    ok = True
    report = {}
    for task in ns.tasks:
        res = {}
        for scen in scens:
            if (task, scen) not in errors:
                with open(pkl(task, scen), "rb") as fh:
                    res[scen] = pickle.load(fh)
        exclude: set[str] = set()
        if "fresh" in res and "fresh2" in res:  # model arrays that are not reproducible across fresh processes
            exclude = {d["array"] for d in _model_diffs(res["fresh"]["model_start"], res["fresh2"]["model_start"],
                                                        res["fresh"]["names"], set())}
            exclude |= {d["array"] for d in _model_diffs(res["fresh"]["model_end"], res["fresh2"]["model_end"],
                                                         res["fresh"]["names"], set())}
            if exclude:
                print(f"NOTE {task:16s} model arrays differ between two fresh processes, excluded: {sorted(exclude)}")
        report[f"{task} excluded_model_arrays"] = sorted(exclude)
        for scen in ns.scenarios:
            base = SCENARIOS[scen][0]
            if base is None:
                continue
            key = f"{task} {scen}"
            if (task, scen) in errors or (task, base) in errors:
                ok = False
                err = errors.get((task, scen)) or errors.get((task, base))
                report[key] = {"error": err}
                print(f"FAIL {task:16s} {base} vs {scen:18s} ERROR child failed:\n{err}", flush=True)
                continue
            cmp = _compare(res[base], res[scen], exclude)
            cmp["open_episode_s"] = res[scen]["open_episode_s"]
            cmp["prev"] = res[scen]["prev"]
            passed = (cmp["start_identical"] and cmp["model_identical"] and cmp["model_end_identical"]
                      and cmp["vis_identical"] and cmp["traj_identical"] and cmp["counts_identical"])
            ok = ok and passed
            report[key] = cmp
            reset_s = cmp["open_episode_s"]
            print(f"{'PASS' if passed else 'FAIL'} {task:16s} {base} vs {scen:18s} start={cmp['start_identical']} "
                  f"model={cmp['model_identical']} model_end={cmp['model_end_identical']} vis={cmp['vis_identical']} "
                  f"traj={cmp['traj_identical']} steps={cmp['steps']} first_divergent={cmp['first_divergent_step']} "
                  f"native_counts_equal={cmp['counts_identical']} "
                  f"open_episode_s={'-' if reset_s is None else f'{reset_s:.3f}'}", flush=True)
            if not passed:
                print(f"     {task} {scen}: {_fmt_diff(cmp)} native_counts={cmp['native_counts']}", flush=True)
        if "reused_same" in res:
            moved = [r for r in res["reused_same"]["prev"][0].get("articulated", [])]
            vis = res["reused_same"]["prev"][0].get("vis_after", {})
            print(f"INFO {task:16s} disturbance moved {len(moved)} articulated joints "
                  f"{[(r[0], round(r[1], 3), round(r[3], 3)) for r in moved][:6]} vis_after={vis}", flush=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"wall_s={time.perf_counter() - t_wall:.0f} processes={len(jobs)}")
    print("ALL BIT-IDENTICAL" if ok else "MISMATCH", f"(details: {out_dir / 'report.json'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
