"""Prove that a reused (pooled) LIBERO worker resets to exactly the state of a freshly built environment.

Run with the LIBERO simulator interpreter (``libero``/``robosuite``/``mujoco`` importable, ``MUJOCO_GL`` set):

    python scripts/probes/libero_pristine_reset_proof.py --tasks libero_spatial:0 libero_object:3 libero_goal:5

For every task it starts separate processes for: ``fresh`` (new ``LiberoAdapter``), ``noop`` (adapter opened on the
same init state, re-opened without acting), ``reused_same`` / ``reused_other`` (a previous episode on the same / a
different init state moved the arm, closed the jaw and displaced the objects, then ``open_episode`` on the target).
Each process records MuJoCo's full integration state (``mj_getState(mjSTATE_INTEGRATION)``: time, qpos, qvel, act,
ctrl, qacc_warmstart, mocap, userdata, plugin state, applied forces, eq_active) plus robosuite's gripper command and
arm controller goals right after the reset and after every native step of a fixed action sequence driven through the
worker's action API (``execute``) and its raw ``osc_pose_7d`` policy path, and the native step count of each action.
Every variant must be bit-identical to ``fresh``; exit status 1 otherwise. Starts at most ``--jobs`` simulators.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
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
SCENARIOS = {"fresh": None, "noop": "same", "reused_same": "same", "reused_other": "other"}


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


def child(out: str, task: str, seed: int, layout: int, scenario: str) -> None:
    from ni_rua.robot.backends.libero.worker import LiberoAdapter, _parse_args

    run_dir = out + ".run"

    def args(lay: int):
        return _parse_args(["--task", task, "--seed", str(seed), "--layout-id", str(lay), "--run-dir", run_dir,
                            "--camera-resolution", "128"])

    prev = {None: layout, "same": layout, "other": layout + 1}[SCENARIOS[scenario]]
    t0 = time.perf_counter()
    adapter = LiberoAdapter(args(prev))
    build_s = time.perf_counter() - t0
    reset_s = None
    if scenario != "fresh":
        if scenario.startswith("reused"):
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
            adapter.sim.forward()
            for _ in range(15):
                adapter.env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
        t1 = time.perf_counter()
        adapter.open_episode(args(layout))
        reset_s = time.perf_counter() - t1
    start = _state(adapter)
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
    with open(out, "wb") as fh:
        pickle.dump({"start": start, "traj": np.asarray(traj), "counts": counts, "build_s": build_s,
                     "open_episode_s": reset_s}, fh)


def _compare(a: dict, b: dict) -> dict:
    ta, tb = a["traj"], b["traj"]
    n = min(len(ta), len(tb))
    first = next((i for i in range(n) if ta[i].tobytes() != tb[i].tobytes()), None)
    if first is None and len(ta) != len(tb):
        first = n
    same_start = a["start"].tobytes() == b["start"].tobytes()
    return {
        "start_identical": same_start,
        "start_max_abs": float(np.max(np.abs(a["start"] - b["start"]))) if a["start"].shape == b["start"].shape else None,
        "traj_identical": first is None,
        "first_divergent_step": first,
        "steps": [len(ta), len(tb)],
        "native_counts": [[c[2] for c in a["counts"]], [c[2] for c in b["counts"]]],
        "counts_identical": a["counts"] == b["counts"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="+", default=["libero_spatial:0", "libero_object:3", "libero_goal:5", "libero_10:2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--child", nargs=5, metavar=("OUT", "TASK", "SEED", "LAYOUT", "SCENARIO"), help=argparse.SUPPRESS)
    ns = ap.parse_args()
    if ns.child:
        out, task, seed, layout, scenario = ns.child
        child(out, task, int(seed), int(layout), scenario)
        return 0

    out_dir = Path(ns.out_dir or tempfile.mkdtemp(prefix="libero_pristine_reset_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if p)
    jobs = [(task, scen, str(out_dir / f"{task.replace(':', '_')}_{scen}.pkl")) for task in ns.tasks for scen in SCENARIOS]

    def run(job):
        task, scen, out = job
        proc = subprocess.run(
            [sys.executable, __file__, "--child", out, task, str(ns.seed), str(ns.layout), scen],
            env=env, cwd=str(out_dir), capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{task} {scen} failed:\n{proc.stderr[-3000:]}")

    with ThreadPoolExecutor(max_workers=max(1, ns.jobs)) as pool:
        list(pool.map(run, jobs))

    ok = True
    report = {}
    for task in ns.tasks:
        res = {}
        for scen in SCENARIOS:
            with open(out_dir / f"{task.replace(':', '_')}_{scen}.pkl", "rb") as fh:
                res[scen] = pickle.load(fh)
        for scen in ("noop", "reused_same", "reused_other"):
            cmp = _compare(res["fresh"], res[scen])
            cmp["open_episode_s"] = res[scen]["open_episode_s"]
            passed = cmp["start_identical"] and cmp["traj_identical"] and cmp["counts_identical"]
            ok = ok and passed
            report[f"{task} {scen}"] = cmp
            print(f"{'PASS' if passed else 'FAIL'} {task:18s} fresh vs {scen:12s} start_identical={cmp['start_identical']} "
                  f"traj_identical={cmp['traj_identical']} steps={cmp['steps']} first_divergent={cmp['first_divergent_step']} "
                  f"native_counts={cmp['native_counts']} open_episode_s={cmp['open_episode_s']:.3f}", flush=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("ALL BIT-IDENTICAL" if ok else "MISMATCH", f"(details: {out_dir / 'report.json'})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
