"""How often a C1 pick-and-place works from random starts when the believed object pose is wrong.

Planning sees the wrong pose. Contacts, gates and the final judgement always use the true state.
Every trial is fixed by its object, level and seed, so bulky traces are hashed and not kept.
"""
import argparse
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

XY_M, YAW_DEG = 0.03, 20.0          # how far an item may start from its place in the scene


def unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def draw(seed):
    """Start candidates and an error direction. Every error level reuses them, so levels are paired."""
    rng = np.random.default_rng(seed)
    error = unit(rng), unit(rng)
    starts = [(rng.uniform(-XY_M, XY_M, 2), np.deg2rad(rng.uniform(-YAW_DEG, YAW_DEG))) for _ in range(200)]
    return starts, error


def wrong(pose, error, level):
    """A pose off by `level` millimetres and `level` degrees."""
    result = pose.copy()
    result[:3, 3] += error[0] * level / 1000
    result[:3, :3] = Rotation.from_rotvec(error[1] * np.deg2rad(level)).as_matrix() @ pose[:3, :3]
    return result


def touching(session, instance):
    m, d, body = session.model, session.data, session.model.body(instance).id
    names = set()
    for c in d.contact:
        bodies = [int(m.geom_bodyid[g]) if g >= 0 else -1 for g in c.geom]
        if body in bodies and c.dist < 0.002:
            names.update(b for b in bodies if b != body)
    return names


def scatter(session, instance, starts):
    """Move one item to the first start that touches nothing new, then let it settle."""
    m, d = session.model, session.data
    q = m.jnt_qposadr[m.body_jntadr[m.body(instance).id]]
    home, normal = d.qpos[q:q + 7].copy(), touching(session, instance)
    for xy, yaw in starts:
        d.qpos[q:q + 2] = home[:2] + xy
        turn = Rotation.from_euler("z", yaw) * Rotation.from_quat(np.roll(home[3:], -1))
        d.qpos[q + 3:q + 7] = np.roll(turn.as_quat(), 1)
        mj.mj_forward(m, d)
        if touching(session, instance) <= normal:
            for _ in range(500):
                mj.mj_step(m, d)
            mj.mj_forward(m, d)
            return dict(xy_m=xy.tolist(), yaw_rad=float(yaw))
    raise ValueError("NoFreeStart")


def run(job):
    instance, level, seed, output = job
    from dexdemo.simulation.life_c1 import LifeC1
    folder, started = Path(output) / f"{instance}-{level:g}-{seed}", time.monotonic()
    s = LifeC1(folder)
    s.open_hand_control = False
    row = dict(instance=instance, level=level, seed=seed, steps=[], stored=False, failed=None)
    try:
        starts, error = draw(seed)
        row["start"] = scatter(s, instance, starts)
        exact = s.perceive
        s.perceive = lambda: {n: wrong(p, error, level) if n == instance else p for n, p in exact().items()}
        receiver = s.rules["receiver_by_instance"][instance]

        def call(name, **args):
            result = s.call(name, dict(instance=instance, **args))
            data = result.get("data", {})
            trial = (data.get("diagnostics") or {}).get("trial") or {}
            step = dict(skill=name, ok=result["ok"], reason=result.get("reason_code"),
                        phase=trial.get("final_phase"), feedback=(trial.get("feedback") or {}).get("reason"))
            row["steps"].append(step)
            if not result["ok"]:
                row["failed"] = step
            return result["ok"], data.get("reach")

        def reach(skill, **args):
            ok, state = call("CheckReach")
            if ok and state == "move":
                ok, _ = call("MoveBase")
            return ok and call(skill, **args)[0]

        if reach("PickObject"):
            rig, context = s.held[2], s.held[4]
            palm = np.eye(4)
            palm[:3, :3], palm[:3, 3] = s.data.xmat[rig.palm].reshape(3, 3), s.data.xpos[rig.palm]
            off = np.linalg.inv(palm @ np.linalg.inv(context["T_object_palm"])) @ s.true_pose(instance)
            row["held_error"] = dict(
                mm=float(1000 * np.linalg.norm(off[:3, 3])),
                deg=float(np.degrees(Rotation.from_matrix(off[:3, :3]).magnitude())))
            reach("PlaceObject", receiver=receiver)
        row["stored"] = s.measure()["at"][instance] == receiver
    except Exception as exc:                    # one broken trial must not lose the others
        row["failed"] = dict(skill="error", reason=repr(exc))
    row["seconds"] = round(time.monotonic() - started)
    s.close()
    row["traces"] = {}
    for path in folder.rglob("*.npz"):
        row["traces"][path.name] = sha256(path.read_bytes()).hexdigest()
        path.unlink()
    return row


def summary(rows):
    result = {}
    for row in rows:
        cell = result.setdefault(f"{row['instance']} {row['level']:g}", dict(trials=0, picked=0, stored=0, failures={}))
        cell["trials"] += 1
        cell["picked"] += any(s["skill"] == "PickObject" and s["ok"] for s in row["steps"])
        cell["stored"] += row["stored"]
        if row["failed"]:
            name = f"{row['failed']['skill']}: {row['failed']['reason']}"
            cell["failures"][name] = cell["failures"].get(name, 0) + 1
    return dict(sorted(result.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--items", nargs="+", default=["cup_1", "bowl_1"])
    parser.add_argument("--levels", nargs="+", type=float, default=[0, 2, 5, 10], help="mm and degrees of error")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(6)))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    jobs = [(i, v, s, str(args.output)) for v in args.levels for s in args.seeds for i in args.items]
    rows = []
    with get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool, \
            (args.output / "rows.jsonl").open("w") as log:
        for row in pool.imap_unordered(run, jobs, chunksize=1):
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
    text = json.dumps(summary(rows), indent=1, ensure_ascii=False)
    (args.output / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
