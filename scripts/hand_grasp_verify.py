"""Unchanged wrist gates on searched grasps: nominal, shifted, open hand, release, fresh reintegration."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import GraspCandidate
from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.grasp_validation import WristDrive, finger_id, validate_grasp
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.wa37_release import release
from scripts.hand_grasp_search import CAP_NM, oracle_scene

# Pre-registered: every case must pass, and the open hand must fail.
SHIFTS_M = {"nominal": (0, 0, 0), "x+2mm": (.002, 0, 0), "x-2mm": (-.002, 0, 0),
            "y+2mm": (0, .002, 0), "y-2mm": (0, -.002, 0)}
DRIVE_MARGIN_NM = 3.6     # added after C1 picks failed on grasps that sat at the 4 N·m cap


def reintegrate(scene, hand, c, trace):
    """Replay only the recorded commands in a fresh model and recount loaded digits and support."""
    rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
    m, d = rig.model, rig.data
    m.actuator_forcelimited[rig.drives] = True
    m.actuator_forcerange[rig.drives] = [-CAP_NM, CAP_NM]
    d.qpos[:] = trace["qpos"][0]
    d.ctrl[:] = trace["ctrl"][0]
    mj.mj_forward(m, d)
    hand_geoms, obj = set(rig.hand_geoms), set(rig.object_geoms)
    worst, least, most = 0.0, 9, 0.0
    f = np.zeros(6)
    n = len(trace["qpos"])
    for i in range(1, n):
        d.ctrl[:] = trace["ctrl"][i]
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        worst = max(worst, float(np.max(abs(d.qpos - trace["qpos"][i]))))
        if i < 2200:
            continue
        digits, support = set(), 0.0
        for k, con in enumerate(d.contact):
            pair = set(map(int, con.geom))
            if not pair & obj:
                continue
            mj.mj_contactForce(m, d, k, f)
            if pair & hand_geoms:
                who = finger_id(rig, (pair & hand_geoms).pop())
                if f[0] > 1e-4 and who is not None:
                    digits.add(who)
            else:
                support += f[0]
        least, most = min(least, len(digits)), max(most, support)
    return dict(max_qpos_error=worst, min_hold_digits=least, max_hold_support_N=float(most),
                object_rise_m=float(trace["qpos"][-1][-5] - trace["qpos"][850][-5]))


def verify(job):
    instance, index, raw, output = job
    hand = O6Grasp()
    _, _, scene = oracle_scene(instance.split("-s")[0])
    quat = Rotation.from_rotvec(raw["rotvec"]).as_quat()
    opening, goal = map(np.asarray, (raw["opening"], raw["goal"]))
    closure = FingerClosure((0.0, 1.0), (opening, goal), channels=hand.names)
    cases, hashes = {}, {}
    for name, shift in [*SHIFTS_M.items(), ("open", (0, 0, 0))]:
        c = GraspCandidate(index, tuple(np.add(raw["position"], shift)), tuple(quat), tuple(goal),
                           tuple(hand.expand(goal)), tuple(opening), (), None, 0.0, 0.0, (),
                           tuple(raw["axis"]))
        extra = {}
        close = name != "open"
        try:
            gate, trace = validate_grasp(scene, hand, c, close=close, preload=0.0,
                                         drive=WristDrive(1.0, CAP_NM, 550), closure=closure,
                                         after_hold=(lambda rig: extra.update(release(rig, c))) if close else None)
        except RuntimeError as exc:
            cases[name] = dict(success=False, failures=[str(exc)])
            continue
        row = asdict(gate)
        if close:
            row["release"] = extra["result"]
            row["drive_peak_nm"] = float(abs(trace["drive_force"][1500:]).max())
            row["success"] = bool(gate.success and extra["result"]["success"]
                                  and row["drive_peak_nm"] < DRIVE_MARGIN_NM)
            if gate.success:
                row["reintegration"] = reintegrate(scene, hand, c, trace)
        cases[name] = row
        if name in ("nominal", "open"):
            path = output / f"{instance}-{index:02d}-{name}.npz"
            np.savez_compressed(path, **trace, **extra.get("trace", {}))
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
        if name == "nominal" and not row["success"]:
            break
    ok = (len(cases) == len(SHIFTS_M) + 1 and all(cases[k]["success"] for k in SHIFTS_M)
          and "ObjectSlip" in cases["open"]["failures"]
          and all(cases[k]["reintegration"]["max_qpos_error"] == 0 for k in SHIFTS_M))
    return dict(instance=instance, index=index, ok=bool(ok), tilt_deg=raw["tilt"], mode=raw["mode"],
                search_score=raw["score"], grasp=raw, cases=cases, sha256=hashes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path)
    p.add_argument("instances", nargs="+")
    p.add_argument("--top", type=int, default=16)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = a.library / "verify"
    out.mkdir(exist_ok=True)
    jobs = [(o, i, c, out) for o in a.instances
            for i, c in enumerate(json.loads((a.library / f"{o}.json").read_text())["candidates"][:a.top])]
    with Pool(a.workers) as pool:
        rows = pool.map(verify, jobs, chunksize=1)
    for o in a.instances:
        mine = [r for r in rows if r["instance"] == o]
        (out / f"{o}.json").write_text(json.dumps(dict(
            friction=dict(hand_object=0.8, object_table=1.0), drive_cap_nm=CAP_NM, shifts_m=SHIFTS_M,
            passed=sum(r["ok"] for r in mine), tried=len(mine), candidates=mine), indent=1))
        print(o, "passed", sum(r["ok"] for r in mine), "/", len(mine))
        for r in mine:
            n = r["cases"]["nominal"]
            print("  ", r["index"], r["ok"], r["mode"], round(r["tilt_deg"]),
                  {k: v["success"] for k, v in r["cases"].items()}, n["failures"],
                  n.get("release", {}).get("failures"), "digits", n.get("min_hold_digits"),
                  "slip_mm", round(1000 * n.get("max_slip_m", 0), 2), "depth_mm", round(1000 * n.get("max_penetration_m", 0), 2))


if __name__ == "__main__":
    main()
