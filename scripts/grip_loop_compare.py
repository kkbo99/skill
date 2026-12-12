"""Open loop against the hold controller at the five verify positions, with feedback-fault controls.

Every grasp with a measured grip range is run from start offsets on the range grid at and below its lower
edge (a grip set too light, as an Agent might misjudge it). Open loop keeps that grip; the closed loop may
tighten up to the measured upper edge only. Both are judged by the same rule as hand_grasp_verify (lift-hold
gate, release, drive peak < 3.6 N·m) and by a fresh-model replay of the recorded commands. Sensor faults
(NaN, stale, missing) are injected at lift; the controller must latch FeedbackFault and stop adjusting.
"""
import argparse
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dexdemo.planning.grip_library import load_ranges, search_grasps
from dexdemo.simulation.grasp_validation import HOLD_START
from dexdemo.simulation.grip_hold import (SHIFTS_M, FaultySensor, HoldController, candidate, case_passed,
                                          replay, run_trial, summarize, with_offset)
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.hand_grasp_search import oracle_scene
from scripts.hand_grasp_verify import reintegrate

FAULTS = ("nan", "stale", "missing")
HELD_OUT_M = {"xy+1.4mm": (.0014, .0014, 0), "x+1.4y-1.4mm": (.0014, -.0014, 0),
              "x-1.4y+1.4mm": (-.0014, .0014, 0), "xy-1.4mm": (-.0014, -.0014, 0)}   # not used to revise v1


def job(args):
    instance, grasp_id, raw, start, hi, shift_name, mode, output = args
    hand = O6Grasp()
    _, _, scene = oracle_scene(instance)
    c, closure = candidate(with_offset(raw, start, hand), hand, {**SHIFTS_M, **HELD_OUT_M}[shift_name])
    sensor = FaultySensor(mode, HOLD_START + 300) if mode in FAULTS else None
    if mode == "open_hand":
        result = run_trial(scene, hand, c, closure, close=False)
        return dict(grasp_id=grasp_id, start_nm=start, shift=shift_name, mode=mode,
                    held=False, open_hand_slip="ObjectSlip" in result["gate"].failures,
                    failures=list(result["gate"].failures))
    controller = None if mode == "open" else HoldController(start, hi, **({"sensor": sensor} if sensor else {}))
    result = run_trial(scene, hand, c, closure, controller=controller)
    passed, _ = case_passed(result)
    error = replay(scene, hand, c, result["trace"])
    verify_replay = reintegrate(scene, hand, c, result["trace"])["max_qpos_error"]
    summary = summarize(result, gesture_id=json.dumps(raw.get("gesture")), offset_nm=start,
                        controller=controller, replay_error=error)
    name = f"{grasp_id.split('/')[-1]}-{start:+.2f}-{shift_name}-{mode}.npz"
    path = output / name
    np.savez_compressed(path, **{k: v for k, v in result["trace"].items() if k != "contacts"})
    return dict(grasp_id=grasp_id, start_nm=start, shift=shift_name, mode=mode,
                held=bool(passed and error == 0 and verify_replay in (0, 0.0)),
                replay_error=error, verify_replay_error=verify_replay, summary=summary,
                fault_latched_without_later_adjustment=None if sensor is None else bool(
                    controller.status == "FeedbackFault"
                    and all(e["step"] < sensor.at_step for e in controller.events if "added_nm" in e)),
                trace=name, sha256=sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instance")
    p.add_argument("output", type=Path)
    p.add_argument("--ranges", type=Path, required=True)
    p.add_argument("--reports", type=Path, nargs="+", required=True)
    p.add_argument("--below", type=int, default=2, help="grid steps below the lower edge to start from")
    p.add_argument("--held-out", action="store_true", help="diagonal 1.4 mm offsets instead of the verify five")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = a.output / "npz"
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(a.ranges.read_text())
    ranges, grid = load_ranges(a.ranges), data["grid_nm"]
    known = search_grasps(a.instance, a.reports)
    jobs = []
    for gid, row in sorted(ranges.items()):
        if row["range_nm"] is None or gid not in known:
            continue
        lo, hi = row["range_nm"]
        i = grid.index(lo)
        starts = sorted(set(grid[max(0, i - a.below):i + 1]) | {0.0})
        raw = known[gid][0]
        for start in starts:
            for shift in (HELD_OUT_M if a.held_out else SHIFTS_M):
                jobs += [(a.instance, gid, raw, start, hi, shift, mode, out) for mode in ("open", "closed")]
        if not a.held_out:
            jobs += [(a.instance, gid, raw, lo, hi, "nominal", mode, out) for mode in FAULTS + ("open_hand",)]
    with Pool(a.workers) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    table = {}
    for r in rows:
        if r["mode"] in ("open", "closed"):
            key = f"{r['start_nm']:+.2f}" if r["start_nm"] in grid else "?"
            cell = table.setdefault(r["mode"], {}).setdefault(key, [0, 0])
            cell[0] += r["held"]
            cell[1] += 1
    faults = [r for r in rows if r["mode"] in FAULTS]
    report = dict(instance=a.instance, ranges=str(a.ranges), ranges_sha256=sha256(a.ranges.read_bytes()).hexdigest(),
                  controller=dict((k, getattr(HoldController, k)) for k in
                                  ("PERIOD", "STEP_NM", "WINDOW", "SLIP_TRIGGER_M", "FRICTION_USE", "GUARD_NM",
                                   "STALE_LIMIT", "ACTIVE_FROM")),
                  success_by_start_nm=table,
                  fault_latched=sum(r["fault_latched_without_later_adjustment"] for r in faults),
                  fault_runs=len(faults),
                  open_hand_slipped=sum(r["open_hand_slip"] for r in rows if r["mode"] == "open_hand"),
                  open_hand_runs=sum(r["mode"] == "open_hand" for r in rows),
                  rows=rows)
    path = a.output / f"{a.instance}-loop-compare{'-held-out' if a.held_out else ''}.json"
    path.write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({k: report[k] for k in ("success_by_start_nm", "fault_latched", "fault_runs",
                                              "open_hand_slipped", "open_hand_runs")}, indent=1))


if __name__ == "__main__":
    main()
