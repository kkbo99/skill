"""Measure the grip range of every library grasp with the unchanged hand_grasp_verify gates.

For each wrist-validated grasp of an object (looked up as pick_place does) and each grip offset on a
pre-registered grid, the final grip aims past the validated one by what gives that drive torque when the
finger is blocked. ``scripts.hand_grasp_verify.verify`` then runs the five positions, the open-hand control,
the release and the fresh-model replay, with the 3.6 N·m drive margin. The range of a grasp is the longest
run of consecutive grid offsets that pass, and it must contain 0, the validated grip. Nothing is estimated.
"""
import argparse
from hashlib import sha256
import json
from multiprocessing import Pool
from pathlib import Path

from dexdemo.planning.grip_library import library_entries, search_grasps
from dexdemo.simulation.grip_hold import with_offset
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.hand_grasp_verify import DRIVE_MARGIN_NM, SHIFTS_M, verify
from scripts.hand_grasp_search import CAP_NM

GRID_NM = (-2.0, -1.5, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)   # pre-registered before any scan


def job(args):
    instance, number, grasp_id, raw, offset, output = args
    row = verify((instance, number, with_offset(raw, offset, O6Grasp()), output))
    return grasp_id, offset, row


def passing_run(results):
    """Longest run of consecutive grid offsets that pass and that contains 0, or None."""
    ok = [results[o]["ok"] for o in GRID_NM]
    zero = GRID_NM.index(0.0)
    if not ok[zero]:
        return None
    lo = hi = zero
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(GRID_NM) - 1 and ok[hi + 1]:
        hi += 1
    return [GRID_NM[lo], GRID_NM[hi]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instance")
    p.add_argument("output", type=Path)
    p.add_argument("--reports", type=Path, nargs="+", required=True, help="hand_grasp_verify reports")
    p.add_argument("--per-gesture", type=int, default=0, help="scan only this many grasps of each gesture")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    out = a.output / "npz"
    out.mkdir(parents=True, exist_ok=True)
    entries, rejected = library_entries(a.instance)
    known = search_grasps(a.instance, a.reports)
    chosen, count = [], {}
    for entry in entries:
        if entry["grasp_id"] not in known:
            continue
        raw = known[entry["grasp_id"]][0]
        key = json.dumps(raw.get("gesture"))
        if a.per_gesture and count.get(key, 0) >= a.per_gesture:
            continue
        count[key] = count.get(key, 0) + 1
        chosen.append((entry["grasp_id"], raw))
    jobs = [(a.instance, 100 * i + j, gid, raw, o, out)
            for i, (gid, raw) in enumerate(chosen) for j, o in enumerate(GRID_NM)]
    with Pool(a.workers) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    grasps = []
    for gid, raw in chosen:
        results = {o: r for g, o, r in rows if g == gid}
        grasps.append(dict(
            grasp_id=gid, gesture=raw.get("gesture"), range_nm=passing_run(results),
            offsets={str(o): dict(ok=r["ok"], cases={k: dict(success=v["success"], failures=v.get("failures"),
                                                              release=(v.get("release") or {}).get("failures"),
                                                              drive_peak_nm=v.get("drive_peak_nm"),
                                                              max_slip_m=v.get("max_slip_m"),
                                                              replay_error=(v.get("reintegration") or {}).get("max_qpos_error"))
                                                     for k, v in r["cases"].items()},
                                  sha256=r["sha256"]) for o, r in sorted(results.items())}))
        print(gid, raw.get("gesture"), "range_nm", grasps[-1]["range_nm"],
              [int(results[o]["ok"]) for o in GRID_NM], flush=True)
    report = dict(instance=a.instance, gates="hand_grasp_verify", drive_cap_nm=CAP_NM,
                  drive_margin_nm=DRIVE_MARGIN_NM, shifts_m=SHIFTS_M, friction=dict(hand_object=0.8, object_table=1.0),
                  grid_nm=list(GRID_NM), reports={str(p): sha256(p.read_bytes()).hexdigest() for p in a.reports},
                  library_rejected=rejected, grasps=grasps)
    path = a.output / f"{a.instance}-grip-ranges.json"
    path.write_text(json.dumps(report, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
