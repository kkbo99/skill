"""Publish strictly verified hand grasps to the grasp library that LifeC1 reads, and validate them there."""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning import wa37_grasp as lib
from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import GraspCandidate
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.hand_grasp_search import oracle_scene

BACKEND = "o6_physics_search"


def row_of(instance, raw):
    asset, pose, scene = oracle_scene(instance)
    hand = O6Grasp()
    opening, goal = map(np.asarray, (raw["opening"], raw["goal"]))
    c = GraspCandidate(0, tuple(raw["position"]), tuple(Rotation.from_rotvec(raw["rotvec"]).as_quat()),
                       tuple(goal), tuple(hand.expand(goal)), tuple(opening), (), None, 0.0,
                       -float(raw["score"]), (), tuple(raw["axis"]))
    return lib.source_record(
        c, grasp_id=f"{BACKEND}/{instance}/{lib.digest(raw)[:16]}", scene=scene, hand=hand, asset=asset,
        region=asset["region"], revision=f"{lib.DISH_PROFILE}/{instance}/physics-search",
        profile=lib.DISH_PROFILE, object_pose=pose, backend=BACKEND,
        version=lib.file_hash(Path(__file__).with_name("hand_grasp_search.py")), seed=0,
        evidence={"search_candidate": lib.digest(raw)}, preload=0.0,
        closure=FingerClosure((0.0, 1.0), (opening, goal), channels=hand.names))


def turned(raw, degrees):
    """The same grasp turned about the upright axis of a round object. It is validated again."""
    r = Rotation.from_euler("z", degrees, degrees=True)
    return dict(raw, position=r.apply(raw["position"]).tolist(), axis=r.apply(raw["axis"]).tolist(),
                rotvec=(r * Rotation.from_rotvec(raw["rotvec"])).as_rotvec().tolist())


def validate(row):
    report = lib.validate_grasp(grasp_id=row["grasp_id"], scene_ref=row["scene_revision"],
                                physical_profile=lib.DISH_PROFILE, seed=0)
    return row["grasp_id"], report.get("ok"), report.get("reason_code"), report.get("detail")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("verified", type=Path, nargs="+", help="reports from hand_grasp_verify")
    p.add_argument("--turns", type=int, default=1, help="copies about the upright axis, round objects only")
    p.add_argument("--keep", type=int, default=99, help="verified grasps used from each report")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    rows = []
    for path in a.verified:
        passed = [r for r in json.loads(path.read_text())["candidates"] if r["ok"]][:a.keep]
        rows += [row_of(r["instance"].split("-s")[0], turned(r["grasp"], 360 * k / a.turns) if k else r["grasp"])
                 for r in passed for k in range(a.turns)]
    lib.store_records(rows)
    with Pool(a.workers) as pool:
        for result in pool.imap_unordered(validate, rows):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
