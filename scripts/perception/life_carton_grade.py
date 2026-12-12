"""Compare carton estimates with the simulator's answer."""
import argparse
import json
from pathlib import Path

import numpy as np

from dexdemo.perception.known_pose import pose_difference
from scripts.perception.life_carton_predict import half_turn


def grade(capture, source):
    rows = []
    same = [np.eye(4), half_turn(np.load(capture / "shape.npz")["axis_xy"])]
    for row in json.loads((capture / f"predictions-{source}.json").read_text()):
        truth = json.loads((capture / "oracle" / row["name"] / "truth.json").read_text())
        graded = dict(name=row["name"], kind=truth["kind"], pixels=list(truth["pixels"].values()),
                      status=row["status"], reason=row["reason"], views=row.get("views"),
                      inliers=row.get("inliers"), free=row.get("free_space_violation"), coverage=row.get("coverage"),
                      cost=row.get("cost"), rival=row.get("rival_cost"), seconds=row["seconds"])
        pose = row.get("pose") or row.get("rejected_pose")
        if pose and truth["kind"] != "absent":
            actual, pose = np.array(truth["pose"]), np.array(pose)
            metres, degrees = pose_difference(pose, actual, same)
            graded.update(error_mm=round(1000 * metres, 2), error_deg=round(degrees, 2))
        rows.append(graded)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("source", choices=("sam", "oracle"))
    args = parser.parse_args()
    rows = grade(args.capture, args.source)
    (args.capture / f"grade-{args.source}.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['name']:13s} px={r['pixels']} {r['status']:9s} {str(r['reason']):22s} v={r['views']} "
              f"err={r.get('error_mm')}mm/{r.get('error_deg')}deg in={r['inliers']} free={r['free']} "
              f"cov={r['coverage']} cost={r['cost']} rival={r['rival']} {r['seconds']}s")


if __name__ == "__main__":
    main()
