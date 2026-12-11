"""Bounded R7 opposition probes for C1 bowl, plate and spoon."""
import argparse
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.wa37_grasp import index_data, store_records, validate_grasp, wrist_inputs
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from scripts.wa37_astra_grounding import write
from scripts.wa37_cup_wall import fit
from scripts.wa37_wrist_audit import audit

# Two shallow contacts per dish. Tilt the second seed to improve distal/table clearance.
PATCHES = {
    "bowl_1": ("bowl_1_wall_12", ((.003, 0), (.006, 25))),
    "plate_1": ("plate_1_wall_15", ((.002, 0), (.004, 25))),
    "spoon_1": ("spoon_1_handle", ((.008, 0), (.016, 25))),
}


def table_gap(row):
    scene, hand, c, closure, _ = wrist_inputs(row)
    rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
    paths = [(c.opening, h) for h in np.linspace(APPROACH, 0., 22)]
    paths.extend((closure.at(t), 0.) for t in np.linspace(0., 1., 12))
    gap = .25
    for controls, h in paths:
        rig.initialize_hand(controls, h)
        for g in rig.hand_geoms:
            for support in rig.support_geoms:
                gap = min(gap, mj.mj_geomDistance(rig.model, rig.data, g, support, .25, None))
    return gap


def run(index, output, obj):
    records = json.loads(index.read_text())["entries"]
    parent = next(records[k]["record"] for k in sorted(records) if records[k]["record"]["asset_id"] == obj)
    patch, seeds = PATCHES[obj]
    destination = output / obj
    destination.mkdir(parents=True, exist_ok=False)
    os.environ["WA37_GRASP_RUNS"] = str(destination / "library")
    rows = []
    for slot, (depth, tilt) in enumerate(seeds):
        row = fit(parent, depth, tilt, patch_name=patch, handle=obj == "spoon_1")
        gap = table_gap(row)
        screen = row["contact_precheck"]
        if gap < -1e-5:
            screen["ok"] = False
            screen["failures"].append("TableInterference")
        row["geometric_failures"] = screen["failures"]
        row["local_fit"]["min_hand_table_gap_m"] = gap
        store_records([row])
        write(destination / f"candidate-{slot}.json", row)
        # Both rejected candidates may run as wrist-only diagnostics. Never promote on physical gate alone.
        trial = validate_grasp(grasp_id=row["grasp_id"], scene_ref=row["scene_revision"],
                               physical_profile=row["physics_profile"], seed=0)
        accepted = False
        if screen["ok"] and trial["ok"]:
            replay = audit(row, destination / "library" / trial["run_id"], destination / f"audit-{slot}",
                           validation=index_data()["entries"][row["grasp_id"]]["validation"])
            accepted = replay["accepted_wrist"]
        rows.append(dict(slot=slot, geometric=screen["ok"], geometric_failures=screen["failures"],
                         local_fit=row["local_fit"], physical=trial, verified_wrist=accepted))
        write(destination / "results.json", rows)
        print(obj, slot, screen["failures"], trial["reason_code"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("object", choices=PATCHES)
    args = parser.parse_args()
    run(args.index.resolve(), args.output.resolve(), args.object)
