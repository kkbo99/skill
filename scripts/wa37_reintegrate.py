"""Reintegrate the three frozen PHY-01 wrist grasps before considering joint execution."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np

from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.ctrl01_benchmark import digest, save, trial
from scripts.v04_grasp_benchmark import fixture
from scripts.v04_phy_v2_benchmark import staged_closure


def run(history, output):
    manifest = json.loads((history / "manifest.json").read_text())
    robot = Path("assets/linker-sim-assets/hands/o6/o6_right.xml")
    if (mujoco.__version__ != manifest["mujoco"] or digest(robot) != manifest["model"]
            or (manifest["seed"], manifest["proposal_budget"], manifest["cap_nm"],
                manifest["preload"], manifest["gain"]) != (0, 24, 4, 0.012, 1)):
        raise ValueError("frozen_profile_mismatch")
    group = {"index": 18, "gain": manifest["gain"], "preload": manifest["preload"]}
    population = next(entry for entry in json.loads((history / "optimized.json").read_text())
                      if entry["mu"] == 0.8)
    expected = {record["candidate"]: record for record in population["runs"]}
    if set(expected) != {21, 23, 17}:
        raise ValueError("archive_mismatch")
    output.mkdir(parents=True, exist_ok=False)
    save(output / "manifest.json", dict(history_manifest=digest(history / "manifest.json"),
         model=digest(robot), mujoco=mujoco.__version__, candidate_ids=[21, 23, 17],
         cases=["nominal", "world_x_plus_2mm", "open_hand"], attempts=9, retries=0))
    scene = replace(fixture("box"), friction=.8, support_friction=1., independent_friction=True)
    xml = ElementTree.fromstring(scene.fixture_xml)
    body = xml.find("worldbody/body[@name='tool']")
    position = np.fromstring(body.get("pos"), sep=" ")
    position[0] += .002
    body.set("pos", " ".join(map(str, position)))
    shifted = replace(scene, fixture_xml=ElementTree.tostring(xml, encoding="unicode"))
    hand = O6Grasp()
    candidates = {candidate.index: candidate for candidate, _, _ in
                  DexterousGraspPlanner().proposals(scene, 24, 0, orientation_search="vertical")}
    reports = []
    for index, archived in expected.items():
        path = history / archived["trace"]
        if digest(path) != archived["sha256"]:
            raise ValueError("trace_hash_mismatch")
        candidate = candidates[index]
        closure, _ = staged_closure(scene, hand, candidate, group["preload"])
        if closure is None or candidate.failures:
            raise ValueError("frozen_candidate_not_reproduced")
        for label, world, close in (("nominal", scene, True), ("world_x_plus_2mm", shifted, True),
                                    ("open_hand", scene, False)):
            row, trace = trial(output, world, hand, candidate, closure, group, "C",
                               f"{index}-{label}", close)
            row["case"] = label
            if label == "nominal":
                with np.load(path, allow_pickle=False) as original:
                    row["arrays_compared"] = len(original.files)
                    row["different_arrays"] = [key for key in sorted(set(original.files) | set(trace))
                        if key not in original or key not in trace or not np.array_equal(trace[key], original[key])]
            reports.append(row)
            save(output / "report.json", reports)
            print(index, label, row["success"], row["failures"], row.get("different_arrays"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.history, args.output)
