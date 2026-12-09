"""Execute the committed B0 matrix without editing its thresholds or budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
import json
import platform
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.simulation.grasp_scene import GraspScene, numbers
from dexdemo.simulation.grasp_validation import validate_grasp

MANIFEST = Path("config/simulation/v04_b0.json")


def fixture(case):
    roll, pitch, yaw = np.deg2rad(case.get("rpy_deg", [90, 0, 0] if case["shape"] in
                                         ("capsule", "cylinder") else [0, 0, 0]))
    quat = np.empty(4)
    mj.mju_euler2Quat(quat, np.array([roll, pitch, yaw]), "XYZ")
    scene = GraspScene.primitive(case["shape"], case["size"], mass=case.get("mass", .05),
                                friction=case.get("friction", .8), xy=case.get("xy", (0., 0.)),
                                xyzw=np.roll(quat, -1), support_height=case.get("support_height", .06))
    if case.get("tilted_support"):
        root = ET.fromstring(scene.fixture_xml)
        world = root.find("worldbody")
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, quat)
        up = rotation.reshape(3, 3)[:, 2]
        center = np.array([0., 0., .065])
        ET.SubElement(world, "geom", name="tilted_support", type="box", size=".036 .031 .008",
                      pos=numbers(center-up*.008), quat=numbers(quat), friction="1 .005 .0001")
        world.find("body[@name='tool']").set("pos", numbers(center+up*(case["size"][2]+.0003)))
        scene = replace(scene, fixture_xml=ET.tostring(root, encoding="unicode"))
    if case.get("explicit_pair_friction"):
        root = ET.fromstring(scene.fixture_xml)
        for geom in root.findall("worldbody/body[@name='tool']/geom"):
            geom.set("priority", "1")
            geom.set("condim", "4")
        scene = replace(scene, fixture_xml=ET.tostring(root, encoding="unicode"))
    return scene


def run(case, mode, manifest, output):
    planner = DexterousGraspPlanner()
    scene = fixture(case)
    start = perf_counter()
    candidates = planner.plan(scene, manifest["candidate_budget"], manifest["seed"],
                              orientation_search=mode)
    elapsed = perf_counter() - start
    directory = output / mode / case["id"]
    directory.mkdir(parents=True)
    feasible = [c for c in candidates if not c.failures]
    trials = []
    for preload in manifest["preloads_rad"]:
        for candidate in feasible:
            result, trace = validate_grasp(scene, planner.hand, candidate, preload=preload)
            file = directory / f"{len(trials):02}.npz"
            np.savez_compressed(file, **trace)
            trials.append(dict(candidate=candidate.index, preload_rad=preload, **asdict(result),
                               trace=str(file.relative_to(output)), sha256=sha256(file.read_bytes()).hexdigest()))
            if result.success or len(trials) == manifest["rollout_budget"]:
                break
        if trials and (trials[-1]["success"] or len(trials) == manifest["rollout_budget"]):
            break
    return dict(case=case, mode=mode, scene_xml=scene.fixture_xml, plan_seconds=elapsed,
                candidates=[asdict(c) for c in candidates], static_passes=len(feasible), attempts=trials,
                first_success=bool(trials and trials[0]["success"]),
                final_success=any(t["success"] for t in trials),
                no_rollout_reason=("NoFeasibleGrasp" if not feasible else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run, case, mode, manifest, args.output)
                for mode in manifest["modes"] for case in manifest["cases"]]
        rows = [job.result() for job in jobs]
    report = dict(manifest_path=str(args.manifest), manifest_sha256=sha256(raw).hexdigest(), manifest=manifest, mujoco=mj.__version__,
                  numpy=np.__version__, platform=platform.platform(), rows=rows)
    (args.output/"report.json").write_text(json.dumps(report, allow_nan=False, separators=(",", ":"))+"\n")
    for row in rows:
        print(row["mode"], row["case"]["id"], row["static_passes"], row["first_success"],
              row["final_success"], [(t["candidate"], t["failures"]) for t in row["attempts"]])


if __name__ == "__main__":
    main()
