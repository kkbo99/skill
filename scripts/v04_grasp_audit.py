"""Verify hashes and independently reintegrate the Phase A MuJoCo trials."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from dexdemo.planning.dexterous_grasp import Contact, GraspCandidate
from dexdemo.simulation.grasp_scene import GraspScene
from dexdemo.simulation.grasp_validation import evaluate_trace, validate_grasp
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.scene import Box
from scripts.v04_grasp_benchmark import CASES


def audit(root, *, reintegrate=False):
    report = json.loads((root/"report.json").read_text())
    if [case["name"] for case in report["cases"]] != list(CASES):
        raise ValueError("missing or unexpected benchmark case")
    if reintegrate:
        if report["mujoco"] != mujoco.__version__ or report["numpy"] != np.__version__:
            raise ValueError("replay requires the archived MuJoCo and NumPy versions")
        for name, digest in report["model_sha256"].items():
            if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{name}: O6 asset hash mismatch")
        hand = O6Grasp()
    for case in report["cases"]:
        attempts = case["attempts"]
        candidates = {entry["index"]: entry for entry in case["candidates"]}
        if sorted(candidates) != list(range(report["budget"])) or len(case["candidates"]) != len(candidates):
            raise ValueError(f"{case['name']}: candidate budget or IDs mismatch")
        if sum(trial["closing"] for trial in attempts) > report["max_rollouts"]:
            raise ValueError(f"{case['name']}: rollout budget exceeded")
        if reintegrate:
            scene = GraspScene(case["fixture_xml"], tuple(case["allowed"]), case["force_screen_friction"],
                               tuple(Box(**item) for item in case["obstacles"]), case["source"])
        passed, controls = [], []
        for attempt in attempts:
            entry = candidates[attempt["candidate"]]
            if entry["failures"]:
                raise ValueError(f"{case['name']}: rejected static candidate was executed")
            artifact = root / attempt["trace"]
            if sha256(artifact.read_bytes()).hexdigest() != attempt["sha256"]:
                raise ValueError(f"{artifact}: SHA-256 mismatch")
            with np.load(artifact, allow_pickle=False) as trace:
                verdict = evaluate_trace(trace, trace["initial_gap_m"])
                if reintegrate:
                    candidate = GraspCandidate(**{**entry,
                                                  "contacts": tuple(Contact(**c) for c in entry["contacts"])})
                    replay, arrays = validate_grasp(scene, hand, candidate, close=attempt["closing"],
                                                    preload=attempt["preload_rad"])
                    if (replay != verdict or set(trace.files) != arrays.keys()
                            or any(not np.array_equal(trace[key], arrays[key]) for key in trace.files)):
                        raise ValueError(f"{artifact}: independently integrated state differed")
            result = asdict(verdict)
            result["failures"] = list(result["failures"])
            if result != {name: attempt[name] for name in result}:
                raise ValueError(f"{artifact}: physical verdict mismatch")
            pair = attempt["candidate"], attempt["preload_rad"]
            if attempt["closing"] and verdict.success:
                passed.append(pair)
            elif not attempt["closing"]:
                if verdict.success:
                    raise ValueError(f"{artifact}: open-hand negative control passed")
                controls.append(pair)
        if len(passed) > 1 or passed != controls or bool(passed) != (case["outcome"] == "physics_validated"):
            raise ValueError(f"{case['name']}: summary verdict or open-hand control mismatch")
        if case["name"] == "capsule_obstacle" and (attempts or any(
                "CollisionDetected" not in entry["failures"] for entry in candidates.values())):
            raise ValueError("obstacle control must reject every candidate for collision before rollout")
        check = "state replay" if reintegrate else "saved metrics"
        print(f"{case['name']} {len(passed)}/{len(attempts)} validated rollouts; hashes and {check} match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--reintegrate", action="store_true", help="rerun dynamics and compare every recorded array")
    args = parser.parse_args()
    audit(args.evidence, reintegrate=args.reintegrate)
