"""Check archived raw trajectories, recorded verdicts and the robot-only controls."""
import argparse
from dataclasses import asdict
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from dexdemo.simulation.grasp_validation import evaluate_trace


def check(directory):
    data = json.loads((directory/"report.json").read_text())
    count = 0
    for row in data["rows"]:
        observed = row["physical_validation"]
        inertia = np.asarray(observed["body_inertia_kg_m2"])
        if (not observed["finite"] or not np.isfinite(inertia).all()
                or observed["object_mass_kg"] <= 0 or not np.all(inertia > 0)
                or 2*max(inertia) > sum(inertia)+1e-9):
            raise ValueError(f"{row['asset']}: invalid mass or inertia")
        candidates = {candidate["index"]: candidate for candidate in row["candidates"]}
        if len(candidates) != data["budget"]:
            raise ValueError("candidate budget mismatch")
        if sum(not c["failures"] for c in candidates.values()) != row["static_passed"]:
            raise ValueError("candidate accounting mismatch")
        passed = []
        for attempt in row["attempts"]:
            if candidates[attempt["candidate"]]["failures"] and not attempt.get("diagnostic"):
                raise ValueError("statically rejected trial was not labeled diagnostic")
            path = directory/row["asset"]/attempt["trace"]
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != attempt["sha256"]:
                    raise ValueError(f"{path}: SHA-256 mismatch")
            with np.load(path, allow_pickle=False) as trace:
                if not np.isfinite(trace["qpos"]).all() or not np.isfinite(trace["ctrl"]).all():
                    raise ValueError(f"{path}: nonfinite trajectory")
                if "joint" in observed:
                    measured = trace["samples"][:, 1]
                    if (attempt["target_actuated"] or trace["ctrl"].shape[1] != 9
                            or not np.isclose(measured[-1], attempt["final_hinge_rad"])):
                        raise ValueError(f"{path}: articulated control or state mismatch")
                else:
                    recomputed = json.loads(json.dumps(asdict(evaluate_trace(trace, trace["initial_gap_m"]))))
                    if any(not np.isclose(value, attempt[key], rtol=1e-10, atol=1e-12)
                           if type(value) is float else value != attempt[key]
                           for key, value in recomputed.items()):
                        raise ValueError(f"{path}: physical verdict mismatch")
            if attempt["success"] and not attempt.get("diagnostic"):
                passed.append(attempt["candidate"])
            count += 1
        if bool(passed) != row["success"] or len(passed) > 1:
            raise ValueError("trial accounting mismatch")
        print(row["asset"], "successful candidates", passed, "trajectories", len(row["attempts"]))
    print(f"{directory}: {count} verified trajectory hashes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    for folder in parser.parse_args().directories:
        check(folder)
