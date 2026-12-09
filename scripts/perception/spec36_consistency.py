"""Replay order and compare legacy batch versus persistent native TSDF on identical ROI inputs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.open3d_geometry import tsdf_points
from scripts.perception.spec36_benchmark import profiles, read_views
from scripts.perception.spec36_evaluate import distance_stats
from dexdemo.perception.reconstruction import ReconstructionSession
from dexdemo.core.task_spec import Predicate, TaskSpec


def compare(a, b):
    if not len(a) or not len(b):
        return dict(forward=distance_stats([]), reverse=distance_stats([]), counts=[len(a), len(b)])
    return dict(forward=distance_stats(cKDTree(b).query(a)[0]),
                reverse=distance_stats(cKDTree(a).query(b)[0]), counts=[len(a), len(b)])


def evaluate(capture, reconstruction, destination):
    matrix = json.loads((capture / "matrix.json").read_text())
    task = TaskSpec(id="inspect-geometry", action="grasp", timeout_s=1.,
                    goals=[Predicate(kind="held", subject="object:1", unit="bool")])
    rows = []
    for case in matrix["cases"]:
        case_dir = capture / case["id"] / "input"
        if not case_dir.exists():
            continue
        data = list(read_views(case_dir, "oracle_fixture"))
        stage = reconstruction / case["id"] / f"{len(data):02d}"
        options = profiles(matrix, case)
        result = dict(case=case["id"], order={}, batch={}, restart={})
        checkpoint = json.loads((stage.parent / "checkpoints.json").read_text())
        inputs = {key: (frame, mask) for frame, mask, key in data}
        for name, record in checkpoint.items():
            restart = ReconstructionSession.restore(record, inputs.__getitem__)
            result["restart"][name] = dict(version=restart.evidence_version(), points=len(restart.points))
        for name in ("first_hit-5mm", "centroid-5mm", "representative-5mm", "tsdf-10mm-t30-w0.5"):
            reverse = ReconstructionSession(task, "object:1", matrix["calibration"], options[name],
                                            source="oracle_fixture")
            for idx, (frame, mask, key) in enumerate(reversed(data)):
                # Reassign acquisition time solely for the order invariance experiment.
                clock = idx * 50_000_000
                shifted = replace(frame, rgb_time_ns=clock, pose_time_ns=clock, depth_time_ns=clock)
                reverse.ingest(shifted, mask, key, stationary=True)
            with np.load(stage / f"{name}.npz", allow_pickle=False) as file:
                forward = file["xyz_m"]
            result["order"][name] = compare(forward, reverse.points)
            if name.startswith("tsdf-"):
                roi_inputs = []
                for frame, mask, _ in data:
                    surface = reconstruct(frame, mask)
                    low, high = case["roi"]
                    keep = np.all((surface.xyz_m >= low) & (surface.xyz_m < high), axis=1)
                    clipped = np.zeros_like(mask)
                    x, y = surface.uv[keep].T
                    clipped[y, x] = True
                    roi_inputs.append((frame, clipped))
                batch = tsdf_points(roi_inputs, stationary_scene=True, voxel_m=.01)
                result["batch"] = compare(forward, batch)
        rows.append(result)
    with destination.open("x") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "reconstruction", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.capture, args.reconstruction, args.destination)


if __name__ == "__main__":
    main()
