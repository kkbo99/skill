"""Offline local-plane diagnostic on frozen SceneGeometry publications, separated by source."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from dexdemo.perception.pose_geometry import estimate
from scripts.perception.scene_replay import verify_geometry_evidence


def replay(directory, output, source, tolerance_m):
    records = []
    reasons = Counter()
    frames = 0
    for path in sorted(directory.glob("*/*/graph.json")):
        graph = json.loads(path.read_text())
        if graph["source"] != source:
            raise ValueError("source mismatch")
        frames += 1
        for rejection in graph["rejections"]:
            reasons[rejection["reason"]] += 1
        for node in graph["nodes"]:
            cloud = path.parent / node["cloud"]
            verify_geometry_evidence(graph, node, cloud)
            rejection = node["fusion_rejection"]
            if node["status"] != "visible" or rejection == "ambiguous_task_target":
                result = dict(status="unknown", reason=rejection or node["status"])
            else:
                with np.load(cloud, allow_pickle=False) as arrays:
                    result = estimate(arrays["visible_xyz_m"], "plane", "B4", tolerance_m)
            records.append(dict(frame=str(path.parent.relative_to(directory)),
                                graph_sha256=sha256(path.read_bytes()).hexdigest(),
                                source=source, geometry_version=node["state"]["geometry_version"],
                                instance=node["state"]["instance"], result=result))
    if not frames:
        raise ValueError("no frozen scene graphs")
    statuses = Counter(r["result"]["status"] for r in records)
    summary = dict(frames=frames, nodes=len(records), statuses=dict(statuses),
                   geometry_rejections=dict(reasons), source=source, tolerance_m=tolerance_m,
                   task="visible_plane", budget_source="declared_simulation_tolerance")
    output.write_text(json.dumps(dict(summary=summary, records=records), allow_nan=False, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", required=True, choices=("semantic_prediction", "oracle_fixture"))
    parser.add_argument("--tolerance-m", type=float, required=True)
    args = parser.parse_args()
    replay(args.directory, args.output, args.source, args.tolerance_m)
