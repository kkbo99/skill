"""Replay D0/D1/D2 on verified original Worker C registered semantic predictions."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter, process_time

from dexdemo.core.task_spec import TaskSpec
from dexdemo.perception.geometry import DepthRange
from dexdemo.perception.object_boundary import compare_boundary_views, observe_boundary
from dexdemo.perception.pose_pcl import PCLUnavailable
from dexdemo.perception.rgbd import RGBDPair
from dexdemo.perception.scene_geometry import SceneGeometry
from scripts.perception.pose46_semantic_integration import StaticExportEvidence, registered_views


def run(bundle, predictions, *, tolerance_m, relative_step):
    views, labels = registered_views(bundle, predictions)
    frames, batches = zip(*views.values())
    pair = RGBDPair(*frames, 0)
    provider = StaticExportEvidence(bundle / "calibration.json")
    ranges = {c: DepthRange(*r["depth_range_m"]) for c, r in provider.cameras.items()}
    task = TaskSpec(id="original-c1-boundary-replay", action="grasp", timeout_s=1.,
                    goals=[dict(kind="held", subject=f"{label}:1", unit="bool") for label in labels])
    graph = SceneGeometry(task=task, kinds={}, active_evidence=provider, depth_ranges=ranges,
                          stationary_scene=True).update(pair, *batches, source="semantic_prediction")
    # Use the original pose integration workspace. No ground truth region enters the estimator.
    lower, upper = [-.6, -.6, -.1], [1.6, 1.6, 1.]
    result = dict(schema="obj50-original-c1-boundary-v1", calibration=provider.version,
                  tolerance_m=tolerance_m, relative_step=relative_step, labels=labels,
                  detections={k: [m.label for m in batch] for k, (_, batch) in views.items()},
                  missing=[label for label in labels if not any(n.label == label for n in graph.nodes)],
                  scene_rejections=graph.rejections, instances=[])
    for node in graph.nodes:
        instance = dict(instance=node.state.instance, geometry_version=node.state.geometry_version,
                        fusion_rejection=node.fusion_rejection, paths=[])
        result["instances"].append(instance)
        if node.fusion_rejection or len(node.view_evidence) != 2:
            continue
        masks = {}
        for view in node.view_evidence:
            _, batch = views[view.camera_id]
            masks[view.camera_id] = next(m.mask for m in batch if m.local_id == view.local_id)
        for path in ("D0", "D1", "D2"):
            start, cpu = perf_counter(), process_time()
            try:
                if path == "D2":
                    data = compare_boundary_views(pair, masks[pair.fixed.camera], masks[pair.wrist.camera],
                                                  lower, upper, tolerance_m=tolerance_m,
                                                  fixed_range=ranges[pair.fixed.camera],
                                                  wrist_range=ranges[pair.wrist.camera])
                else:
                    data = observe_boundary(pair.fixed, masks[pair.fixed.camera], lower, upper,
                                            tolerance_m=tolerance_m, depth_range=ranges[pair.fixed.camera],
                                            relative_step=relative_step if path == "D1" else None)
            except PCLUnavailable as exc:
                instance["paths"].append(dict(path=path, blocked=str(exc)))
                continue
            rows = data["samples"]
            keys = ["boundary_type", "exterior_depth", "cross_view", "pcl_label_bits"]
            counts = {k: dict(Counter(str(r[k]) for r in rows if k in r)) for k in keys}
            instance["paths"].append(dict(path=path, elapsed_s=perf_counter()-start,
                                          cpu_s=process_time()-cpu, counts=counts, evidence=data))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["bundle", "predictions", "output"]:
        parser.add_argument(key, type=Path)
    parser.add_argument("--tolerance-m", type=float, required=True)
    parser.add_argument("--relative-step", type=float, required=True)
    args = parser.parse_args()
    report = run(args.bundle, args.predictions, tolerance_m=args.tolerance_m,
                 relative_step=args.relative_step)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
