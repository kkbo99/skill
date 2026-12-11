"""Replay the frozen #46 real SAM outputs on #50's observation-only model publisher."""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

from dexdemo.core.task_spec import TaskSpec
from dexdemo.perception.geometry import DepthRange
from dexdemo.perception.object_model import publish_object_model
from dexdemo.perception.reconstruction import ReconstructionConfig, ReconstructionSession
from dexdemo.perception.rgbd import RGBDPair
from dexdemo.perception.scene_geometry import SceneGeometry
from dexdemo.perception.semantic_observation import load_semantic_observation
from scripts.perception.pose46_semantic_integration import (
    CASE, CAMERAS, StaticExportEvidence, checksum, registered_views, write,
)

# Frozen before the first #50 replay. Each of the eight registered prompt requests
# contributes to each view configuration, including undetected and ambiguous targets.
REPORTS = {"": "48da295426f27cd852dca078ae3ec7f260acbbcf29e26c78b93fe3ca75819ab0",
           "-objects": "00660ecaf4d283d9fe2f49d15f54b4d459f2a0a87bf84f53fa090ba5adc3d4c7"}
VIEWS = ("top", "oblique", "both")


class ExportModelEvidence(StaticExportEvidence):
    def __init__(self, path, predictions, reports):
        super().__init__(path)
        self.semantics = {}
        for row in reports["images"]:
            file = predictions / CASE / row["image"] / "semantic.npz"
            if checksum(file) != row["semantic_sha256"]:
                raise ValueError("semantic export replaced")
            self.semantics[row["image"]] = load_semantic_observation(file)

    def semantic_observation(self, binding):
        if self.calibration(binding) is not None:
            return self.semantics.get(binding.camera)


def replay_request(bundle, predictions, expected, label, mode, model_output):
    if checksum(predictions / "report.json") != expected:
        raise ValueError("unregistered semantic run")
    views, labels = registered_views(bundle, predictions)
    if label not in labels:
        raise ValueError("unregistered task")
    provider = ExportModelEvidence(bundle / "calibration.json", predictions,
                                   json.loads((predictions / "report.json").read_bytes()))
    task = TaskSpec(id="obj50-visible-surface", action="grasp", timeout_s=1.,
                    goals=[dict(kind="held", subject=f"{label}:1", unit="bool")])
    owner = SceneGeometry(task=task, kinds={}, active_evidence=provider, stationary_scene=True,
                          depth_ranges={k: DepthRange(*v["depth_range_m"]) for k, v in provider.cameras.items()})
    frames, batches = zip(*views.values())
    fixed = batches[0] if mode != "oblique" else []
    wrist = batches[1] if mode != "top" else []
    graph = owner.update(RGBDPair(*frames, 0), fixed, wrist, source="semantic_prediction")
    nodes = [n for n in graph.nodes if n.label == label]
    if len(nodes) != 1:
        ids = {m.local_id for batch in (fixed, wrist) for m in batch if m.label == label}
        reasons = sorted({r["reason"] for r in graph.rejections if
                          ids.intersection(r.get("local_ids", (r.get("local_id"),)))})
        return dict(status="unknown", reason="identity_ambiguous" if nodes else
                    (";".join(reasons) if reasons else "target_missing"))
    node, = nodes
    session = ReconstructionSession(task, node.state.instance, provider.version, ReconstructionConfig(),
                                    depth_ranges=owner.depth_ranges)
    if node.fusion_rejection:
        return dict(status="unknown", reason=node.fusion_rejection)
    for view in node.view_evidence:
        frame, masks = views[view.camera_id]
        mask = next(m for m in masks if m.local_id == view.local_id)
        oid = f"{CASE}/{frame.camera}"
        provider.register_calibration(frame, view, oid)
        update = session.ingest_scene_view(graph, node, frame, mask, oid, stationary=True)
        if update.reason:
            return dict(status="invalid", reason=update.reason)
    product = publish_object_model(graph, session, now_ns=graph.stamp_ns)
    record = product.consume(graph, session, now_ns=graph.stamp_ns)
    write(model_output, record)
    try:
        product.consume(graph, session, now_ns=graph.stamp_ns, required_observables=("visible_surface",),
                        diagnostic=True)
    except ValueError as error:
        if not str(error).startswith("missing_observables"):
            raise
        return dict(status="unknown", reason=str(error), model_sha256=checksum(model_output))
    try:
        product.consume(graph, session, now_ns=graph.stamp_ns, required_observables=("visible_surface",))
        release = "consumed"
    except ValueError as error:
        if str(error) != "unqualified_object_surface":
            raise
        release = str(error)
    return dict(status="diagnostic_consumed", release=release, model_sha256=checksum(model_output), instance=node.state.instance,
                observable=record["diagnostic_observable"])


def replay(source, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for suffix, expected in REPORTS.items():
        bundle, predictions = source / ("bundle" + suffix), source / ("predictions" + suffix)
        if checksum(predictions / "report.json") != expected:
            raise ValueError("unregistered semantic report")
        _, labels = registered_views(bundle, predictions)
        for label in labels:
            for mode in VIEWS:
                start, cpu = time.perf_counter(), time.process_time()
                filename = f"{label}-{mode}.json"
                result = replay_request(bundle, predictions, expected, label, mode, output / filename)
                rows.append(dict(label=label, mode=mode, model_file=filename if "model_sha256" in result else None,
                                 report_sha256=expected, required=["visible_surface"], **result,
                                 elapsed_s=time.perf_counter()-start, cpu_s=time.process_time()-cpu))
    wall = [r["elapsed_s"] for r in rows]
    write(output / "requests.json", dict(schema="obj50-sam46-replay-1", rows=rows, cameras=CAMERAS,
          inference="frozen_offline", wall_s_p50_p95=np.percentile(wall, [50, 95]).tolist(),
          first_request_s=wall[0], peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
          (1 if sys.platform == "darwin" else 1024)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    replay(**vars(parser.parse_args()))
