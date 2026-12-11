"""Read-only Worker C RGB-D / Worker B SAM-to-pose replay at Worker A's palm-goal gate."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from dexdemo.planning.wa37_geometry import Rejected
from dexdemo.planning.wa37_observed_region import region_goal


def replay_goal(bundle, predictions, library, *, instance, primitive, scene_version,
                required_observables, max_sigma_m, hand_shape_ref, palm_xyzw, offset_world_m):
    """Evaluate an independently specified request against the static two-camera export."""
    from scripts.perception.pose46_semantic_integration import (
        checksum, propose, published_region, registered_scene,
    )

    views, task, provider, graph, atlas, snapshot = registered_scene(bundle, predictions, library)
    receipt = dict(task=task.id, instance=instance, requested_scene=scene_version,
                   scene_version=graph.scene_version, primitive=primitive, source=graph.source,
                   sam_report_sha256=checksum(predictions / "report.json"), calibration=provider.version,
                   occupancy_version=snapshot.version, motion_authorized=False)
    node = next((node for node in graph.nodes if node.state.instance == instance), None)
    if node is None:
        return dict(receipt, status="rejected", reason="target_missing")
    receipt["object_state"] = node.state.model_dump(mode="json")
    if node.fusion_rejection:
        return dict(receipt, status="rejected", reason=node.fusion_rejection)
    try:
        aff, region, margin = propose(node, primitive)
        evidence, session = published_region(graph, node, atlas, snapshot, provider, region,
                                             aff, margin, primitive, views)
        record = evidence.consume(graph, session, atlas, region, now_ns=graph.stamp_ns)
        receipt.update(affordance=aff.model_dump(mode="json"), evidence_version=evidence.version,
                       pose_evidence=record, stage="worker_a_region_goal")
        goal = region_goal(evidence, graph, session, atlas, region, now_ns=graph.stamp_ns,
                           instance=instance, region_id=f"visible-{primitive}", scene_version=scene_version,
                           max_sigma_m=max_sigma_m, required_observables=required_observables,
                           hand_shape_ref=hand_shape_ref, palm_xyzw=palm_xyzw, offset_world_m=offset_world_m)
    except Rejected as error:
        return dict(receipt, status="rejected", reason=error.code)
    except ValueError as error:
        return dict(receipt, status="rejected", reason=str(error))
    return dict(receipt, status="candidate", goal=goal)


def observe_competition_target():
    """Assess the host-configured Worker C capture with the Worker A planner."""
    from dexdemo.toolbox import failure

    names = ("WORKER_B_BUNDLE", "WORKER_B_PREDICTIONS", "WORKER_B_OCTOMAP", "WORKER_B_REQUEST")
    if not all(os.environ.get(name) for name in names):
        return failure("observation_configuration_missing")
    inputs = [Path(os.environ[name]).resolve() for name in names]
    if not all(path.exists() for path in inputs):
        return failure("observation_input_missing")
    # A dedicated host interpreter can carry optional native perception dependencies.
    python = Path(os.environ.get("WORKER_B_PYTHON") or sys.executable).absolute()
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "receipt.json"
        try:
            subprocess.run([python, "-m", "dexdemo.perception.competition_observations", *inputs, output],
                           cwd=Path(__file__).resolve().parents[2], check=True, timeout=120,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            raw = output.read_bytes()
            receipt = json.loads(raw)
        except subprocess.TimeoutExpired:
            return failure("observation_timeout")
        except (OSError, ValueError, subprocess.CalledProcessError):
            return failure("observation_replay_failed")
    accepted = receipt["status"] == "candidate"
    record = receipt.get("pose_evidence", {})
    fit = record.get("result", {})
    summary = dict(instance=receipt["instance"], primitive=receipt["primitive"],
                   source=receipt["source"], stage=receipt.get("stage", "perception"),
                   scene_version=receipt["scene_version"], sam_report_sha256=receipt["sam_report_sha256"],
                   evidence_version=receipt.get("evidence_version"), receipt_sha256=sha256(raw).hexdigest(),
                   observation_count=len(record.get("observations", [])), frame=record.get("base"),
                   observable=fit.get("observable", []), inliers=fit.get("inliers"),
                   finite_points=fit.get("finite_points"), residual_m=fit.get("residual_m"))
    return dict(ok=accepted, status=receipt["status"], reason_code=receipt.get("reason"),
                verified=False, motion_authorized=False, evidence_ids=[summary["receipt_sha256"]],
                observation=summary, goal=receipt.get("goal"))


def main():
    from scripts.perception.pose46_semantic_integration import write

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "predictions", "library", "request", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    write(args.output, replay_goal(args.bundle, args.predictions, args.library, **request))


if __name__ == "__main__":
    main()
