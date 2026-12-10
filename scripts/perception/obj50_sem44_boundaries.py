"""Historical SEM44 cloth contours. Grade saved predictions separately from inference."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

from dexdemo.core.task_spec import TaskSpec
from dexdemo.perception.object_boundary import compare_boundary_views, observe_boundary
from dexdemo.perception.rgbd import RGBDPair, load_observation, observation_digest
from dexdemo.perception.scene_geometry import InstanceMask, SceneGeometry
from dexdemo.perception.semantic_observation import load_semantic_observation
from scripts.perception.pose46_semantic_integration import checksum

SCENES = ("amber_table", "sage_table", "worker_c_c1")
ROLES = ("fixed", "wrist")
# Whole metric support, never selected from simulator labels.
BOUNDS = ([-10., -10., -10.], [10., 10., 10.])


def predict(root, out, tolerance, relative_step):
    portable = root / "portable-inputs"
    rows = json.loads((portable / "relative-context.json").read_bytes())["rows"]
    sam = {r["id"]: r for r in map(json.loads, (root / "sam/v2/rows.jsonl").read_text().splitlines())}
    snapshots = json.loads((root / "v5/report.json").read_bytes())["snapshots"]
    results = []
    for scene in SCENES:
        snapshot, = [i for i, r in enumerate(snapshots) if r["scene"] == scene]
        for policy in ("v2", "v5"):
            frames, batches, runs = [], [], []
            for role in ROLES:
                req, = [r for r in rows if r["scene"] == scene and r["query"] == "dishcloth"
                        and r["view"] == "00-" + role]
                capture = portable / req["observation"]
                if checksum(capture) != req["observation_sha256"]:
                    raise ValueError("SEM44 acquisition digest mismatch")
                frame = load_observation(capture)
                if frame.camera != role:
                    raise ValueError("SEM44 camera mismatch")
                frames.append(frame)
                if policy == "v5":
                    path = root / "v5" / f"{snapshot}-{role}.npz"
                    semantic = load_semantic_observation(path)
                    batch = [m for m in semantic.to_instance_masks(frame, "simulation-capture")
                             if m.label == "dishcloth"]
                else:
                    candidate = sam[req["id"]]
                    path = root / "sam/v2" / candidate["file"]
                    if checksum(path) != candidate["sha256"] or not np.array_equal(
                            np.asarray(Image.open(path.with_name("rgb.png")).convert("RGB")), frame.rgb):
                        raise ValueError("SEM44 SAM image or predictions mismatch")
                    with np.load(path, allow_pickle=False) as z:
                        batch = [InstanceMask("dishcloth", f"{req['id']}-{i}", z["masks"][i].astype(bool))
                                 for i in candidate["kept"]]
                batches.append(batch)
                for obj in batch:
                    for mode in ("D0", "D1"):
                        start = perf_counter()
                        evidence = observe_boundary(frame, obj.mask, *BOUNDS, tolerance_m=tolerance,
                                                    relative_step=relative_step if mode == "D1" else None)
                        runs.append(dict(path=mode, camera=role, candidate=obj.local_id,
                                         elapsed_s=perf_counter()-start, input_sha256=checksum(path),
                                         evidence=evidence))
            pair = RGBDPair(*frames, 20_000_000)
            task = TaskSpec(id="dishcloth-boundary-replay", action="grasp", timeout_s=1.,
                            goals=[dict(kind="held", subject="dishcloth:1", unit="bool")])
            graph = SceneGeometry(task=task, kinds={}, stationary_scene=True).update(
                pair, *batches, source="semantic_prediction")
            for node in graph.nodes:
                if node.fusion_rejection or len(node.view_evidence) != 2:
                    continue
                ids = dict(zip(node.views, node.view_ids, strict=True))
                masks = [next(m.mask for m in batch if m.local_id == ids[f.camera])
                         for f, batch in zip(frames, batches, strict=True)]
                start = perf_counter()
                evidence = compare_boundary_views(pair, *masks, *BOUNDS, tolerance_m=tolerance)
                runs.append(dict(path="D2", camera=pair.fixed.camera, candidate=ids[pair.fixed.camera],
                                 corresponding_id=ids[pair.wrist.camera], elapsed_s=perf_counter()-start,
                                 evidence=evidence))
            results.append(dict(scene=scene, policy=policy, shape=frames[0].depth_m.shape,
                                candidates=[[m.local_id for m in batch] for batch in batches],
                                rejections=graph.rejections, paths=runs))
    out.write_text(json.dumps(dict(tolerance_m=tolerance, relative_step=relative_step,
                                   results=results), allow_nan=False))


def grade(root, predictions, output):
    rows = json.loads(predictions.read_bytes())["results"]
    for case in rows:
        for run in case["paths"]:
            evidence = run.pop("evidence")
            samples = evidence["samples"]
            run["tangent_segments"] = sum(r["tangent_segment"] is not None for r in samples)
            run["pixels"] = len(samples)
            for k in ("boundary_type", "exterior_depth", "cross_view", "pcl_label_bits"):
                run[k] = Counter(str(r[k]) for r in samples if k in r)
            if case["scene"] == "worker_c_c1":
                run["grade"] = "original_c1_depth_attribution_failed"
                continue
            oracle = root / "capture/oracle" / case["scene"] / ("00-" + run["camera"] + ".npz")
            with np.load(oracle, allow_pickle=False) as z:
                rgbd_file = root / "capture/observations" / case["scene"] / oracle.name
                if (z["observation_sha256"].item() != checksum(rgbd_file)
                        or observation_digest(load_observation(rgbd_file)) != evidence["frame_digest"]):
                    raise ValueError("Oracle bound to different observation")
                target_id, = np.flatnonzero(z["geom_name"] == "dishcloth")
                target = (z["labels"][..., 0] == target_id) & (z["labels"][..., 1] == 5)
            contour = target & ~binary_erosion(target)
            distances = distance_transform_edt(~contour)
            uv = np.array([r["uv"] for r in samples], int).reshape(-1, 2)
            u, v = uv.T
            match_indices = np.array([r.get("cross_view") == "corresponding_contour" for r in samples], bool)
            run["matched_on_target"] = int(target[v[match_indices], u[match_indices]].sum())
            run["matched_within_one_px_contour"] = int((distances[v[match_indices], u[match_indices]] <= 1).sum())
            run.update(on_target=int(target[v, u].sum()), within_one_px_contour=int((distances[v, u] <= 1).sum()),
                       oracle_contour_pixels=int(contour.sum()), oracle_sha256=checksum(oracle))
    output.write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for action in ("predict", "grade"):
        p = subs.add_parser(action)
        p.add_argument("root", type=Path)
        p.add_argument("predictions", type=Path)
        if action == "grade":
            p.add_argument("output", type=Path)
        else:
            p.add_argument("--tolerance-m", type=float, required=True)
            p.add_argument("--relative-step", type=float, required=True)
    args = parser.parse_args()
    if args.action == "grade":
        grade(args.root, args.predictions, args.output)
    else:
        predict(args.root, args.predictions, args.tolerance_m, args.relative_step)
