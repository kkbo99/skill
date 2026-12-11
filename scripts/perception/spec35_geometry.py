"""Frozen CPU comparison. Oracle surfaces and masks are diagnostic inputs."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from dexdemo.core.task_spec import Predicate, TaskSpec
from dexdemo.perception.geometry import TaskReconstruction, reconstruct
from dexdemo.perception.open3d_geometry import backproject, filtered_surface, register_local, tsdf_points
from scripts.perception.evaluate import oracle_data
from scripts.perception.reconstruct import observation_pairs
from scripts.perception.scene_geometry_fixture import oracle_record, surface_error
from scripts.perception.scene_replay import read_masks


def sample_error(points, oracle, name, *, ellipsoid=False):
    if not len(points):
        return None
    i, = np.flatnonzero(oracle["geom_name"] == name)
    center, half = oracle["geom_position_m"][i], oracle["geom_half_size_m"][i]
    if ellipsoid:
        offset = points - center
        radius = np.linalg.norm(offset, axis=1)
        normalized = np.linalg.norm(offset / half, axis=1)
        near = np.divide(radius, normalized, out=np.full_like(radius, half.min()), where=normalized > 0)
        errors = abs(radius - near)
    else:
        errors = surface_error(points, center, half)
    return float(np.quantile(errors, .95))


def coverage(points, reference):
    if not len(points) or not len(reference):
        return 0.
    return float(np.mean(cKDTree(points).query(reference)[0] <= .015))


def artifact(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def local_fusion(frames, masks, oracle, output):
    task = TaskSpec(id="local-litter", action="grasp",
                    goals=[Predicate(kind="held", subject="litter:1", unit="bool")], timeout_s=1.)
    engine = TaskReconstruction(task, voxel_m=.01)
    raw = [reconstruct(frame, mask) for frame, mask in zip(frames, masks)]
    for sample in sorted(raw, key=lambda value: value.stamp_ns):
        fused = engine.integrate(sample, "litter:1")
    reference = np.concatenate([value.xyz_m for value in raw])
    points = fused.xyz_m
    start = perf_counter()
    tsdf = tsdf_points(zip(frames, masks), stationary_scene=True, voxel_m=.01)
    elapsed = 1e3 * (perf_counter() - start)
    artifact(output, reference_xyz_m=reference, tsdf_xyz_m=tsdf, voxel_xyz_m=points)
    return {"voxel_points": len(points), "tsdf_points": len(tsdf), "tsdf_ms": elapsed,
            "voxel_coverage_15mm": coverage(points, reference), "tsdf_coverage_15mm": coverage(tsdf, reference),
            "voxel_supported_15mm": coverage(reference, points), "tsdf_supported_15mm": coverage(reference, tsdf),
            "voxel_surface_p95_m": sample_error(points, oracle, "trash_proxy"),
            "tsdf_surface_p95_m": sample_error(tsdf, oracle, "trash_proxy")}


def validate_graph(graph, pair):
    expected = ("perception-scene-1", "oracle_fixture", "open3d", pair.fixed.base, pair.fixed.clock,
                pair.fixed.scene_version, max(pair.fixed.depth_time_ns, pair.wrist.depth_time_ns))
    actual = tuple(graph[key] for key in ("schema", "source", "surface_backend", "base", "clock",
                                         "scene_version", "stamp_ns"))
    if actual != expected or graph["arch01"]["candidate_objects"]:
        raise ValueError("graph does not bind to the Open3D fixture observation")


def novel_disposition(graph, camera, local_id):
    """Read both frozen SPEC-35 rejections and observation-only OBJ-SPEC-01 nodes."""
    for node in graph["nodes"]:
        if (camera, local_id) in zip(node["views"], node["view_ids"]):
            if node["label"] != "novel" or node["state"]["kind"] != "unknown":
                raise ValueError("unknown fixture unexpectedly acquired a declared object type")
            return "observed_unknown_kind"
    for row in graph["rejections"]:
        if ((row.get("camera"), row.get("local_id")) == (camera, local_id)
                or local_id in row.get("local_ids", ())):
            return row["reason"]
    raise ValueError("missing novel fixture disposition")


def standalone(capture, fixture, replay, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for folder, prefix, paths, pair in observation_pairs(capture / "observations"):
        case = folder.name
        report = {"case": case, "pair": prefix, "frames": {}, "icp": []}
        graph = json.loads((replay / case / prefix / "graph.json").read_text())
        validate_graph(graph, pair)
        observations, oracles, masks, regions = {}, {}, {}, {}
        for role in ("fixed", "wrist"):
            frame, path = getattr(pair, role), paths[role]
            rel = path.relative_to(capture / "observations")
            fingerprint, oracle = oracle_record(capture / "oracle" / rel, path)
            oracles[role] = oracle
            observations[role] = frame
            masks[role] = {m.local_id: m for m in read_masks(fixture / "masks" / rel, path, "oracle_fixture")}
            a, b = reconstruct(frame), backproject(frame)
            if not np.array_equal(a.uv, b.uv):
                raise ValueError("metric projection support differs")
            parity = float(np.linalg.norm(a.xyz_m - b.xyz_m, axis=1).max()) if len(b.xyz_m) else None
            _, _, region, _, _ = oracle_data(capture / "oracle" / rel, frame, fingerprint)
            one, two = reconstruct(frame, region), filtered_surface(frame, region)
            regions[role] = (one, two)
            report["frames"][role] = {
                "observation_sha256": fingerprint, "projection_points": len(b.xyz_m), "outside_range_pixels": int(frame.valid.sum()) - len(b.xyz_m),
                "projection_max_diff_m": parity,
                "spoon_bowl_mask_pixels": int(region.sum()), "spoon_bowl_valid_points": len(one.xyz_m),
                "spoon_bowl_filtered_points": len(two.xyz_m), "spoon_bowl_filtered_normals":
                    int(np.isfinite(two.normals).all(axis=1).sum()),
                "spoon_bowl_numpy_surface_p95_m": sample_error(one.xyz_m, oracle, "spoon_bowl_proxy", ellipsoid=True),
                "spoon_bowl_open3d_surface_p95_m": sample_error(two.xyz_m, oracle, "spoon_bowl_proxy", ellipsoid=True)}
        for role, bundle in masks.items():
            for item in bundle.values():
                if item.label != "novel":
                    continue
                frame = observations[role]
                cloud = filtered_surface(frame, item.mask)
                disposition = novel_disposition(graph, role, item.local_id)
                report["frames"][role]["novel_fixture"] = {
                    "mask_pixels": int(item.mask.sum()), "visible_points": len(cloud.xyz_m),
                    "valid_normals": int(np.isfinite(cloud.normals).all(axis=1).sum()),
                    "semantic_rejection": None if disposition == "observed_unknown_kind" else disposition}
                if disposition == "observed_unknown_kind":
                    report["frames"][role]["novel_fixture"]["disposition"] = disposition
                artifact(output / case / f"{prefix}-{role}-novel.npz",
                         xyz_m=cloud.xyz_m, normals=cloud.normals, uv=cloud.uv)
        for match in graph["stereo"]:
            left, right = masks["fixed"][match["fixed"]], masks["wrist"][match["wrist"]]
            if left.label != match["label"] or right.label != match["label"]:
                raise ValueError("stereo mask labels differ from the recorded graph")
            a = filtered_surface(pair.fixed, left.mask)
            b = filtered_surface(pair.wrist, right.mask)
            result = asdict(register_local(b, a))
            if result["transform"] is not None:
                result["transform"] = result["transform"].tolist()
            report["icp"].append(dict(label=match["label"], **result))
        artifact(output / case / f"{prefix}-functional-spoon-bowl.npz", **{
            f"{role}_{label}_xyz_m": cloud.xyz_m
            for role, clouds in regions.items() for label, cloud in zip(("numpy", "open3d"), clouds)})
        if prefix == "00" and case in {"dinner", "low_resolution", "missing_depth", "occlusion"}:
            targets = [next((m.mask for m in masks[side].values() if m.label == "litter"), None)
                       for side in ("fixed", "wrist")]
            if all(value is not None for value in targets):
                report["litter_fusion"] = local_fusion(
                    [pair.fixed, pair.wrist], targets, oracles["fixed"], output / case / f"{prefix}-litter.npz")
        rows.append(report)
    result = {"source": "oracle_fixture", "open3d": version("open3d"),
              "numpy": np.__version__, "scipy": version("scipy"), "python": platform.python_version(),
              "platform": platform.platform(), "rows": rows}
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "fixture", "replay", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    standalone(args.capture, args.fixture, args.replay, args.output)


if __name__ == "__main__":
    main()
