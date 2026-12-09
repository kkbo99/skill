"""Offline metrics against disjoint, higher-resolution clean simulation renders."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import cKDTree

from dexdemo.perception.geometry import reconstruct
from scripts.perception.spec36_benchmark import read_views


RADII_MM = (2, 3, 5, 10, 15)


def crop(points, roi):
    low, high = roi
    return points[np.all((points >= low) & (points < high), axis=1)]


def distances(tree, query):
    if tree is None or not len(query):
        return np.empty(0)
    return tree.query(query)[0]


def distance_stats(values):
    return dict(p50_m=float(np.quantile(values, .5)) if len(values) else None,
                p95_m=float(np.quantile(values, .95)) if len(values) else None,
                coverage={str(mm): float(np.mean(values <= mm / 1000)) if len(values) else 0.
                          for mm in RADII_MM})


def region_error(points, case, reference_distances):
    if not len(points):
        return None
    offset = points - case["target"]
    if case["id"] == "spoon":
        radii = np.array([.022, .014, .005])
        normalized = np.linalg.norm(offset / radii, axis=1)
        distance = np.linalg.norm(offset, axis=1)
        nearest = np.divide(distance, normalized, out=np.full_like(distance, radii.min()), where=normalized > 0)
        error = np.abs(distance - nearest)
    elif case["id"] == "plate":
        extents = np.column_stack((np.linalg.norm(offset[:, :2], axis=1) - .084, abs(offset[:, 2]) - .007))
        error = abs(np.linalg.norm(np.maximum(extents, 0.), axis=1) + np.minimum(extents.max(axis=1), 0.))
    else:
        error = reference_distances
    return float(np.quantile(error, .95)) if len(error) else None


def aperture(points, frame, hole):
    if not hole.any():
        return None
    optical = (points - frame.T_base_optical[:3, 3]) @ frame.T_base_optical[:3, :3]
    optical = optical[optical[:, 2] > 0]
    image = optical @ frame.K.T
    pixels = np.rint(image[:, :2] / image[:, 2, None]).astype(int)
    x, y = pixels.T
    use = (x >= 0) & (x < hole.shape[1]) & (y >= 0) & (y < hole.shape[0])
    shadow = np.zeros_like(hole)
    np.logical_or.at(shadow, (y[use], x[use]),
                     optical[use, 2] + .003 < frame.depth_m[y[use], x[use]])
    return dict(reference_aperture_pixels=int(hole.sum()),
                blocked_aperture_pixels=int((shadow & hole).sum()))


def evaluate(capture, reconstruction, output):
    matrix = json.loads((capture / "matrix.json").read_text())
    run = json.loads((reconstruction / "run.json").read_text())
    if (run["source"] != "oracle_fixture" or
            run["matrix_sha256"] != sha256((capture / "matrix.json").read_bytes()).hexdigest()):
        raise ValueError("incompatible reconstruction provenance")
    references, tree, holes = {}, {}, {}
    cases = {c["id"]: c for c in matrix["cases"]}
    for name in sorted({row["case"] for row in run["rows"]}):
        case = cases[name]
        views = list(read_views(capture / name / "reference", "independent_render_reference"))
        references[name] = np.concatenate([crop(reconstruct(frame, mask).xyz_m, case["roi"])
                                           for frame, mask, _ in views])
        if not len(references[name]):
            raise ValueError(f"no reference samples for {name}")
        tree[name] = cKDTree(references[name])
        if name == "handle":
            frame, mask, _ = views[0]
            holes[name] = frame, (binary_fill_holes(mask) & ~mask & frame.valid)
    known, rows, confusion = {}, [], Counter()
    summaries = defaultdict(list)
    for item in run["rows"]:
        name, stage = item["case"], item["stage"]
        key = (name, stage)
        folder = reconstruction / name / f"{stage:02d}"
        file = reconstruction / item["file"]
        with np.load(file, allow_pickle=False) as data:
            points = data["xyz_m"]
        if key not in known:
            with np.load(folder / "adaptive.npz", allow_pickle=False) as data:
                normals = data["visible_normals"]
                observed = data["visible_xyz_m"]
            known[key] = (cKDTree(observed) if len(observed) else None, normals)
        observed_tree, normals = known[key]
        output_tree = cKDTree(points) if len(points) else None
        to_ref = distances(tree[name], points)
        from_ref = distances(output_tree, references[name])
        from_obs = (distances(output_tree, observed_tree.data) if observed_tree is not None else np.empty(0))
        to_obs = distances(observed_tree, points)
        reference_coverage = distance_stats(from_ref)
        measured_support = distance_stats(to_obs)
        record = dict(item, reference_points=len(references[name]), valid_observed_normals=int(np.isfinite(normals).all(1).sum()),
                      toward_reference=distance_stats(to_ref), reference_coverage=reference_coverage,
                      observed_coverage=distance_stats(from_obs), measured_support=measured_support,
                      functional_region_p95_m=region_error(points, cases[name], to_ref))
        if name in holes:
            record["aperture"] = aperture(points, *holes[name])
        if item["backend"] == "adaptive":
            offline = (len(points) >= 20 and reference_coverage["coverage"]["5"] >= .90
                       and measured_support["coverage"]["3"] >= .95 and record["functional_region_p95_m"] <= .005)
            online = item["decision"]["action"] == "retain"
            confusion[("retain" if online else "request") + ("_sufficient" if offline else "_insufficient")] += 1
            record["independent_reference_sufficient"] = offline
        rows.append(record)
        summaries[item["backend"]].append(item["ms"])
    latency = {k: dict(p50_ms=float(np.quantile(v, .5)), p95_ms=float(np.quantile(v, .95)), n=len(v))
               for k, v in summaries.items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(dict(source="offline_disjoint_render_reference", decision_confusion=confusion,
                       peak_rss_bytes=run["process_peak_rss_bytes"], latency=latency, rows=rows),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "reconstruction", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.capture, args.reconstruction, args.output)


if __name__ == "__main__":
    main()
