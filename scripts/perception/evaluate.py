"""Offline evaluation only. Optional masks must come from a separate predictor."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scipy.optimize import linear_sum_assignment

from dexdemo.perception.rgbd import load_observation


def mask_metrics(predictions, truth, *, min_iou=.5):
    if not 0 < min_iou <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    targets = [truth == label for label in np.unique(truth) if label > 0]
    iou = np.zeros((len(predictions), len(targets)))
    for row, prediction in enumerate(predictions):
        if prediction.shape != truth.shape or prediction.dtype != bool:
            raise ValueError("predictions must be aligned Boolean masks")
        for col, target in enumerate(targets):
            iou[row, col] = np.count_nonzero(prediction & target) / np.count_nonzero(prediction | target)
    eligible = iou >= min_iou
    # One additional match always outweighs any possible change in total IoU.
    benefit = np.where(eligible, 1 + min(iou.shape) + iou, 0.)
    rows, cols = linear_sum_assignment(benefit, maximize=True)
    matched = eligible[rows, cols]
    tp = int(matched.sum())
    return dict(matched_ious=sorted(iou[rows[matched], cols[matched]].tolist()), true_positives=tp,
                false_positives=len(predictions) - tp, false_negatives=len(targets) - tp,
                precision=tp / len(predictions) if predictions else None,
                recall=tp / len(targets) if targets else None)


def oracle_data(path, frame, observation_sha256):
    with np.load(path, allow_pickle=False) as oracle:
        if (oracle["schema_version"].item() != "oracle-1"
                or oracle["scene_version"].item() != frame.scene_version
                or oracle["stamp_ns"].item() != frame.depth_time_ns
                or oracle["camera"].item() != frame.camera
                or oracle["observation_sha256"].item() != observation_sha256):
            raise ValueError("Oracle and observation do not bind to the same capture")
        labels = oracle["labels"]
        if labels.shape != (*frame.valid.shape, 2):
            raise ValueError("Oracle mask does not align with the observation")
        names = oracle["geom_name"]
        table, = np.flatnonzero(names == "table")
        table_mask = (labels[..., 0] == table) & (labels[..., 1] == 5)
        spoon, = np.flatnonzero(names == "spoon_bowl_proxy")
        spoon_mask = (labels[..., 0] == spoon) & (labels[..., 1] == 5)
        spoon_center = oracle["geom_position_m"][spoon]
        spoon_axes = oracle["geom_half_size_m"][spoon]
        center = oracle["geom_position_m"][table]
        half_size = oracle["geom_half_size_m"][table]
    # Use the analytical upper face to exclude visible table sides from plane error.
    y, x = np.nonzero(table_mask)
    pixels = np.column_stack((x, y, np.ones(len(x))))
    rotation = frame.T_base_optical[:3, :3]
    origin = frame.T_base_optical[:3, 3]
    rays = pixels @ np.linalg.inv(frame.K).T @ rotation.T
    height = center[2] + half_size[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = (height - origin[2]) / rays[:, 2]
        xy = origin[:2] + rays[:, :2] * distance[:, None]
    hit = (distance > 0) & np.all(abs(xy - center[:2]) < half_size[:2] - .002, axis=1)
    table_mask[y, x] = hit
    return table_mask, height, spoon_mask, spoon_center, spoon_axes


def run(observations, reconstruction, oracle_root, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in sorted(observations.glob("*/*.npz")):
        name = path.relative_to(observations)
        frame = load_observation(path)
        fingerprint = sha256(path.read_bytes()).hexdigest()
        table, height, spoon, center, axes = oracle_data(oracle_root / name, frame, fingerprint)
        with np.load(reconstruction / name, allow_pickle=False) as surface:
            if (surface["scene_version"].item() != frame.scene_version
                    or surface["stamp_ns"].item() != frame.depth_time_ns
                    or surface["camera"].item() != frame.camera
                    or surface["observation_sha256"].item() != fingerprint):
                raise ValueError("geometry and observation do not bind to the same capture")
            u, v = surface["uv"].T
            measured_table = surface["xyz_m"][table[v, u]]
            error = abs(measured_table[:, 2] - height)
            offset = surface["xyz_m"][spoon[v, u]] - center
            normalized = np.linalg.norm(offset / axes, axis=1)
            radial_length = np.linalg.norm(offset, axis=1)
            radius = np.divide(radial_length, normalized, out=np.full_like(radial_length, axes.min()),
                               where=normalized > 0)
            spoon_error = abs(radial_length - radius)
            rows.append(dict(view=str(name), valid_fraction=surface["valid_fraction"].item(),
                             normals=int(np.count_nonzero(np.isfinite(surface["normals"]).all(axis=1))),
                             table_pixel_coverage=float(len(error) / max(1, table.sum())),
                             table_error_p50_m=float(np.median(error)) if len(error) else None,
                             table_error_p95_m=float(np.quantile(error, .95)) if len(error) else None,
                             spoon_visible_valid_pixels=len(spoon_error),
                             spoon_radial_error_p95_m=float(np.quantile(spoon_error, .95)) if len(spoon_error) else None,
                             geometry_ms=surface["geometry_ms"].item()))
    if not rows:
        raise ValueError("no observation files selected")
    latencies = [row["geometry_ms"] for row in rows]
    report = dict(schema_version=1, views=rows, geometry_p50_ms=float(np.median(latencies)),
                  geometry_p95_ms=float(np.quantile(latencies, .95)),
                  detector_status="not_run_weights_pending")
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("reconstruction", type=Path)
    parser.add_argument("oracle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.observations, args.reconstruction, args.oracle, args.output)


if __name__ == "__main__":
    main()
