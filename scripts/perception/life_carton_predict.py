"""Estimate carton poses from a capture. Reads observations and masks, never the oracle pose."""
import argparse
import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np

from dexdemo.perception.known_pose import KnownShape, locate, observed_points, PosePolicy
from dexdemo.perception.rgbd import load_observation

CAMERAS = ("third_top", "third_oblique")


def half_turn(axis_xy):
    """The carton's collision shape is identical after half a turn about its vertical centre line."""
    result = np.diag([-1., -1., 1., 1.])
    result[:2, 3] = 2 * np.asarray(axis_xy)
    return result


def predict(capture, source, name):
    raw = np.load(capture / "shape.npz")
    shape = KnownShape(raw["vertices"], raw["faces"], [half_turn(raw["axis_xy"])])
    diagonal = np.linalg.norm(shape.upper - shape.lower)
    views, candidates = [], {}
    for camera in CAMERAS:
        frame = load_observation(capture / "observations" / name / f"{camera}.npz")
        if source == "oracle":
            mask = np.load(capture / "oracle" / name / "masks.npz")[camera]
            masks = [mask] if mask.sum() > 20 else []
        else:
            masks = list(np.load(capture / "candidates" / f"{name}-{camera}.npz")["masks"])
        candidates[camera] = len(masks)
        kept = []
        for mask in masks:
            points = observed_points(frame, mask, PosePolicy())
            if len(points) and np.linalg.norm(np.ptp(points, axis=0)) < 1.1 * diagonal and points[:, 2].mean() < 1.:
                kept.append(mask)
        views.append((frame, kept))
    started = time.monotonic()
    result = locate(views, shape)
    return dict(name=name, candidates=candidates, seconds=round(time.monotonic() - started, 2), **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("source", choices=("sam", "oracle"))
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    names = [c["id"] for c in json.loads((args.capture / "manifest.json").read_text())["cases"]]
    with get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(partial(predict, args.capture, args.source), names, chunksize=1)
    (args.capture / f"predictions-{args.source}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
