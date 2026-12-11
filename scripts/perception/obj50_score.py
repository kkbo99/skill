"""Score #50 archived SAM reconstruction diagnostics against evaluator-only #46 pixel masks."""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from scripts.perception.obj50_replay import REPORTS, VIEWS
from scripts.perception.pose46_semantic_integration import CASE, CAMERAS, checksum, write
from dexdemo.perception.semantic_observation import load_semantic_observation

LABELS = {name: suffix for suffix, labels in (("", ("plate", "cup", "bowl", "milk_carton")),
          ("-objects", ("bottle", "spoon", "cloth", "box"))) for name in labels}
ORACLE = "284658f3e67514d793a387cd1d24717e6299b94f1ce2a9b72e767fb475cb7495"


def index_rows(rows):
    expected = {(target, view) for target in LABELS for view in VIEWS}
    keys = [(r["label"], r["mode"]) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("missing, repeated or unknown requests")
    for r in rows:
        if r["report_sha256"] != REPORTS[LABELS[r["label"]]] or r["required"] != ["visible_surface"]:
            raise ValueError("request binding changed")
    return dict(zip(keys, rows, strict=True))


def counts(support, truth):
    return dict(pixels=int(support.sum()), correct=int((truth & support).sum()),
                wrong=int((support & ~truth).sum()))


def score(source, replay, oracle_path):
    if checksum(oracle_path) != ORACLE:
        raise ValueError("unregistered oracle")
    with np.load(oracle_path, allow_pickle=False) as archive:
        truth = {k: archive[k] for k in archive.files if k != "audit"}
    rows = index_rows(json.loads((replay / "requests.json").read_bytes())["rows"])
    surfaces = []
    requests = []
    for (label, mode), row in rows.items():
        record = dict(label=label, mode=mode, status=row["status"], reason=row.get("reason"), release=row.get("release"))
        requests.append(record)
        if row["model_file"] is None:
            if row["status"] in {"consumed", "diagnostic_consumed"}:
                raise ValueError("missing model")
            continue
        filename = f"{label}-{mode}.json"
        if row["model_file"] != filename or checksum(replay / filename) != row["model_sha256"]:
            raise ValueError("model digest or identity differs")
        model = json.loads((replay / filename).read_bytes())
        if model["instance"] != label + ":1":
            raise ValueError("instance mismatch")
        camera_rows = model["surfaces"]
        cameras = [s["camera"] for s in camera_rows]
        if len(cameras) != len(set(cameras)) or not set(cameras).issubset(CAMERAS):
            raise ValueError("unexpected model camera")
        record["wrong_pixels"] = 0
        for s in camera_rows:
            camera = s["camera"]
            key = camera + "_" + label
            if key not in truth:
                record["wrong_pixels"] = None
                continue
            directory = source / ("predictions" + LABELS[label])
            if checksum(directory / "report.json") != row["report_sha256"]:
                raise ValueError("semantic run mismatch")
            index = json.loads((directory / "report.json").read_bytes())
            image, = [item for item in index["images"] if item["image"] == camera]
            path = directory / CASE / camera / "semantic.npz"
            if checksum(path) != image["semantic_sha256"]:
                raise ValueError("semantic artifact mismatch")
            sem = load_semantic_observation(path)
            det, = [d for d in sem.detections if d.local_id == s["local_id"]
                    and sem.queries[d.query_index].label == label]
            if sem.digest != s["semantic_digest"] or det.mask_digest != s["mask_digest"]:
                raise ValueError("surface and mask differ")
            uv = np.asarray(s["supported_uv"], dtype=int).reshape(-1, 2)
            if (uv < 0).any() or (uv >= det.mask.shape[::-1]).any():
                raise ValueError("out of bounds")
            support = np.zeros_like(det.mask)
            support[uv[:, 1], uv[:, 0]] = True
            if support.sum() != s["supported_pixels"] or (support & ~det.mask).any():
                raise ValueError("invalid pixel support")
            inside = cv2.erode(det.mask.astype("uint8"), np.ones((3, 3), np.uint8)).astype(bool)
            grade = counts(support, truth[key])
            record["wrong_pixels"] += grade["wrong"]
            surfaces.append(dict(label=label, mode=mode, camera=camera, baseline=counts(det.mask, truth[key]),
                                 supported=grade, interior=counts(support & inside, truth[key]),
                                 contour=counts(support & ~inside, truth[key])))
    return dict(schema="obj50-surface-grade-1", oracle_sha256=ORACLE, requests=requests, surfaces=surfaces,
                statuses=dict(Counter(r["status"] for r in requests)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "replay", "oracle", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    write(args.output, score(args.source, args.replay, args.oracle))
