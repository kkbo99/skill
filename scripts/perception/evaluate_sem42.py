"""Evaluate saved SEM-42 image predictions against a separately opened simulation Oracle."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from dexdemo.perception.rgbd import load_observation
from scripts.perception.evaluate import mask_metrics
from scripts.perception.evaluate_sam31 import TARGETS


MASK_IOU_THRESHOLD = .5
SCORE_THRESHOLD = .5
DUPLICATE_IOU_THRESHOLD = .8
GEOMETRY_LABEL = 5  # MuJoCo mjOBJ_GEOM in the capture's segmentation image.
INSTANCE_GEOMETRIES = {
    **{label.replace(" ", "_"): groups for label, groups in TARGETS.items()},
    "trash_can": (("bin_shell_proxy", "lid_proxy", "bin_pedal_proxy", "bin_handle_proxy"),),
    "trash_can_lid": (("lid_proxy", "bin_handle_proxy"),),
    "dishcloth": (("dishcloth",),),
    "stapler": (("stapler_base", "stapler_top", "stapler_hinge"),),
    "sponge": (("sponge",),),
}
LEGACY_PARTS = {"cup_handle": "cup", "trash_can_lid": "trash_can"}
LEGACY_NEGATIVES = {"banana", "stapler"}
COUNT_FIELDS = ("true_positives", "false_positives", "false_negatives")


def normalize_prompt(value):
    if isinstance(value, str):
        label = "_".join(value.lower().split())
        parent = LEGACY_PARTS.get(label)
        role = "part" if parent else "negative" if label in LEGACY_NEGATIVES else "object"
        value = dict(text=value, label=label, role=role, parent=parent)
    text, label, role, parent = value["text"], value["label"], value["role"], value.get("parent")
    if any(not isinstance(field, str) or not field.strip() for field in (text, label)):
        raise ValueError("Prompt text and canonical label are required")
    if role not in {"object", "part", "negative"}:
        raise ValueError("Invalid prompt role")
    if (role == "part" and (not isinstance(parent, str) or not parent.strip() or parent == label)
            or role != "part" and parent is not None):
        raise ValueError("A part prompt needs a distinct parent canonical label")
    return dict(text=text, label=label, role=role, parent=parent)


def path_component(value):
    if not isinstance(value, str) or not value or value in {".", ".."} or Path(value).name != value:
        raise ValueError("Invalid case, image or scene identifier")
    return value


def manifest_entries(manifest, report):
    if report["manifest_sha256"] != sha256(manifest).hexdigest():
        raise ValueError("Prediction manifest digest differs from evaluation manifest")
    if report.get("policy", {}).get("score_threshold") != SCORE_THRESHOLD:
        raise ValueError(f"Prediction run must use the frozen score threshold {SCORE_THRESHOLD}")
    expected, tracking_cases = {}, []
    for case in json.loads(manifest)["cases"]:
        case_id = path_component(case["id"])
        if case.get("tracking"):
            tracking_cases.append(case_id)
            continue
        scene = path_component(case["scene"])
        prompts = [normalize_prompt(value) for value in case["prompts"]]
        for name in case["images"]:
            image = path_component(name)
            for index, prompt in enumerate(prompts):
                key = (case_id, image, index)
                if key in expected:
                    raise ValueError("Evaluation manifest repeats a case/image/prompt")
                expected[key] = (scene, prompt)
    rows = {(row["case"], row["image"], row["prompt_index"]): row for row in report["rows"]}
    if not expected or rows.keys() != expected.keys() or len(rows) != len(report["rows"]):
        raise ValueError("Prediction row coverage differs from evaluation manifest")
    for key, (scene, prompt) in expected.items():
        row = rows[key]
        if (type(row["prompt_index"]) is not int or row["scene"] != scene or row["prompt"] != prompt["text"]):
            raise ValueError("Prediction row scene or prompt differs from evaluation manifest")
    return expected, rows, tracking_cases


def read_oracle(path, frame, observation_sha256):
    archive = path.read_bytes()
    with np.load(BytesIO(archive), allow_pickle=False) as source:
        if (source["schema_version"].item() != "oracle-1"
                or source["scene_version"].item() != frame.scene_version
                or source["stamp_ns"].item() != frame.depth_time_ns
                or source["camera"].item() != frame.camera
                or source["observation_sha256"].item() != observation_sha256):
            raise ValueError("Oracle and observation do not bind to the same capture")
        labels, names = source["labels"], source["geom_name"]
    if (labels.shape != (*frame.valid.shape, 2) or labels.dtype.kind not in "iu"
            or names.ndim != 1 or names.dtype.kind != "U"):
        raise ValueError("Oracle segmentation does not align with the observation")
    visible_geom_ids = labels[..., 0][labels[..., 1] == GEOMETRY_LABEL]
    if np.any((visible_geom_ids < 0) | (visible_geom_ids >= len(names))):
        raise ValueError("Oracle segmentation contains unknown geometry IDs")
    return labels, names, sha256(archive).hexdigest()


def read_prediction(path, frame, row, observation_sha256):
    if row["observation_sha256"] != observation_sha256:
        raise ValueError("Prediction observation digest differs from evaluation observation")
    image = (path / "rgb.png").read_bytes()
    archive = (path / "predictions.npz").read_bytes()
    if sha256(image).hexdigest() != row["rgb_sha256"] or sha256(archive).hexdigest() != row["predictions_sha256"]:
        raise ValueError("Prediction artifact digest differs from its run record")
    rgb = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if rgb is None or rgb.shape != frame.rgb.shape or not np.array_equal(rgb[..., ::-1], frame.rgb):
        raise ValueError("Prediction RGB differs from the observation")
    with np.load(BytesIO(archive), allow_pickle=False) as source:
        masks, boxes, scores, ids = (source[key] for key in ("masks", "boxes_xyxy", "scores", "ids"))
    if masks.ndim != 3 or masks.shape[1:] != frame.valid.shape or masks.dtype != bool:
        raise ValueError("Prediction Boolean masks must use native resolution")
    count = len(masks)
    if (boxes.shape != (count, 4) or scores.shape != (count,) or ids.shape != (count,)
            or boxes.dtype.kind not in "fiu" or scores.dtype.kind not in "fiu"
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or ids.dtype.kind not in "iu" or len(np.unique(ids)) != count):
        raise ValueError("Prediction instance fields are inconsistent")
    routing = row.get("routing")
    if routing is not None and (
        len(routing) != count
        or any(type(entry["raw_index"]) is not int or not isinstance(entry["reason"], str) for entry in routing)
        or {entry["raw_index"] for entry in routing} != set(range(count))
    ):
        raise ValueError("Routing coverage differs from the set of raw prediction indices")
    selected = scores >= SCORE_THRESHOLD
    return masks[selected], ids[selected], count, Counter(entry["reason"] for entry in routing) if routing is not None else None


def target_plane(segmentation, names, prompt):
    plane = np.zeros(segmentation.shape[:2], dtype=np.int32)
    label, role = prompt["label"], prompt["role"]
    groups = INSTANCE_GEOMETRIES.get(label, ((label, f"{label}_visual", f"{label}_proxy"),))
    geometry_ids = [np.flatnonzero(np.isin(names, group)) for group in groups]
    present = any(len(indices) for indices in geometry_ids)
    if role == "negative" and present:
        raise ValueError(f"Negative prompt has matching Oracle geometry for {label!r}")
    if role == "part" and not present:
        return None
    if role == "object" and not present:
        raise ValueError(f"No Oracle geometry mapping for positive label {label!r}")
    is_geom = segmentation[..., 1] == GEOMETRY_LABEL
    for index, indices in enumerate(geometry_ids, 1):
        plane[is_geom & np.isin(segmentation[..., 0], indices)] = index
    return plane


def duplicate_pairs(masks, ids):
    pairs = []
    for (left_id, left), (right_id, right) in combinations(zip(ids, masks), 2):
        intersection = np.count_nonzero(left & right)
        iou = intersection / np.count_nonzero(left | right) if intersection else 0.0
        if iou >= DUPLICATE_IOU_THRESHOLD:
            pairs.append({"prediction_ids": [int(left_id), int(right_id)], "iou": iou})
    return pairs


def parent_evidence(group, child, child_masks, child_ids):
    parents = [(row, masks, ids) for row, masks, ids in group
               if row["label"] == child["parent"] and row["role"] == "object"]
    pairs = []
    for row, parent_masks, parent_ids in parents:
        for child_id, child_mask in zip(child_ids, child_masks):
            child_area = np.count_nonzero(child_mask)
            for parent_id, parent_mask in zip(parent_ids, parent_masks):
                overlap = np.count_nonzero(child_mask & parent_mask)
                pairs.append(dict(child_prediction_id=int(child_id), parent_prediction_id=int(parent_id),
                                  parent_prompt_index=row["prompt_index"],
                                  containment=overlap / child_area if child_area else None))
    return dict(parent_label=child["parent"], parent_prompt_found=bool(parents), pairs=pairs)


def summarize(rows):
    scored = [row for row in rows if row["status"] == "scored"]
    tp, fp, fn = (sum(row[field] for row in scored) for field in COUNT_FIELDS)
    ious = [iou for row in scored for iou in row["matched_ious"]]
    negatives = [row for row in scored if row["role"] == "negative"]
    false_alarms = sum(not row["negative_clean"] for row in negatives)
    routing = Counter()
    for row in rows:
        routing.update(row["routing_counts"] or {})
    return dict(rows=len(rows), scored_rows=len(scored), unscored_rows=len(rows) - len(scored),
                true_positives=tp, false_positives=fp, false_negatives=fn,
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
                mean_matched_iou=sum(ious) / len(ious) if ious else None,
                negative_rows=len(negatives), negative_false_alarm_rows=false_alarms,
                negative_false_alarm_rate=false_alarms / len(negatives) if negatives else None,
                negative_false_positive_instances=sum(row["false_positives"] for row in negatives),
                raw_proposals=sum(row["raw_proposals"] for row in rows),
                predictions=sum(row["predictions"] for row in rows),
                routing_rows=sum(row["routing_counts"] is not None for row in rows),
                routing_counts=dict(routing),
                same_prompt_duplicate_pairs=sum(len(row["same_prompt_duplicate_pairs"]) for row in rows))


def grouped_metrics(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {name: summarize(group) for name, group in groups.items()}


def evaluate(manifest, run, capture):
    manifest = manifest.read_bytes()
    report_bytes = (run / "report.json").read_bytes()
    entries, prediction_rows, tracking_cases = manifest_entries(manifest, json.loads(report_bytes))
    groups = defaultdict(list)
    for (case, image, index), (scene, prompt) in entries.items():
        groups[case, scene, image].append((index, prompt, prediction_rows[case, image, index]))
    results = []
    for (case, scene, image), prompts in groups.items():
        archive = Path(scene) / (image + ".npz")
        observation = (capture / "observations" / archive).read_bytes()
        frame = load_observation(BytesIO(observation))
        digest = sha256(observation).hexdigest()
        predictions = [
            read_prediction(run / case / image / f"{index:02d}", frame, prediction, digest)
            for index, _, prediction in prompts
        ]
        segmentation, names, oracle_digest = read_oracle(capture / "oracle" / archive, frame, digest)
        group = []
        for (index, prompt, prediction), (masks, ids, raw_count, routing) in zip(prompts, predictions):
            truth = target_plane(segmentation, names, prompt)
            row = dict(case=case, scene=scene, image=image, prompt_index=index, prompt=prompt["text"],
                       label=prompt["label"], role=prompt["role"], parent=prompt["parent"],
                       observation_sha256=digest, oracle_sha256=oracle_digest,
                       rgb_sha256=prediction["rgb_sha256"], predictions_sha256=prediction["predictions_sha256"],
                       raw_proposals=raw_count, predictions=len(masks), routing_counts=routing,
                       same_prompt_duplicate_pairs=duplicate_pairs(masks, ids))
            if truth is None:
                row.update(status="unscored", reason="no independent part mask", matched_ious=[],
                           mean_matched_iou=None, precision=None, recall=None)
            else:
                row.update(status="scored", **mask_metrics(list(masks), truth, min_iou=MASK_IOU_THRESHOLD))
                ious = row["matched_ious"]
                row["mean_matched_iou"] = sum(ious) / len(ious) if ious else None
            if row["role"] == "negative":
                row["negative_clean"] = len(masks) == 0
            group.append((row, masks, ids))
        for row, masks, ids in group:
            if row["role"] == "part":
                row["parent_evidence"] = parent_evidence(group, row, masks, ids)
            results.append(row)
    return dict(schema_version="sem42-evaluation-1", manifest_sha256=sha256(manifest).hexdigest(),
                prediction_report_sha256=sha256(report_bytes).hexdigest(), mask_iou_threshold=MASK_IOU_THRESHOLD,
                score_threshold=SCORE_THRESHOLD, duplicate_iou_threshold=DUPLICATE_IOU_THRESHOLD,
                skipped_tracking_cases=tracking_cases,
                aggregate=summarize(results), per_case=grouped_metrics(results, "case"),
                per_scene=grouped_metrics(results, "scene"), per_prompt=grouped_metrics(results, "prompt"),
                per_role=grouped_metrics(results, "role"), rows=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.manifest, args.run, args.capture)
    with args.output.open("x") as output:
        output.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
