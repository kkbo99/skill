"""Evaluate bound VLM/SAM artifacts without eliminating missing trials from the ledger."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.perception.evaluate import mask_metrics
from scripts.perception.sem44_freeze import digest


def unique(rows):
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate trial ID")
    return result


def checked_file(root, relative, expected):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or digest(path) != expected:
        raise ValueError("artifact path or digest mismatch")
    return path


def read_rows(path):
    return unique([json.loads(line) for line in path.read_text().splitlines()])


def artifact_masks(row, root, shape):
    if "file" in row:
        path = checked_file(root, row["file"], row["sha256"])
        with np.load(path, allow_pickle=False) as archive:
            all_masks = archive["masks"]
        kept = row["kept"]
        if any(type(i) != int or not 0 <= i < len(all_masks) for i in kept) or len(set(kept)) != len(kept):
            raise ValueError("invalid selected mask index")
        if all_masks.dtype != bool or all_masks.shape[1:] != shape:
            raise ValueError("native mask array mismatch")
        return list(all_masks[kept])
    masks = []
    for item in row.get("candidates", []):
        if "mask_path" not in item:
            continue
        path = checked_file(root, item["mask_path"], item["mask_sha256"])
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None or mask.shape != shape or not np.isin(mask, [0, 255]).all():
            raise ValueError("invalid mask bitmap")
        masks.append(mask != 0)
    return masks


def load_historical(root, keys, batch, inputs):
    root = root.resolve()
    rows = {}
    for split, name in [
        ("historical", "historical"),
        ("development", "development"),
        ("prior_holdout", "holdout"),
    ]:
        folder = root / (name + "-hybrid")
        report = json.loads((folder / "report.json").read_bytes())
        entries = {(r["case"], r["image"], r["prompt_index"]): r for r in report["rows"]}
        for ident, k in keys.items():
            if k["split"] != split:
                continue
            r = entries.pop((k["case"], k["view"], k["prompt_index"]))
            if r["observation_sha256"] != k["observation_sha256"] or r["prompt"] != batch[ident]["query"]:
                raise ValueError("historical row differs from frozen request")
            base = folder / r["case"] / r["image"] / f"{r['prompt_index']:02d}"
            rgb = checked_file(base, "rgb.png", r["rgb_sha256"])
            if not np.array_equal(cv2.imread(str(rgb)), cv2.imread(str(inputs / batch[ident]["image"]))):
                raise ValueError("historical RGB differs from frozen image")
            preds = checked_file(base, "predictions.npz", r["predictions_sha256"])
            with np.load(preds, allow_pickle=False) as f:
                kept = np.flatnonzero(f["scores"] >= 0.5).tolist()
            rows[ident] = dict(
                id=ident,
                image_sha256=batch[ident]["image_sha256"],
                query=r["prompt"],
                file=str(preds.relative_to(root)),
                sha256=r["predictions_sha256"],
                kept=kept,
                latency_ms=r["latency_ms"],
                status="historical_run",
                route=r["route"],
            )
        if entries:
            raise ValueError("unexpected rows in historical run")
    return rows


def rate(a, b):
    return a / b if b else None


def iou(mask, other):
    return rate(np.count_nonzero(mask & other), np.count_nonzero(mask | other)) or 0.0


def rectangle(box, shape):
    x1, y1, x2, y2 = box
    if not np.isfinite(box).all() or not (0 <= x1 < x2 <= shape[1] and 0 <= y1 < y2 <= shape[0]):
        raise ValueError("bounding box does not lie in native image")
    result = np.zeros(shape, dtype=bool)
    result[int(np.floor(y1)) : int(np.ceil(y2)), int(np.floor(x1)) : int(np.ceil(x2))] = True
    return result


def box_scores(boxes, truth):
    from scipy.optimize import linear_sum_assignment

    gt = []
    for i in np.unique(truth[truth > 0]):
        yy, xx = np.nonzero(truth == i)
        gt.append(rectangle([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1], truth.shape))
    pair = np.zeros((len(boxes), len(gt)))
    for i, box in enumerate(boxes):
        pred = rectangle(box, truth.shape)
        pair[i] = [iou(pred, g) for g in gt]
    valid = pair >= 0.5
    a, b = linear_sum_assignment(np.where(valid, 1 + min(pair.shape) + pair, 0), maximize=True)
    tp = int(valid[a, b].sum())
    return [tp, len(boxes) - tp, len(gt) - tp]


def row_score(r, req, entry, truth, parents, root, modality):
    shape = (req["height"], req["width"])
    if r is not None and (r["image_sha256"], r["query"]) != (req["image_sha256"], req["query"]):
        raise ValueError("prediction image/query mismatch")
    present = r is not None
    r = r or {}
    masks = artifact_masks(r, root, shape)
    candidates = r.get("candidates", [])
    boxes = [item["bbox_xyxy"] for item in candidates if "bbox_xyxy" in item]
    points = list(r.get("raw_native_points", [])) + [i["point_xy"] for i in candidates if "point_xy" in i]
    for p in points:
        if (
            len(p) != 2
            or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in p)
            or not (0 <= p[0] < shape[1] and 0 <= p[1] < shape[0])
        ):
            raise ValueError("point outside native image")
    if "file" in r:
        for m in masks:
            yy, xx = np.nonzero(m)
            if not len(xx):
                raise ValueError("empty selected mask")
            boxes.append([int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)])
    det_status = r.get("statuses", {}).get("segment", r.get("status", "missing_run"))
    errors = {"error", "invalid_input", "inference_error", "invalid_output", "invalid_response"}
    complete = present and det_status not in errors
    result = dict(
        id=req["id"],
        split=entry["split"],
        case=entry["case"],
        view=entry["view"],
        query=req["query"],
        label=entry["label"],
        role=entry["role"],
        present=present,
        complete=complete,
        status=det_status,
        native_statuses=r.get("statuses"),
        masks=len(masks),
        boxes=len(boxes),
        points=len(points),
        point_requested=modality == "box" or "raw_native_points" in r,
        target_instances=None,
        mask_counts=None,
        box_counts=None,
        matched_ious=[],
        point_hits=0,
        distinct_point_targets=0,
        confused_part_proposals=0,
        part_proposals=0,
        parent_scorable=parents is not None,
        point_false_part_hits=0,
        scored=truth is not None,
        route=r.get("route"),
        native_timing=r.get("native_timing"),
        timing={
            k: r[k]
            for k in (
                "latency_ms",
                "image_encode_ms",
                "batch_count",
                "batch_gpu_wall_ms",
                "batch_cpu_generate_wall_ms",
                "batch_preprocess_wall_ms",
                "peak_cuda_bytes",
            )
            if k in r
        },
    )
    if truth is None:
        return result
    if truth.shape != shape:
        raise ValueError("ground truth dimensions differ")
    n = len(np.unique(truth[truth > 0]))
    result["target_instances"] = n
    if modality == "mask":
        v = mask_metrics(masks, truth)
        result["mask_counts"] = [v[k] for k in ("true_positives", "false_positives", "false_negatives")]
        result["matched_ious"] = v["matched_ious"]
    result["box_counts"] = box_scores(boxes, truth)
    indices = [int(truth[int(y), int(x)]) for x, y in points]
    result["point_hits"] = sum(i > 0 for i in indices)
    result["distinct_point_targets"] = len(set(indices) - {0})
    if parents is not None:
        other = [parents == i for i in np.unique(parents[parents > 0])]
        parts = [truth == i for i in np.unique(truth[truth > 0])]
        proposals = masks if modality == "mask" else [rectangle(b, shape) for b in boxes]
        for mask in proposals:
            whole = max((iou(mask, p) for p in other), default=0)
            part = max((iou(mask, p) for p in parts), default=0)
            result["confused_part_proposals"] += int(whole >= 0.5 and whole > part)
        result["part_proposals"] = len(proposals)
        result["point_false_part_hits"] = int(
            sum(parents[int(y), int(x)] > 0 and truth[int(y), int(x)] == 0 for x, y in points)
        )
    return result


def prf(counts):
    tp, fp, fn = map(int, counts)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=rate(tp, tp + fp),
        recall=rate(tp, tp + fn),
        f1=rate(2 * tp, 2 * tp + fp + fn),
    )


def latency_summary(rows):
    samples = {}
    for row in rows:
        for name, value in row["timing"].items():
            if value is not None and name != "batch_count":
                samples.setdefault(name, []).append(value)
        for mode, readings in (row.get("native_timing") or {}).items():
            for name, value in readings.items():
                samples.setdefault(mode + "_" + name, []).append(value)
    return {
        name: dict(
            n=len(values),
            p50=float(np.median(values)),
            p95=float(np.quantile(values, 0.95)),
            max=float(max(values)),
        )
        for name, values in samples.items()
    }


def summarize(rows, modality):
    scored = [r for r in rows if r["scored"]]
    negative = [r for r in scored if r["role"] == "negative"]
    completed_neg = [r for r in negative if r["complete"]]
    fp_neg = sum((r["masks"] if modality == "mask" else r["boxes"]) > 0 for r in completed_neg)
    hit = sum(r["point_hits"] for r in scored)
    total_points = sum(r["points"] for r in scored)
    targets = sum(r["target_instances"] for r in scored)
    point_targets = sum(r["target_instances"] for r in scored if r["point_requested"])
    matched = [v for r in scored for v in r["matched_ious"]]
    summary = dict(
        rows=len(rows),
        request_timing=latency_summary(rows),
        scored_rows=len(scored),
        completed=sum(r["complete"] for r in rows),
        missing_run=sum(not r["present"] for r in rows),
        status_counts=dict(Counter(r["status"] for r in rows)),
        target_instances=targets,
        visible_positive_rows=sum(r["target_instances"] > 0 for r in scored),
        mean_matched_mask_iou=rate(sum(matched), len(matched)),
        matched_mask_count=len(matched),
        mean_mask_iou_all_targets=rate(sum(matched), targets) if modality == "mask" else None,
        negative_rows=len(negative),
        completed_negative_rows=len(completed_neg),
        negative_false_alarm_rows=fp_neg,
        negative_false_alarm_rate=rate(fp_neg, len(completed_neg)),
        negative_unknown_rows=len(negative) - len(completed_neg),
        point_hits=hit,
        points_submitted=total_points,
        point_hit_rate=rate(hit, total_points),
        distinct_point_targets=sum(r["distinct_point_targets"] for r in scored),
        point_requested_targets=point_targets,
        point_target_recall=rate(sum(r["distinct_point_targets"] for r in scored), point_targets),
        part_confusions=sum(r["confused_part_proposals"] for r in scored),
        part_proposals=sum(r["part_proposals"] for r in scored),
    )
    summary["part_confusion_rate"] = rate(summary["part_confusions"], summary["part_proposals"])
    for metric in ("mask_counts", "box_counts"):
        if metric == "mask_counts" and modality != "mask":
            continue
        counts = [r[metric] for r in scored]
        summary[metric] = prf([sum(v[j] for v in counts) for j in range(3)])
        completed_counts = [r[metric] for r in scored if r["complete"]]
        summary[metric + "_completed"] = prf([sum(v[j] for v in completed_counts) for j in range(3)])
    return summary


def key_digest(rows):
    portable = [{k: v for k, v in row.items() if k not in {"observation", "oracle"}} for row in rows]
    return sha256(json.dumps(portable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_truth_planes(keys, keyfile, lock, flex):
    truths = {}
    supplemental = {}
    for i, k in keys.items():
        if not k["scorable"]:
            truths[i] = None
            continue
        p = checked_file(keyfile.parent, k["truth"], k["truth_sha256"])
        if k["scene"] == "worker_c_c1" and k["label"] == "dishcloth":
            if flex is None or not (flex / (k["view"] + ".npz")).exists():
                truths[i] = None
                continue
            p = flex / (k["view"] + ".npz")
            with np.load(p, allow_pickle=False) as f:
                if f["observation_sha256"].item() != k["observation_sha256"]:
                    raise ValueError("flex key observation mismatch")
            supplemental[i] = digest(p)
            if supplemental[i] != lock["cloth_color_supplement_sha256"][p.name]:
                raise ValueError("unregistered flex supplement")
        with np.load(p, allow_pickle=False) as f:
            truths[i] = f["instances"]
    parents = {
        (k["split"], k["case"], k["view"], k["label"]): truths[i]
        for i, k in keys.items()
        if k["role"] == "object"
    }
    return truths, parents, supplemental


def evaluate(frozen, predictions, kind, flex=None):
    lock = json.loads(Path("config/perception/sem44-matrix-lock.json").read_bytes())
    manifest = frozen / "inputs/batch.json"
    requests = unique(json.loads(manifest.read_bytes())["rows"])
    keyfile = frozen / "private/oracle.json"
    key = json.loads(keyfile.read_bytes())
    if (
        digest(manifest) != lock["model_inputs"]["batch.json"]
        or key_digest(key["rows"]) != lock["key_sha256"]
    ):
        raise ValueError("frozen request or independent oracle key differs from the matrix lock")
    keys = unique(key["rows"])
    if key["batch_sha256"] != digest(manifest) or keys.keys() != requests.keys():
        raise ValueError("evaluation key mismatch")
    if kind == "historical":
        root = predictions
        pred = load_historical(root, keys, requests, manifest.parent)
    elif predictions is None:
        root, pred = frozen, {}
    else:
        root = predictions.parent
        pred = read_rows(predictions)
        if any("raw_sha256" in r and "raw_native_points" in r for r in pred.values()):
            raw = read_rows(root / "raw.jsonl")
            if raw.keys() != pred.keys():
                raise ValueError("native raw and parsed trial coverage mismatch")
            for ident, r in pred.items():
                record = raw[ident]
                encoded = json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
                if sha256(encoded).hexdigest() != r["raw_sha256"]:
                    raise ValueError("raw generation digest mismatch")
                r["native_timing"] = {
                    mode: {
                        k: value
                        for k, value in record.get(mode, {}).items()
                        if k.endswith("_ms") or k.startswith("peak_gpu_")
                    }
                    for mode in ("segment", "point")
                }
    if pred.keys() - keys.keys():
        raise ValueError("predictions contain unexpected ids")
    truths, parents, supplemental = load_truth_planes(keys, keyfile, lock, flex)
    modality = "box" if kind == "box" else "mask"
    rows = [
        row_score(
            pred.get(i),
            req,
            keys[i],
            truths[i],
            parents.get((keys[i]["split"], keys[i]["case"], keys[i]["view"], keys[i]["parent"])),
            root,
            modality,
        )
        for i, req in requests.items()
    ]
    return dict(
        batch_sha256=digest(manifest),
        oracle_key_sha256=digest(keyfile),
        flex_supplement=supplemental,
        prediction_sha256=digest(predictions) if predictions and predictions.is_file() else None,
        historical_reports=(
            {
                name: digest(predictions / (name + "-hybrid") / "report.json")
                for name in ("historical", "development", "holdout")
            }
            if kind == "historical"
            else None
        ),
        modality=modality,
        aggregate=summarize(rows, modality),
        by_split={
            sp: summarize([r for r in rows if r["split"] == sp], modality)
            for sp in sorted({r["split"] for r in rows})
        },
        by_query={
            q: summarize([r for r in rows if r["query"] == q], modality)
            for q in sorted({r["query"] for r in rows})
        },
        rows=rows,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("frozen", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--kind", choices=["historical", "mask", "box"], required=True)
    cli.add_argument("--flex", type=Path)
    args = cli.parse_args()
    result = evaluate(args.frozen, args.predictions, args.kind, args.flex)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
