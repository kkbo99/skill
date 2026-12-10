"""Replay the preregistered V4 + point merge, then score against frozen labels."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts.perception.evaluate_sem44 import (
    artifact_masks,
    checked_file,
    evaluate,
    iou,
    load_truth_planes,
    summarize,
    unique,
)
from scripts.perception.sem42_predict import checksum
from scripts.perception.sem44_joint import read_rows


def merge_masks(base, points, threshold):
    masks = list(base)
    origins = [[f"v4:{i}"] for i in range(len(base))]
    for identifier, mask in points:
        idx = next(
            (i for i, other in enumerate(masks) if iou(mask, other) >= threshold), None
        )
        if idx is None:
            origins.append([identifier])
            masks.append(mask)
        else:
            origins[idx].append(identifier)
    return masks, origins


def assignments(masks, truth):
    labels = np.unique(truth[truth > 0])
    matrix = np.zeros((len(masks), len(labels)))
    for i, mask in enumerate(masks):
        for j, label in enumerate(labels):
            matrix[i, j] = iou(mask, truth == label)
    valid = matrix >= 0.5
    rows, cols = linear_sum_assignment(
        np.where(valid, 1 + min(matrix.shape) + matrix, 0), maximize=True
    )
    return {int(r): int(labels[c]) for r, c in zip(rows, cols) if valid[r, c]}


def cluster_ranges(rows, point):
    """Descriptive image-cluster bootstrap on already seen regression scenes."""
    clusters = {}
    for row in rows:
        if row["scored"]:
            counts = clusters.setdefault(
                point[row["id"]]["image_sha256"], np.zeros(3, int)
            )
            counts += row["mask_counts"]
    rng = np.random.default_rng(49)
    values = np.asarray(list(clusters.values()))
    indices = rng.integers(len(values), size=(2000, len(values)))
    tp, fp, fn = values[indices].sum(axis=1).T
    summaries = {}
    for metric, denom in (("precision", tp + fp), ("recall", tp + fn)):
        valid = denom > 0
        summaries[metric] = {
            "defined_draws": int(valid.sum()),
            "percentiles_2_5_97_5": np.quantile(
                tp[valid] / denom[valid], [0.025, 0.975]
            ).tolist()
            if valid.any()
            else None,
        }
    return {"rgb_clusters": len(values), "draws": 2000, "seed": 49, **summaries}


def run(args):
    output = args.output
    config = json.loads(args.config.read_text())
    policy = json.loads(args.policy.read_text())
    if checksum(args.v4 / "rows.jsonl") != config["v4_rows_sha256"]:
        raise ValueError("V4 frozen rows differ")
    report = json.loads((args.point / "report.json").read_text())
    if (
        checksum(args.point / "rows.jsonl") != report["rows_sha256"]
        or checksum(args.config) != report["config_sha256"]
        or checksum(args.policy) != report["policy_sha256"]
    ):
        raise ValueError("point run digest or frozen policy mismatch")
    output.mkdir(parents=True, exist_ok=False)
    base, point = [read_rows(p / "rows.jsonl") for p in (args.v4, args.point)]
    if base.keys() != point.keys() or len(base) != 227:
        raise ValueError("incomplete matrix")
    combined = output / "rows.jsonl"
    with combined.open("x") as stream:
        for ident, row in point.items():
            old = base[ident]
            if any(row[k] != old[k] for k in ("id", "query", "image_sha256")):
                raise ValueError("different input for point and V4")
            shape = (row["height"], row["width"])
            a = artifact_masks(old, args.v4, shape)
            b = artifact_masks(row, args.point, shape)
            for call in row["calls"]:
                if "raw_file" in call:
                    with np.load(
                        checked_file(args.point, call["raw_file"], call["raw_sha256"]),
                        allow_pickle=False,
                    ) as native:
                        if native["out_obj_ids"].tolist() != call["returned_ids"]:
                            raise ValueError("incorrect native object ledger")
                        if (
                            "first_returned_ids" in call
                            and native["first_out_obj_ids"].tolist()
                            != call["first_returned_ids"]
                        ):
                            raise ValueError("incorrect first click ledger")
            for candidate, mask in zip(row["candidates"], b, strict=True):
                calls = [
                    c for c in row["calls"] if c["call_id"] == candidate["call_id"]
                ]
                if (
                    len(calls) != 1
                    or calls[0]["proposal_id"] != candidate["proposal_id"]
                ):
                    raise ValueError("detached point mask")
                call = calls[0]
                path = checked_file(args.point, call["raw_file"], call["raw_sha256"])
                with np.load(path, allow_pickle=False) as outputs:
                    index = candidate["source_index"]
                    if outputs["out_obj_ids"][index] != 1 or not np.array_equal(
                        outputs["out_binary_masks"][index], mask
                    ):
                        raise ValueError("mask differs from native obj_id return")
            masks, sources = merge_masks(
                a,
                [(c["mask_id"], m) for c, m in zip(row["candidates"], b, strict=True)],
                policy["duplicate_iou"],
            )
            path = output / (ident + ".npz")
            np.savez_compressed(
                path, masks=np.stack(masks) if masks else np.empty((0, *shape), bool)
            )
            merged = {
                "id": ident,
                "query": row["query"],
                "image_sha256": row["image_sha256"],
                "kept": list(range(len(masks))),
                "file": path.name,
                "sha256": checksum(path),
                "sources": sources,
                "legacy_mapping": "legacy_mapping_unavailable",
                "v4_kept": old["kept"],
                "v4_artifact": old["sha256"],
                "raw_native_points": row["raw_native_points"],
                "status": "candidate" if masks else "no_usable_mask",
            }
            stream.write(json.dumps(merged) + "\n")
    scores = {}
    for name, path in (
        ("v4", args.v4 / "rows.jsonl"),
        ("point", args.point / "rows.jsonl"),
        ("merged", combined),
    ):
        scores[name] = evaluate(args.frozen, path, "mask", args.flex)
        scored = scores[name]["rows"]
        scores[name]["descriptive_cluster_ranges"] = {
            split: cluster_ranges(
                [r for r in scored if split == "all" or r["split"] == split], point
            )
            for split in ["all", *scores[name]["by_split"]]
        }
        scores[name]["by_role"] = {
            role: summarize([r for r in scored if r["role"] == role], "mask")
            for role in sorted({r["role"] for r in scored})
        }
        scores[name]["by_split_and_label"] = {
            split: {
                label: summarize(
                    [r for r in scored if r["split"] == split and r["label"] == label],
                    "mask",
                )
                for label in sorted({r["label"] for r in scored if r["split"] == split})
            }
            for split in scores[name]["by_split"]
        }
        (output / (name + "-scores.json")).write_text(
            json.dumps(scores[name], indent=2) + "\n"
        )
    keyfile = args.frozen / "private/oracle.json"
    entries = json.loads(keyfile.read_text())["rows"]
    lock = json.loads(Path("config/perception/sem44-matrix-lock.json").read_text())
    truths, _, _ = load_truth_planes(unique(entries), keyfile, lock, args.flex)
    merged = read_rows(combined)
    breakdown = []
    for entry in entries:
        ident = entry["id"]
        row = point[ident]
        item = {k: entry[k] for k in ("id", "split", "role", "label", "scorable")}
        item.update(point_rows=[], calls=len(row["calls"]))
        breakdown.append(item)
        if not entry["scorable"]:
            continue
        truth = truths[ident]

        am = artifact_masks(base[ident], args.v4, truth.shape)
        bm = artifact_masks(merged[ident], output, truth.shape)
        old_match, new_match = assignments(am, truth), assignments(bm, truth)
        old_targets, new_targets = set(old_match.values()), set(new_match.values())
        old_fp, new_fp = (
            set(range(len(am))) - old_match.keys(),
            set(range(len(bm))) - new_match.keys(),
        )
        item.update(
            new_tp=sorted(new_targets - old_targets),
            lost_tp=sorted(old_targets - new_targets),
            new_fp=sorted(new_fp - old_fp),
            removed_fp=sorted(old_fp - new_fp),
        )
        targets_by_point = {}
        for c, m in zip(
            row["candidates"],
            artifact_masks(point[ident], args.point, truth.shape),
            strict=True,
        ):
            targets_by_point[c["call_id"]] = m
        for call in row["calls"]:
            x, y = map(int, call["pixel_xy"])
            target = int(truth[y, x])
            mask = targets_by_point.get(call["call_id"])
            overlap = iou(mask, truth == target) if target and mask is not None else 0.0
            item["point_rows"].append(
                {
                    "call_id": call["call_id"],
                    "target": target,
                    "same_target_iou": overlap,
                    "accepted": mask is not None,
                    "target_matched_in_v4": target in old_targets,
                }
            )
    (output / "paired.json").write_text(json.dumps(breakdown, indent=2) + "\n")
    counts = {}
    for split in ["all"] + sorted({r["split"] for r in breakdown}):
        selected = [
            r
            for r in breakdown
            if r["scorable"] and (r["split"] == split or split == "all")
        ]
        points = [p for r in selected for p in r["point_rows"]]
        opportunities = sum(
            len(
                {
                    p["target"]
                    for p in r["point_rows"]
                    if p["target"] and not p["target_matched_in_v4"]
                }
            )
            for r in selected
        )
        rescued = sum(
            len(
                set(r["new_tp"]) & {p["target"] for p in r["point_rows"] if p["target"]}
            )
            for r in selected
        )
        counts[split] = {
            k: sum(len(r[k]) for r in selected)
            for k in ("new_tp", "lost_tp", "new_fp", "removed_fp")
        }
        counts[split].update(
            v4_missed_targets_with_points=opportunities,
            recovered_pointed_misses=rescued,
            correct_points=sum(bool(p["target"]) for p in points),
            conditional_correct=sum(bool(p["same_target_iou"] >= 0.5) for p in points),
            incorrect_points=sum(not p["target"] for p in points),
            propagated_wrong_point=sum(
                not p["target"] and p["accepted"] for p in points
            ),
        )
    statuses = Counter(c["status"] for r in point.values() for c in r["calls"])
    (output / "paired-summary.json").write_text(
        json.dumps({"counts": counts, "call_status": statuses}, indent=2) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("frozen", "flex", "point", "v4", "output", "config", "policy"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
