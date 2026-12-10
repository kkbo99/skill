"""Score C1 SAM paths against the frozen oracle after inference and pair by target or FP mask."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from dexdemo.perception.rgbd import array_digest
from dexdemo.perception.semantic_lineage import deduplicate
from scripts.perception.evaluate_sem44 import artifact_masks, checked_file, iou, key_digest, load_truth_planes, prf, unique
from scripts.perception.evaluate_sem49_concept import classify
from scripts.perception.sem42_predict import POLICY, checksum
from scripts.perception.sem44_joint import read_rows
from scripts.perception.sem49_point import local_mask


def selected(row, root):
    branch = row["result"]
    if branch["status"] == "error":
        raise ValueError("incomplete SAM path")
    masks = []
    for call in branch["calls"]:
        if not call["terminal"]:
            continue
        with np.load(checked_file(root, call["artifact"], call["sha256"]), allow_pickle=False) as raw:
            for item in call["returns"]:
                mask = raw["masks" if row["arm"] == "box" else "out_binary_masks"][item["index"]]
                if array_digest(mask) != item["mask_digest"]:
                    raise ValueError("changed SAM mask")
                if branch["decisions"][item["mask_id"]]["reason"] == "kept_for_diagnosis":
                    masks.append(mask)
    return masks


def molmo_point(row, root):
    items, masks = [], []
    for call in row["calls"]:
        if "raw_file" not in call:
            if call.get("attempted") and call["status"] == "inference_error":
                raise ValueError("incomplete historical point output")
            continue
        with np.load(checked_file(root, call["raw_file"], call["raw_sha256"]), allow_pickle=False) as raw:
            idx, mask = local_mask(raw, 1)
            x, y = call["pixel_xy"]
            if call["status"] == "retained" and idx is not None and mask[int(y), int(x)]:
                masks.append(mask)
                items.append(dict(mask_id=call["call_id"], mask_digest=array_digest(mask),
                                  score=float(raw["out_probs"][idx])))
    decisions = deduplicate(items, masks, POLICY["score_threshold"], POLICY["duplicate_iou"])
    return [m for m, item in zip(masks, items) if decisions[item["mask_id"]]["reason"] == "kept_for_diagnosis"]


def pair(before, after, bm, am):
    bt, at = [{r["target_id"] for r in records if r["outcome"] == "tp"} for records in (before, after)]
    bf, af = [[i for i, r in enumerate(records) if r["outcome"] == "fp"] for records in (before, after)]
    overlaps = np.zeros((len(bf), len(af)))
    for i, left in enumerate(bf):
        for j, right in enumerate(af):
            overlaps[i, j] = iou(bm[left], am[right])
    eligible = overlaps >= .5
    x, y = linear_sum_assignment(np.where(eligible, 1 + min(overlaps.shape) + overlaps, 0), maximize=True)
    kept = [(bf[i], af[j]) for i, j in zip(x, y) if eligible[i, j]]
    return dict(new_tp=sorted(at - bt), lost_tp=sorted(bt - at), retained_fp=kept,
                new_fp=sorted(set(af) - {j for _, j in kept}), removed_fp=sorted(set(bf) - {i for i, _ in kept}))


def summarize(rows, arm):
    records = [r for row in rows for r in row["scores"][arm]]
    targets = sum(row["targets"] for row in rows)
    hits = [r["matched_iou"] for r in records if r["outcome"] == "tp"]
    return dict(rows=len(rows), targets=targets, **prf((len(hits), len(records)-len(hits), targets-len(hits))),
                matched_iou=float(np.mean(hits)) if hits else None, target_iou=sum(hits)/targets if targets else None,
                fp_reasons=dict(Counter(r["fp_class"] for r in records if r["outcome"] == "fp")))


def visualize(path, image, truth, masks, caption):
    frames = []
    for planes, color in (([truth == v for v in np.unique(truth) if v], [0, 190, 255]),
                          (masks, [255, 110, 30])):
        pixels = np.asarray(image).copy()
        for mask in planes:
            pixels[mask] = pixels[mask] * .45 + np.asarray(color) * .55
        frames.append(Image.fromarray(pixels))
    panel = Image.new("RGB", (image.width * 2, image.height + 24))
    for i, frame in enumerate(frames):
        panel.paste(frame, (image.width * i, 24))
    draw = ImageDraw.Draw(panel)
    draw.text((4, 4), "Frozen target | " + caption, fill="white")
    draw.text((image.width + 4, 4), "Selected SAM masks", fill="white")
    panel.save(path)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    historical = args.historical
    frozen = historical / "frozen"
    oracle = frozen / "private/oracle.json"
    key = json.loads(oracle.read_bytes())
    lock = json.loads(Path("config/perception/sem44-matrix-lock.json").read_bytes())
    if key_digest(key["rows"]) != lock["key_sha256"] or checksum(frozen / "inputs/batch.json") != key["batch_sha256"]:
        raise ValueError("unregistered historical matrix")
    keys = {k: v for k, v in unique(key["rows"]).items() if v["scene"] == "worker_c_c1"}
    if list(keys) != [f"r{i:04d}" for i in range(161, 183)]:
        raise ValueError("incomplete C1")
    truths, parents, _ = load_truth_planes(keys, oracle, lock, historical / "flex-key-v3")
    inputs = read_rows(frozen / "inputs/rows.jsonl")
    roots = dict(v0=historical / "artifacts/v0", v2=historical / "sam/v2",
                 v3=historical / "artifacts/v3", v4=historical / "sam/v4", v5=historical / "artifacts/v5",
                 molmo_single=args.point_root / "full", molmo_repeat=args.point_root / "repeat-full")
    base = {arm: read_rows(root / ("candidates.jsonl" if arm == "v3" else "rows.jsonl"))
            for arm, root in roots.items()}
    review = read_rows(args.review / "rows.jsonl")
    sam = {}
    for root in args.sam:
        checked = json.loads((root / "report.json").read_bytes())
        if checksum(root / "rows.jsonl") != checked["rows_sha256"]:
            raise ValueError("SAM output digest differs")
        for line in (root / "rows.jsonl").read_text().splitlines():
            row = json.loads(line)
            index = (row["arm"], row["id"])
            if index in sam:
                raise ValueError("duplicate SAM row")
            sam[index] = row, root
    astra_arms = ("point", "point_repeat", "box")
    arms = (*astra_arms, "qwen_point", "qwen_point_repeat")
    if sam.keys() != {(a, k) for a in arms for k in keys}:
        raise ValueError("incomplete SAM ledgers")
    ledger, timings = [], defaultdict(list)
    for ident, k in keys.items():
        req, truth = inputs[ident], truths[ident]
        other = {v["label"]: truths[i] for i, v in keys.items()
                 if v["view"] == k["view"] and v["label"] != k["label"] and v["role"] != "negative"}
        parent = parents.get((k["split"], k["case"], k["view"], k["parent"]))
        masks, pairs, sam_status = {}, {}, {}
        for arm, root in roots.items():
            r = base[arm][ident]
            if any(req[n] != r[n] for n in ("id", "image_sha256", "query")):
                raise ValueError("historical RGB/query mismatch")
            masks[arm] = molmo_point(r, root) if arm.startswith("molmo") else artifact_masks(r, root, truth.shape)
        old = base["v4"][ident]["kept"]
        for s3 in ("s3a", "s3b"):
            reviewed = review[ident]["candidates"]
            if sorted(i["mask_index"] for i in reviewed) != sorted(old):
                raise ValueError("incomplete V4 candidate review")
            masks[s3] = [masks["v4"][old.index(i["mask_index"])] for i in reviewed if i["reviews"][s3]["decision"] == "yes"]
        for arm in arms:
            r, root = sam[arm, ident]
            if any(req[n] != r[n] for n in ("id", "image_sha256", "query")):
                raise ValueError("SAM input drift")
            masks[arm] = selected(r, root)
            stage_times = [r["sam_sync_ms"], r["sam_wall_ms"]]
            if r["api_seconds"] is not None:
                stage_times.append(r["api_seconds"] * 1000 + r["sam_wall_ms"])
            timings[arm].append(stage_times)
            sam_status[arm] = dict(api=r["api_status"], locator=r["locator_status"], sam=r["result"]["status"],
                                   call_status=[c["status"] for c in r["result"]["calls"]])
        scores = {a: classify(m, truth, parent, other, k["role"]) for a, m in masks.items()}
        for a in astra_arms:
            refs = ["v2", "v4", "s3a", "s3b"] + (["molmo_single", "qwen_point"] if a == "point" else ["molmo_repeat", "qwen_point_repeat"] if a == "point_repeat" else [])
            for ref in refs:
                pairs[ref + "_to_" + a] = pair(scores[ref], scores[a], masks[ref], masks[a])
            targets = len(np.unique(truth[truth > 0]))
            tp = sum(x["outcome"] == "tp" for x in scores[a])
            if tp < targets or len(scores[a]) > tp:
                with Image.open(frozen / "inputs" / req["image"]) as src:
                    visualize(args.output / f"{ident}-{a}.png", src.convert("RGB"), truth, masks[a], a + " | " + req["query"])
        ledger.append(dict(id=ident, query=req["query"], label=k["label"], role=k["role"], view=k["view"],
                           targets=targets, scores=scores, sam_status=sam_status, pairs=pairs))
    summary = {"all": {a: summarize(ledger, a) for a in masks}}
    for attr in ("label", "role", "view"):
        summary[attr] = {v: {a: summarize([r for r in ledger if r[attr] == v], a) for a in masks}
                         for v in sorted({r[attr] for r in ledger})}
    summary["paired"] = {p: {s: sum(len(r["pairs"][p][s]) for r in ledger)
                               for s in ("new_tp", "lost_tp", "new_fp", "removed_fp", "retained_fp")}
                         for p in ledger[0]["pairs"]}
    summary["timing_ms"] = {a: {name: dict(total=float(col.sum()), p50=float(np.percentile(col, 50)),
                                           p95=float(np.percentile(col, 95)))
                               for name, col in zip(("sam_sync", "sam_wall", "api_plus_sam"), np.array(times).T)}
                            for a, times in timings.items()}
    for name, data in (("rows", ledger), ("summary", summary)):
        (args.output / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("historical", "point-root", "review", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--sam", nargs="+", required=True, type=Path)
    run(parser.parse_args())
