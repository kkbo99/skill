"""Classify SAM concept outputs against independent frozen instance planes after inference."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from dexdemo.perception.rgbd import array_digest
from scripts.perception.evaluate_sem44 import (artifact_masks, checked_file, iou, key_digest, load_truth_planes,
                                              prf, read_rows, unique, rectangle)
from scripts.perception.sem44_freeze import digest


def assigned(masks, plane):
    ids = np.unique(plane[plane > 0])
    scores = np.zeros((len(masks), len(ids)))
    for i, mask in enumerate(masks):
        scores[i] = [iou(mask, plane == label) for label in ids]
    eligible = scores >= .5
    row, col = linear_sum_assignment(np.where(eligible, 1 + min(scores.shape) + scores, 0), maximize=True)
    return {int(i): int(ids[j]) for i, j in zip(row, col) if eligible[i, j]}, scores


def classify(masks, plane, parent, others, role):
    if plane is None:
        return [dict(outcome="unscored") for _ in masks]
    matches, overlaps = assigned(masks, plane)
    result = []
    for i, mask in enumerate(masks):
        best = float(overlaps[i].max(initial=0))
        row = dict(outcome="tp" if i in matches else "fp", target_id=matches.get(i), best_target_iou=best,
                   matched_iou=(iou(mask, plane == matches[i]) if i in matches else None))
        if i not in matches:
            parent_iou = float(assigned([mask], parent)[1].max(initial=0)) if parent is not None else None
            alternatives = {k: float(assigned([mask], v)[1].max(initial=0)) for k, v in others.items()}
            if best >= .5:
                reason = "duplicate_target"
            elif parent_iou is not None and parent_iou >= .5:
                reason = "whole_instead_of_part"
            elif max(alternatives.values(), default=0) >= .5:
                reason = "other_labeled_class"
            elif role == "negative":
                reason = "negative_prompt_unresolved_surface"
            elif best > 0:
                reason = "subthreshold_target_overlap"
            else:
                reason = "unresolved_surface"
            row.update(fp_class=reason, parent_iou=parent_iou, other_label_ious=alternatives)
        result.append(row)
    return result


def run(args):
    base = args.baseline
    keyfile = base / "frozen/private/oracle.json"
    rows = json.loads(keyfile.read_bytes())["rows"]
    lock = json.loads(Path("config/perception/sem44-matrix-lock.json").read_bytes())
    if key_digest(rows) != lock["key_sha256"]:
        raise ValueError("oracle key differs from frozen matrix")
    keys = unique(rows)
    truths, parents, _ = load_truth_planes(keys, keyfile, lock, base / "flex-key-v3")
    images = read_rows(base / "frozen/inputs/rows.jsonl")
    labels = {}
    for key, k in keys.items():
        if truths[key] is not None and k["role"] != "negative":
            labels.setdefault((images[key]["image_sha256"], k["split"]), {})[k["label"]] = truths[key]

    def score(key, masks):
        k = keys[key]
        parent = parents.get((k["split"], k["case"], k["view"], k["parent"]))
        other = dict(labels.get((images[key]["image_sha256"], k["split"]), {}))
        other.pop(k["label"], None)
        return classify(masks, truths[key], parent, other, k["role"])

    ledger = []
    for route in ("v2", "v4"):
        folder = base / "sam" / route
        predictions = read_rows(folder / "rows.jsonl")
        prior = json.loads((base / f"scores/final/{route}.json").read_bytes())
        if predictions.keys() != keys.keys() or digest(folder / "rows.jsonl") != prior["prediction_sha256"]:
            raise ValueError("legacy coverage/digest mismatch")
        for old in prior["rows"]:
            key = old["id"]
            req, r = images[key], predictions[key]
            masks = artifact_masks(r, folder, (req["height"], req["width"]))
            scores = score(key, masks)
            if old["scored"] and sum(t["outcome"] == "fp" for t in scores) != old["mask_counts"][1]:
                raise ValueError("legacy false positives differ from independent replay")
            for t, mask, index in zip(scores, masks, r["kept"], strict=True):
                t.update(mask_index=index, mask_digest=array_digest(mask))
            ledger.append(dict(route=route, request_id=key, split=old["split"], query=old["query"],
                               scored=old["scored"], mapping="legacy_mapping_unavailable", results=scores))
    out = dict(legacy=ledger, fp_classes={
        route: dict(Counter(t["fp_class"] for row in ledger if row["route"] == route
                            for t in row["results"] if t["outcome"] == "fp")) for route in ("v2","v4")})
    if args.run is not None:
        rows_path = args.run / "rows.jsonl"
        meta = json.loads((args.run / "report.json").read_bytes())
        policy = json.loads(args.policy.read_bytes())
        if digest(rows_path) != meta["rows_sha256"] or digest(args.policy) != meta["policy_sha256"]:
            raise ValueError("diagnostic lineage or policy mismatch")
        run_rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
        if [r["request_id"] for r in run_rows] != list(policy["requests"]):
            raise ValueError("diagnostic request coverage mismatch")
        trial = []
        for row in run_rows:
            key = row["request_id"]
            if row["image_sha256"] != images[key]["image_sha256"] or keys[key]["split"] != policy["split"]:
                raise ValueError("diagnostic image or split mismatch")
            proposals = {p["proposal_id"]: p for p in row["proposals"]}
            if keys[key]["role"] != row["role"] or row["query"] != images[key]["query"]:
                raise ValueError("request role or query mismatch")
            if [a["arm"] for a in row["arms"]] != policy["arms"]:
                raise ValueError("incomplete planned arm coverage")
            for arm in row["arms"]:
                masks, selected = [], []
                outside = []
                for call in arm["calls"]:
                    if call["status"] != "returned":
                        continue
                    path = checked_file(args.run, call["artifact"], call["sha256"])
                    with np.load(path, allow_pickle=False) as f:
                        native = f["masks"]
                    if len(native) != len(call["returns"]):
                        raise ValueError("lost native returns")
                    for mask, rec in zip(native, call["returns"], strict=True):
                        if array_digest(mask) != rec["mask_digest"]:
                            raise ValueError("native mask mismatch")
                        if call["terminal"]:
                            if rec["relation"]["mask_fraction_in_box"] == 0:
                                diagnostic = score(key, [mask])[0]
                                proposal = proposals[call["proposal_id"]]
                                anchor = None
                                if truths[key] is not None:
                                    box_mask = rectangle(proposal["bbox_xyxy"], mask.shape)
                                    labels_in_box, pixels = np.unique(truths[key][box_mask], return_counts=True)
                                    positive = [(int(n), int(v)) for v, n in zip(labels_in_box, pixels) if v > 0]
                                    positive.sort(reverse=True)
                                    if positive and (len(positive) == 1 or positive[0][0] > positive[1][0]):
                                        anchor = positive[0][1]
                                outside.append(dict(mask_id=rec["mask_id"], exemplar_majority_target=anchor,
                                                    other_target=(anchor != diagnostic["target_id"] if anchor is not None
                                                                  and diagnostic["outcome"] == "tp" else None),
                                                    postprocess=arm["decisions"][rec["mask_id"]]["reason"], **diagnostic))
                            if arm["decisions"][rec["mask_id"]]["reason"] == "kept_for_diagnosis":
                                masks.append(mask)
                                selected.append(rec["mask_id"])
                scores = score(key, masks)
                ids = [t["target_id"] for t in scores if t["outcome"] == "tp"]
                scored = truths[key] is not None
                n = len(set(np.unique(truths[key])) - {0}) if scored else None
                counts = [len(ids),len(masks)-len(ids),n-len(ids)] if scored else None
                trial.append(dict(request_id=key, arm=arm["arm"], status=arm["status"], counts=counts,
                                  query_index=keys[key]["prompt_index"], role=keys[key]["role"],
                                  observation_sha256=keys[key]["observation_sha256"], target_count=n,
                                  mask_ids=selected, outcomes=scores, outside=outside))
        out.update(trials=trial, metrics={arm: prf(np.sum([t["counts"] for t in trial
                   if t["arm"] == arm and t["counts"] is not None],axis=0)) for arm in policy["arms"]})
        by_key = {(t["request_id"],t["arm"]): t for t in trial}
        out["paired_targets"] = []
        for key in policy["requests"]:
            control = by_key[key,"text"]
            for arm_name in ("box", "text_box"):
                condition = by_key[key,arm_name]
                def hits(t):
                    return {r["target_id"] for r in t["outcomes"] if r["outcome"] == "tp"}
                old, new = hits(control), hits(condition)
                out["paired_targets"].append(dict(request_id=key, arm=arm_name, scored=control["counts"] is not None,
                                                  new_tp=sorted(new-old), lost_tp=sorted(old-new)))
        for arm_name, metrics in out["metrics"].items():
            kept = [t for t in trial if t["arm"] == arm_name and t["counts"] is not None]
            matched = [r["matched_iou"] for t in kept for r in t["outcomes"] if r["outcome"] == "tp"]
            metrics.update(scored_requests=len(kept), mean_matched_iou=float(np.mean(matched)) if matched else None,
                           mean_all_target_iou=sum(matched)/(metrics["tp"]+metrics["fn"]),
                           negative_false_alarm_rows=sum(t["role"] == "negative" and bool(t["mask_ids"]) for t in kept),
                           negative_rows=sum(t["role"] == "negative" for t in kept))
    with args.output.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "policy", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--run", type=Path)
    run(parser.parse_args())
