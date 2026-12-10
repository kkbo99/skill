"""Freeze E2's geometry on #49's historical development text+box arm only."""
import argparse
import json
from pathlib import Path

from dexdemo.perception.semantic_association import associate_boxes
from dexdemo.perception.semantic_lineage import resolve_concept_mask
from scripts.perception.evaluate_sem44 import prf
from scripts.perception.sem44_freeze import digest


DEV_REPORT = "acb9c787a76bd3254d6bf3a28dc8b13ac2ad11eaf2e22a559da747bd507e372d"
DEV_SCORES = "375c82d8119f8cdaee9995523514b17788191f1cbf0458d2d141d35e053b3c12"
# Fixed priority for ties: moderate overlap first, then permissive, then strict.
RECIPES = [(0.25, 0.5, 0.5), (0.1, 0.25, 1.), (0.5, 0.75, 0.25)]


def load_dev(run, scores_path):
    if digest(run / "report.json") != DEV_REPORT or digest(scores_path) != DEV_SCORES:
        raise ValueError("expected frozen S1 scores and lineage")
    report = json.loads((run / "report.json").read_bytes())
    if digest(run / "rows.jsonl") != report["rows_sha256"]:
        raise ValueError("S1 row digest mismatch")
    policy = Path("config/perception/sem49-concept-diagnostic.json")
    if digest(policy) != report["policy_sha256"]:
        raise ValueError("S1 sampling policy mismatch")
    selection = json.loads(policy.read_bytes())
    if selection["split"] != "development":
        raise ValueError("development-only calibration")
    rows = [json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()]
    trials = [r for r in json.loads(scores_path.read_bytes())["trials"] if r["arm"] == "text_box"]
    if [r["request_id"] for r in rows] != list(selection["requests"]):
        raise ValueError("development coverage mismatch")
    for row, trial in zip(rows, trials, strict=True):
        key = row["request_id"]
        if key != trial["request_id"] or trial["role"] != row["role"]:
            raise ValueError("development score binding mismatch")
        labels = dict(zip(trial["mask_ids"], trial["outcomes"], strict=True))
        maps = {}
        for mask_id in labels:
            maps[mask_id], _ = resolve_concept_mask(run, DEV_REPORT, key, "text_box", mask_id,
                                                    row["image_sha256"], row["query"])
        proposals = {p["proposal_id"]: p["bbox_xyxy"] for p in row["proposals"]}
        yield key, proposals, maps, labels, trial["target_count"]


def evaluate(rows, policy):
    counts = [0, 0, 0]
    decisions = {}
    for key, boxes, masks, labels, targets in rows:
        rows_out = associate_boxes(boxes, masks, policy)
        selected = [r["mask_id"] for r in rows_out.values() if r["reason"] == "matched"]
        per_row = None
        if targets is not None:
            # All scored S1 text+box representatives are unique frozen TPs. A
            # subset can reuse their assignment exactly without rematching.
            target_ids = [r["target_id"] for r in labels.values()]
            if (any(r["outcome"] != "tp" for r in labels.values())
                    or len(set(target_ids)) != len(labels)):
                raise ValueError("frozen assignment cannot score arbitrary subsets")
            per_row = [len(selected), 0, targets-len(selected)]
            counts = [n+m for n, m in zip(counts, per_row)]
        decisions[key] = dict(counts=per_row, proposals=rows_out)
    return dict(thresholds=policy, metrics=prf(counts), rows=decisions)


def freeze(run, scores, replay, config):
    rows = list(load_dev(run, scores))
    trials = [evaluate(rows, dict(min_bbox_iou=i, min_containment=c, max_center_distance=d))
              for i, c, d in RECIPES]
    best = max(trials, key=lambda trial: trial["metrics"]["f1"])
    summary = dict(schema="sem53-independent-association-1", thresholds=best["thresholds"],
                   selection="maximum development mask F1, fixed grid order breaks ties",
                   development_report_sha256=DEV_REPORT, development_scores_sha256=DEV_SCORES,
                   grid=[{k: v for k, v in trial.items() if k != "rows"} for trial in trials])
    replay.write_text(json.dumps(trials, indent=2) + "\n")
    config.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "scores", "replay", "config"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    freeze(args.run, args.scores, args.replay, args.config)
