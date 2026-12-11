"""Audit the frozen C1 point tracker outputs offline, including empty native returns."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.perception.evaluate_sem44 import checked_file, key_digest, load_truth_planes, unique
from scripts.perception.evaluate_sem49_concept import classify
from scripts.perception.evaluate_sem53_sam import pair, selected, summarize
from scripts.perception.sam31_experiment import CHECKPOINT_SHA256
from scripts.perception.sem42_predict import META_REVISION, checksum
from scripts.perception.sem44_joint import read_rows
from scripts.perception.sem53_astra import PLAN_HASH, validate
from scripts.perception.sem53_usage import tokens


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def check_native(raw, prefix, call, size):
    ids = raw[prefix + "out_obj_ids"]
    masks = raw[prefix + "out_binary_masks"]
    boxes = raw[prefix + "out_boxes_xywh"]
    probs = raw[prefix + "out_probs"]
    expected = call["first_ids" if prefix else "returned_ids"]
    require(ids.tolist() == expected and len(set(expected)) == len(ids), "native ID mismatch")
    require(masks.shape == (len(ids), *size) and masks.dtype == bool, "invalid full masks")
    require(boxes.shape == (len(ids), 4) and np.isfinite(boxes).all(), "invalid native boxes")
    require(probs.shape == ids.shape and np.isfinite(probs).all(), "invalid native scores")
    return expected, masks, probs


def check_call(root, prop, call, repeat, plane):
    x, y = prop["coordinates"]
    height, width = plane.shape
    require(call["pixel_xy"] == [x, y] and call["relative_xy"] == [x/width, y/height],
            "point transform mismatch")
    require(call["proposal_id"] == prop["proposal_id"] and call["frame"] == 0 and call["obj_id"] == 1
            and call["session_id"] == call["call_id"] and call["positive"] and call["terminal"]
            and call["clear_old_points"] and call["clicks"] == 1 + repeat, "invalid point call")
    path = checked_file(root, call["artifact"], call["sha256"])
    detail = dict(call_id=call["call_id"], proposal_id=prop["proposal_id"], xy=[x, y],
                  target_at_click=int(plane[int(y), int(x)]), native_file=path.name,
                  sha256=call["sha256"], status=call["status"])
    with np.load(path, allow_pickle=False) as raw:
        if repeat:
            detail["first_ids"], _, _ = check_native(raw, "first_", call, plane.shape)
        ids, masks, probs = check_native(raw, "", call, plane.shape)
        detail["returned_ids"] = ids
        if 1 not in ids:
            require(not call["returns"] and call["status"] == "missing_local_object",
                    "missing object reported as returned")
            return detail
        index = ids.index(1)
        mask = masks[index]
        item, = call["returns"]
        require(call["status"] == "returned" and item["index"] == index and
                item["score"] == float(probs[index]) and item["point_inside"] == bool(mask[int(y), int(x)]),
                "native object selection mismatch")
        detail.update(mask_id=item["mask_id"], native_score=item["score"], mask_pixels=int(mask.sum()),
                      target_pixels_hit={str(int(v)): int((mask & (plane == v)).sum())
                                         for v in np.unique(plane[plane > 0])})
    return detail


def run(zones, historical, plan):
    sam = zones / "sam"
    report = load(sam / "report.json")
    require(checksum(plan) == PLAN_HASH == report["plan_sha256"], "plan drift")
    require(checksum(Path(__file__).with_name("sem53_sam.py")) == report["source_sha256"],
            "producer source drift")
    require(checksum(Path("config/perception/sem49-point.json")) == report["point_config_sha256"],
            "tracker configuration drift")
    require(report["checkpoint_sha256"] == CHECKPOINT_SHA256 and report["model_revision"] == META_REVISION,
            "unregistered model")
    weight_log = checked_file(sam, "load.jsonl", report["load_sha256"])
    require(load(weight_log)["validated"] == dict(matched=1623, missing=[], unexpected=[], shape_mismatch={}),
            "incomplete weight load")
    rows = checked_file(sam, "rows.jsonl", report["rows_sha256"])
    arms = ("point", "point_repeat", "box")
    native = {}
    for row in map(json.loads, rows.read_text().splitlines()):
        index = (row["id"], row["arm"])
        require(index not in native, "duplicate SAM row")
        native[index] = row
    frozen = historical / "frozen"
    keyfile = frozen / "private/oracle.json"
    oracle = load(keyfile)
    lock = load(Path("config/perception/sem44-matrix-lock.json"))
    require(key_digest(oracle["rows"]) == lock["key_sha256"] and
            checksum(frozen / "inputs/batch.json") == oracle["batch_sha256"], "oracle drift")
    keys = unique([k for k in oracle["rows"] if k["scene"] == "worker_c_c1"])
    planes, parents, _ = load_truth_planes(keys, keyfile, lock, historical / "flex-key-v3")
    inputs = read_rows(frozen / "inputs/rows.jsonl")
    queries = unique(load(plan)["queries"])
    require(keys.keys() == queries.keys() and set(native) == {(k, a) for k in keys for a in arms},
            "incomplete C1")
    ledger, sessions, usage = [], set(), Counter()
    for ident, k in keys.items():
        req, plane = inputs[ident], planes[ident]
        require(plane is not None, "missing evaluation plane")
        checked_file(frozen / "inputs", req["image"], req["image_sha256"])
        api_path = zones / "api" / f"point-{ident}.json"
        api = load(api_path)
        payload = "".join(c["text"] for message in api["raw"]["output"]
                          for c in message.get("content", []) if c["type"] == "output_text")
        parsed = validate(json.loads(payload), "point", req["width"], req["height"])
        require(parsed == api["parsed"] and api["image_inputs"] == [req["image_sha256"]]
                and api["arm"] == "point" and api["status"] == "completed", "Astra payload mismatch")
        usage.update(tokens(api["raw"]["usage"]))
        other = {v["label"]: planes[i] for i, v in keys.items()
                 if v["view"] == k["view"] and v["label"] != k["label"] and v["role"] != "negative"}
        parent = parents.get((k["split"], k["case"], k["view"], k["parent"]))
        scores, masks, details = {}, {}, {}
        for arm in arms:
            row = native[ident, arm]
            require(all(row[n] == req[n] == queries[ident][n] for n in ("image_sha256", "query", "width", "height"))
                    and row["image_index"] == 0 and plane.shape == (req["height"], req["width"]),
                    "observation drift")
            if arm.startswith("point"):
                require(all(api[n] == row[n] for n in ("id", "image_sha256", "query"))
                        and checksum(api_path) == row["api_sha256"], "Astra linkage drift")
                require([{k: v for k, v in p.items() if k != "proposal_id"} for p in row["proposals"]]
                        == parsed["instances"], "Astra proposal mismatch")
                details[arm] = []
                for prop, call in zip(row["proposals"], row["result"]["calls"], strict=True):
                    require(call["session_id"] not in sessions, "reused session identifier")
                    sessions.add(call["session_id"])
                    details[arm].append(check_call(sam, prop, call, arm == "point_repeat", plane))
            masks[arm] = selected(row, sam)
            scores[arm] = classify(masks[arm], plane, parent, other, k["role"])
        pairs = {a: pair(scores["box"], scores[a], masks["box"], masks[a]) for a in arms[:2]}
        ledger.append(dict(id=ident, label=k["label"], role=k["role"], view=k["view"],
                           targets=len(np.unique(plane[plane > 0])), api_sha256=checksum(api_path),
                           scores=scores, calls=details, e0_pairs=pairs))
    reference = unique(load(zones / "score/rows.json"))
    require(all(r["scores"][a] == reference[r["id"]]["scores"][a] for r in ledger for a in arms),
            "scores differ from frozen evaluator")
    timing = {}
    for arm in arms[:2]:
        rows = [native[key, arm] for key in keys]
        api_ms = np.array([r["api_seconds"] * 1000 for r in rows])
        sam_ms = np.array([r["sam_wall_ms"] for r in rows])
        timing[arm] = {name: np.percentile(values, [50, 95]).tolist()
                       for name, values in (("api", api_ms), ("sam_wall", sam_ms), ("api_plus_sam", api_ms + sam_ms))}
    labels = {label: {arm: summarize([r for r in ledger if r["label"] == label], arm) for arm in arms}
              for label in sorted({r["label"] for r in ledger})}
    return dict(model=report["model_revision"], checkpoint=report["checkpoint_sha256"],
                p50_p95_ms=timing, by_label=labels,
                point_api_usage=dict(usage), all={a: summarize(ledger, a) for a in arms}, rows=ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("zones", "historical", "plan", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    data = run(args.zones, args.historical, args.plan)
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
