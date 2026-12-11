"""Offline paired C1 regression evaluator. Write only to a private evidence directory."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from scripts.perception.evaluate_sem44 import (
    artifact_masks,
    checked_file,
    digest,
    iou,
    load_truth_planes,
    prf,
    rate,
    read_rows,
    rectangle,
    summarize,
    unique,
)
from scripts.perception.evaluate_sem49_point import assignments
from scripts.perception.evaluate_sem49_review import match, totals
from scripts.perception.sem53_astra import MODEL, validate


def load(path):
    return json.loads(path.read_bytes())


def response(api, arm, req, expected_images):
    path = api / f"{arm}-{req['id']}.json"
    if not path.exists():
        return "not_run", None
    row = load(path)
    if (
        row["arm"] != arm
        or any(row[k] != req[k] for k in ("id", "query", "image_sha256"))
        or row["image_inputs"] != expected_images
    ):
        raise ValueError(f"detached {path.name}")
    if row["status"] != "completed":
        return row.get("error", row["status"]), None
    if row["model"] != MODEL and not row["model"].startswith(MODEL + "-"):
        raise ValueError("unexpected model")
    raw = row["raw"]
    parts = [
        p["text"]
        for item in raw["output"]
        if item["type"] == "message"
        for p in item["content"]
        if p["type"] == "output_text"
    ]
    if (
        raw["status"] != "completed"
        or raw["model"] != row["model"]
        or not row["request_id"]
        or json.loads("".join(parts)) != row["parsed"]
    ):
        raise ValueError(f"unbound parsed response {path.name}")
    return "completed", validate(row["parsed"], arm, req["width"], req["height"])


def bounds(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def localization(kind, coords, truth, parent, status):
    labels = [int(v) for v in np.unique(truth) if v > 0]
    matrix = np.zeros((len(coords), len(labels)))
    parent_hits = 0
    if kind == "point":
        for idx, (x, y) in enumerate(coords):
            if not (0 <= x < truth.shape[1] and 0 <= y < truth.shape[0]):
                raise ValueError("point outside native image")
            x, y = int(x), int(y)
            matrix[idx] = [truth[y, x] == label for label in labels]
            parent_hits += int(
                parent is not None and parent[y, x] > 0 and truth[y, x] == 0
            )
    else:
        boxes = [rectangle(bounds(truth == label), truth.shape) for label in labels]
        parts = [truth == label for label in labels]
        parents = (
            [] if parent is None else [parent == v for v in np.unique(parent) if v > 0]
        )
        for idx, box in enumerate(coords):
            pred = rectangle(box, truth.shape)
            matrix[idx] = [iou(pred, target) for target in boxes]
            whole = max((iou(pred, target) for target in parents), default=0)
            parent_hits += int(
                whole >= 0.5 and whole > max((iou(pred, p) for p in parts), default=0)
            )
    hit = match(matrix, list(range(len(coords))), labels)
    best = (matrix.max(axis=1) if labels else np.zeros(len(coords))).tolist()
    return {
        "status": status,
        "coords": coords,
        "matched": hit,
        "fp": [i for i in range(len(coords)) if i not in hit],
        "missed": sorted(set(labels) - {v["target"] for v in hit.values()}),
        "raw_hits": sum(x >= 0.5 for x in best),
        "duplicate_hits": sum(x >= 0.5 for x in best) - len(hit),
        "parent_confusions": parent_hits,
        "target_count": len(labels),
    }


def fp_change(before, after):
    """Bounds across proposals without a shared false-instance identity."""
    return {
        "new_fp_range": [max(0, after - before), after],
        "removed_fp_range": [max(0, before - after), before],
    }


def aggregate(rows, arm):
    selected = [r for r in rows if r["arms"][arm]["status"] != "not_run"]
    a = [r["arms"][arm] for r in selected]
    hits = [m["iou"] for v in a for m in v["matched"].values()]
    n = sum(v["target_count"] for v in a)
    proposals = sum(len(v["coords"]) for v in a)
    return {
        "planned": len(rows),
        "evaluated": len(a),
        "status": dict(Counter(r["arms"][arm]["status"] for r in rows)),
        "scores": prf([len(hits), proposals - len(hits), n - len(hits)]) if a else None,
        "submitted": proposals,
        "raw_hit_rate": rate(sum(v["raw_hits"] for v in a), proposals),
        "duplicate_hits": sum(v["duplicate_hits"] for v in a),
        "matched_similarity": rate(sum(hits), len(hits)),
        "all_target_similarity": rate(sum(hits), n),
        "parent_confusions": sum(v["parent_confusions"] for v in a),
        "negative_fp": sum(
            len(r["arms"][arm]["fp"]) for r in selected if r["role"] == "negative"
        ),
    }


def panel(path, source, query, truth, arm, result):
    with Image.open(source) as im:
        rgb = np.array(im.convert("RGB"))
    for label in np.unique(truth[truth > 0]):
        mask = truth == label
        rgb[mask ^ binary_erosion(mask, iterations=2)] = [0, 255, 144]
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    for i, coords in enumerate(result["coords"]):
        color = "yellow" if i in result["matched"] else "red"
        if len(coords) == 2:
            x, y = coords
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color, width=2)
        else:
            x, y, right, bottom = coords
            draw.rectangle((x, y, right - 1, bottom - 1), outline=color, width=2)
    draw.rectangle((0, 0, canvas.width, 20), fill="black")
    draw.text(
        (4, 3),
        f"{arm} | {query} | {result['status']} | green: GT, yellow: TP, red: FP",
        fill="white",
    )
    canvas.save(path)


def run(args):
    base = args.sem49
    manifest = load(
        checked_file(
            base,
            "manifest/files.json",
            "414b398537a045b5a6ffe53f4e3b085b6398803ef2e8da7fa2979dcad0fa9448",
        )
    )

    def frozen(rel):
        return checked_file(base, rel, manifest[rel])

    prefix = "inputs/historical/"
    input_dir = prefix + "frozen/inputs/"
    if not args.api.is_dir():
        raise ValueError("missing API ledger directory")
    keyfile = frozen(prefix + "frozen/private/oracle.json")
    keys = {r["id"]: r for r in load(keyfile)["rows"] if r["scene"] == "worker_c_c1"}
    requests = unique(load(frozen(input_dir + "batch.json"))["rows"])
    lock = load(Path("config/perception/sem44-matrix-lock.json"))
    truth, parents, _ = load_truth_planes(
        keys, keyfile, lock, base / prefix / "flex-key-v3"
    )
    if len(keys) != 22 or any(x is None for x in truth.values()):
        raise ValueError("incomplete C1 labels")
    molmo = read_rows(
        checked_file(
            args.sem44,
            "molmo/results/candidates.jsonl",
            "852e54efbfcd0a09b8cc4a718a365789ecdccf71d54f1ecb59f7c2550cde391c",
        )
    )
    qwen = read_rows(
        checked_file(
            args.sem44,
            "qwen/ground.jsonl",
            "fbb63536ef881d6da9e7005ae25964ea515e6c6bd764ff9aab9a818564e3ca69",
        )
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    panels = out / "failures"
    panels.mkdir()
    s3rows = read_rows(frozen("scores/S3/rows.jsonl"))
    v2path = frozen(prefix + "sam/v2/rows.jsonl")
    v2rows = read_rows(v2path)
    rows = []
    seen = set()
    for rid, k in keys.items():
        req, plane = requests[rid], truth[rid]
        src = frozen(input_dir + req["image"])
        if digest(src) != req["image_sha256"]:
            raise ValueError("frozen RGB mismatch")
        for pred in (molmo[rid], qwen[rid], v2rows[rid]):
            if any(
                pred[field] != req[field] for field in ("id", "query", "image_sha256")
            ):
                raise ValueError("baseline input mismatch")
        parent = parents.get((k["split"], k["case"], k["view"], k["parent"]))
        row = {f: k[f] for f in ("id", "view", "label", "role")}
        row.update(
            query=req["query"], image_sha256=req["image_sha256"], arms={}, paired={}
        )
        for kind in ("point", "box"):
            status, parsed = response(args.api, kind, req, [req["image_sha256"]])
            seen.add(f"{kind}-{rid}.json")
            field = "point_xy" if kind == "point" else "bbox_xyxy"
            mol = molmo[rid]
            mcoords = (
                mol["raw_native_points"]
                if kind == "point"
                else [c[field] for c in mol["candidates"]]
            )
            qcoords = [c[field] for c in qwen[rid]["candidates"]]
            astr = [v["coordinates"] for v in parsed["instances"]] if parsed else []
            for name, coords, state in (
                ("astra", astr, parsed["status"] if parsed else status),
                (
                    "molmo",
                    mcoords,
                    mol["statuses"]["point" if kind == "point" else "segment"],
                ),
                ("qwen", qcoords, qwen[rid]["status"]),
            ):
                arm = f"{name}_{kind}"
                result = localization(kind, coords, plane, parent, state)
                row["arms"][arm] = result
                if (
                    name == "astra"
                    and state != "not_run"
                    and (result["fp"] or result["missed"])
                ):
                    panel(
                        panels / f"{rid}-{arm}.png",
                        src,
                        req["query"],
                        plane,
                        arm,
                        result,
                    )
            if status == "not_run":
                continue
            astro = row["arms"]["astra_" + kind]
            new = {v["target"] for v in astro["matched"].values()}
            v2 = artifact_masks(v2rows[rid], v2path.parent, plane.shape)
            v2_matches = assignments(v2, plane)
            v4 = s3rows[rid]["arms"]["v4"]
            for ref, targets, fp in [
                ("v2_mask", set(v2_matches.values()), len(v2) - len(v2_matches)),
                ("v4_mask", {v["target"] for v in v4["tp"].values()}, len(v4["fp"])),
                *(
                    (name, {x["target"] for x in r["matched"].values()}, len(r["fp"]))
                    for name, r in row["arms"].items()
                    if name in ("qwen_" + kind, "molmo_" + kind)
                ),
            ]:
                row["paired"][f"astra_{kind}_vs_{ref}"] = dict(
                    new_tp=sorted(new - targets),
                    lost_tp=sorted(targets - new),
                    fp_before=fp,
                    fp_after=len(astro["fp"]),
                    **fp_change(fp, len(astro["fp"])),
                )
        rows.append(row)
    pairs = read_rows(frozen("scores/S3/candidate-pairs.jsonl"))
    prereq = read_rows(frozen("raw/S3/presentations/requests.jsonl"))
    reviews = []
    for cid, old in pairs.items():
        if old["request_id"] not in keys:
            continue
        req = prereq[cid]
        status, parsed = response(
            args.api, "review", req, [v["sha256"] for v in req["views"]]
        )
        seen.add(f"review-{cid}.json")
        if req["request_id"] != old["request_id"] or req["query"] != old["query"]:
            raise ValueError("review binding mismatch")
        review = {
            "id": cid,
            "request_id": old["request_id"],
            "truth": old["v4_outcome"],
            "qwen": old["answers"]["s3a"],
            "qwen_s3b": old["answers"]["s3b"],
            "astra": dict(status=status, **(parsed or {})),
        }
        reviews.append(review)
        if parsed and parsed["decision"] != (
            "yes" if old["v4_outcome"] == "tp" else "no"
        ):
            src = frozen("raw/S3/presentations/" + req["views"][0]["file"])
            with Image.open(src) as im:
                im.save(panels / f"review-{cid}.png")
    if len(reviews) != 7 or {p.name for p in args.api.glob("*.json")} - seen:
        raise ValueError("unexpected request coverage")
    mask_reports = {f"v{n}": f"scores/s0-v{n}.json" for n in (0, 2, 3, 4, 5)}
    for mode in ("full", "repeat-full"):
        for stage in ("point", "merged"):
            mask_reports[f"s2_{mode}_{stage}"] = f"scores/S2-{mode}/{stage}-scores.json"
    masks = {}
    for arm, path in mask_reports.items():
        baseline = unique(load(frozen(path))["rows"])
        masks[arm] = summarize([baseline[r] for r in keys], "mask")
    for name in ("s3a", "s3b"):
        masks[name] = totals([s3rows[i] for i in keys], name)
    groups = {"all": rows}
    for field in ("view", "label", "role"):
        for value in sorted({r[field] for r in rows}):
            groups[f"{field}/{value}"] = [r for r in rows if r[field] == value]
    summary = {
        "a0": masks,
        "a1": {
            g: {arm: aggregate(rs, arm) for arm in rows[0]["arms"]}
            for g, rs in groups.items()
        },
        "a3": {},
    }
    summary["a1_paired"] = {}
    for name in sorted({name for row in rows for name in row["paired"]}):
        pairs = [r["paired"][name] for r in rows if name in r["paired"]]
        summary["a1_paired"][name] = dict(
            compared_queries=len(pairs),
            new_tp=sum(len(p["new_tp"]) for p in pairs),
            lost_tp=sum(len(p["lost_tp"]) for p in pairs),
            **{k: sum(p[k] for p in pairs) for k in ("fp_before", "fp_after")},
            **{
                k: [sum(p[k][i] for p in pairs) for i in (0, 1)]
                for k in ("new_fp_range", "removed_fp_range")
            },
        )
    for arm in ("qwen", "qwen_s3b", "astra"):
        summary["a3"][arm] = dict(
            Counter(
                (r["truth"] + "_" + r[arm].get("decision", r[arm]["status"]))
                for r in reviews
            )
        )
        summary["a3"][arm + "_status"] = dict(
            Counter(r[arm]["status"] for r in reviews)
        )
    for filename, data in (
        ("summary", summary),
        ("localization-pairs", rows),
        ("review-pairs", reviews),
    ):
        (out / (filename + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("sem44", "sem49", "api", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
