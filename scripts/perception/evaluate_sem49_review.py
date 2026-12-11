"""Score paired S3 answers independently against frozen labels. Offline evaluator only."""

import argparse
from hashlib import sha256
from collections import Counter, defaultdict
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from dexdemo.perception.rgbd import array_digest
from scripts.perception.evaluate_sem44 import (
    checked_file,
    iou,
    key_digest,
    prf,
    rate,
    read_rows,
    unique,
)
from scripts.perception.sem44_qwen import MODEL, REVISION, digest, parse
from scripts.perception.sem49_qwen_review import parse_answer, prepare
from scripts.perception.sem49_review import render


def match(overlap, indices, ids):
    matrix = overlap[indices, :]
    valid = matrix >= 0.50
    a, b = linear_sum_assignment(
        np.where(valid, 1 + min(matrix.shape) + matrix, 0), maximize=True
    )
    return {
        indices[i]: dict(target=ids[j], iou=float(matrix[i, j]))
        for i, j in zip(a, b)
        if valid[i, j]
    }


def check_reviews(requests, old, directory, arm):
    records = read_rows(directory / "answers.jsonl")
    manifest = directory / "runtime.json"
    runtime = json.loads(manifest.read_text())
    runtime_digest = digest(manifest)
    if (
        runtime["model"] != MODEL
        or runtime["revision"] != REVISION
        or runtime["dependency_sha256"]
        != digest(Path(__file__).with_name("sem44_qwen.py"))
        or runtime["input_sha256"] != digest(requests)
        or runtime["arm"] != arm
        or runtime["runner_sha256"]
        != digest(Path(__file__).with_name("sem49_qwen_review.py"))
        or any(runtime["load_audit"].values())
        or runtime["indexed_tensors"] != 750
    ):
        raise ValueError("runtime mismatch")
    source = read_rows(requests)
    if records.keys() != source.keys() or source.keys() != old.keys():
        raise ValueError("candidate coverage mismatch")
    for rid, r in records.items():
        req = source[rid]
        if (
            any(
                r[k] != req[k]
                for k in ("views", "query", "request_id", "mask_index", "mask_digest")
            )
            or r["runtime_sha256"] != runtime_digest
            or r["arm"] != arm
        ):
            raise ValueError("detached review")
        try:
            _, prompt = prepare(req, requests.parent, arm)
        except (ValueError, KeyError, OSError):
            if (r["status"], r["decision"]) != ("invalid_input", "unknown"):
                raise ValueError("unusable presentation yielded a semantic decision")
            continue
        if r.get("prompt") != prompt:
            raise ValueError("review prompt mismatch")
        if r["status"] == "inference_error":
            if r["decision"] != "unknown":
                raise ValueError("failed call published a decision")
            continue
        try:
            parsed = parse_answer(r["raw_text"], arm)
        except (ValueError, KeyError, TypeError):
            if (r["status"], r["decision"]) != ("invalid_output", "unknown"):
                raise ValueError("incorrect invalid-output handling")
        else:
            if any(r[k] != v for k, v in parsed.items()):
                raise ValueError("review differs from raw text")
    return records


def schema_diagnostic(record):
    """Post-hoc CPU sensitivity analysis. Never changes the frozen decision."""
    if record["status"] != "invalid_output":
        return record["decision"]
    raw = record["raw_text"].strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    try:
        obj = json.loads(fenced.group(1) if fenced else raw)
        attrs = obj["visible_attributes"]
        if (
            not isinstance(attrs, list)
            or not attrs
            or not all(isinstance(v, str) and v.strip() for v in attrs)
        ):
            return "unknown"
        obj["visible_attributes"] = ", ".join(attrs)
        return parse_answer(json.dumps(obj), "s3b")["decision"]
    except (ValueError, KeyError, TypeError):
        return "unknown"


def totals(rows, arm):
    scored = [r for r in rows if r["arms"][arm] is not None]
    tp = fp = fn = negative_fp = whole = 0
    matched = []
    for r in scored:
        data = r["arms"][arm]
        tp += len(data["tp"])
        fp += len(data["fp"])
        fn += r["targets"] - len(data["tp"])
        matched.extend(x["iou"] for x in data["tp"].values())
        negative_fp += len(data["fp"]) if r["role"] == "negative" else 0
        whole += len(data["whole_confound"])
    return dict(
        prf((tp, fp, fn)),
        negative_fp=negative_fp,
        part_whole_confusion=whole,
        mean_iou_all=rate(sum(matched), tp + fn),
        mean_iou_matched=rate(sum(matched), tp),
        scored=len(scored),
        missing_labels=len(rows) - len(scored),
    )


def paired(rows, old, new):
    changes = Counter(dict(new_tp=0, lost_tp=0, new_fp=0, removed_fp=0))
    for row in rows:
        a, b = row["arms"][old], row["arms"][new]
        if a is None:
            continue
        old_targets = {e["target"] for e in a["tp"].values()}
        new_targets = {e["target"] for e in b["tp"].values()}
        changes.update(
            dict(
                new_tp=len(new_targets - old_targets),
                lost_tp=len(old_targets - new_targets),
                new_fp=len(set(b["fp"]) - set(a["fp"])),
                removed_fp=len(set(a["fp"]) - set(b["fp"])),
            )
        )
    return dict(changes)


def report_group(rows, names):
    scores = {arm: totals(rows, arm) for arm in names}
    summary = dict(
        scores=scores,
        comparisons={},
        risk_coverage={},
        statuses={},
        cluster_intervals={},
    )
    for arm in ("legacy", "s3a", "s3b"):
        summary["statuses"][arm] = dict(
            Counter(c["reviews"][arm]["status"] for r in rows for c in r["candidates"])
        )
        for ref in {"legacy": ["v4"], "s3a": ["v4", "legacy"], "s3b": ["v4", "s3a"]}[
            arm
        ]:
            summary["comparisons"][f"{arm}_vs_{ref}"] = paired(rows, ref, arm)
        curve = []
        for name in (arm, arm + "_with_unknown", "v4"):
            res = scores[name]
            count = res["tp"] + res["fp"]
            base = scores["v4"]
            curve.append(
                dict(
                    policy=name,
                    covered=count,
                    coverage=rate(count, base["tp"] + base["fp"]),
                    risk=rate(res["fp"], count),
                    tp_retention=rate(res["tp"], base["tp"]),
                    fp_retention=rate(res["fp"], base["fp"]),
                )
            )
        summary["risk_coverage"][arm] = curve
        # Sample whole scene clusters, including their views and query repetitions.
        clusters = defaultdict(list)
        for r in rows:
            clusters[(r["split"], r["scene"])].append(r)
        vals = []
        for group in clusters.values():
            a, b = totals(group, arm), totals(group, "v4")
            vals.append([a["tp"], a["fp"], b["tp"], b["fp"]])
        vals = np.array(vals)
        draws = np.random.default_rng(49).integers(len(vals), size=(2000, len(vals)))
        v = vals[draws].sum(axis=1)

        def ci(num, den):
            ok = den > 0
            return (
                np.quantile(num[ok] / den[ok], [0.025, 0.975]).tolist()
                if ok.any() and len(vals) > 1
                else None
            )

        summary["cluster_intervals"][arm] = dict(
            n=len(vals),
            tp_retention=ci(v[:, 0], v[:, 2]),
            risk=ci(v[:, 1], v[:, 0] + v[:, 1]),
        )
    return summary


def evaluate(args):
    frozen = args.archive / "frozen"
    lock = json.loads(Path("config/perception/sem44-matrix-lock.json").read_text())
    gt = json.loads((frozen / "private/oracle.json").read_text())
    if (
        key_digest(gt["rows"]) != lock["key_sha256"]
        or digest(frozen / "inputs/batch.json") != lock["model_inputs"]["batch.json"]
    ):
        raise ValueError("matrix lock mismatch")
    batch = unique(json.loads((frozen / "inputs/batch.json").read_text())["rows"])
    gt = unique(gt["rows"])
    archive_audit = json.loads((args.archive / "qwen/review.verified.json").read_text())
    if (
        digest(args.archive / "qwen/review.jsonl") != archive_audit["output_sha256"]
        or digest(args.archive / "sam/v5-review.jsonl")
        != archive_audit["request_sha256"]
    ):
        raise ValueError("archived legacy answer or candidate index mismatch")
    old = read_rows(args.archive / "qwen/review.jsonl")
    legacy_inputs = read_rows(args.archive / "sam/v5-review.jsonl")
    for rid, r in old.items():
        req = legacy_inputs[rid]
        if (
            any(
                r[k] != req[k]
                for k in ("id", "query", "bbox_xyxy", "image_sha256", "crop_rgb_sha256")
            )
            or parse(r["raw_text"], "review", 0, 0)["decision"] != r["decision"]
        ):
            raise ValueError("old answer mismatch")
    q = args.run / "presentations/requests.jsonl"
    reviews = dict(
        legacy=old,
        s3a=check_reviews(q, old, args.run / "s3a", "s3a"),
        s3b=check_reviews(q, old, args.run / "s3b", "s3b"),
    )
    sources = defaultdict(dict)
    for rid, r in read_rows(q).items():
        if any(
            legacy_inputs[rid][k] != r[k]
            for k in (
                "request_id",
                "mask_index",
                "mask_digest",
                "query",
                "image_sha256",
                "bbox_xyxy",
            )
        ):
            raise ValueError("old and new candidate identity mismatch")
        sources[r["request_id"]][r["mask_index"]] = r
    root = args.archive / "sam/v4"
    if (
        digest(root / "rows.jsonl")
        != json.loads((root / "report.json").read_text())["rows_sha256"]
    ):
        raise ValueError("V4 index mismatch")
    joint = read_rows(root / "rows.jsonl")
    if joint.keys() != gt.keys():
        raise ValueError("V4 matrix incomplete")
    truth = {}
    for key, g in gt.items():
        if not g["scorable"]:
            truth[key] = None
            continue
        p = checked_file(frozen / "private", g["truth"], g["truth_sha256"])
        if g["scene"] == "worker_c_c1" and g["label"] == "dishcloth":
            name = g["view"] + ".npz"
            p = checked_file(
                args.flex, name, lock["cloth_color_supplement_sha256"][name]
            )
        with np.load(p, allow_pickle=False) as data:
            truth[key] = data["instances"]
    parents = {
        (g["split"], g["case"], g["view"], g["label"]): truth[key]
        for key, g in gt.items()
        if g["role"] == "object"
    }
    result = []
    for key, g in gt.items():
        j = joint[key]
        with np.load(
            checked_file(root, j["file"], j["sha256"]), allow_pickle=False
        ) as archive:
            masks = archive["masks"][j["kept"]]
        t = truth[key]
        ids = [] if t is None else np.unique(t[t > 0]).astype(int).tolist()
        overlaps = np.array([[iou(m, t == i) for i in ids] for m in masks]).reshape(
            len(masks), len(ids)
        )
        parent = parents.get((g["split"], g["case"], g["view"], g["parent"]))
        confounded = set()
        if parent is not None and t is not None:
            for i, m in enumerate(masks):
                best = max(
                    (iou(m, parent == x) for x in np.unique(parent[parent > 0])),
                    default=0.0,
                )
                if best >= 0.5 and best > max(overlaps[i], default=0.0):
                    confounded.add(i)
        candidates = []
        selectors = {"v4": list(range(len(masks))), "s3b_schema_diagnostic": []}
        for arm in reviews:
            selectors[arm] = []
            selectors[arm + "_with_unknown"] = []
        for i, (mask, native) in enumerate(zip(masks, j["kept"], strict=True)):
            src = sources[key][native]
            if (
                array_digest(mask) != src["mask_digest"]
                or src["mask_artifact_sha256"] != j["sha256"]
            ):
                raise ValueError("native mask differs")
            original = checked_file(
                frozen / "inputs", batch[key]["image"], src["image_sha256"]
            )
            with Image.open(original) as im:
                replayed = render(im.convert("RGB"), mask)
            for (view, extent), stored in zip(replayed, src["views"], strict=True):
                if (
                    extent != stored["original_box_xyxy"]
                    or sha256(view.tobytes()).hexdigest() != stored["rgb_sha256"]
                ):
                    raise ValueError("presentation differs from the original candidate")
            c = dict(id=src["id"], mask_index=native, within_budget=i < 4, reviews={})
            for arm, answers in reviews.items():
                a = answers[src["id"]]
                c["reviews"][arm] = dict(decision=a["decision"], status=a["status"])
                if a["decision"] == "yes":
                    selectors[arm].append(i)
                if a["decision"] != "no":
                    selectors[arm + "_with_unknown"].append(i)
            c["s3b_schema_diagnostic"] = schema_diagnostic(reviews["s3b"][src["id"]])
            if c["s3b_schema_diagnostic"] == "yes":
                selectors["s3b_schema_diagnostic"].append(i)
            candidates.append(c)
        arms = {}
        for arm, indices in selectors.items():
            if t is None:
                arms[arm] = None
                continue
            matches = match(overlaps, indices, ids)
            arms[arm] = dict(
                tp={candidates[i]["id"]: m for i, m in matches.items()},
                fp=[candidates[i]["id"] for i in indices if i not in matches],
                whole_confound=[
                    candidates[i]["id"] for i in indices if i in confounded
                ],
            )
        result.append(
            dict(
                id=key,
                **{
                    k: g[k] for k in ("scene", "case", "split", "view", "role", "label")
                },
                query=j["query"],
                targets=len(ids) if t is not None else None,
                candidates=candidates,
                arms=arms,
            )
        )
    names = result[0]["arms"].keys()
    summary = {
        split: report_group(
            [r for r in result if split == "all" or r["split"] == split], names
        )
        for split in ["all", *sorted({r["split"] for r in result})]
    }
    for split, stats in summary.items():
        rows = [r for r in result if split == "all" or r["split"] == split]
        stats["schema_diagnostic"] = dict(
            decisions=dict(
                Counter(
                    c["s3b_schema_diagnostic"] for r in rows for c in r["candidates"]
                )
            ),
            vs_s3a=paired(rows, "s3a", "s3b_schema_diagnostic"),
        )
    transitions = {}
    for left, right in (("legacy", "s3a"), ("s3a", "s3b")):
        transitions[right + "_vs_" + left] = dict(
            Counter(
                c["reviews"][left]["status"] + "->" + c["reviews"][right]["status"]
                for row in result
                for c in row["candidates"]
            )
        )
    timing = {}
    budgets = {}
    policy = json.loads(Path("config/perception/sem49-policy.json").read_text())
    for arm in ("s3a", "s3b"):
        records = list(reviews[arm].values())
        batches = {r["batch"]: r for r in records if "batch_generate_ms" in r}
        runtime = json.loads((args.run / arm / "runtime.json").read_text())
        configs = {}
        for filename in ("generation_config.json", "preprocessor_config.json"):
            path = checked_file(
                args.run / "processor", filename, runtime["checkpoint_sha256"][filename]
            )
            configs[filename] = json.loads(path.read_text())
        eos = set(configs["generation_config.json"]["eos_token_id"])
        processor = configs["preprocessor_config.json"]
        by_request = defaultdict(Counter)
        for r in records:
            counts = by_request[r["request_id"]]
            counts["reviewer"] += 1
            if "raw_token_ids" in r:
                token_ids = r["raw_token_ids"]
                counts["generated_tokens"] += next(
                    (i + 1 for i, tok in enumerate(token_ids) if tok in eos),
                    len(token_ids),
                )
                patches = sum(int(np.prod(grid)) for grid in r["image_grid_thw"])
                counts["visual_tokens"] += patches // processor["merge_size"] ** 2
                counts["pixels"] += patches * processor["patch_size"] ** 2
        budgets[arm] = {
            key: dict(
                counts=dict(v),
                over_limits=[k for k, n in v.items() if n > policy["limits"][k]],
            )
            for key, v in by_request.items()
        }
        timing[arm] = dict(
            rows=len(records),
            measured_batches=len(batches),
            cold_start_s=runtime["cold_start_s"],
            gpu=runtime["gpu"],
            peak_cuda_bytes=max(
                (r["peak_cuda_bytes"] for r in batches.values()), default=None
            ),
        )
        for metric in ("batch_generate_ms", "batch_preprocess_ms"):
            values = [r[metric] for r in batches.values()]
            timing[arm][metric] = (
                dict(
                    total=sum(values),
                    p50=float(np.median(values)),
                    p95=float(np.quantile(values, 0.95)),
                )
                if values
                else None
            )
    strata = {
        field: {
            value: {
                arm: totals([r for r in result if r[field] == value], arm)
                for arm in ("v4", "legacy", "s3a", "s3b")
            }
            for value in sorted({r[field] for r in result})
        }
        for field in ("role", "label")
    }
    gate = json.loads(Path("config/perception/sem49-policy.json").read_text())[
        "review_gate"
    ]
    gate_results = {}
    for arm in ("s3a", "s3b"):
        dev = summary["development"]["risk_coverage"][arm][0]
        overall = summary["all"]["risk_coverage"][arm][0]
        dev_pass = (
            dev["tp_retention"] is not None
            and dev["fp_retention"] is not None
            and dev["tp_retention"] >= gate["min_correct_retention"]
            and dev["fp_retention"] <= gate["max_fp_retention"]
        )
        all_pass = (
            overall["tp_retention"] is not None
            and overall["tp_retention"] >= 0.99
            and overall["risk"] is not None
            and overall["risk"] <= 0.03
            and summary["all"]["scores"][arm]["fp"]
            < summary["all"]["scores"]["v4"]["fp"]
        )
        gate_results[arm] = dict(
            development_pass=dev_pass,
            secondary_all_pass=all_pass,
            recommendation="eligible_for_blind_test"
            if dev_pass and all_pass
            else "diagnostic_only",
        )
    detail = dict(
        gate_results=gate_results,
        request_resource_counts=budgets,
        transitions=transitions,
        performance=timing,
        strata=strata,
        over_budget=[
            c["id"] for r in result for c in r["candidates"] if not c["within_budget"]
        ],
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "candidate-pairs.jsonl").open("x") as f:
        for row in result:
            for c in row["candidates"]:
                candidate_id = c["id"]
                pair = dict(
                    id=candidate_id,
                    request_id=row["id"],
                    query=row["query"],
                    label=row["label"],
                    split=row["split"],
                )
                v4 = row["arms"]["v4"]
                pair["v4_outcome"] = (
                    None if v4 is None else ("tp" if candidate_id in v4["tp"] else "fp")
                )
                pair["answers"] = {}
                for arm, records in reviews.items():
                    response = records[candidate_id]
                    pair["answers"][arm] = {
                        k: response[k]
                        for k in (
                            "status",
                            "decision",
                            "observed",
                            "contradiction",
                            "uncertainty",
                            "raw_text",
                            "error",
                        )
                        if k in response
                    }
                f.write(json.dumps(pair) + "\n")
    (args.output / "detail.json").write_text(
        json.dumps(detail, indent=2, allow_nan=False)
    )
    (args.output / "rows.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in result)
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "flex", "run", "output"):
        p.add_argument(k, type=Path)
    evaluate(p.parse_args())
