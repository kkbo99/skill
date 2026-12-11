"""Reconstruct point and V4 costs from archived executions and the pinned processor."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scripts.perception.sem44_joint import read_rows
from scripts.perception.sem44_molmo import REVIEWED_LOCK_SHA256, digest, verify_snapshot


def run(args):
    from transformers import AutoProcessor

    if digest(args.lock) != REVIEWED_LOCK_SHA256:
        raise ValueError("unexpected Molmo source")
    verify_snapshot(args.weights, json.loads(args.lock.read_text()))
    processor = AutoProcessor.from_pretrained(
        str(args.weights.resolve()), trust_remote_code=True, local_files_only=True
    )
    layout_fn = sys.modules[type(processor).__module__].image_layout
    raw, molmo, sam, point = [
        read_rows(p)
        for p in (
            args.molmo / "raw.jsonl",
            args.molmo / "candidates.jsonl",
            args.v4 / "rows.jsonl",
            args.point / "rows.jsonl",
        )
    ]
    if not raw.keys() == molmo.keys() == sam.keys() == point.keys():
        raise ValueError("incomplete usage rows")
    report = json.loads((args.point / "report.json").read_text())
    limits = json.loads(args.policy.read_text())["limits"]
    rows = []
    for ident, row in point.items():
        w, h = row["width"], row["height"]
        seq = raw[ident]
        tokens = sum(len(seq[mode]["generated_ids"]) for mode in ("point", "segment"))
        visual = patches = 0
        for mode in ("point", "segment"):
            x = seq[mode]["transform"]
            layout = layout_fn(h, w, x["max_crops"])
            if len(layout["patch_pos_ids"]) != x["image_tensor_shape"][1]:
                raise ValueError("processor layout differs from archived run")
            visual += len(layout["token_pooling"])
            patches += len(layout["patch_pos_ids"])
        clicks = sum(c.get("click_count", 1) for c in row["calls"] if c["attempted"])
        # Each V4 proposal runs set_text_prompt and add_geometric_prompt separately.
        v4_calls = 2 * len(molmo[ident]["candidates"])
        total = (
            sum(seq[k]["wall_ms"] for k in ("segment", "point"))
            + row["latency_ms"]
            + sam[ident]["latency_ms"]
            + sam[ident]["image_encode_ms"]
        )
        peak = max(
            [report["peak_bytes"]]
            + [seq[k]["peak_gpu_allocated_bytes"] for k in ("segment", "point")]
        )
        pixels = (
            patches * 378**2
            + (clicks + int(sam[ident]["image_encode_ms"] > 0)) * 1008**2
        )
        used = {
            "locator": 2,
            "segmenter": clicks + v4_calls,
            "reviewer": 0,
            "pixels": pixels,
            "visual_tokens": visual,
            "generated_tokens": tokens,
            "peak_gpu_bytes": peak,
            "timeout_s": total / 1000,
        }
        rows.append(
            {
                "id": ident,
                "measured_stage_sum_ms": total,
                "point_adapter_ms": row["latency_ms"],
                "point_sam_ms": sum(c.get("wall_ms", 0) for c in row["calls"]),
                "point_molmo_ms": seq["point"]["wall_ms"],
                "point_adapter_cpu_ms": row["cpu_ms"],
                "molmo_point_cpu_ms": seq["point"]["cpu_process_ms"],
                "molmo_preprocess_ms": seq["point"]["preprocess_wall_ms"],
                "clicks": clicks,
                "v4_sam_forward_calls": v4_calls,
                "usage": used,
                "over_budget": [k for k, v in used.items() if v > limits[k]],
            }
        )
    args.output.mkdir(exist_ok=False)
    (args.output / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        "rows": len(rows),
        "over_budget": sum(bool(r["over_budget"]) for r in rows),
        "load_ms": report["load_ms"],
        "peak_gpu_bytes": report["peak_bytes"],
        "timings": {},
        "limits": limits,
        "scope": "offline warm stage sum; excludes queue, startup, worker transfer, evaluator, reviewer, geometry and reobservation",
    }
    for k in (
        "measured_stage_sum_ms",
        "point_adapter_ms",
        "point_sam_ms",
        "point_molmo_ms",
        "point_adapter_cpu_ms",
    ):
        v = [r[k] for r in rows]
        summary["timings"][k] = {
            "p50": float(np.median(v)),
            "p95": float(np.quantile(v, 0.95)),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "lock", "molmo", "v4", "point", "output", "policy"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(parser.parse_args())
