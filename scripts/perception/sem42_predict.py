"""Official SAM 3.1 single-frame predictions bound at RGB-D ingress."""

import argparse
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import re

import numpy as np

from dexdemo.perception.rgbd import load_observation
from scripts.perception.sam31_experiment import (
    CHECKPOINT_SHA256, as_numpy, meta_model, save_predictions, timed, verify_checkpoint,
)


META_REVISION = "931158ed160467ef343b345a2e7d6a413d61ac45"
POLICY = dict(proposal_threshold=.25, score_threshold=.5, duplicate_iou=.8, part_containment=.8,
              precision="cuda-bfloat16-autocast", resolution=1008)
META_ENTRY_POINTS = {
    "model_builder.py": "60cef72b1f7e4a2162d1c3f1ad2c0451bbbdc10e3484433a9aa2d016fed6b448",
    "model/sam3_image_processor.py": "d8738a0efb6138b01c0dc5deceffd29de9e675860a9a1ed3822b08766373333b",
    "assets/bpe_simple_vocab_16e6.txt.gz": "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a",
}
LEGACY_LABELS = {"trash can": "trash_can", "trash can lid": "trash_can_lid", "cup handle": "cup_handle"}
LEGACY_PARTS = {"cup handle": "cup", "trash can lid": "trash_can"}
LEGACY_NEGATIVES = {"banana", "stapler"}


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError("invalid capture identifier")
    return value


def parse_cases(manifest):
    cases = []
    for case in manifest["cases"]:
        if case.get("tracking"):
            continue
        images = tuple(_identifier(name) for name in case["images"])
        queries = []
        for value in case["prompts"]:
            if isinstance(value, str):
                parent = LEGACY_PARTS.get(value)
                role = "part" if parent else "negative" if value in LEGACY_NEGATIVES else "object"
                value = dict(text=value, label=LEGACY_LABELS.get(value, value), role=role)
                if parent:
                    value["parent"] = parent
            if not isinstance(value, dict) or not all(isinstance(value.get(k), str) and value[k].strip()
                                                    for k in ("text", "label", "role")):
                raise ValueError("invalid semantic query")
            if (value["role"] not in {"object", "part", "negative"}
                    or (value["role"] == "part") != bool(value.get("parent"))
                    or ("parent" in value and not isinstance(value["parent"], str))):
                raise ValueError("semantic query role or parent mismatch")
            queries.append(value)
        if not images or len(set(images)) != len(images) or not queries:
            raise ValueError("missing or repeated capture input")
        cases.append(dict(id=_identifier(case["id"]), scene=_identifier(case["scene"]),
                          images=images, prompts=queries))
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("empty matrix or duplicate case ID")
    return cases


def _relation(first, second, *, containment=False):
    intersection = int(np.count_nonzero(first & second))
    denominator = int(np.count_nonzero(first if containment else first | second))
    return intersection / denominator if denominator else 0.


def route_candidates(queries, proposals):
    """Filter proposals while preserving their original indices and decision reasons."""
    kept, audit = [], []
    for candidate in sorted(proposals, key=lambda row: (-row[4], row[0], row[1])):
        query, index, mask, box, score = candidate
        prompt = queries[query]
        role, label = prompt["role"], prompt["label"]
        local_id = f"q{query}:{index}"
        row = dict(query_index=query, raw_index=index, local_id=local_id)
        if score < POLICY["score_threshold"]:
            row["reason"] = "below_threshold"
        elif role == "negative":
            row["reason"] = "negative_query"
        elif not np.any(mask) or min(box[2] - box[0], box[3] - box[1]) <= 0:
            row["reason"] = "empty_geometry"
        else:
            duplicate = next((other for other in kept if
                              (queries[other[0]]["role"], queries[other[0]]["label"]) == (role, label)
                              and _relation(mask, other[2]) >= POLICY["duplicate_iou"]), None)
            if duplicate is not None:
                row.update(reason="duplicate_mask", duplicate_of=f"q{duplicate[0]}:{duplicate[1]}")
            else:
                row["reason"] = "retained"
                kept.append(candidate)
        audit.append(row)

    for row in audit:
        query = queries[row["query_index"]]
        if query["role"] != "part" or row["reason"] != "retained":
            continue
        child = next(candidate for candidate in kept if candidate[:2] == (row["query_index"], row["raw_index"]))
        parent_candidates = [(_relation(child[2], parent[2], containment=True), parent)
                             for parent in kept
                             if (queries[parent[0]]["role"], queries[parent[0]]["label"]) == ("object", query["parent"])]
        cover, parent = max(parent_candidates, key=lambda pair: pair[0], default=(0., None))
        row["parent_id"] = f"q{parent[0]}:{parent[1]}" if cover >= POLICY["part_containment"] else None
        row["parent_containment"] = cover
    return sorted(kept, key=lambda row: row[:2]), sorted(audit, key=lambda row: (row["query_index"], row["raw_index"]))


def freeze_payload(manifest):
    root = Path(__file__).resolve().parents[2]
    paths = ["scripts/perception/sem42_predict.py", "scripts/perception/sam31_experiment.py",
             "scripts/perception/evaluate_sem42.py", "dexdemo/perception/semantic_observation.py",
             "dexdemo/perception/rgbd.py", "scripts/perception/evaluate_sam31.py",
             "scripts/perception/evaluate.py", "scripts/perception/sem42_holdout_capture.py",
             "config/perception/sem42-holdout-capture.json"]
    return dict(schema="sem42-policy-1", manifest_sha256=checksum(manifest), policy=POLICY,
                model_revision=META_REVISION, checkpoint_sha256=CHECKPOINT_SHA256, meta_entry_points=META_ENTRY_POINTS,
                source_files={name: checksum(root / name) for name in paths})


def _native_arrays(prediction, image_shape):
    masks = as_numpy(prediction["masks"])
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    boxes, scores = as_numpy(prediction["boxes"]), as_numpy(prediction["scores"])
    if masks.ndim != 3 or masks.shape[1:] != image_shape:
        raise ValueError("official SAM masks do not match native image resolution")
    if (boxes.shape != (len(masks), 4) or scores.shape != (len(masks),)
            or not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError("invalid official SAM prediction arrays")
    return masks > .5, boxes, scores


def _one_image(path, case, image, processor, provenance, output, calibration, torch):
    from PIL import Image

    from dexdemo.perception.semantic_observation import (
        FrameBinding, SemanticDetection, SemanticObservation, SemanticQuery, save_semantic_observation,
    )

    encoded = path.read_bytes()
    frame = load_observation(BytesIO(encoded))
    binding = FrameBinding.from_frame(frame, calibration)
    path_digest = sha256(encoded).hexdigest()
    queries = case["prompts"]
    height, width = frame.valid.shape
    picture = Image.fromarray(frame.rgb)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state, encode_ms = timed(lambda: processor.set_image(picture), "cuda")
        rows, proposals = [], []
        for index, query in enumerate(queries):
            prediction, elapsed = timed(lambda: processor.set_text_prompt(query["text"], state), "cuda")
            masks, boxes, scores = _native_arrays(prediction, frame.valid.shape)
            target = output / case["id"] / image / f"{index:02d}"
            row = save_predictions(target, frame.rgb, masks, boxes, scores, np.arange(len(masks)), elapsed)
            rows.append(dict(case=case["id"], scene=case["scene"], image=image, prompt_index=index,
                             prompt=query["text"], observation_sha256=path_digest,
                             observation_digest=binding.observation_digest, calibration=calibration,
                             rgb_sha256=checksum(target / "rgb.png"),
                             predictions_sha256=checksum(target / "predictions.npz"),
                             **row))
            clipped = np.clip(boxes, (0, 0, 0, 0), (width, height, width, height))
            proposals.extend((index, n, mask, tuple(map(float, box)), float(score))
                             for n, (mask, box, score) in enumerate(zip(masks, clipped, scores)))

    kept, audit = route_candidates(queries, proposals)
    detections = tuple(SemanticDetection(f"q{query}:{raw}", query, mask, box, score)
                       for query, raw, mask, box, score in kept)
    observation = SemanticObservation(binding, provenance,
                                      tuple(SemanticQuery(q["role"], q["text"], q["label"], q.get("parent"))
                                            for q in queries), detections)
    observation_path = output / case["id"] / image / "semantic.npz"
    save_semantic_observation(observation_path, observation)
    for row in rows:
        row["routing"] = [decision for decision in audit if decision["query_index"] == row["prompt_index"]]
        row["semantic_digest"] = observation.digest
    return rows, dict(case=case["id"], scene=case["scene"], image=image, encode_ms=encode_ms,
                      observation_digest=binding.observation_digest, semantic_digest=observation.digest,
                      semantic_sha256=checksum(observation_path))


def run_report_header(frozen, **runtime):
    return {**frozen, **runtime, "schema": "sem42-run-1"}


def run(args):
    frozen = freeze_payload(args.manifest)
    if json.loads(args.frozen_policy.read_text()) != frozen:
        raise ValueError("locked prompts, thresholds, or source files changed")
    cases = parse_cases(json.loads(args.manifest.read_text()))
    verify_checkpoint(args.checkpoint)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import sam3
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    package = Path(sam3.__file__).resolve().parent
    for path, expected in META_ENTRY_POINTS.items():
        if checksum(package / path) != expected:
            raise ValueError(f"installed Meta SAM 3.1 source differs from {META_REVISION}: {path}")

    from dexdemo.perception.semantic_observation import ModelProvenance

    if torch.cuda.device_count() != 1:
        raise ValueError("expose only the coordinated GPU with CUDA_VISIBLE_DEVICES")
    free, total = torch.cuda.mem_get_info()
    cap = args.max_memory_gib * 1024**3
    if not np.isfinite(cap) or not 0 < cap <= free:
        raise ValueError("coordinated memory limit exceeds currently available memory")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=False)
    audit_path = args.output / "checkpoint-audit.jsonl"
    model, load_ms = timed(lambda: meta_model(args.checkpoint, "cuda", audit_path), "cuda")
    audits = [json.loads(line) for line in audit_path.read_text().splitlines()]
    if len(audits) != 1 or audits[0]["validated"]["matched"] != 1623:
        raise ValueError("missing full Multiplex load audit")
    processor = Sam3Processor(model.model.detector, resolution=POLICY["resolution"],
                              device="cuda", confidence_threshold=POLICY["proposal_threshold"])
    provenance = ModelProvenance("Meta SAM 3.1 Multiplex", META_REVISION, CHECKPOINT_SHA256, dict(POLICY))
    report = run_report_header(frozen, checkpoint_audit_sha256=checksum(audit_path),
                  frozen_policy_sha256=checksum(args.frozen_policy),
                  cold_load_ms=load_ms, torch=torch.__version__, torchvision=version("torchvision"),
                  numpy=np.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                  configured_cuda_limit_gib=args.max_memory_gib, rows=[], images=[])
    started = args.output / "run-start.json"
    write_json(started, report)
    for case in cases:
        for image in case["images"]:
            rows, record = _one_image(args.observations / case["scene"] / f"{image}.npz", case, image,
                                      processor, provenance, args.output, args.calibration, torch)
            report["rows"].extend(rows)
            report["images"].append(record)
            print(case["id"], image, len(rows), flush=True)
    report["peak_cuda_bytes"] = dict(allocated=torch.cuda.max_memory_allocated(),
                                     reserved=torch.cuda.max_memory_reserved())
    for key, values in (("encode_ms", [row["encode_ms"] for row in report["images"]]),
                        ("latency_ms", [row["latency_ms"] for row in report["rows"]])):
        report[key] = dict(p50=float(np.quantile(values, .5)), p95=float(np.quantile(values, .95)))
    write_json(args.output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("manifest", type=Path)
    freeze.add_argument("output", type=Path)
    predict = commands.add_parser("predict")
    for name in ("manifest", "observations", "output"):
        predict.add_argument(name, type=Path)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--calibration", required=True)
    predict.add_argument("--frozen-policy", type=Path, required=True)
    predict.add_argument("--max-memory-gib", type=float, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        parse_cases(json.loads(args.manifest.read_text()))
        write_json(args.output, freeze_payload(args.manifest))
    else:
        run(args)


if __name__ == "__main__":
    main()
