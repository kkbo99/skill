"""Offline RGB-only SAM 3.1 text and box inference on a frozen prompt batch."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.perception.sam31_experiment import CHECKPOINT_SHA256, meta_model, save_predictions, timed, verify_checkpoint
from scripts.perception.sem42_diagnostics import normalized_box, request_state
from scripts.perception.sem42_predict import META_ENTRY_POINTS, META_REVISION, POLICY, _native_arrays, checksum


def read_rows(path):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["id"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError("empty or duplicate request id")
        rows[key] = row
    if not rows:
        raise ValueError("empty batch")
    return rows


def bound_boxes(request, row, image_digest, shape):
    if (request["id"], request["query"], image_digest) != (row["id"], row["query"], row["image_sha256"]):
        raise ValueError("proposal does not bind the input image and query")
    return [normalized_box(proposal["bbox_xyxy"], shape) for proposal in row["candidates"]]


def infer(processor, base, query, boxes, shape):
    # None selects the text-only control. An empty proposal list is a genuine miss.
    prompts = [None] if boxes is None else boxes
    groups = []
    for box in prompts:
        state = request_state(base)
        state = processor.set_text_prompt(query, state)
        if box is not None:
            state = processor.add_geometric_prompt(list(box), True, state)
        groups.append(_native_arrays(state, shape))
    if not groups:
        return np.empty((0, *shape), bool), np.empty((0, 4)), np.empty(0)
    return tuple(np.concatenate(column) for column in zip(*groups, strict=True))


def run(args):
    import sam3
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    requests = read_rows(args.requests)
    proposals = read_rows(args.proposals) if args.proposals else None
    if proposals is not None and set(requests) != set(proposals):
        raise ValueError("incomplete or unexpected proposal rows")
    package = Path(sam3.__file__).resolve().parent
    if any(checksum(package / name) != digest for name, digest in META_ENTRY_POINTS.items()):
        raise ValueError("unapproved SAM source")
    verify_checkpoint(args.checkpoint)
    if torch.cuda.device_count() != 1:
        raise ValueError("expose the coordinated GPU only")
    free, total = torch.cuda.mem_get_info()
    cap = 32 * 1024**3
    if cap > free:
        raise RuntimeError("insufficient free GPU memory for the reserved budget")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    args.output.mkdir(parents=True, exist_ok=False)
    audit = args.output / "load.jsonl"
    model, load_ms = timed(lambda: meta_model(args.checkpoint, "cuda", audit), "cuda")
    records = [json.loads(line)["validated"] for line in audit.read_text().splitlines()]
    if records != [dict(matched=1623, missing=[], unexpected=[], shape_mismatch={})]:
        raise ValueError("incomplete SAM checkpoint audit")
    processor = Sam3Processor(model.model.detector, resolution=POLICY["resolution"], device="cuda",
                              confidence_threshold=POLICY["proposal_threshold"])
    metadata = dict(schema="sem44-sam-1", model_revision=META_REVISION, weights_sha256=CHECKPOINT_SHA256,
                    source_sha256=checksum(Path(__file__)), policy=POLICY, requests_sha256=checksum(args.requests),
                    proposals_sha256=checksum(args.proposals) if args.proposals else None, load_ms=load_ms,
                    load_audit_sha256=checksum(audit), torch=torch.__version__, device=torch.cuda.get_device_name())
    rows_path = args.output / "rows.jsonl"
    previous = None
    with rows_path.open("x") as rows, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index, request in enumerate(requests.values()):
            data = (args.requests.parent / request["image"]).read_bytes()
            digest = sha256(data).hexdigest()
            if digest != request["image_sha256"]:
                raise ValueError("image content differs from frozen request")
            encode_ms = 0.
            if previous != digest:
                with Image.open(BytesIO(data)) as image:
                    pixels = np.asarray(image.convert("RGB"))
                base, encode_ms = timed(lambda: processor.set_image(Image.fromarray(pixels)), "cuda")
                previous = digest
            shape = pixels.shape[:2]
            boxes = None if proposals is None else bound_boxes(request, proposals[request["id"]], digest, shape)
            arrays, elapsed = timed(lambda: infer(processor, base, request["query"], boxes, shape), "cuda")
            masks, coordinates, scores = arrays
            output = args.output / f"{index:05d}"
            raw = save_predictions(output, pixels, masks, coordinates, scores, np.arange(len(scores)), elapsed)
            kept = []
            for i in np.argsort(-scores, kind="stable"):
                if scores[i] < POLICY["score_threshold"] or not masks[i].any():
                    continue
                if any((masks[i] & masks[j]).sum() >= POLICY["duplicate_iou"] * (masks[i] | masks[j]).sum()
                       for j in kept):
                    continue
                kept.append(int(i))
            bundle = output / "predictions.npz"
            row = dict(id=request["id"], query=request["query"], image_sha256=digest, status="candidate" if kept else "undetected",
                       file=str(bundle.relative_to(args.output)), sha256=checksum(bundle), kept=kept,
                       image_encode_ms=encode_ms, **raw)
            rows.write(json.dumps(row, allow_nan=False) + "\n")
            rows.flush()
    metadata.update(rows_sha256=checksum(rows_path), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
    (args.output / "report.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "output", "checkpoint"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--proposals", type=Path)
    run(parser.parse_args())
