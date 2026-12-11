"""Run official precision and spatial-prompt diagnostics on frozen SEM-42 captures."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import json
import os
from unittest.mock import patch
from pathlib import Path

import numpy as np

from dexdemo.perception.rgbd import load_observation, observation_digest
from scripts.perception.sam31_experiment import (
    CHECKPOINT_SHA256, meta_model, save_predictions, timed, verify_checkpoint,
)
from scripts.perception.sem42_predict import (
    META_ENTRY_POINTS, META_REVISION, POLICY, _native_arrays, checksum, parse_cases, write_json,
)


def normalized_box(box, image_shape):
    height, width = image_shape
    edges = np.asarray(box, dtype=float)
    if edges.shape != (4,) or not np.isfinite(edges).all():
        raise ValueError("expected finite image box")
    x1, y1, x2, y2 = edges
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("box lies outside the image or has zero area")
    return ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)


def linear_then_activation(activation, linear, inputs):
    """Diagnostic equivalent of the pinned fused operation without its BF16 casts."""
    return activation()(linear(inputs))


def request_state(base):
    return {**base, "backbone_out": dict(base["backbone_out"])}


def read_locator(path, manifest_bytes, cases):
    data = json.loads(path.read_bytes())
    if data["schema"] != "sem42-locator-1" or data["manifest_sha256"] != sha256(manifest_bytes).hexdigest():
        raise ValueError("locator manifest mismatch")
    rows = {(row["case"], row["image"], row["prompt_index"]): row for row in data["rows"]}
    expected = {(case["id"], image, index)
                for case in cases for image in case["images"] for index in range(len(case["prompts"]))}
    if set(rows) != expected or len(rows) != len(data["rows"]):
        raise ValueError("locator observation or prompt index mismatch")
    return data["model"], rows


def _box_predictions(processor, base, boxes, shape):
    selected = []
    for item in boxes[:3]:
        box = item["xyxy"]
        center_box = normalized_box(box, shape)
        state = request_state(base)
        arrays = _native_arrays(processor.add_geometric_prompt(list(center_box), True, state), shape)
        x1, y1, x2, y2 = box
        for mask, predicted_box, score in zip(*arrays, strict=True):
            support = mask[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].sum()
            if support and 4 * support >= mask.sum():
                selected.append((mask, predicted_box, score))
    kept = []
    for mask, box, score in sorted(selected, key=lambda item: item[2], reverse=True):
        if any(np.count_nonzero(mask & previous) >= .8 * np.count_nonzero(mask | previous)
               for previous, _, _ in kept):
            continue
        kept.append((mask, box, score))
    if not kept:
        return np.empty((0, *shape), bool), np.empty((0, 4)), np.empty(0)
    masks, bbox, scores = zip(*kept, strict=True)
    return np.asarray(masks), np.asarray(bbox), np.asarray(scores)


def _inference(processor, base, prompt, boxes, shape, mode):
    if mode != "box":
        text = _native_arrays(processor.set_text_prompt(prompt, request_state(base)), shape)
        if mode == "text" or np.any(text[2] >= POLICY["score_threshold"]):
            return text, "text"
    return _box_predictions(processor, base, boxes, shape), "box" if boxes else "no_locator_box"


def run(args):
    from PIL import Image
    import sam3
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    package = Path(sam3.__file__).resolve().parent
    if any(checksum(package / path) != expected for path, expected in META_ENTRY_POINTS.items()):
        raise ValueError("installed Meta SAM 3.1 entry points differ from approved source")
    verify_checkpoint(args.checkpoint)
    if torch.cuda.device_count() != 1:
        raise ValueError("expose only the coordinated GPU")
    free, total = torch.cuda.mem_get_info()
    cap = args.max_memory_gib * 1024**3
    if not np.isfinite(cap) or not 0 < cap < total or cap > free:
        raise ValueError("coordinated memory limit exceeds available memory")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    torch.cuda.reset_peak_memory_stats()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    manifest = args.manifest.read_bytes()
    cases = parse_cases(json.loads(manifest))
    locator_model, locations = (None, {})
    if args.mode != "text":
        if args.locator is None:
            raise ValueError("box mode requires image-only locator evidence")
        locator_model, locations = read_locator(args.locator, manifest, cases)
    elif args.locator is not None:
        raise ValueError("text baseline must not accept locator evidence")
    args.output.mkdir(parents=True, exist_ok=False)
    audit = args.output / "checkpoint-audit.jsonl"
    model, load_ms = timed(lambda: meta_model(args.checkpoint, "cuda", audit), "cuda")
    records = [json.loads(line) for line in audit.read_text().splitlines()]
    expected = dict(matched=1623, missing=[], unexpected=[], shape_mismatch={})
    if len(records) != 1 or records[0]["validated"] != expected:
        raise ValueError("missing full Multiplex load audit")
    operation = nullcontext()
    if args.precision == "fp32":
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        if any(param.dtype != torch.float32 for param in model.model.parameters()):
            raise ValueError("FP32 requires FP32 official model parameters")
        from sam3.model import vitdet

        # The pinned upstream fused operation hard-casts inputs and parameters
        # to BF16. An unmodified no-autocast run fails at the next FP32 linear.
        operation = patch.object(vitdet, "addmm_act", linear_then_activation)
    processor = Sam3Processor(model.model.detector, resolution=POLICY["resolution"], device="cuda",
                              confidence_threshold=POLICY["proposal_threshold"])
    report = dict(schema="sem42-diagnostic-1", manifest_sha256=sha256(manifest).hexdigest(),
                  precision=args.precision, mode=args.mode, locator=locator_model,
                  fp32_fused_replacement="eager_linear_then_activation" if args.precision == "fp32" else None,
                  locator_sha256=checksum(args.locator) if args.locator is not None else None,
                  policy=POLICY, model_revision=META_REVISION, checkpoint_sha256=CHECKPOINT_SHA256,
                  checkpoint_audit_sha256=checksum(audit), torch=torch.__version__, device=torch.cuda.get_device_name(),
                  cold_load_ms=load_ms, images=[], rows=[])
    with operation, torch.inference_mode(), torch.autocast("cuda", enabled=args.precision == "bf16", dtype=torch.bfloat16):
        for case in cases:
            for image in case["images"]:
                data = (args.observations / case["scene"] / f"{image}.npz").read_bytes()
                frame = load_observation(BytesIO(data))
                digest = sha256(data).hexdigest()
                frame_digest = observation_digest(frame)
                base, encode_ms = timed(lambda: processor.set_image(Image.fromarray(frame.rgb)), "cuda")
                report["images"].append(dict(case=case["id"], image=image, encode_ms=encode_ms))
                for index, query in enumerate(case["prompts"]):
                    prompt = query["text"]
                    boxes = []
                    if locations:
                        row = locations[case["id"], image, index]
                        if ((row["prompt"], row["scene"], row["observation_sha256"], row["observation_digest"],
                             row["calibration"]) != (prompt, case["scene"], digest, frame_digest, args.calibration)):
                            raise ValueError("locator evidence did not bind this native capture and prompt")
                        boxes = row["boxes"]
                    result, elapsed = timed(lambda: _inference(
                        processor, base, prompt, boxes, frame.valid.shape, args.mode), "cuda")
                    (masks, coordinates, scores), route = result
                    output = args.output / case["id"] / image / f"{index:02d}"
                    saved = save_predictions(output, frame.rgb, masks, coordinates, scores,
                                             np.arange(len(masks)), elapsed)
                    report["rows"].append(dict(case=case["id"], scene=case["scene"], image=image,
                                               prompt_index=index, prompt=prompt, observation_sha256=digest,
                                               rgb_sha256=checksum(output / "rgb.png"),
                                               predictions_sha256=checksum(output / "predictions.npz"),
                                               route=route, locator_boxes=len(boxes), **saved))
                print(case["id"], image, flush=True)
    report["peak_cuda_bytes"] = dict(allocated=torch.cuda.max_memory_allocated(),
                                     reserved=torch.cuda.max_memory_reserved())
    write_json(args.output / "report.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "observations", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--precision", choices=("fp32", "bf16"), required=True)
    p.add_argument("--mode", choices=("text", "box", "hybrid"), default="text")
    p.add_argument("--locator", type=Path)
    p.add_argument("--calibration")
    p.add_argument("--max-memory-gib", type=float, default=32)
    os.environ["HF_HUB_OFFLINE"] = "1"
    run(p.parse_args())


if __name__ == "__main__":
    main()
