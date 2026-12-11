"""Offline Molmo3 grounding on a frozen RGB-only batch. Requires the pinned GPU environment."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image


REVIEWED_LOCK_SHA256 = "a897aace26124744f0951f4ae5e83d9fde9f9ac98a16be2be196472936805b8a"
PROMPTS = {
    "segment": "Segment {query}.",
    "point": "Point to {query}.",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_snapshot(model_dir, lock):
    files = lock["sha256"]
    extras = {p.name for p in model_dir.iterdir()} - set(files)
    if extras:
        raise ValueError(f"unexpected files in model snapshot: {sorted(extras)}")
    for name, expected in files.items():
        path = model_dir / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError(f"snapshot mismatch: {name}")


def append(path, payload):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")


def load_rgb(batch_dir, row):
    source = (batch_dir / row["image"]).resolve()
    if not source.is_relative_to(batch_dir) or source.suffix.lower() != ".png":
        raise ValueError("expected a batch-local RGB PNG")
    if digest(source) != row["image_sha256"]:
        raise ValueError("image digest mismatch")
    with Image.open(source) as image:
        if image.mode != "RGB" or image.size != (row["width"], row["height"]):
            raise ValueError("image mode or dimensions mismatch")
        return image.copy()


def generate(torch, model, processor, image, prompt):
    content = [{"type": "image"}, {"type": "text", "text": prompt}]
    begin = time.perf_counter()
    cpu_start = time.process_time()
    batch = processor.apply_chat_template(
        [{"role": "user", "content": content}], images=[image], tokenize=True,
    )
    meta, = processor._mm_metadata([image], None)
    transform = {"image_index": 0, "size_wh": list(meta["size"]),
                 "mapping_shape_hw": list(meta["mapping_shape"]),
                 "image_tensor_shape": list(batch["pixel_values"].shape) if "pixel_values" in batch else None,
                 "max_crops": processor.max_crops}
    encoded = time.perf_counter()
    batch = batch.to("cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_event, end_event = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start_event.record()
    with torch.inference_mode():
        result = model.generate(**batch, do_sample=False, max_new_tokens=96, return_dict_in_generate=True)
    end_event.record()
    torch.cuda.synchronize()
    ids = result.sequences[0, batch["input_ids"].shape[1]:].tolist()
    document = processor.decode(ids, result.grounding[0], images=[image], mask_threshold=0.5)
    return {
        "prompt": prompt, "transform": transform, "generated_ids": ids,
        "raw_text": processor.tokenizer.decode(ids, skip_special_tokens=False), "document": document,
        "complete": bool(ids and ids[-1] == processor.tokenizer.eos_token_id),
        "preprocess_wall_ms": 1000 * (encoded - begin), "gpu_elapsed_ms": start_event.elapsed_time(end_event),
        "wall_ms": 1000 * (time.perf_counter() - begin), "cpu_process_ms": 1000 * (time.process_time() - cpu_start),
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
    }


def extract(raw, mode, processor, image, output, identifier):
    if not raw["complete"]:
        raise ValueError("generation terminated before EOS")
    objects = []
    for element in raw["document"]["multi_modal"]:
        if mode == "point" and element["type"] == "points":
            for coord in element["coordinates"]:
                x, y = coord["x"], coord["y"]
                if coord["mm_ix"] != 0 or not (0 <= x < image.width and 0 <= y < image.height):
                    raise ValueError("invalid point index or pixel")
                objects.append([x, y])
        if mode == "segment" and element["type"] == "segmentation":
            masks = element.get("masks") or []
            indices = element.get("mm_ids")
            if indices is not None and indices != [0] * len(masks):
                raise ValueError("invalid mask image index")
            for rle in masks:
                mask = processor.rle_to_mask(rle)
                if mask.shape != (image.height, image.width) or not mask.any():
                    raise ValueError("empty mask or invalid mask dimensions")
                yy, xx = np.where(mask)
                filename = f"masks/{identifier}-{len(objects)}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(output / filename)
                score = element.get("confidence")
                if score is not None and not (math.isfinite(score) and 0 <= score <= 1):
                    raise ValueError("invalid model confidence")
                objects.append({
                    "bbox_xyxy": [int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)],
                    "bbox_source": "tight_native_mask", "mask_path": filename, "mask_sha256": digest(output / filename),
                    "mask_source": "molmo3_native", "confidence": score, "generated_label": element.get("label"),
                })
    return objects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "lock", "batch", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ[flag] = "1"
    if digest(args.lock) != REVIEWED_LOCK_SHA256:
        raise ValueError("model snapshot lock has not been reviewed")
    lock = json.loads(args.lock.read_text())
    verify_snapshot(args.model_dir, lock)
    import torch
    import transformers
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = json.loads(args.batch.read_text())["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate batch ID")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "masks").mkdir()
    torch.manual_seed(44)
    begin = time.perf_counter()
    opts = {"trust_remote_code": True, "local_files_only": True}
    processor = AutoProcessor.from_pretrained(str(args.model_dir.resolve()), **opts)
    model, loading = AutoModelForImageTextToText.from_pretrained(
        str(args.model_dir.resolve()), dtype=torch.bfloat16, use_safetensors=True, output_loading_info=True, **opts,
    )
    audit = {k: list(v) for k, v in loading.items()}
    (args.out / "loading.json").write_text(json.dumps(audit, indent=2, default=str) + "\n")
    if any(audit.values()):
        raise ValueError("unexpected checkpoint loading diagnostics")
    model.cuda().eval()
    torch.cuda.synchronize()
    manifest = {
        "model": lock["model"], "revision": lock["revision"], "license": lock["license"],
        "loading_sha256": digest(args.out / "loading.json"), "snapshot_lock_sha256": digest(args.lock), "batch_sha256": digest(args.batch), "script_sha256": digest(Path(__file__)),
        "prompts": PROMPTS, "transformers": transformers.__version__, "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(), "load_seconds": time.perf_counter()-begin,
        "processor": type(processor).__name__, "model_class": type(model).__name__, "dtype": str(model.dtype),
        "seed": 44, "mask_threshold": 0.5, "max_new_tokens": 96, "do_sample": False,
        "coordinates": "original RGB pixels; half-open xyxy; no external resize or crop",
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest_hash = digest(manifest_path)
    for i, row in enumerate(rows):
        record = {k: row[k] for k in ("id", "query", "image_sha256", "width", "height")}
        record.update(manifest_sha256=manifest_hash, candidates=[], raw_native_points=[], statuses={})
        raw_record = {"id": row["id"], "manifest_sha256": manifest_hash}
        for mode, template in PROMPTS.items():
            try:
                image = load_rgb(args.batch.resolve().parent, row)
                prediction = generate(torch, model, processor, image, template.format(query=row["query"]))
                raw_record[mode] = prediction
                objects = extract(prediction, mode, processor, image, args.out, f"{i:06d}")
                record["candidates" if mode == "segment" else "raw_native_points"] = objects
                expected_type = "segmentation" if mode == "segment" else "points"
                has_grounding = any(e["type"] == expected_type for e in prediction["document"]["multi_modal"])
                status = "no_detection" if has_grounding else "unknown_output"
                record["statuses"][mode] = "proposed" if objects else status
            except Exception as exc:
                record["statuses"][mode] = "error"
                raw_record.setdefault("errors", {})[mode] = f"{type(exc).__name__}: {exc}"
        append(args.out / "raw.jsonl", raw_record)
        record["raw_sha256"] = hashlib.sha256(json.dumps(raw_record, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        append(args.out / "candidates.jsonl", record)
        print(f"{i+1}/{len(rows)} {row['id']} {record['statuses']}", flush=True)


if __name__ == "__main__":
    main()
