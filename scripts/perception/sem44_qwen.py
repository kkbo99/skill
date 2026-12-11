"""Offline Qwen3-VL image grounding and semantic review. No Oracle inputs.

Pass --requests batch.json ({"rows":[...]}) or JSONL. Each row names id, image
and query. Mode defaults to ground. Review rows add bbox_xyxy in original
pixel-edge coordinates and are evaluated on the scene and candidate crop.
"""
import argparse
import hashlib
import inspect
from io import BytesIO
import json
import math
import platform
import re
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
CHECKPOINT_MANIFEST_SHA256 = "9389a736ed504e00ad11befe107912b960f535f502c15267bff8e681b6aed7af"
TRANSFORMERS_SOURCES = {
    "models/qwen2/tokenization_qwen2_fast.py": "1025a3b86526283bd86a447f0fe2d991d09775b32d3fdcc233c9e447b0611049",
    "models/qwen2_vl/image_processing_qwen2_vl_fast.py": "09bfa9b17df7c3f0c6159bc34008ee50f21d2472cd5bae7e5c21ba1ca13a423c",
    "models/qwen3_vl/modeling_qwen3_vl.py": "685b10cbc48556343df4e159199c5884d02db9ad227640f0f4fbe75ddf0b2a99",
    "models/qwen3_vl/processing_qwen3_vl.py": "efd8d64aaf608aad1ffb3e6d503d6a99e5227d007df95c1d9fa905d998cda4a9",
}
PROMPTS = {
    "ground": 'Locate every visually identifiable instance of the requested target: {query}. Treat a named part separately from the whole object. If absent or uncertain return []. Return only a JSON array of objects with keys "bbox_2d" [x1,y1,x2,y2] and "point_2d" [x,y] inside the target, all integer coordinates normalized to 0..1000.',
    "inventory": 'List the visible objects and separately identifiable parts. Return a JSON array of objects with keys "label" and "part_of" (null if standalone).',
    "correspond": 'The two RGB images are separate views, index 0 then index 1. Identify only confident cross-view correspondences of the requested target: {query}. Ground each correspondence with one interior point per view, normalized integers 0..1000. For ambiguous identity, unseen targets, or insufficient evidence, return no matches. Output a JSON object with keys "status" ("matched", "absent", "ambiguous" or "unknown") and "matches" (array of objects with point_0 and point_1).',
    "review": 'The first image shows the whole scene. The second is a candidate crop from it. Does the central subject in the second image visibly match this target: {query}? Distinguish functional parts from the whole object. Answer unknown for insufficient visual evidence. Output only a JSON object with keys "decision" ("yes", "no", or "unknown") and "observed" (brief visual evidence).',
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_checkpoint(directory, official):
    meta = json.loads(official.read_text())
    if meta["id"] != MODEL or meta["sha"] != REVISION:
        raise ValueError("unexpected model authority")
    expected_files = sorted((s["rfilename"], s["size"], s["blobId"], s.get("lfs", {}).get("sha256"))
                            for s in meta["siblings"])
    manifest = json.dumps(expected_files, separators=(",", ":")).encode()
    if hashlib.sha256(manifest).hexdigest() != CHECKPOINT_MANIFEST_SHA256:
        raise ValueError("checkpoint metadata differs from the frozen official file list")
    results = {}
    for entry in meta["siblings"]:
        name = entry["rfilename"]
        path = directory / name
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"size mismatch: {name}")
        actual = digest(path)
        if "lfs" in entry:
            valid = actual == entry["lfs"]["sha256"]
        else:
            blob = b"blob " + str(entry["size"]).encode() + b"\0" + path.read_bytes()
            valid = hashlib.sha1(blob).hexdigest() == entry["blobId"]
        if not valid:
            raise ValueError(f"content mismatch: {name}")
        results[name] = actual
    if set(p.name for p in directory.iterdir()) != set(results):
        raise ValueError("unlisted checkpoint files")
    return results


def coordinates(values, count, limit=1000):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("coordinate count")
    if any(type(v) is not int or not 0 <= v <= limit for v in values):
        raise ValueError("coordinate range or type")
    return values


def parse(raw, mode, width, height, second_size=None):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.DOTALL)
    value = json.loads(fenced.group(1) if fenced else raw)
    if mode == "correspond":
        status = value["status"]
        matches = value["matches"]
        if (status not in ("matched", "absent", "ambiguous", "unknown")
                or not isinstance(matches, list) or bool(matches) != (status == "matched")):
            raise ValueError("inconsistent correspondence status")
        pairs = []
        for match in matches:
            pair = []
            for i, (w, h) in enumerate(((width, height), second_size)):
                x, y = coordinates(match[f"point_{i}"], 2)
                if x == 1000 or y == 1000:
                    raise ValueError("point outside pixel domain")
                pair.append({"image_index": i, "point_xy": [x*w//1000, y*h//1000]})
            pairs.append(pair)
        return {"matches": pairs, "status": status}
    if mode == "review":
        decision = value["decision"]
        if decision not in ("yes", "no", "unknown") or not isinstance(value["observed"], str):
            raise ValueError("invalid review")
        return {"decision": decision, "observed": value["observed"], "status": decision}
    if not isinstance(value, list):
        raise ValueError("expected JSON list")
    if mode == "inventory":
        if any(not isinstance(v["label"], str) or not isinstance(v["part_of"], (str, type(None))) for v in value):
            raise ValueError("invalid inventory")
        return {"inventory": value, "status": "reported"}
    candidates = []
    for v in value:
        left, top, right, bottom = coordinates(v["bbox_2d"], 4)
        x, y = coordinates(v["point_2d"], 2)
        if not (left < right and top < bottom and left <= x < right and top <= y < bottom):
            raise ValueError("degenerate bbox or exterior point")
        candidates.append({
            "bbox_xyxy": [left * width // 1000, top * height // 1000,
                          math.ceil(right * width / 1000), math.ceil(bottom * height / 1000)],
            "point_xy": [x * width // 1000, y * height // 1000],
        })
    return {"candidates": candidates, "status": "localized" if candidates else "not_detected"}


def prepare(row, base, result):
    from PIL import Image
    path = base / row["image"]
    data = path.read_bytes()
    image_hash = hashlib.sha256(data).hexdigest()
    with Image.open(BytesIO(data)) as source:
        scene = source.convert("RGB")
    width, height = scene.size
    result.update(image_sha256=image_hash, width=width, height=height, image_index=0)
    if ((row.get("width", width), row.get("height", height)) != (width, height)
            or row.get("image_sha256", image_hash) != image_hash):
        raise ValueError("frozen input mismatch")
    imgs = [scene]
    mode = result["mode"]
    if mode == "correspond":
        view = row["second_view"]
        other_path = base / view["image"]
        other_data = other_path.read_bytes()
        other_hash = hashlib.sha256(other_data).hexdigest()
        with Image.open(BytesIO(other_data)) as source:
            other = source.convert("RGB")
        if (other_hash == image_hash or other_hash != view["image_sha256"]
                or other.size != (view["width"], view["height"])):
            raise ValueError("invalid distinct second view")
        imgs.append(other)
        result["second_view"] = dict(image_index=1, image_sha256=other_hash, width=other.width, height=other.height)
    if mode == "review":
        box = row["bbox_xyxy"]
        if (not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
                or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError("invalid candidate crop")
        crop = scene.crop(box)
        imgs.append(crop)
        result.update(bbox_xyxy=box, crop_image_index=1,
                      crop_rgb_sha256=hashlib.sha256(crop.tobytes()).hexdigest())
    prompt = PROMPTS[mode].format(query=row["query"])
    result.update(prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    content = [{"type": "image", "image": img} for img in imgs]
    return [{"role": "user", "content": content + [{"type": "text", "text": prompt}]}]


def main():
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "official", "requests", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--batch-size", type=int, default=4)
    cli.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = cli.parse_args()
    gpu = args.device == "cuda:0"
    synchronize = torch.cuda.synchronize if gpu else lambda: None
    rows = (json.loads(args.requests.read_text())["rows"] if args.requests.suffix == ".json"
            else [json.loads(line) for line in args.requests.read_text().splitlines() if line.strip()])
    if len({r["id"] for r in rows}) != len(rows) or args.batch_size < 1:
        raise ValueError("duplicate request IDs or invalid batch size")
    if args.output.exists() or args.output.with_suffix(".runtime.json").exists():
        raise FileExistsError("use a fresh output prefix")
    package = Path(transformers.__file__).parent
    if (transformers.__version__ != "4.57.3"
            or any(digest(package / name) != expected for name, expected in TRANSFORMERS_SOURCES.items())):
        raise ValueError("transformers version or pinned sources differ")
    hashes = validate_checkpoint(args.model, args.official)
    tick = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=False, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model, loading_info = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False, output_loading_info=True,
        dtype=torch.bfloat16 if gpu else torch.float32, device_map={"": args.device}, attn_implementation="sdpa",
    )
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    state_names = set(model.state_dict())
    load_audit = dict(loading_info=loading_info, indexed_tensor_count=len(index),
                      state_tensor_count=len(state_names), missing_indexed=sorted(set(index)-state_names),
                      unindexed_state=sorted(state_names-set(index)))
    print("checkpoint load audit", json.dumps(load_audit, default=str), flush=True)
    if any(loading_info.values()) or load_audit["missing_indexed"] or load_audit["unindexed_state"]:
        raise ValueError("checkpoint did not load all and only expected tensors")
    model.eval()
    synchronize()
    paths = {cls.__name__: Path(inspect.getfile(cls)) for cls in
             (type(processor), type(processor.image_processor), type(processor.tokenizer), type(model))}
    runtime = dict(model=MODEL, revision=REVISION, source_files={name: [p.name, digest(p)] for name, p in paths.items()},
                   load_audit=load_audit, checkpoint_sha256=hashes, torch=torch.__version__, transformers=transformers.__version__,
                   python=platform.python_version(), gpu=torch.cuda.get_device_name() if gpu else None, cuda=torch.version.cuda,
                   device=args.device, cpu_threads=torch.get_num_threads(),
                   dtype="bfloat16" if gpu else "float32", attention="sdpa", load_seconds=time.perf_counter()-tick,
                   requests_sha256=digest(args.requests), script_sha256=digest(Path(__file__)),
                   batch_size=args.batch_size, max_new_tokens=256, do_sample=False)
    with args.output.with_suffix(".runner.py").open("xb") as f:
        f.write(Path(__file__).read_bytes())
    runtime_path = args.output.with_suffix(".runtime.json")
    with runtime_path.open("x") as f:
        json.dump(runtime, f, indent=2)
    print(json.dumps(runtime), flush=True)
    runtime_hash = digest(runtime_path)
    with args.output.open("x") as out:
        for start in range(0, len(rows), args.batch_size):
            records, messages, valid = [], [], []
            for row in rows[start:start+args.batch_size]:
                record = dict(id=row["id"], query=row["query"], mode=row.get("mode", "ground"),
                              revision=REVISION, runtime_sha256=runtime_hash)
                if record["mode"] == "ground":
                    record["candidates"] = []
                records.append(record)
                try:
                    messages.append(prepare(row, args.requests.parent, record))
                    valid.append(record)
                except Exception as exc:
                    record.update(status="invalid_input", error=str(exc))
            if valid:
                try:
                    start_cpu = time.perf_counter()
                    inputs = processor.apply_chat_template(messages, tokenize=True, padding=True,
                        add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
                    synchronize()
                    pre_ms = (time.perf_counter()-start_cpu)*1000
                    if gpu:
                        torch.cuda.reset_peak_memory_stats()
                    tick = time.perf_counter()
                    with torch.inference_mode():
                        tokens = model.generate(**inputs, max_new_tokens=256, do_sample=False)
                    synchronize()
                    generation_ms = (time.perf_counter()-tick)*1000
                    generated = tokens[:, inputs["input_ids"].shape[1]:]
                    texts = processor.batch_decode(generated, skip_special_tokens=True)
                    grids = iter(inputs["image_grid_thw"].tolist())
                    for record in valid:
                        record["processed_image_grid_thw"] = [next(grids) for _ in range(2 if record["mode"] in ("review", "correspond") else 1)]
                    for record, raw in zip(valid, texts, strict=True):
                        record.update(raw_text=raw, batch_count=len(valid), batch_gpu_wall_ms=generation_ms if gpu else None,
                                      batch_cpu_generate_wall_ms=None if gpu else generation_ms,
                                      batch_preprocess_wall_ms=pre_ms, peak_cuda_bytes=torch.cuda.max_memory_allocated() if gpu else None)
                        try:
                            second = record.get("second_view")
                            size = (second["width"], second["height"]) if second else None
                            record.update(parse(raw, record["mode"], record["width"], record["height"], size))
                        except Exception as exc:
                            record.update(status="invalid_output", error=str(exc))
                except Exception as exc:
                    for record in valid:
                        record.update(status="inference_error", error=repr(exc))
            for record in records:
                out.write(json.dumps(record, ensure_ascii=False)+"\n")
            out.flush()
            print(start + len(records), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
