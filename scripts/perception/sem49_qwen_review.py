"""Run either frozen S3 review arm on two authenticated, already rendered images."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time

from PIL import Image

from scripts.perception.sem44_qwen import (MODEL, REVISION, TRANSFORMERS_SOURCES,
                                          PROMPTS, digest, parse, validate_checkpoint)

DECOMPOSED = """Image 1 shows the scene and image 2 its context crop. Both mark exactly the same candidate in cyan. Review only the visibly marked region against the requested target: {query}. Determine whether the query names an object or a part. For a part, assess its visible relationship to its parent. For an object, assess object identity. Keep unseen mechanism or function separate from visible identity. Answer yes when visible evidence supports this candidate, no for a specific visible contradiction, or unknown when identification is ambiguous or unsupported. Return only a JSON object with string fields referent (what is marked), visible_attributes, part_parent (use 'not applicable' for object queries), unseen_function (or 'none required'), contradiction (required for no, otherwise 'none'), uncertainty (required for unknown, otherwise 'none'), and decision (yes/no/unknown)."""


def parse_answer(raw, arm):
    if arm == "s3a":
        result = parse(raw, "review", 0, 0)
        if not result["observed"].strip():
            raise ValueError("empty visible evidence")
        return result
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.DOTALL)
    value = json.loads(fenced.group(1) if fenced else raw)
    fields = ("referent","visible_attributes","part_parent","unseen_function","contradiction","uncertainty","decision")
    if not isinstance(value, dict) or any(not isinstance(value.get(k), str) or not value[k].strip() for k in fields):
        raise ValueError("missing decomposed review field")
    decision = value["decision"]
    if decision not in {"yes","no","unknown"}:
        raise ValueError("invalid decision")
    required = {"no":"contradiction","unknown":"uncertainty"}.get(decision)
    if required and value[required].strip().lower().strip(".") in {"none","n/a","not applicable","no","unknown"}:
        raise ValueError(f"{decision} without {required}")
    return dict(value, status=decision)


def prepare(row, directory, arm):
    views = row["views"]
    w, h = row["width"], row["height"]
    box = row["bbox_xyxy"]
    x0,y0,x1,y1 = box
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("invalid original candidate extent")
    if len(views) != 2 or views[0]["original_box_xyxy"] != [0,0,w,h]:
        raise ValueError("wrong scene view")
    content = []
    for i, view in enumerate(views):
        x,y,r,b = view["original_box_xyxy"]
        path = directory / view["file"]
        if (view["index"] != i or path.name != f"{row['id']}-{i}.png" or path.parent != directory
                or not (0 <= x <= x0 < x1 <= r <= w and 0 <= y <= y0 < y1 <= b <= h)
                or digest(path) != view["sha256"]):
            raise ValueError("view binding mismatch")
        with Image.open(path) as source:
            im = source.convert("RGB")
        if (list(im.size) != view["size"] or im.size != (r-x,b-y)
                or sha256(im.tobytes()).hexdigest() != view["rgb_sha256"]):
            raise ValueError("render digest or coordinate mismatch")
        content.append(dict(type="image", image=im))
    prompt = (PROMPTS["review"] if arm == "s3a" else DECOMPOSED).format(query=row["query"])
    return [dict(role="user",content=content+[dict(type="text",text=prompt)])], prompt


def run(args):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(transformers.__file__).parent
    if transformers.__version__ != "4.57.3" or any(digest(root/k)!=v for k,v in TRANSFORMERS_SOURCES.items()):
        raise ValueError("transformers implementation differs")
    hashes = validate_checkpoint(args.model, args.official)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    processor.tokenizer.padding_side = "left"
    model, info = Qwen3VLForConditionalGeneration.from_pretrained(args.model, local_files_only=True,
        trust_remote_code=False, output_loading_info=True, dtype=torch.bfloat16, device_map={"":"cuda:0"}, attn_implementation="sdpa")
    names = set(json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"])
    if any(info.values()) or names != set(model.state_dict()) or len(names) != 750:
        raise ValueError("incomplete model load")
    model.eval()
    torch.cuda.synchronize()
    runtime = dict(arm=args.arm, model=MODEL, revision=REVISION, checkpoint_sha256=hashes, load_audit=info,
        indexed_tensors=len(names), input_sha256=digest(args.requests), runner_sha256=digest(Path(__file__)),
        dependency_sha256=digest(Path(__file__).with_name("sem44_qwen.py")), cold_start_s=time.perf_counter()-started,
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
        cuda=torch.version.cuda, dtype="bfloat16", attention="sdpa", batch_size=8, do_sample=False, max_new_tokens=256)
    runtime_file = args.output/"runtime.json"
    runtime_file.write_text(json.dumps(runtime,indent=2))
    run_id = digest(runtime_file)
    rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate candidates")
    with (args.output/"answers.jsonl").open("x") as out:
        for start in range(0,len(rows),8):
            records, messages, valid = [], [], []
            prep = time.perf_counter()
            for row in rows[start:start+8]:
                record = {k:row[k] for k in ("id","request_id","query","mask_index","mask_digest","views")}
                record.update(arm=args.arm, runtime_sha256=run_id, batch=start//8, decision="unknown")
                records.append(record)
                try:
                    message, prompt = prepare(row,args.requests.parent,args.arm)
                    record.update(prompt=prompt,prompt_sha256=sha256(prompt.encode()).hexdigest())
                    messages.append(message)
                    valid.append(record)
                except Exception as exc:
                    record.update(status="invalid_input",error=repr(exc))
            if valid:
                try:
                    inputs = processor.apply_chat_template(messages,tokenize=True,padding=True,add_generation_prompt=True,
                                                return_dict=True,return_tensors="pt").to(model.device)
                    torch.cuda.synchronize()
                    prep_ms = (time.perf_counter()-prep)*1000
                    torch.cuda.reset_peak_memory_stats()
                    tick = time.perf_counter()
                    with torch.inference_mode():
                        generated = model.generate(**inputs,max_new_tokens=256,do_sample=False)[:,inputs.input_ids.shape[1]:]
                    torch.cuda.synchronize()
                    elapsed = (time.perf_counter()-tick)*1000
                    grids = iter(inputs.image_grid_thw.tolist())
                    for i,(rec,raw) in enumerate(zip(valid,processor.batch_decode(generated,skip_special_tokens=True),strict=True)):
                        rec.update(raw_text=raw, raw_token_ids=generated[i].tolist(), image_grid_thw=[next(grids),next(grids)],
                                   input_tokens=int(inputs.attention_mask[i].sum()),batch_preprocess_ms=prep_ms,
                                   batch_generate_ms=elapsed,peak_cuda_bytes=torch.cuda.max_memory_allocated())
                        try:
                            rec.update(parse_answer(raw,args.arm))
                        except (ValueError,TypeError,KeyError) as exc:
                            rec.update(status="invalid_output",error=repr(exc))
                except Exception as exc:
                    for rec in valid:
                        rec.update(status="inference_error",decision="unknown",error=repr(exc))
            for rec in records:
                out.write(json.dumps(rec)+"\n")
            out.flush()
            print(start+len(records),"/",len(rows),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model","official","requests","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--arm",choices=("s3a","s3b"),required=True)
    run(cli.parse_args())
