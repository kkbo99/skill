"""Run three SAM concept arms with per-call native outputs on a frozen RGB-only subset."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from dexdemo.perception.rgbd import array_digest
from dexdemo.perception.semantic_lineage import deduplicate, spatial_relation
from scripts.perception.sam31_experiment import CHECKPOINT_SHA256, meta_model, timed, verify_checkpoint
from scripts.perception.sem42_diagnostics import normalized_box, request_state
from scripts.perception.sem42_predict import META_ENTRY_POINTS, META_REVISION, POLICY, _native_arrays, checksum
from scripts.perception.sem44_joint import read_rows


def requests_for_arm(arm, proposals):
    if arm == "text":
        return [None]
    if arm in ("box", "text_box"):
        return proposals
    raise ValueError("unknown concept arm")


def run_arm(processor, base, req, arm, proposals, output, device):
    calls, results, masks = [], [], []
    shape = req["height"], req["width"]
    for group, proposal in enumerate(requests_for_arm(arm, proposals)):
        state = request_state(base)
        box = proposal["bbox_xyxy"] if proposal else None
        steps = (["text"] if arm != "box" else []) + (["box"] if box else [])
        for step_index, step in enumerate(steps):
            call_id = f"{req['id']}-{arm}-{group}-{step_index}"
            prompt = req["query"] if step == "text" else list(normalized_box(box, shape))
            terminal = step_index == len(steps) - 1
            record = dict(call_id=call_id, proposal_id=proposal["proposal_id"] if proposal else None,
                          step=step, prompt=prompt, terminal=terminal, obj_id=None, returns=[])
            calls.append(record)
            started = perf_counter()
            try:
                if step == "text":
                    state, ms = timed(lambda: processor.set_text_prompt(prompt, state), device)
                else:
                    state, ms = timed(lambda: processor.add_geometric_prompt(prompt, True, state), device)
                native, boxes, scores = _native_arrays(state, shape)
                path = output / (call_id + ".npz")
                np.savez_compressed(path, masks=native, boxes=boxes, scores=scores)
                record.update(status="returned", ms=ms, artifact=path.name, sha256=checksum(path))
                for i, (mask, xyxy, score) in enumerate(zip(native, boxes, scores, strict=True)):
                    item = dict(mask_id=f"{call_id}-m{i}", mask_digest=array_digest(mask), index=i,
                                score=float(score), bbox_xyxy=xyxy.tolist(),
                                relation=spatial_relation(mask, box if step == "box" else None))
                    record["returns"].append(item)
                    if terminal:
                        results.append(item)
                        masks.append(mask)
            except Exception as exc:
                record.update(status="model_or_artifact_error", error=repr(exc), ms=(perf_counter()-started)*1000)
                break
    failed = any(c["status"] != "returned" for c in calls)
    decisions = deduplicate(results, masks, POLICY["score_threshold"], POLICY["duplicate_iou"])
    status = "error" if failed else ("evaluated" if calls else "no_proposal")
    return dict(arm=arm, status=status, calls=calls, decisions=decisions, reviewer=None,
                final_scope="diagnostic_only", parent_instance_evidence=None)


def run(args):
    import sam3
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    policy = json.loads(args.policy.read_bytes())
    if any(POLICY[k] != v for k, v in policy["policy"].items()):
        raise ValueError("SAM policy drift")
    if checksum(args.molmo / "candidates.jsonl") != policy["proposals_sha256"]:
        raise ValueError("unregistered locator outputs")
    if checksum(args.inputs) != "15a716b77730823fef560583e726787e16aaf829f162643e14ffa5e223407038":
        raise ValueError("unregistered requests")
    requests = read_rows(args.inputs)
    proposals = read_rows(args.molmo / "candidates.jsonl")
    raw = read_rows(args.molmo / "raw.jsonl")
    source = Path(sam3.__file__).resolve().parent
    if any(checksum(source / k) != v for k, v in META_ENTRY_POINTS.items()):
        raise ValueError("unapproved SAM source")
    verify_checkpoint(args.checkpoint)
    free, total = torch.cuda.mem_get_info()
    if torch.cuda.device_count() != 1 or free < 32 * 1024**3:
        raise RuntimeError("coordinated GPU unavailable")
    torch.cuda.set_per_process_memory_fraction(32 * 1024**3 / total)
    args.output.mkdir(parents=True, exist_ok=False)
    audit = args.output / "load.jsonl"
    model, load_ms = timed(lambda: meta_model(args.checkpoint, "cuda", audit), "cuda")
    if [json.loads(l)["validated"] for l in audit.read_text().splitlines()] != [
        dict(matched=1623, missing=[], unexpected=[], shape_mismatch={})]:
        raise ValueError("incomplete SAM load")
    processor = Sam3Processor(model.model.detector, resolution=POLICY["resolution"], device="cuda",
                              confidence_threshold=POLICY["proposal_threshold"])
    manifest_path = args.molmo / "manifest.json"
    report = dict(schema="sem49-concept-lineage-1", policy_sha256=checksum(args.policy),
                  source_sha256=checksum(Path(__file__)), load_ms=load_ms, load_audit_sha256=checksum(audit),
                  model_revision=META_REVISION, weights_sha256=CHECKPOINT_SHA256, entrypoints=META_ENTRY_POINTS,
                  locator_manifest=json.loads(manifest_path.read_bytes()), score_meaning="SAM detector score",
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), input_rows_sha256=checksum(args.inputs))
    rows = args.output / "rows.jsonl"
    with rows.open("x") as stream, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for key, role in policy["requests"].items():
            req, locator, raw_row = requests[key], proposals[key], raw[key]
            data = args.inputs.parent / req["image"]
            encoded = json.dumps(raw_row, ensure_ascii=False, allow_nan=False).encode()
            if (checksum(data) != req["image_sha256"] or sha256(encoded).hexdigest() != locator["raw_sha256"]
                    or checksum(manifest_path) != locator["manifest_sha256"]
                    or any(locator[k] != req[k] for k in ("id", "query", "image_sha256", "width", "height"))):
                raise ValueError("request/locator/raw binding mismatch")
            props = [dict(p, proposal_id=f"{key}-molmo-{i}") for i, p in enumerate(locator["candidates"])]
            row = dict(request_id=key, query=req["query"], query_sha256=sha256(req["query"].encode()).hexdigest(),
                       role=role, query_scope=policy["query_scope"], image_index=0, image_sha256=req["image_sha256"],
                       size_wh=[req["width"], req["height"]], locator_raw=raw_row, locator_status=locator["statuses"],
                       proposals=props, arms=[])
            try:
                with Image.open(data) as opened:
                    image = opened.convert("RGB")
                if image.size != tuple(row["size_wh"]):
                    raise ValueError("RGB native size mismatch")
                base, row["encode_ms"] = timed(lambda: processor.set_image(image), "cuda")
                for arm in policy["arms"]:
                    row["arms"].append(run_arm(processor, base, req, arm, props, args.output, "cuda"))
            except Exception as exc:
                row["error"] = repr(exc)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    report.update(rows_sha256=checksum(rows), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "molmo", "checkpoint", "policy", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
