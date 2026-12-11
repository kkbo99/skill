"""Run C1 Astra or archived Qwen locations through frozen SAM concept and isolated tracker paths."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from dexdemo.perception.rgbd import array_digest
from dexdemo.perception.semantic_lineage import deduplicate
from scripts.perception.sam31_experiment import CHECKPOINT_SHA256, meta_model, timed, verify_checkpoint
from scripts.perception.sem42_predict import META_ENTRY_POINTS, META_REVISION, POLICY, checksum
from scripts.perception.sem44_joint import read_rows
from scripts.perception.sem49_concept import run_arm
from scripts.perception.sem49_point import isolated_call, local_mask


def point_arm(model, image, row, proposals, output, repeat):
    import torch

    calls, returns, masks = [], [], []
    excluded = {}
    arm = "point_repeat" if repeat else "point"

    def tensor(values, integer=False):
        return torch.tensor(values, dtype=torch.int32 if integer else torch.float32)

    for i, prop in enumerate(proposals):
        point = prop["coordinates"]
        call_id = f"{row['id']}-{arm}-{i}"
        call = dict(call_id=call_id, proposal_id=prop["proposal_id"], terminal=True,
                    obj_id=1, session_id=call_id, frame=0, pixel_xy=point, clicks=2 if repeat else 1,
                    relative_xy=[v / d for v, d in zip(point, image.size)], positive=True,
                    clear_old_points=True, returns=[])
        calls.append(call)
        native, ms = timed(lambda: isolated_call(model, image, point, tensor, repeat), "cuda")
        path = output / (call_id + ".npz")
        np.savez_compressed(path, **native)
        call.update(status="returned", ms=ms, artifact=path.name, sha256=checksum(path),
                    returned_ids=native["out_obj_ids"].tolist())
        if repeat:
            call["first_ids"] = native["first_out_obj_ids"].tolist()
        idx, mask = local_mask(native, 1)
        if mask is None:
            call["status"] = "missing_local_object"
            continue
        mid = call_id + "-obj1"
        inside = bool(mask[int(point[1]), int(point[0])])
        item = dict(mask_id=mid, index=idx, mask_digest=array_digest(mask),
                    score=float(native["out_probs"][idx]), point_inside=inside)
        call["returns"].append(item)
        if inside:
            returns.append(item)
            masks.append(mask)
        else:
            excluded[mid] = dict(reason="point_outside_mask")
    decisions = deduplicate(returns, masks, POLICY["score_threshold"], POLICY["duplicate_iou"])
    return dict(arm=arm, calls=calls, decisions=decisions | excluded, reviewer=None,
                status="evaluated" if calls else "no_proposal")


def run(args):
    import sam3
    import torch
    from sam3.model.sam3_image_processor import Sam3Processor

    point_cfg = json.loads(args.point_config.read_bytes())
    source = Path(sam3.__file__).resolve().parent
    for name, digest in (META_ENTRY_POINTS | {
        "model/sam3_multiplex_tracking.py": point_cfg["tracking_source_sha256"]
    }).items():
        if checksum(source / name) != digest:
            raise ValueError("unexpected SAM source")
    if checksum(args.requests) != point_cfg["requests_sha256"]:
        raise ValueError("incorrect historical request matrix")
    verify_checkpoint(args.checkpoint)
    free, total = torch.cuda.mem_get_info()
    if torch.cuda.device_count() != 1 or free < 32 * 1024**3:
        raise RuntimeError("coordinated GPU unavailable")
    torch.cuda.set_per_process_memory_fraction(32 * 1024**3 / total)
    inputs = read_rows(args.requests)
    queries = json.loads(args.plan.read_bytes())["queries"]
    if [q["id"] for q in queries] != [f"r{i:04d}" for i in range(161, 183)]:
        raise ValueError("incomplete C1 manifest")
    args.output.mkdir(parents=True, exist_ok=False)
    audit = args.output / "load.jsonl"
    predictor, load_ms = timed(lambda: meta_model(args.checkpoint, "cuda", audit), "cuda")
    if [json.loads(l)["validated"] for l in audit.read_text().splitlines()] != [
        dict(matched=1623, missing=[], unexpected=[], shape_mismatch={})
    ] or type(predictor.model).__name__ != "Sam3MultiplexTrackingWithInteractivity":
        raise ValueError("incorrect model or incomplete weights")
    processor = Sam3Processor(predictor.model.detector, resolution=POLICY["resolution"], device="cuda",
                              confidence_threshold=POLICY["proposal_threshold"])
    qwen = None
    if args.qwen_ground:
        if checksum(args.qwen_ground) != "fbb63536ef881d6da9e7005ae25964ea515e6c6bd764ff9aab9a818564e3ca69":
            raise ValueError("incorrect archived Qwen output")
        qwen = read_rows(args.qwen_ground)
    rows = args.output / "rows.jsonl"
    with rows.open("x") as out, torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for q in queries:
            req = inputs[q["id"]]
            if any(q[k] != req[k] for k in ("id", "query", "image_sha256", "width", "height")):
                raise ValueError("plan/request mismatch")
            image_path = args.requests.parent / req["image"]
            if checksum(image_path) != q["image_sha256"]:
                raise ValueError("RGB binding mismatch")
            with Image.open(image_path) as src:
                image = src.convert("RGB")
            if image.size != (q["width"], q["height"]):
                raise ValueError("wrong original image size")
            for arm in args.arms:
                source_arm = "point" if arm.startswith("point") else "box"
                if qwen is None:
                    path = args.api / f"{source_arm}-{q['id']}.json"
                    api = json.loads(path.read_bytes())
                    status = api["status"]
                    seconds = api["seconds"]
                    if api["arm"] != source_arm or any(api[k] != q[k] for k in ("id", "query", "image_sha256")):
                        raise ValueError("locator binding mismatch")
                    parsed = api["parsed"] if status == "completed" else None
                    locator_status = parsed["status"] if parsed else None
                    proposals = parsed["instances"] if locator_status == "found" else []
                else:
                    path = args.qwen_ground
                    api = qwen[q["id"]]
                    if source_arm != "point" or any(api[k] != q[k] for k in ("id", "query", "image_sha256")):
                        raise ValueError("archived Qwen point mismatch")
                    status, seconds = "archived_qwen", None
                    locator_status = api["status"]
                    proposals = [dict(coordinates=c["point_xy"], local_id=f"qwen-{i}") for i, c in enumerate(api["candidates"])]
                proposals = [p | dict(proposal_id=f"{q['id']}-{source_arm}-p{i}") for i, p in enumerate(proposals)]
                start = perf_counter()
                enc = 0.
                for p in proposals:
                    c = p["coordinates"]
                    if source_arm == "point" and not (len(c) == 2 and 0 <= c[0] < image.width and 0 <= c[1] < image.height):
                        raise ValueError("invalid native point")
                if source_arm == "point":
                    result = point_arm(predictor.model, image, req, proposals, args.output, arm == "point_repeat")
                else:
                    base = None
                    if proposals:
                        base, enc = timed(lambda: processor.set_image(image), "cuda")
                    boxes = [p | dict(bbox_xyxy=p["coordinates"]) for p in proposals]
                    result = run_arm(processor, base, req, "text_box", boxes, args.output, "cuda")
                wall = (perf_counter() - start) * 1000
                record = q | dict(arm=("qwen_" + arm if qwen is not None else arm), proposals=proposals, api_sha256=checksum(path), api_status=status,
                                   locator_status=locator_status, api_seconds=seconds,
                                   image_index=0, parent_evidence="unverified", encode_ms=enc, sam_wall_ms=wall,
                                   sam_sync_ms=enc + sum(c["ms"] for c in result["calls"]), result=result)
                out.write(json.dumps(record, allow_nan=False) + "\n")
                out.flush()
    report = dict(schema="sem53-sam-1", policy=POLICY, checkpoint_sha256=CHECKPOINT_SHA256,
                  source_sha256=checksum(Path(__file__)), model_revision=META_REVISION, load_ms=load_ms,
                  point_config_sha256=checksum(args.point_config), plan_sha256=checksum(args.plan),
                  torch=torch.__version__, gpu=torch.cuda.get_device_name(), load_sha256=checksum(audit),
                  rows_sha256=checksum(rows), peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("api", "plan", "requests", "output", "checkpoint", "point-config"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--qwen-ground", type=Path, help="Replay frozen Qwen points instead of Astra API records")
    parser.add_argument("--arms", nargs="+", choices=("box", "point", "point_repeat"),
                        default=["box", "point", "point_repeat"])
    run(parser.parse_args())
