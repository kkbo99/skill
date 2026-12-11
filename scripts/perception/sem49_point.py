"""Offline instance refinement of frozen Molmo points with official SAM 3.1."""

import argparse
import json
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.perception.sam31_experiment import (
    CHECKPOINT_SHA256,
    meta_model,
    timed,
    verify_checkpoint,
)
from scripts.perception.sem42_predict import META_ENTRY_POINTS, META_REVISION, checksum
from scripts.perception.sem44_joint import read_rows


def bound_points(request, proposal, raw, manifest):
    if any(
        request[k] != proposal[k]
        for k in ("id", "query", "image_sha256", "width", "height")
    ):
        raise ValueError("proposal/request binding mismatch")
    if raw["id"] != request["id"] or {
        raw["manifest_sha256"],
        proposal["manifest_sha256"],
    } != {manifest}:
        raise ValueError("Molmo identity mismatch")
    if (
        sha256(
            json.dumps(raw, ensure_ascii=False, allow_nan=False).encode()
        ).hexdigest()
        != proposal["raw_sha256"]
    ):
        raise ValueError("Molmo raw sequence mismatch")
    if proposal["statuses"]["point"] not in {"proposed", "no_detection"}:
        return []
    data = raw["point"]
    size = [request["width"], request["height"]]
    if not data["complete"] or data["prompt"] != "Point to " + request["query"] + ".":
        raise ValueError("truncated or misbound generation")
    if data["transform"]["image_index"] != 0 or data["transform"]["size_wh"] != size:
        raise ValueError("incorrect original image")
    points = []
    for group in data["document"]["multi_modal"]:
        if group["type"] != "points":
            continue
        for coord in group["coordinates"]:
            x, y = coord["x"], coord["y"]
            if coord["mm_ix"] != 0 or not (0 <= x < size[0] and 0 <= y < size[1]):
                raise ValueError("incorrect image index or point outside image")
            points.append([x, y])
    if points != proposal["raw_native_points"]:
        raise ValueError("raw and parsed Molmo points differ")
    return points


def isolated_call(model, image, point, tensor, repeat=False):
    width, height = image.size
    relative = [point[0] / width, point[1] / height]
    state = model.init_state(resource_path=[image])
    if (state["num_frames"], state["orig_width"], state["orig_height"]) != (
        1,
        width,
        height,
    ):
        raise ValueError("incorrect session dimensions")

    def prompt():
        frame, output = model.add_prompt(
            inference_state=state,
            frame_idx=0,
            obj_id=1,
            points=tensor([relative]),
            point_labels=tensor([1], integer=True),
            rel_coordinates=True,
            clear_old_points=True,
        )
        if frame != 0:
            raise ValueError("wrong output frame")
        ids = np.asarray(output["out_obj_ids"])
        masks = np.asarray(output["out_binary_masks"])
        if (
            ids.ndim != 1
            or len(set(ids.tolist())) != len(ids)
            or masks.dtype != bool
            or masks.shape != (len(ids), height, width)
        ):
            raise ValueError("invalid tracker output")
        return {
            k: np.asarray(output[k])
            for k in ("out_obj_ids", "out_binary_masks", "out_boxes_xywh", "out_probs")
        }

    first = prompt()
    if repeat:
        second = prompt()
        return second | {"first_" + k: v for k, v in first.items()}
    return first


def local_mask(output, obj_id):
    ids = output["out_obj_ids"].tolist()
    if obj_id not in ids:
        return None, None
    index = ids.index(obj_id)
    return index, output["out_binary_masks"][index]


def run(args):
    import sam3
    import torch

    config = json.loads(args.config.read_text())
    repeat = config.get("same_point_second_click", False)
    clicks = 2 if repeat else 1
    limits = json.loads(args.policy.read_text())["limits"]
    for name, path in [
        ("molmo_manifest", args.molmo / "manifest.json"),
        ("molmo_raw", args.molmo / "raw.jsonl"),
        ("molmo_candidates", args.molmo / "candidates.jsonl"),
    ]:
        if checksum(path) != config[name + "_sha256"]:
            raise ValueError("frozen input mismatch: " + name)
    manifest = json.loads((args.molmo / "manifest.json").read_text())
    if (
        checksum(args.requests) != config["requests_sha256"]
        or manifest["batch_sha256"] != config["batch_sha256"]
    ):
        raise ValueError("request batch mismatch")
    requests, candidates, raw = [
        read_rows(p)
        for p in (
            args.requests,
            args.molmo / "candidates.jsonl",
            args.molmo / "raw.jsonl",
        )
    ]
    if requests.keys() != candidates.keys() or requests.keys() != raw.keys():
        raise ValueError("incomplete input")
    package = Path(sam3.__file__).parent
    for name, digest in (
        META_ENTRY_POINTS
        | {"model/sam3_multiplex_tracking.py": config["tracking_source_sha256"]}
    ).items():
        if checksum(package / name) != digest:
            raise ValueError("unexpected upstream source")
    verify_checkpoint(args.checkpoint)
    free, total = torch.cuda.mem_get_info()
    if torch.cuda.device_count() != 1 or limits["peak_gpu_bytes"] > free:
        raise RuntimeError("GPU unavailable")
    torch.cuda.set_per_process_memory_fraction(limits["peak_gpu_bytes"] / total)
    args.output.mkdir(parents=True, exist_ok=False)
    audit = args.output / "load.jsonl"
    predictor, load_ms = timed(
        lambda: meta_model(args.checkpoint, "cuda", audit), "cuda"
    )
    if [json.loads(l)["validated"] for l in audit.read_text().splitlines()] != [
        {"matched": 1623, "missing": [], "unexpected": [], "shape_mismatch": {}}
    ]:
        raise ValueError("partial weights")
    model = predictor.model
    if type(model).__name__ != "Sam3MultiplexTrackingWithInteractivity":
        raise ValueError("incorrect model branch")
    ids = config["smoke_ids"] if args.smoke else list(requests)
    report = {
        "schema": config["schema"],
        "model_revision": META_REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "load_ms": load_ms,
        "load_sha256": checksum(audit),
        "policy_sha256": checksum(args.policy),
        "config_sha256": checksum(args.config),
        "source_sha256": checksum(Path(__file__)),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "molmo": config["molmo_manifest_sha256"],
    }

    def tensor(values, integer=False):
        return torch.tensor(values, dtype=torch.int32 if integer else torch.float32)

    with (
        (args.output / "rows.jsonl").open("x") as stream,
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for ident in ids:
            begin, cpu = time.monotonic(), time.process_time()
            req, proposal, seq = requests[ident], candidates[ident], raw[ident]
            image_path = args.requests.parent / req["image"]
            if checksum(image_path) != req["image_sha256"]:
                raise ValueError("incorrect RGB")
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            if image.size != (req["width"], req["height"]):
                raise ValueError("incorrect RGB dimensions")
            points = bound_points(req, proposal, seq, config["molmo_manifest_sha256"])
            row = dict(
                **req,
                raw_native_points=points,
                molmo_raw_sha256=proposal["raw_sha256"],
                molmo_status=proposal["statuses"]["point"],
                query_sha256=sha256(req["query"].encode()).hexdigest(),
                operation="instance_refinement",
                image_index=0,
                parent_evidence="unverified",
                calls=[],
                candidates=[],
            )
            for i, point in enumerate(points):
                pid = f"{ident}-point-{i}"
                call = {
                    "proposal_id": pid,
                    "call_id": pid + "-sam",
                    "obj_id": 1,
                    "pixel_xy": point,
                    "relative_xy": [v / dim for v, dim in zip(point, image.size)],
                    "point_labels": [1],
                    "frame": 0,
                    "rel_coordinates": True,
                    "session_id": pid + "-isolated",
                    "attempted": False,
                }
                row["calls"].append(call)
                if (i + 1) * clicks > limits[
                    "segmenter"
                ] or time.monotonic() - begin >= limits["timeout_s"]:
                    call["status"] = "budget_exhausted"
                    continue
                call["attempted"] = True
                try:
                    output, call["wall_ms"] = timed(
                        partial(isolated_call, model, image, point, tensor, repeat),
                        "cuda",
                    )
                    raw_file = args.output / (pid + ".npz")
                    np.savez_compressed(raw_file, **output)
                    ids_out = output["out_obj_ids"].tolist()
                    call.update(
                        raw_file=raw_file.name,
                        raw_sha256=checksum(raw_file),
                        returned_ids=ids_out,
                    )
                    if repeat:
                        call.update(
                            first_returned_ids=output["first_out_obj_ids"].tolist(),
                            click_count=2,
                            click_ids=[pid + "-add", pid + "-replace"],
                            clear_old_points=True,
                        )
                    idx, mask = local_mask(output, call["obj_id"])
                    if mask is None:
                        call["status"] = "missing_local_object"
                        continue
                    at_point = bool(mask[int(point[1]), int(point[0])])
                    call.update(
                        point_inside=at_point,
                        score=float(output["out_probs"][idx]),
                        score_name="tracker_obj_id_to_score",
                    )
                    if time.monotonic() - begin >= limits["timeout_s"]:
                        call["status"] = "timeout"
                    elif not at_point:
                        call["status"] = "point_outside_mask"
                    else:
                        path = args.output / (pid + ".png")
                        Image.fromarray(mask.astype("uint8") * 255).save(path)
                        row["candidates"].append(
                            {
                                "mask_path": path.name,
                                "mask_sha256": checksum(path),
                                "proposal_id": pid,
                                "call_id": call["call_id"],
                                "mask_id": pid + "-obj1",
                                "source_index": idx,
                            }
                        )
                        call["status"] = "retained"
                except (
                    ValueError,
                    RuntimeError,
                    TypeError,
                    IndexError,
                    KeyError,
                    AssertionError,
                ) as exc:
                    call.update(
                        status="inference_error", error=f"{type(exc).__name__}: {exc}"
                    )
            row.update(
                status=(
                    "inference_error"
                    if any(c["status"] == "inference_error" for c in row["calls"])
                    else "candidate"
                    if row["candidates"]
                    else row["molmo_status"]
                    if not points
                    else "no_usable_mask"
                ),
                latency_ms=1000 * (time.monotonic() - begin),
                cpu_ms=1000 * (time.process_time() - cpu),
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    report.update(
        rows_sha256=checksum(args.output / "rows.jsonl"),
        rows=len(ids),
        peak_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("requests", "molmo", "checkpoint", "output", "policy", "config"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
