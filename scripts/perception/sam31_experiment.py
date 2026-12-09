"""Repeatable SAM 3.1 evaluation on RGB-only exported MuJoCo observations."""
import argparse
from contextlib import ExitStack
from hashlib import file_digest
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


CHECKPOINT_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
CHECKPOINT_BYTES = 3502755717
PALETTE = [(40, 220, 230), (246, 138, 61), (177, 104, 242), (118, 226, 93)]


def parameter_audit(expected, actual):
    common = expected.keys() & actual.keys()
    mismatch = {key: [list(expected[key].shape), list(actual[key].shape)] for key in sorted(common)
                if expected[key].shape != actual[key].shape}
    return dict(missing=sorted(expected.keys() - actual.keys()),
                unexpected=sorted(actual.keys() - expected.keys()), shape_mismatch=mismatch,
                matched=len(common) - len(mismatch))


def verify_checkpoint(checkpoint):
    if checkpoint.stat().st_size != CHECKPOINT_BYTES:
        raise ValueError("checkpoint length does not match Meta SAM 3.1")
    with checkpoint.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("checkpoint SHA-256 does not match Meta SAM 3.1")


def auditing_loader(torch, output, projection=None):
    original = torch.nn.Module.load_state_dict

    def audit(model, state, *args, **kwargs):
        if not isinstance(state, dict) or len(state) < 100:
            return original(model, state, *args, **kwargs)
        report = parameter_audit(model.state_dict(), state)
        projection_record = None
        if projection is not None:
            state, projection_record = projection(model, state, report, torch)
        final = parameter_audit(model.state_dict(), state)
        record = dict(module=type(model).__name__, raw=report, projection=projection_record, validated=final)
        with output.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
        if final["missing"] or final["shape_mismatch"] or final["unexpected"]:
            raise RuntimeError(f"checkpoint incompatible with {type(model).__name__}; see {output}")
        return original(model, state, strict=True, assign=True)

    return audit


def project_ultralytics_text_model(model, state, report, torch):
    """Project precisely the text-image graph. Refuse any unexplained difference."""
    from re import fullmatch

    backbone = model.backbone
    neck = backbone.vision_backbone
    prefix = "backbone.vision_backbone."
    tail = {prefix + f"{group}.3.{layer}.{param}"
            for group in ("convs", "sam2_convs")
            for layer in ("conv_1x1", "conv_3x3") for param in ("weight", "bias")}
    if (type(model).__name__ != "SAM3SemanticModel" or backbone.scalp != 1
            or len(neck.convs) != 4 or len(neck.sam2_convs) != 4
            or set(report["missing"]) != tail or report["shape_mismatch"]):
        return state, {"refused": "unrecognized image graph or missing tensors"}
    explanations = {}
    for key in report["unexpected"]:
        if fullmatch(prefix.replace(".", r"\.") + r"trunk\.blocks\.\d+\.attn\.freqs_cis", key):
            buffer = model.get_submodule(key.rsplit(".", 1)[0]).freqs_cis
            actual = state[key]
            if buffer.shape != actual.shape or not torch.allclose(buffer, actual, atol=1e-6, rtol=1e-6):
                return state, {"refused": f"regenerated rotary buffer differs: {key}"}
            explanations[key] = "identical regenerated rotary buffer"
        elif key.startswith(prefix + "propagation_convs.") and key.endswith((".weight", ".bias")):
            explanations[key] = "video propagation neck outside text-image graph"
        elif fullmatch(r"geometry_encoder\.points_(direct|pool|pos_enc)_project\.(weight|bias)", key):
            explanations[key] = "point projection outside text-only request"
        else:
            return state, {"refused": f"unrecognized extra tensor: {key}"}
    # The original graph always discards these levels after applying the neck.
    # Earlier levels are independent, so the retained feature tensors are unchanged.
    neck.convs = neck.convs[:-1]
    neck.sam2_convs = neck.sam2_convs[:-1]
    backbone.scalp = 0
    return {k: v for k, v in state.items() if k not in explanations}, {
        "removed_unused_output_level": sorted(tail), "excluded": explanations,
    }


def meta_model(checkpoint, device, audit_path):
    import torch
    from sam3 import model_builder as builder

    skeleton = builder.build_sam3_multiplex_video_model

    def build_tracker(**kwargs):
        # The upstream predictor loads the merged checkpoint again into the assembled model.
        # The temporary bare tracker has neither merged namespace nor final backbone.
        return skeleton(**(kwargs | {"checkpoint_path": None, "load_from_HF": False, "device": "cpu"}))

    read_weights = torch.load

    def load_mapped(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).resolve() == checkpoint.resolve():
            kwargs.update(mmap=True, weights_only=True)
        return read_weights(file, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, "load", load_mapped))
        stack.enter_context(patch.object(builder, "build_sam3_multiplex_video_model", build_tracker))
        stack.enter_context(patch.object(torch.nn.Module, "load_state_dict",
                                        auditing_loader(torch, audit_path)))
        if device == "cpu":
            stack.enter_context(patch.object(torch.nn.Module, "cuda", lambda model: model.cpu()))
        return builder.build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint), use_fa3=False, use_rope_real=False,
            compile=False, warm_up=False, async_loading_frames=False)


def ultra_model(checkpoint, device, threshold, audit_path, projected):
    import torch
    from ultralytics.models.sam import SAM3SemanticPredictor

    predictor = SAM3SemanticPredictor(overrides=dict(model=str(checkpoint), device=device,
                                                      imgsz=1008, conf=threshold, save=False, verbose=False,
                                                      compile=False))
    with patch.object(torch.nn.Module, "load_state_dict",
                      auditing_loader(torch, audit_path, project_ultralytics_text_model if projected else None)):
        predictor.setup_model(verbose=False)
    return predictor


def as_numpy(tensor):
    return tensor.detach().float().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)


def save_predictions(output, rgb, masks, boxes, scores, ids, elapsed_ms):
    from PIL import Image, ImageDraw

    masks = np.asarray(masks, dtype=bool)
    size = rgb.shape[:2]
    count = len(masks)
    boxes, scores, ids = np.asarray(boxes), np.asarray(scores), np.asarray(ids)
    if masks.shape != (count, *size):
        raise ValueError("predictions must use native image resolution")
    if boxes.shape != (count, 4) or scores.shape != (count,) or ids.shape != (count,):
        raise ValueError("inconsistent prediction instance fields")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("non-finite prediction coordinates or score")
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rgb).save(output / "rgb.png")
    composite = rgb.copy()
    for obj_id, mask in zip(ids, masks):
        composite[mask] = .55 * composite[mask] + .45 * np.array(PALETTE[int(obj_id) % len(PALETTE)])
    overlay = Image.fromarray(composite)
    draw = ImageDraw.Draw(overlay)
    for box, score, obj_id in zip(boxes, scores, ids):
        color = PALETTE[int(obj_id) % len(PALETTE)]
        draw.rectangle(tuple(map(float, box)), outline=color, width=1)
        draw.text(tuple(map(float, box[:2])), f"{obj_id}: {score:.2f}", fill=color)
    overlay.save(output / "overlay.png")
    np.savez_compressed(output / "predictions.npz", masks=masks, boxes_xyxy=boxes, scores=scores, ids=ids)
    row = dict(instances=count, ids=ids.tolist(), boxes_xyxy=boxes.tolist(), scores=scores.tolist(),
               latency_ms=elapsed_ms)
    (output / "result.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def export_rgb(input_dir, output, cases, tracking_input_dir=None):
    from PIL import Image

    for case in cases:
        path = output / case["id"]
        path.mkdir(parents=True, exist_ok=True)
        root = tracking_input_dir if case.get("tracking") and tracking_input_dir is not None else input_dir
        for name in case["images"]:
            with np.load(root / case["scene"] / (name + ".npz"), allow_pickle=False) as frame:
                expected = {"rgb", "depth_m", "valid", "K", "T_base_optical", "camera", "base", "clock",
                            "rgb_time_ns", "depth_time_ns", "pose_time_ns", "scene_version", "schema_version"}
                if set(frame.files) != expected or frame["schema_version"].item() != "rgbd-1":
                    raise ValueError("expected a non-Oracle RGB-D observation")
                Image.fromarray(frame["rgb"]).save(path / (name + ".png"))


def timed(call, device):
    import torch

    if device != "cpu":
        torch.cuda.synchronize()
    started = perf_counter()
    value = call()
    if device != "cpu":
        torch.cuda.synchronize()
    return value, 1000 * (perf_counter() - started)


def image_results(args, cases, model):
    from PIL import Image

    if args.backend == "meta":
        from sam3.model.sam3_image_processor import Sam3Processor
        processor = Sam3Processor(model.model.detector, device=args.device, confidence_threshold=args.threshold)

    rows = []
    for case in cases:
        if case.get("tracking"):
            continue
        path = args.inputs / case["id"] / (case["images"][0] + ".png")
        picture = Image.open(path).convert("RGB")
        rgb = np.asarray(picture)
        if args.backend == "meta":
            state, encode_ms = timed(lambda: processor.set_image(picture), args.device)
        else:
            _, encode_ms = timed(lambda: model.set_image(str(path)), args.device)
        for index, prompt in enumerate(case["prompts"]):
            with args.torch.inference_mode():
                if args.backend == "meta":
                    pred, ms = timed(lambda: processor.set_text_prompt(prompt, state), args.device)
                    masks = as_numpy(pred["masks"]).reshape(-1, *rgb.shape[:2]) > .5
                    boxes, scores = as_numpy(pred["boxes"]), as_numpy(pred["scores"])
                else:
                    result, ms = timed(lambda: model(source=str(path), text=[prompt])[0], args.device)
                    boxes, scores = as_numpy(result.boxes.xyxy), as_numpy(result.boxes.conf)
                    masks = (as_numpy(result.masks.data) > .5 if result.masks is not None
                             else np.empty((0, *rgb.shape[:2]), bool))
            row = save_predictions(args.output / case["id"] / f"{index:02d}", rgb, masks, boxes, scores,
                                   np.arange(len(masks)), ms)
            rows.append(dict(case=case["id"], prompt=prompt, encode_ms=encode_ms, **row))
        if args.backend != "meta":
            model.reset_image()
    return rows


def tracking_results(args, cases, model):
    from PIL import Image

    rows = []
    for case in cases:
        if not case.get("tracking"):
            continue
        frames = [Image.open(args.inputs / case["id"] / (name + ".png")).convert("RGB")
                  for name in case["images"]]
        def request(op, **fields):
            return model.handle_request(dict(type=op, **fields))

        value, initial_ms = timed(lambda: request("start_session", resource_path=frames,
                                                  offload_video_to_cpu=True), args.device)
        session = value["session_id"]
        try:
            _, prompt_ms = timed(lambda: request("add_prompt", session_id=session, frame_index=0,
                                                  text=case["prompts"][0], output_prob_thresh=args.threshold), args.device)
            stream = model.handle_stream_request(dict(type="propagate_in_video", session_id=session,
                                                      propagation_direction="forward", output_prob_thresh=args.threshold))
            tracks = {}
            for _ in frames:
                result, ms = timed(lambda: next(stream, None), args.device)
                if result is None:
                    break
                n, prediction = result["frame_index"], result["outputs"]
                rgb = np.asarray(frames[n])
                masks = as_numpy(prediction["out_binary_masks"]).reshape(-1, *rgb.shape[:2])
                boxes = as_numpy(prediction["out_boxes_xywh"]).copy()
                boxes[:, 2:] += boxes[:, :2]
                boxes *= np.array([rgb.shape[1], rgb.shape[0]] * 2)
                ids = as_numpy(prediction["out_obj_ids"]).astype(int)
                scores = as_numpy(prediction.get("out_probs", np.empty(0)))
                if scores.shape != ids.shape:
                    raise ValueError("tracking scores and IDs are not aligned")
                keep = scores >= args.threshold
                row = save_predictions(args.output / case["id"] / f"{n:02d}", rgb,
                                       masks[keep], boxes[keep], scores[keep], ids[keep], ms)
                tracks[n] = ids[keep].tolist()
                rows.append(dict(case=case["id"], frame=n, **row))
            stream.close()
            if len(tracks) != len(frames):
                raise RuntimeError("video predictor returned an incomplete stream")
            (args.output / case["id"] / "track.json").write_text(json.dumps(
                dict(ids_by_frame=tracks, init_ms=initial_ms, prompt_ms=prompt_ms), indent=2) + "\n")
        finally:
            request("close_session", session_id=session)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--tracking-inputs", type=Path)
    parser.add_argument("--backend", choices=("meta", "ultralytics"), default="meta")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--max-memory-gib", type=float)
    parser.add_argument("--project-ultralytics-text", action="store_true")
    parser.add_argument("--mode", choices=("image", "tracking", "load"), default="image")
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())["cases"]
    if args.export:
        export_rgb(args.inputs, args.output, cases, args.tracking_inputs)
        return
    if args.checkpoint is None:
        parser.error("an explicit local SAM 3.1 checkpoint is required")
    if not 0 < args.threshold <= 1 or (args.mode == "tracking" and args.backend != "meta") or (args.project_ultralytics_text and args.backend != "ultralytics"):
        parser.error("invalid threshold or unsupported tracker backend")
    if args.mode == "tracking" and args.device != "cuda":
        parser.error("Meta tracking requires the coordinated CUDA device")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    import torch
    args.torch = torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.device == "cuda":
        if torch.cuda.device_count() != 1:
            raise ValueError("expose exactly the approved GPU with CUDA_VISIBLE_DEVICES")
        cap = args.max_memory_gib
        if cap is None or not np.isfinite(cap) or cap <= 0:
            parser.error("CUDA requires the coordinated memory limit")
        free, total = torch.cuda.mem_get_info()
        cap_bytes = int(cap * 1024**3)
        if cap_bytes > free:
            raise RuntimeError("approved memory limit exceeds current free GPU memory")
        torch.cuda.set_per_process_memory_fraction(cap_bytes / total)
        torch.cuda.reset_peak_memory_stats()
    verify_checkpoint(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=False)
    audit = args.output / "checkpoint-audit.jsonl"
    if args.backend == "meta":
        model, load_ms = timed(lambda: meta_model(args.checkpoint, args.device, audit), args.device)
    else:
        model, load_ms = timed(lambda: ultra_model(args.checkpoint, args.device, args.threshold, audit, args.project_ultralytics_text), args.device)
    if not audit.is_file():
        raise RuntimeError("no checkpoint parameter audit was performed")
    if args.mode == "load":
        rows = []
    elif args.mode == "tracking":
        rows = tracking_results(args, cases, model)
    else:
        rows = image_results(args, cases, model)
    memory = (dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
              if args.device == "cuda" else None)
    timings = [row["latency_ms"] for row in rows]
    report = dict(backend=args.backend, device=args.device, mode=args.mode, load_ms=load_ms,
                  projected_ultralytics_text=args.project_ultralytics_text,
                  checkpoint_sha256=CHECKPOINT_SHA256, torch=torch.__version__, threshold=args.threshold,
                  peak_cuda_bytes=memory, configured_cuda_limit_gib=args.max_memory_gib, latency_p50_ms=float(np.median(timings)) if timings else None,
                  latency_p95_ms=float(np.quantile(timings, .95)) if timings else None, rows=rows)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
