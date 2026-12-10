"""Independent scoring of frozen predictions against Worker C's MuJoCo render."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


CAMERAS = ("third_top", "third_oblique")


def read_prediction(directory, result, camera, target):
    archived_bytes = (directory / "report.json").read_bytes()
    if sha256(archived_bytes).hexdigest() != result["report_sha256"]:
        raise ValueError("result and SAM report mismatch")
    archived = json.loads(archived_bytes)
    images = archived["images"]
    if [(item["case"], item["scene"], item["image"]) for item in images] != [
            ("worker_c_life", "worker_c_life", name) for name in CAMERAS]:
        raise ValueError("unexpected SAM capture index")
    image = next(item for item in images if item["image"] == camera)
    encoded = (directory / image["case"] / camera / "semantic.npz").read_bytes()
    if sha256(encoded).hexdigest() != image["semantic_sha256"]:
        raise ValueError("SAM mask artifact changed")
    with np.load(BytesIO(encoded), allow_pickle=False) as raw:
        manifest = json.loads(raw["manifest"].item())
        masks = raw["masks"]
    binding = manifest["binding"]
    if (manifest["digest"] != image["semantic_digest"] or binding["camera"] != camera
            or binding["observation_digest"] != image["observation_digest"]
            or binding["scene_version"] != result["scene"] or binding["calibration"] != result["calibration"]):
        raise ValueError("SAM binding mismatch")
    link, = [row for row in result["stereo"] if row["label"] == target]
    local = link["fixed" if camera == "third_top" else "wrist"]
    mask, = [mask for det, mask in zip(manifest["detections"], masks, strict=True)
             if det["local_id"] == local and manifest["queries"][det["query_index"]]["label"] == target]
    return mask


def epoch_digest(source):
    inputs = {camera: {tag: sha256((source / f"rgbd_{camera}_{suffix}.png").read_bytes()).hexdigest()
                       for tag, suffix in (("rgb", "color"), ("depth", "depth"))} for camera in CAMERAS}
    return sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def render_oracle(scene, source, output):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene.resolve()))
    data = mujoco.MjData(model)
    for _ in range(int(1. / model.opt.timestep)):
        mujoco.mj_step(model, data)
    arrays = {}
    audit = dict(scene=epoch_digest(source), scene_sha256=sha256(scene.read_bytes()).hexdigest(),
                 mujoco=mujoco.__version__, cameras={})
    for camera in CAMERAS:
        path = source / f"rgbd_{camera}_color.png"
        original = np.asarray(Image.open(path).convert("RGB"))
        renderer = mujoco.Renderer(model, *original.shape[:2])
        try:
            renderer.update_scene(data, camera=camera)
            rgb_error = abs(renderer.render().astype(np.int16) - original)
            rgb_delta = int(rgb_error.max())
            rgb_changed_fraction = float(np.mean(rgb_error > 0))
            if rgb_delta > 3 or rgb_changed_fraction > .001:
                raise ValueError("RGB replay exceeds rasterization tolerance")
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=camera)
            metric = renderer.render().astype(float)
            renderer.disable_depth_rendering()
            camera_info = json.loads((source / f"rgbd_{camera}.json").read_text())
            near, far = camera_info["depth_range_m"]
            depth = np.where((metric >= near) & (metric <= far), np.round(metric * 1000), 0)
            if not np.array_equal(depth, np.asarray(Image.open(source / f"rgbd_{camera}_depth.png"))):
                raise ValueError("depth replay differs from frozen capture")
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=camera)
            pixels = renderer.render()
        finally:
            renderer.close()
        audit["cameras"][camera] = dict(rgb_max_code_delta=rgb_delta, rgb_channel_changed_fraction=rgb_changed_fraction,
                                         depth_identical=True, camera_json_sha256=sha256(
                                             (source / f"rgbd_{camera}.json").read_bytes()).hexdigest())
        for target in ("bowl", "spoon"):
            body = model.body(target + "_1").id
            geom, kind = pixels[..., 0], pixels[..., 1]
            hit = kind == int(mujoco.mjtObj.mjOBJ_GEOM)
            truth = np.zeros_like(hit)
            truth[hit] = model.geom_bodyid[geom[hit]] == body
            arrays[f"{camera}_{target}"] = truth
    with output.open("xb") as stream:
        np.savez_compressed(stream, audit=json.dumps(audit, sort_keys=True), **arrays)


def grade(oracle_path, expected_sha256, source, prediction_dirs, results):
    encoded = oracle_path.read_bytes()
    if sha256(encoded).hexdigest() != expected_sha256:
        raise ValueError("independent mask archive checksum mismatch")
    with np.load(BytesIO(encoded), allow_pickle=False) as oracle:
        audit = json.loads(oracle["audit"].item())
        truth_masks = {k: oracle[k] for k in oracle.files if k != "audit"}
    epoch = epoch_digest(source)
    if audit["scene"] != epoch:
        raise ValueError("independent mask archive and capture mismatch")
    rows = []
    for camera in CAMERAS:
        metadata = (source / f"rgbd_{camera}.json").read_bytes()
        if sha256(metadata).hexdigest() != audit["cameras"][camera]["camera_json_sha256"]:
            raise ValueError("Worker C acquisition metadata changed")
        camera_info = json.loads(metadata)
        depth = np.asarray(Image.open(source / f"rgbd_{camera}_depth.png")).astype(float)
        for target, prediction_path, result_path in zip(("bowl", "spoon"), prediction_dirs, results):
            report = json.loads(result_path.read_text())
            if report["scene"] != epoch or report["source"] != "semantic_prediction":
                raise ValueError("prediction does not bind the frozen Worker C capture")
            predicted = read_prediction(prediction_path, report, camera, target)
            truth = truth_masks[f"{camera}_{target}"]
            if truth.dtype != bool or truth.shape != predicted.shape or depth.shape != truth.shape:
                raise ValueError("independent mask dimensions changed")
            node = next(n for n in report["nodes"] if n["instance"] == target + ":1")
            # Test which pixels the generated metric ROI actually encloses in this view.
            roi = node["proposal"]
            k = camera_info["intrinsics"]
            v, u = np.indices(depth.shape)
            z = depth * .001
            optical = np.stack(((u-k["cx"])*z/k["fx"], (v-k["cy"])*z/k["fy"], z), axis=-1)
            transform = np.array(camera_info["T_table_from_camera_optical"])
            points = optical @ transform[:3, :3].T + transform[:3, 3]
            entry = dict(camera=camera, target=target, **audit["cameras"][camera],
                         iou=np.count_nonzero(truth & predicted) / np.count_nonzero(truth | predicted))
            for name, box in [("task", roi), ("surface", node.get("visible_surface_probe", {}).get("evidence", {}).get("region"))]:
                if box is None:
                    continue
                inside = (depth > 0) & np.all((points >= box["lower_m"]) & (points < box["upper_m"]), axis=-1)
                selected = predicted & inside
                entry[name] = dict(region_mask_pixels=int(selected.sum()), target_pixels=int((selected & truth).sum()),
                                   target_precision=float((selected & truth).sum() / selected.sum()) if selected.any() else None)
            rows.append(entry)
    return dict(schema="pose46-independent-worker-c-grade-1", mujoco=audit["mujoco"],
                oracle_sha256=expected_sha256, scene_sha256=audit["scene_sha256"],
                results_sha256=[sha256(path.read_bytes()).hexdigest() for path in results], rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    render = subs.add_parser("render")
    for name in ("scene", "source", "output"):
        render.add_argument(name, type=Path)
    replay = subs.add_parser("score")
    for name in ("oracle", "source", "tableware_predictions", "object_predictions",
                 "tableware_result", "object_result", "output"):
        replay.add_argument(name, type=Path)
    replay.add_argument("--oracle-sha256", required=True)
    args = parser.parse_args()
    if args.mode == "render":
        render_oracle(args.scene, args.source, args.output)
    else:
        graded = grade(args.oracle, args.oracle_sha256, args.source, (args.tableware_predictions, args.object_predictions),
                       (args.tableware_result, args.object_result))
        with args.output.open("x") as out:
            json.dump(graded, out, indent=2, allow_nan=False)
            out.write("\n")
