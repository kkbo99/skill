"""Geometry worker. Its only data source is the observations directory."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dexdemo.core.task_spec import TaskSpec
from dexdemo.perception.geometry import TaskReconstruction, reconstruct
from dexdemo.perception.rgbd import RGBDPair, load_observation


def write_result(output, frame, surface, elapsed_ms, observation_sha256):
    rgb = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
    scale = np.zeros(frame.valid.shape, np.uint8)
    scale[frame.valid] = np.clip(frame.depth_m[frame.valid] * 255 / 1.3, 0, 255).astype(np.uint8)
    depth = cv2.applyColorMap(scale, cv2.COLORMAP_TURBO)
    depth[~frame.valid] = 0
    normals = np.zeros_like(rgb)
    u, v = surface.uv.T
    finite = np.isfinite(surface.normals).all(axis=1)
    normals[v[finite], u[finite]] = ((surface.normals[finite, ::-1] + 1) * 127.5).astype(np.uint8)
    if not cv2.imwrite(str(output.with_suffix(".png")), np.hstack((rgb, depth, normals))):
        raise OSError(f"could not save visualization for {output}")
    np.savez_compressed(output.with_suffix(".npz"), xyz_m=surface.xyz_m,
                        normals=surface.normals, uv=surface.uv, geometry_ms=elapsed_ms,
                        scene_version=surface.scene_version, stamp_ns=surface.stamp_ns,
                        valid_fraction=surface.valid_fraction, camera=frame.camera,
                        observation_sha256=observation_sha256)


def observation_pairs(observations, max_skew_ns=20_000_000, *, expected_images=None):
    paths = sorted(observations.glob("*/*.npz"))
    if not paths:
        raise ValueError("no observation files selected")
    groups = {}
    for path in paths:
        prefix, separator, role = path.stem.rpartition("-")
        if not separator or not prefix or role not in ("fixed", "wrist"):
            raise ValueError("capture filenames must identify the pair and camera role")
        groups.setdefault((path.parent, prefix), {})[role] = path
    matrix_path = observations.parent / "matrix.json"
    if expected_images is not None:
        if {(path.parent.name, path.stem) for path in paths} != expected_images:
            raise ValueError("observations do not match the frozen image index")
    elif matrix_path.is_file():
        matrix = json.loads(matrix_path.read_text())
        expected = {(observations / case["id"], f"{index:02d}")
                    for case in matrix["cases"] for index in range(matrix["pairs"])}
        if groups.keys() != expected:
            raise ValueError("observation pairs do not cover the frozen matrix")
    for (folder, prefix), captures in groups.items():
        if captures.keys() != {"fixed", "wrist"}:
            raise ValueError(f"incomplete dual RGB-D pair: {folder.name}/{prefix}")
        fixed, wrist = (load_observation(captures[role]) for role in ("fixed", "wrist"))
        if (fixed.camera, wrist.camera) != ("fixed", "wrist"):
            raise ValueError("observation camera role does not match filename")
        yield folder, prefix, captures, RGBDPair(fixed, wrist, max_skew_ns)


def run(observations, output, *, task=None, masks=None, max_skew_ns=20_000_000):
    if (task is None) != (masks is None):
        raise ValueError("task and observed masks must be supplied together")
    output.mkdir(parents=True, exist_ok=False)
    fusion = {}
    for folder, _, captures, pair in observation_pairs(observations, max_skew_ns):
        fixed, wrist = pair.fixed, pair.wrist
        for role, frame in sorted((("fixed", fixed), ("wrist", wrist)), key=lambda item: item[1].depth_time_ns):
            path = captures[role]
            name = path.relative_to(observations)
            fingerprint = sha256(path.read_bytes()).hexdigest()
            start = perf_counter()
            surface = reconstruct(frame, max_skew_ns=max_skew_ns)
            elapsed_ms = 1e3 * (perf_counter() - start)
            artifact = output / name
            artifact.parent.mkdir(parents=True, exist_ok=True)
            write_result(artifact, frame, surface, elapsed_ms, fingerprint)
            if task is not None:
                instance = task.goals[0].subject
                mask_path = masks / name
                with np.load(mask_path, allow_pickle=False) as predicted:
                    if (set(predicted.files) != {"mask", "instance", "observation_sha256"}
                            or predicted["instance"].item() != instance
                            or predicted["observation_sha256"].item() != fingerprint):
                        raise ValueError("mask must bind to the task instance and observation digest")
                    target = reconstruct(frame, predicted["mask"], max_skew_ns=max_skew_ns)
                session = fusion.setdefault(folder, TaskReconstruction(task))
                result = session.integrate(target, instance)
                np.savez_compressed(artifact.with_name(artifact.stem + ".fusion.npz"),
                                    xyz_m=result.xyz_m, reason=result.reason or "", instance=instance,
                                    observation_sha256=fingerprint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", type=Path)
    parser.add_argument("--masks", type=Path)
    args = parser.parse_args()
    task = TaskSpec.model_validate_json(args.task.read_text()) if args.task else None
    run(args.observations, args.output, task=task, masks=args.masks)


if __name__ == "__main__":
    main()
