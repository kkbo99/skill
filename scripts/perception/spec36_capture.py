"""Render actual multi-view MuJoCo RGB-D plus separate, explicit test fixtures."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from dexdemo.perception.rgbd import save_observation
from dexdemo.simulation.asset_registry import AssetRegistry
from scripts.perception.capture import build_scene, render_view
from scripts.real_asset_benchmark import prepare


def camera_pose(target, azimuth, radius, height):
    angle = np.deg2rad(azimuth)
    offset = np.array([radius * np.cos(angle), radius * np.sin(angle), height])
    forward = -offset / np.linalg.norm(offset)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 3] = target + offset
    pose[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    return pose


def capture(args):
    matrix = json.loads(args.matrix.read_text())
    registry = AssetRegistry(args.cache)
    scans = {key: prepare(registry, args.prepared, key)
             for key in ("ycb_mug", "ycb_bowl", "ycb_bottle", "ycb_lemon")}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "matrix.json").write_bytes(args.matrix.read_bytes())
    for case in matrix["cases"]:
        if case["split"] != args.split:
            continue
        model, version = build_scene(case, scans)
        data = mj.MjData(model)
        mj.mj_forward(model, data)
        ids = [model.geom(name).id for name in case["geometry"]]
        rng = np.random.default_rng(case["seed"])
        scene = args.output / case["id"]
        for kind, views, size in (("input", matrix["input_views"], matrix["resolution"]),
                                  ("reference", matrix["reference_views"], matrix["reference_resolution"])):
            for directory in ("rgbd", "fixture", "visual"):
                (scene / kind / directory).mkdir(parents=True)
            for index, camera in enumerate(views):
                data.time = index * .05
                name = f"{kind}-{index:02d}"
                clean_reference = kind == "reference"
                frame, labels = render_view(model, data, *size, name, version, rng,
                                            0. if clean_reference else case["noise_m"],
                                            0. if clean_reference else case["dropout"], evaluator=True,
                                            optical_pose=camera_pose(case["target"], *camera))
                rgbd = scene / kind / "rgbd" / f"{name}.npz"
                save_observation(rgbd, frame)
                mask = np.isin(labels[..., 0], ids) & (labels[..., 1] == 5)
                np.savez_compressed(scene / kind / "fixture" / rgbd.name,
                                    source="independent_render_reference" if clean_reference else "oracle_fixture",
                                    observation_sha256=sha256(rgbd.read_bytes()).hexdigest(), mask=mask)
                overlay = frame.rgb.copy()
                overlay[mask] = (.55 * overlay[mask] + .45 * np.array([32, 235, 118])).astype(np.uint8)
                if not cv2.imwrite(str(scene / kind / "visual" / f"{name}.png"), overlay[..., ::-1]):
                    raise OSError("could not save capture visualization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix", type=Path, default=Path("config/perception/spec36.json"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "holdout"), required=True)
    capture(parser.parse_args())


if __name__ == "__main__":
    main()
