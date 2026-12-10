"""Build privileged, task-specific geometry fixtures from rendered depth, keeping truth out of fitting."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from dexdemo.perception.geometry import reconstruct
from dexdemo.perception.rgbd import load_observation
from scripts.perception.pose46_capture import TASKS


def fixture(directory):
    manifest = []
    for condition, name, challenge in cases(directory.name == "holdout"):
        dest = directory / condition
        ref = json.loads((dest / "oracle/truth.json").read_text())[name]
        for view in ("fixed", "wrist"):
            frame = load_observation(dest / f"{view}.npz")
            with np.load(dest / f"oracle/{view}.npz") as oracle:
                ids, names = oracle["geom_id"], oracle["names"]
            sel = np.char.startswith(names, f"{name}_roi")
            if challenge == "short_arc":
                sel &= np.isin(names, [f"{name}_roi{i:02}" for i in range(5)])
            if challenge == "same_class_conflict":
                sel |= names == "distractor_cup"
            if challenge == "isotropic_axis":
                sel = np.char.startswith(names, "plate_roi")
            if name == "dishcloth" and challenge in {"nominal", "thin_layers"}:
                sel = np.isin(
                    names, ["dishcloth_cloth", "dishcloth_roi", "dishcloth_upper_fold"]
                )
            mask = np.isin(ids, np.flatnonzero(sel))
            if challenge == "mask_pollution":
                mask = binary_dilation(mask, iterations=5)
            if challenge == "edge_tangent":
                mask = np.isin(ids, np.flatnonzero(names == "dishcloth_cloth"))
            points = reconstruct(frame, mask).xyz_m
            origin = np.asarray(ref["origin_m"])
            rotation = np.asarray(ref["rotation"])
            task = ref["task"]
            if name == "dishcloth" and challenge == "nominal":
                local = (points - origin) @ rotation
                points = points[local[:, 1] > -0.014]
            if challenge == "thin_layers":
                task = "plane"
            if challenge == "single_face":
                height = origin[2] + ref["dimensions_m"][2] / 2
                points = points[np.abs(points[:, 2] - height) < 0.0005]
            if challenge == "visible_corner":
                task = "corner"
                # Both views target the same physical top corner. The privileged
                # ROI selects the local surface patch, never its reference origin as input.
                local = (points - origin) @ rotation
                corner = np.array(ref["dimensions_m"]) / 2
                points = points[np.linalg.norm(local - corner, axis=1) < 0.019]
            if challenge == "isotropic_axis":
                task = "line"
            if challenge == "edge_tangent":
                task = "plane"
            key = f"{condition}-{name}-{challenge}"
            folder = directory / "fixture"
            folder.mkdir(exist_ok=True)
            # Disjoint depth pixels support an independent metric residual check.
            # Reserve no pixels for clouds too sparse for a useful split.
            validation = directory / "validation"
            validation.mkdir(exist_ok=True)
            selected = np.zeros(len(points), dtype=bool)
            if len(points) >= 20:
                rng = np.random.default_rng(46203)
                selected[rng.choice(len(points), len(points) // 5, replace=False)] = (
                    True
                )
            np.save(validation / f"{key}-{view}.npy", points[selected])
            np.save(folder / f"{key}-{view}.npy", points[~selected])
        manifest.append(
            dict(
                key=key,
                condition=condition,
                instance=name,
                task=task,
                challenge=challenge,
            )
        )
    (directory / "fixture/manifest.json").write_text(json.dumps(manifest, indent=2))


def cases(holdout):
    for name in TASKS:
        yield "clean", name, "nominal"
    if holdout:
        yield "clean", "unseen_latch", "nominal"
    yield "clean", "plate", "short_arc"
    yield "clean", "plate", "isotropic_axis"
    yield "clean", "milk_carton", "single_face"
    yield "clean", "milk_carton", "visible_corner"
    yield "clean", "cup", "same_class_conflict"
    yield "clean", "spoon", "mask_pollution"
    yield "clean", "dishcloth", "edge_tangent"
    yield "thin_layers", "dishcloth", "thin_layers"
    for condition in ("low_resolution", "noise", "missing_depth", "occlusion"):
        yield condition, "plate", "nominal"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    fixture(parser.parse_args().directory)
