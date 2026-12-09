"""Report visual versus collision witnesses for functional mesh features."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.simulation.asset_registry import AssetRegistry
from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.real_asset_benchmark import scene_for


def hit(rig, point, vector, group):
    flags = np.zeros(6, dtype=np.uint8)
    flags[group] = 1
    return float(mj.mj_ray(rig.model, rig.data, np.asarray(point, float), np.asarray(vector, float),
                           flags, True, -1, np.full(1, -1, np.int32)))


def check(cache, prepared):
    registry = AssetRegistry(cache)
    hand = O6Grasp()
    report = {}
    for name in ("ycb_mug", "ycb_bowl"):
        scene, scan = scene_for(registry, prepared, name)
        rig = GraspModel(scene, hand, (.5, 0, 2.), (0., 0., 0., 1.))
        mj.mj_forward(rig.model, rig.data)
        z = rig.data.xpos[rig.tool, 2]
        rays = [[hit(rig, [x, y, z+.20], [0, 0, -1], group)
                 for group in (1, 3)] for x in (-.008, 0., .008) for y in (-.008, 0., .008)]
        row = dict(cavity_center_depth_visual_collision_m=rays,
                   cavity_open=all(min(pair) > .16 for pair in rays),
                   cavity_surface_deviation_max_m=max(abs(a-b) for a, b in rays))
        if name == "ycb_mug":
            apertures = []
            for x in (.036, .040, .043, .046, .047, .048, .049):
                heights = np.linspace(.009, .067, 30)
                v, c = ((np.array([hit(rig, [x, -.18, z+h], [0, 1, 0], group)
                                   for h in heights]) >= 0) for group in (1, 3))
                indices = np.flatnonzero(v)
                if len(indices) < 2:
                    continue
                bounds = np.arange(indices[0], indices[-1]+1)
                open_indices = bounds[~v[bounds]]
                if len(open_indices):
                    apertures.append(dict(x_m=x, samples=int(len(open_indices)), also_open=int(
                        np.sum(~c[open_indices]))))
            row["handle_aperture_rays"] = apertures
            row["handle_aperture_retained"] = any(a["also_open"] >= 8 for a in apertures)
        report[name] = row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.cache, args.prepared), indent=2, allow_nan=False))
