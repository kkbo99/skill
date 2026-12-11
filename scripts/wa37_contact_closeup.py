"""Render a saved wrist frame, highlighting the passive collider and measured contact points."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image


def render(model, trace, sample, output):
    m = mj.MjModel.from_binary_path(str(model))
    d = mj.MjData(m)
    obj = m.body("tool").id
    target = np.flatnonzero((m.geom_bodyid == obj) & ((m.geom_contype | m.geom_conaffinity) != 0))
    with np.load(trace, allow_pickle=False) as frames:
        d.qpos[:] = frames["qpos"][sample]
        contacts = frames["contacts"]
        records = contacts[(contacts[:, 0] == sample) & (contacts[:, 9] > .0001)]
    mj.mj_kinematics(m, d)
    mj.mj_camlight(m, d)
    m.geom_group[target] = 0
    m.geom_matid[target] = -1
    m.geom_rgba[target] = [.98, .72, .19, 1]
    m.vis.headlight.ambient[:] = .65
    m.vis.headlight.diffuse[:] = .6
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(m, camera)
    camera.lookat[:] = d.xpos[obj] + [0, 0, .035]
    camera.distance, camera.azimuth, camera.elevation = .23, 145, -18
    with mj.Renderer(m, height=400, width=480) as renderer:
        renderer.update_scene(d, camera=camera)
        for row in records:
            a, b = map(int, row[1:3])
            if (a in target) == (b in target):
                continue
            other = b if a in target else a
            if other < 0 or not m.body(m.geom_bodyid[other]).name.startswith("rh_"):
                continue
            g = renderer.scene.geoms[renderer.scene.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .0018),
                            row[3:6], np.eye(3).ravel(), np.array([.2, 1., .25, 1.], dtype=np.float32))
            renderer.scene.ngeom += 1
        Image.fromarray(renderer.render()).save(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("sample", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(args.model, args.trace, args.sample, args.output)
