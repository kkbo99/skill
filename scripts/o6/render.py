"""Render two simulation states using official visual geometry."""
from pathlib import Path
import cv2
import numpy as np
from dexdemo.simulation.o6 import O6Simulation, mj


def render():
    sim = O6Simulation()
    camera = mj.MjvCamera()
    mj.mjv_defaultFreeCamera(sim.model, camera)
    camera.azimuth, camera.elevation = 132, -14
    camera.distance = sim.model.stat.extent * 1.5
    sim.model.vis.headlight.ambient[:] = .8
    sim.model.vis.headlight.diffuse[:] = 1.4
    options = mj.MjvOption()
    options.geomgroup[3] = 0
    frames = []
    with mj.Renderer(sim.model, height=480, width=640) as renderer:
        for target in ([100]*6, [55, 70, 45, 45, 45, 45]):
            for _ in range(240):
                sim.step(target)
            mj.mj_forward(sim.model, sim.data)
            renderer.update_scene(sim.data, camera=camera, scene_option=options)
            frames.append(renderer.render()[:, :, ::-1].copy())
    return np.hstack(frames)


if __name__ == "__main__":
    out = Path("docs/evidence/o6/mujoco.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), render()):
        raise OSError(out)
