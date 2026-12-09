"""Run from repository root with python -m scripts.p4d.evidence."""
import hashlib
import json
from pathlib import Path

import mujoco as mj
import cv2
import numpy as np

from dexdemo.simulation.tweezers import load, probe, regions, scene


def main():
    target = Path("docs/evidence/p4r/d")
    target.mkdir(parents=True, exist_ok=True)
    p = load()
    xml = scene(p)
    (target / "fixture.xml").write_text(xml)
    m = mj.MjModel.from_xml_string(xml)
    result, d = probe(m)
    report = dict(mujoco=mj.__version__, status="simulation_hypothesis", measurements={},
                  parameters=p, sha256=hashlib.sha256(xml.encode()).hexdigest(),
                  probe=result, released_regions=regions(m, d), sensitivity=[])
    for override in ({"friction": .01, "stand_friction": .01}, {"friction": .8},
                     {"stiffness_Nm_rad": .12}, {"stiffness_Nm_rad": .24}):
        other = mj.MjModel.from_xml_string(scene(dict(p, **override)))
        report["sensitivity"].append(dict(override=override, probe=probe(other)[0]))
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = [.06, 0, .019]
    cam.azimuth, cam.elevation, cam.distance = 110, -36, .112
    with mj.Renderer(m, height=540, width=960) as renderer:
        renderer.update_scene(d, camera=cam)
        rgb = renderer.render()
        renderer.enable_segmentation_rendering()
        ids, types = renderer.render().transpose(2, 0, 1)
        mask = np.zeros(ids.shape, dtype=np.uint8)
        for label, info in enumerate(report["released_regions"].values(), start=1):
            pixels = (types == mj.mjtObj.mjOBJ_GEOM) & (ids == info["geom_id"])
            mask[pixels] = label
            info.update(mask_label=label, visible_pixels=int(pixels.sum()))
        if not cv2.imwrite(str(target / "fixture.png"), rgb[:, :, ::-1]):
            raise OSError("RGB export failed")
        if not cv2.imwrite(str(target / "regions.png"), mask):
            raise OSError("mask export failed")
    (target / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
