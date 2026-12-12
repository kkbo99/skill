"""Do two fixed D1 bases fit at the table ends? Static clearances, settling, reach and pictures."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.simulation.d1_dual import SIDES, dual_model, home
from dexdemo.simulation.grasp_scene import descendants

IGNORED = ("floor",)


def label(m, g):
    return m.geom(g).name or m.body(m.geom_bodyid[g]).name


def solid(m, mask):
    return [g for g in np.flatnonzero(mask) if m.geom_contype[g] | m.geom_conaffinity[g]]


def check(base_y, inset):
    m = dual_model((inset, base_y), (1.2 - inset, base_y))
    d = home(m)
    robot = {s: descendants(m, m.body(f"{s}_d1_base").id)[m.geom_bodyid] for s in SIDES}
    env = solid(m, ~(robot["left"] | robot["right"]))
    env = [g for g in env if label(m, g) not in IGNORED]
    report = dict(base_y_m=base_y, inset_m=inset)
    for side in SIDES:
        other = solid(m, robot["right" if side == "left" else "left"])
        mine = solid(m, robot[side])
        near = {}
        for a in mine:
            for b in env:
                if label(m, b).startswith(("tabletop", "table_edge", "table_leg")) and a in mine and (
                        m.body_weldid[m.geom_bodyid[a]] == 0):
                    continue                    # the base is meant to sit on and be clamped to the table edge
                gap = mj.mj_geomDistance(m, d, a, b, 0.3, None)
                key = (label(m, a), label(m, b))
                if gap < 0.03:
                    near[key] = min(near.get(key, 1), gap)
        report[side] = dict(nearest=[[*k, round(v, 4)] for k, v in sorted(near.items(), key=lambda kv: kv[1])[:8]],
                            other_arm_gap_m=round(min(mj.mj_geomDistance(m, d, a, b, 1.0, None)
                                                      for a in mine for b in other), 3))
    start = d.qpos.copy()
    for _ in range(1500):
        mj.mj_step(m, d)
    mine = robot["left"] | robot["right"]
    report["contacts_after_settling"] = sorted({(label(m, c.geom[0]), label(m, c.geom[1])) for c in d.contact
                                                if min(c.geom) >= 0 and mine[list(c.geom)].any()})
    report["warnings"] = int(d.warning.number.sum())
    report["rack_moved_m"] = round(float(np.linalg.norm(
        d.body("cloth_rack").xpos - home(m).body("cloth_rack").xpos)), 4)
    arms = [m.joint(f"{s}_j{i}").qposadr[0] for s in SIDES for i in range(1, 7)]
    report["arm_drift_rad"] = round(float(np.max(abs(d.qpos[arms] - start[arms]))), 5)
    report["hand_home"] = {s: d.body(f"{s}_hand_base_link").xpos.round(3).tolist() for s in SIDES}
    return m, d, report


def picture(m, d, path, lookat=(0.6, 0.3, 0.85), distance=1.9, azimuth=90, elevation=-40):
    from PIL import Image
    camera = mj.MjvCamera()
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = lookat, distance, azimuth, elevation
    option = mj.MjvOption()
    option.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    for g in range(m.ngeom):
        if m.geom(g).name.startswith(tuple(f"{s}_link" for s in SIDES) + tuple(f"{s}_{n}" for s in SIDES for n in ("flange", "stick", "435"))) and m.geom(g).name.endswith("_col"):
            m.geom_group[g] = 1
    with mj.Renderer(m, 800, 1280) as renderer:
        renderer.update_scene(d, camera, option)
        Image.fromarray(renderer.render()).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for base_y in (0.15, 0.25, 0.35, 0.37, 0.45):
        for inset in (0.0, -0.05, -0.1):
            m, d, report = check(base_y, inset)
            rows.append(report)
            print(json.dumps(report), flush=True)
            if inset == 0.0 and base_y in (0.25, 0.37):
                picture(m, d, args.output / f"view_{base_y}.png")
                picture(m, d, args.output / f"right_{base_y}.png", (1.12, 0.25, 0.85), 0.9, 120, -25)
    (args.output / "layout.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
