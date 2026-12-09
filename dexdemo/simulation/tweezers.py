"""Offline passive tool fixture. SI units, +X from heel to tips, +Y left."""
import json
from math import atan, isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

CONFIG = Path(__file__).resolve().parents[2] / "config/simulation/tweezers.json"
ROLES = {"grip": "hold", **{f"{side}_{part}": role for side in ("left", "right")
                            for part, role in (("pad", "press"), ("tip", "work"))}}


def load(path=CONFIG):
    doc = json.loads(Path(path).read_text())
    if doc["status"] != "simulation_hypothesis" or doc["measurements"]:
        raise ValueError("only uncalibrated simulation assumptions are supported")
    return doc["parameters"]


def scene(p):
    """Generate a standalone MJCF with reusable stand and tool bodies."""
    if p.keys() != load().keys() or any(type(v) not in (int, float) or not isfinite(v)
                                      or v <= 0 for v in p.values()):
        raise ValueError("expected complete positive finite SI parameters")
    length, grip, gap, blade, height, tip = (p[k + "_m"] for k in
                                            ("length", "grip", "gap", "blade", "height", "tip"))
    span = length - grip
    width, rise, rail = (p[k] for k in ("stand_width_m", "stand_height_m", "rail_m"))
    if span <= tip + rail or grip <= rail or width <= gap + 2 * blade or rise <= rail:
        raise ValueError("incompatible tool or support dimensions")
    root = ET.Element("mujoco", model="passive_tweezers")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", timestep="0.0005", integrator="implicitfast")
    vis = ET.SubElement(root, "visual")
    ET.SubElement(vis, "global", offwidth="960", offheight="540")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0.04 -0.1 0.3", dir="0 0.3 -1")
    ET.SubElement(world, "geom", type="plane", size=".3 .3 .01", rgba=".17 .2 .24 1")
    stand = ET.SubElement(world, "body", name="stand")

    def box(parent, name, center, sizes, color, mass=None):
        friction = p["stand_friction" if parent is stand else "friction"]
        geom = ET.SubElement(parent, "geom", type="box", name=name, rgba=color,
                             pos=" ".join(map(str, center)), friction=f"{friction} .001 .0001",
                             size=" ".join(str(x / 2) for x in sizes), solref=".002 1")
        if mass is not None:
            geom.set("mass", str(mass))

    rear, front = grip / 2, grip + (span - tip) / 2
    steel = ".32 .46 .58 1"
    box(stand, "base", ((rear + front) / 2, 0, rail / 2), (front - rear + rail, width, rail), steel)
    for name, x in (("rear", rear), ("front", front)):
        box(stand, name, (x, 0, (rise + rail) / 2), (rail, width, rise - rail), steel)
    tool = ET.SubElement(world, "body", name="tool", pos=f"0 0 {rise + height / 2 + .002}")
    ET.SubElement(tool, "freejoint", name="tool_free")
    mass = p["mass_kg"]
    box(tool, "grip", (grip / 2, 0, 0), (grip, gap + 2 * blade, height), ".1 .64 .58 1", mass * .4)
    for side, sign in (("left", 1), ("right", -1)):
        arm = ET.SubElement(tool, "body", name=side, pos=f"{grip} {sign * (gap + blade) / 2} 0")
        ET.SubElement(arm, "joint", name=side + "_flex", axis=f"0 0 {-sign}",
                      range=f"{-atan(gap / (2 * span))} {atan(gap / span)}", limited="true",
                      stiffness=str(p["stiffness_Nm_rad"]), damping=str(p["damping_Nms_rad"]))
        box(arm, side + "_pad", ((span - tip) / 2, 0, 0), (span - tip, blade, height),
            ".76 .82 .89 1", mass * .3 * (span - tip) / span)
        box(arm, side + "_tip", (span - tip / 2, 0, 0), (tip, blade, height * .55),
            ".96 .56 .16 1", mass * .3 * tip / span)
        ET.SubElement(arm, "site", name=side + "_inner", pos=f"{span} {-sign * blade / 2} 0",
                      size=".00015", rgba="0 0 0 0")
    return ET.tostring(root, encoding="unicode")


def regions(m, d):
    """Oriented world boxes after forward kinematics, columns are local axes."""
    mj.mj_forward(m, d)
    return {name: dict(role=role, geom_id=m.geom(name).id, center_world_m=d.geom(name).xpos.tolist(),
                       rotation_world_from_geom=d.geom(name).xmat.reshape(3, 3).tolist(),
                       half_size_m=m.geom(name).size.tolist()) for name, role in ROLES.items()}


def probe(m):
    """A bench load on each passive hinge, independent of a gripper."""
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    result = {"initial_contacts": d.ncon}
    for stage, torque in (("rest", 0.), ("loaded", .006), ("released", 0.)):
        for side in ("left", "right"):
            d.qfrc_applied[m.joint(side + "_flex").dofadr[0]] = torque
        mj.mj_step(m, d, nstep=1000)
        mj.mj_forward(m, d)
        if any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
            raise RuntimeError("unstable tool simulation")
        delta = d.site("left_inner").xpos - d.site("right_inner").xpos
        result[stage + "_gap_m"] = float(delta @ d.body("tool").xmat.reshape(3, 3)[:, 1])
        if stage == "rest":
            result["rails"] = sorted({m.geom(int(i)).name for c in d.contact for i in c.geom
                                      if m.geom(int(i)).name in ("front", "rear")})
    return result, d
