"""Resolve passive tableware collision geometry from Worker C's generated C1 MJCF."""
from hashlib import sha256
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from .wa37_geometry import Rejected, quaternion, vector

HAND_FRICTION, SUPPORT_FRICTION = .8, 1.


def _read_dish(instance, region, root):
    if instance not in ("plate_1", "bowl_1", "cup_1", "spoon_1", "milk_carton_1"):
        raise ValueError("unregistered dish")
    root = root or os.environ.get("DEXDEMO_WORKER_C_ROOT")
    if not root:
        raise FileNotFoundError("DEXDEMO_WORKER_C_ROOT is required")
    source = (Path(root) / "generated/scene.xml").read_bytes()
    tree = ET.fromstring(source)
    body = tree.find(f"./worldbody/body[@name='{instance}']")
    if body is None or body.find("freejoint") is None or body.find("body") is not None:
        raise ValueError("expected C1 passive dish")
    defaults = tree.find("./default/geom").attrib
    collision = []
    for geom in body.findall("geom"):
        if geom.get("contype", "1") == geom.get("conaffinity", "1") == "0":
            continue
        if geom.get("type") not in {"box", "cylinder", "ellipsoid"} or geom.get("class"):
            raise ValueError("unsupported C1 dish geometry")
        collision.append(ET.Element("geom", defaults | geom.attrib))
    names = [g.attrib["name"] for g in collision]
    if instance == "milk_carton_1":
        # The narrow gable remains collision geometry; grasp the load-bearing carton body.
        eligible, alias = [f"{instance}_col_0"], "body"
    elif instance == "spoon_1":
        eligible, alias = [f"{instance}_handle"], "handle"
    else:
        eligible = [name for name in names if name.startswith(f"{instance}_wall_")]
        alias = "wall"
    selected = eligible if region == alias else [name for name in eligible if name == region]
    if not selected or not set(selected) <= set(names):
        raise ValueError("unregistered contact region")
    world_pose = dict(frame="world", position=[float(x) for x in body.attrib["pos"].split()],
                      xyzw=np.roll([float(x) for x in body.attrib["quat"].split()], -1).tolist())
    return dict(instance=instance, region=region, contact_geoms=selected,
                version=sha256(source).hexdigest(), source_world_pose=world_pose), collision


def dish_asset(instance, region, *, root=None):
    """Return the content-pinned asset, frame and requested allowable collision surfaces."""
    return _read_dish(instance, region, root)[0]


def dish_fixture(asset_ref, object_pose, obstacles=(), *, root=None):
    """Place the C1 collision body in the existing isolated O6 rig with a ground plane."""
    from dexdemo.simulation.grasp_scene import GraspScene, numbers

    current, geoms = _read_dish(asset_ref["instance"], asset_ref["region"], root)
    if current != asset_ref:
        raise Rejected("asset_version_mismatch")
    if object_pose["frame"] != "world":
        raise ValueError("expected world-frame object pose")
    tree = ET.Element("mujoco")
    world = ET.SubElement(tree, "worldbody")
    ET.SubElement(world, "geom", name="support", type="plane", size="1 1 .02")
    body = ET.SubElement(world, "body", name="tool", pos=numbers(vector(object_pose["position"], 3)),
                         quat=numbers(np.roll(quaternion(object_pose["xyzw"]), 1)))
    ET.SubElement(body, "freejoint", name="tool_free")
    body.extend(geoms)
    # The O6 collision source sets 4.0, which would win every unpaired contact. Use the frozen PHY-01 pair.
    return GraspScene(ET.tostring(tree, encoding="unicode"), tuple(current["contact_geoms"]),
                      HAND_FRICTION, tuple(obstacles), support_friction=SUPPORT_FRICTION,
                      independent_friction=True)
