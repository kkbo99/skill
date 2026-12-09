"""Alternative collision model for the P4-C offline simulation only."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.simulation.arm_o6 import ARM, build_xml

PAIRS = {("base_link", "joint1_Link"), ("joint5_Link", "joint7_Link")}


def triangles(link):
    path = ARM / "meshes" / (link + ".STL")
    return np.fromfile(path, dtype="3f,(3,3)f,u2", offset=84)["f1"].astype(float)


def partition(link, axis, plane, split=None, middle=0., flip=1):
    """Vertices of clipped triangles, including intersections along cut edges."""
    tri = triangles(link)
    tri[..., axis] *= flip
    a, b = tri.reshape(-1, 3), np.roll(tri, 1, axis=1).reshape(-1, 3)
    cross = (a[:, axis] < plane) != (b[:, axis] < plane)
    start = a[cross]
    delta = b[cross] - start
    cut = start + delta * ((plane-start[:, axis])/delta[:, axis])[:, None]
    lower = np.vstack((a[a[:, axis] < plane], cut))
    lower[:, axis] *= flip
    yield np.unique(lower, axis=0)
    if split is None:
        return
    upper = np.vstack((a[a[:, axis] >= plane], cut))
    upper[:, axis] *= flip
    # The two prongs must be disconnected above the cut.
    for sign in (-1, 1):
        yield np.unique(upper[(upper[:, split]-middle)*sign > 0], axis=0)


def wrist(link, axis, planes, split, middle, flip):
    root, *branches = partition(link, axis, planes[0]*flip, split, middle, flip)
    yield root
    for z in planes[1:]:
        _, *next_branches = partition(link, axis, z*flip, split, middle, flip)
        for old, new in zip(branches, next_branches):
            yield np.vstack((old[old[:, axis]*flip < z*flip], new[np.isclose(new[:, axis], z, atol=1e-10, rtol=0)]))
        branches = next_branches
    yield from branches


def xml(alternative=True):
    root = ET.fromstring(build_xml())
    contact = root.find("contact")
    for item in contact.findall("exclude"):
        if (item.get("body1"), item.get("body2")) in PAIRS:
            contact.remove(item)
    if alternative:
        parts = {"joint1_Link": partition("joint1_Link", 2, .002, flip=-1),
                 "joint5_Link": wrist("joint5_Link", 2, (.082, .085, .09, .096), 1, 0., 1),
                 "joint7_Link": wrist("joint7_Link", 1, (.061, .060, .058, .056, .052), 2, .043248, -1)}
        for link, clouds in parts.items():
            body = root.find(f".//body[@name='{link}']")
            body.find("geom").attrib.update(contype="0", conaffinity="0", group="1")
            for i, cloud in enumerate(clouds):
                name = f"{link}_part{i}"
                vertices = " ".join("%.9g" % x for x in cloud.ravel())
                ET.SubElement(root.find("asset"), "mesh", name=name, vertex=vertices)
                ET.SubElement(body, "geom", name=name, type="mesh", mesh=name,
                              group="3", rgba="0.2 0.6 1 0")
    return ET.tostring(root, encoding="unicode")


def build(alternative=True):
    return mj.MjModel.from_xml_string(xml(alternative))


def inspect_contacts(model, q, data=None):
    d = data if data is not None else mj.MjData(model)
    d.qpos[:7] = q
    mj.mj_forward(model, d)
    return [(model.body(model.geom_bodyid[c.geom1]).name,
             model.body(model.geom_bodyid[c.geom2]).name, float(c.dist)) for c in d.contact]
