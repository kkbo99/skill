"""Narrower convex bands and fail-closed, sampled simulation checks."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from scripts.p4a2_arm.geometry import xml, wrist, inspect_contacts, triangles


def build_xml(coverage=None):
    scene = ET.fromstring(xml())
    for link, bands in [
        ("joint5_Link", wrist("joint5_Link", 2, (.082, .085, .090, .096, .110,
                              .125, .140, .155, .165), 1, 0., 1)),
        ("joint7_Link", wrist("joint7_Link", 1, (.061, .060, .058, .056, .052,
                              .045, .037, .028, .018, .008, -.002, -.012, -.022, -.032),
                              2, .043248, -1)),
    ]:
        bands = list(bands)
        if coverage is not None:
            source = set(map(tuple, triangles(link).reshape(-1, 3)))
            retained = set(map(tuple, np.vstack(bands)))
            coverage[link] = dict(source_vertices=len(source), missing=len(source-retained),
                                  convex_pieces=len(bands))
        body = scene.find(f".//body[@name='{link}']")
        assets = scene.find("asset")
        for item in body.findall("geom[@name]"):
            if item.get("name").startswith(link+"_part"):
                assets.remove(assets.find(f"mesh[@name='{item.get('mesh')}']"))
                body.remove(item)
        for i, cloud in enumerate(bands):
            name = f"{link}_band{i}"
            ET.SubElement(assets, "mesh", name=name,
                          vertex=" ".join("%.9g" % x for x in cloud.ravel()))
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name,
                          group="3", rgba="0.2 0.6 1 0")
    return ET.tostring(scene, encoding="unicode")


def build(coverage=None):
    return mj.MjModel.from_xml_string(build_xml(coverage))


def check(model, q):
    q = np.asarray(q, dtype=float)
    lo, hi = model.jnt_range[:7].T
    if q.shape != (7,) or not np.isfinite(q).all() or (q < lo).any() or (q > hi).any():
        raise ValueError("outside URDF limits")
    contacts = inspect_contacts(model, q)
    return dict(status="blocked" if contacts else "sample_clear", contacts=contacts)
