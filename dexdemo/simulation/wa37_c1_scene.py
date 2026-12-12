"""Keep C1 environment collisions and add the previously reviewed arm self-collision geometry."""

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj

from .arm_o6 import ARM
from .wa37_palm_parts import refine_right_palm
from scripts.p4a3_arm.collision import build_xml


@lru_cache(maxsize=2)
def competition_xml(scene, version, mobile_base):
    raw = Path(scene).read_bytes()
    if sha256(raw).hexdigest() != version:
        raise ValueError("StaleScene")
    xml = ET.fromstring(raw)
    compiler = xml.find("compiler")
    for key in ("meshdir", "texturedir"):
        compiler.set(key, str((Path(scene).parent / compiler.get(key)).resolve()))
    meshes = xml.find("asset")
    source = ET.fromstring(build_xml())
    split = {}
    for link in ("joint1_Link", "joint5_Link", "joint7_Link"):
        c1 = meshes.find(f"mesh[@name='wy_{link}']")
        c1_bytes = (Path(compiler.get("meshdir")) / c1.attrib["file"]).read_bytes()
        if (
            sha256(c1_bytes).digest()
            != sha256((ARM / "meshes" / (link + ".STL")).read_bytes()).digest()
        ):
            raise ValueError("UnverifiedArmSurface")
        body = source.find(f".//body[@name='{link}']")
        split[link] = []
        for geom in body.findall("geom[@name]"):
            name = geom.get("mesh")
            mesh = source.find(f"./asset/mesh[@name='{name}']")
            if mesh is not None and "vertex" in mesh.attrib:
                meshes.append(deepcopy(mesh))
                split[link].append(name)
        if not split[link]:
            raise ValueError("MissingArmCollisionParts")
    for body in xml.findall(".//worldbody//body"):
        for geom in list(body.findall("geom")):
            if not (geom.get("class") == "wy_col" or geom.get("contype") == "16"):
                continue
            link = body.get("name", "").split("_", 1)[-1]
            parts = (
                split[link]
                if link in split and geom.get("mesh") == "wy_" + link
                else [geom.get("mesh")]
            )
            for i, part in enumerate(parts):
                additional = deepcopy(geom)
                additional.attrib.update(
                    name=f"self_{body.get('name')}_{len(body)}_{i}",
                    contype="32",
                    conaffinity="32",
                    mass="0",
                    group="3",
                    rgba="0 0 0 0",
                )
                if part:
                    additional.set("mesh", part)
                body.append(additional)
    refine_right_palm(xml, Path(compiler.get("meshdir")))
    if mobile_base:
        from .mobile_base import add_mobile_base

        add_mobile_base(xml)
    return xml


@lru_cache(maxsize=2)
def competition_model(scene, version, mobile_base=False):
    xml = competition_xml(scene, version, mobile_base)
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    m.opt.timestep = 0.001
    if mobile_base:
        # Soft contacts let a held object creep far inside the friction cone, which drains the grip.
        # This removes the creep and leaves the friction limit itself unchanged.
        m.opt.noslip_iterations = 5
    return m
