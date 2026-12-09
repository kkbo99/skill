"""Offline-only 7NNaxis URDF + O6 right MJCF composition. No SDK commands."""
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .o6 import ROOT

ARM = ROOT.parents[3] / "third_party/7NNaxis_arm"
URDF = ARM / "urdf/7NNaxis_arm.urdf"
SDK_ARCHIVE = Path(os.environ.get(
    "DEXDEMO_ARM_SDK_ARCHIVE", Path.home() / "Downloads/forcerobot-customer-sdk-v1.0-main.zip"
)).expanduser()
# Hypothetical spacer along local -Z. Neither mount nor base is calibrated.
MOUNT = "0 0 -0.10"


def build_xml():
    robot = ET.parse(URDF)
    scene = ET.parse(ROOT / "o6_right.xml").getroot()
    scene.set("model", "7NNaxis_o6_right_uncalibrated")
    for asset in scene.findall("asset/*[@file]"):
        asset.set("file", str(ROOT / asset.get("file")))
    world = scene.find("worldbody")
    hand = world.find("body")
    world.remove(hand)
    bodies = {"base_link": ET.SubElement(world, "body", name="base_link")}
    for i, joint in enumerate(robot.findall("joint")):
        name = joint.get("name")
        parent = bodies[joint.find("parent").get("link")]
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        body = bodies[child] = ET.SubElement(parent, "body", name=child, gravcomp="1",
                                             pos=origin.get("xyz"), euler=origin.get("rpy"))
        limit = joint.find("limit")
        bounds = f"{limit.get('lower')} {limit.get('upper')}"
        ET.SubElement(body, "joint", name=name, axis=joint.find("axis").get("xyz"),
                      range=bounds, damping="1", armature="0.05")
        scene.find("actuator").insert(i, ET.Element("position", name=name+"_drive",
                                      joint=name, ctrlrange=bounds, kp="150", kv="15"))
    for link in robot.findall("link"):
        name = link.get("name")
        body = bodies[name]
        inertial = link.find("inertial")
        inertia = inertial.find("inertia")
        tensor = " ".join(inertia.get(k) for k in "ixx iyy izz ixy ixz iyz".split())
        ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                      mass=inertial.find("mass").get("value"), fullinertia=tensor)
        mesh = link.find("collision/geometry/mesh").get("filename")
        path = ARM / mesh.removeprefix("package://7NNaxis_arm/")
        ET.SubElement(scene.find("asset"), "mesh", name=name, file=str(path))
        ET.SubElement(body, "geom", type="mesh", mesh=name, rgba=".65 .69 .75 1")
    hand.set("pos", MOUNT)
    hand.set("quat", "0 1 0 0")
    contact = scene.find("contact")
    if contact is None:
        contact = ET.SubElement(scene, "contact")
    for a, b in [("base_link", "joint1_Link"), ("joint5_Link", "joint7_Link")]:
        ET.SubElement(contact, "exclude", body1=a, body2=b)
    bodies["joint7_Link"].append(hand)
    return ET.tostring(scene, encoding="unicode")


def build_model():
    return mj.MjModel.from_xml_string(build_xml())


def _rotation(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle)*k + (1-np.cos(angle))*k@k


def validate(model):
    """Compare independent URDF FK at zero and both signs of every joint."""
    d = mj.MjData(model)
    joints = ET.parse(URDF).findall("joint")
    error = 0.
    for q in np.vstack([np.zeros(7), np.eye(7)*.1, -np.eye(7)*.1]):
        d.qpos[:7] = q
        mj.mj_forward(model, d)
        p, r = np.zeros(3), np.eye(3)
        for angle, joint in zip(q, joints):
            origin = joint.find("origin")
            p += r @ np.fromstring(origin.get("xyz"), sep=" ")
            for axis, a in reversed(list(zip(np.eye(3), map(float, origin.get("rpy").split())))):
                r = r @ _rotation(axis, a)
            r = r @ _rotation(np.fromstring(joint.find("axis").get("xyz"), sep=" "), angle)
            body = d.body(joint.find("child").get("link"))
            error = max(error, abs(body.xpos-p).max(), abs(body.xmat.reshape(3, 3)-r).max())
        np.testing.assert_allclose(d.body("rh_hand_base_link").xpos,
                                   p+r@np.fromstring(MOUNT, sep=" "), atol=1e-7)
        np.testing.assert_allclose(d.body("rh_hand_base_link").xmat.reshape(3, 3),
                                   r @ np.diag([1, -1, -1]), atol=1e-7)
    mj.mj_resetData(model, d)
    d.ctrl[:] = .08
    mj.mj_step(model, d, nstep=480)
    tracking = float(abs(d.qpos[model.actuator_trnid[:, 0]] - d.ctrl).max())
    if tracking > .001 or d.ncon:
        raise RuntimeError("unexpected tracking error or contact in free-space test")
    if error > 1e-6 or any(w.number for w in d.warning) or not np.isfinite(d.qpos).all():
        raise RuntimeError("combined model failed FK or dynamics checks")
    return dict(max_tracking_rad=tracking, max_fk_error=float(error), poses=15, steps=480, contacts=d.ncon,
                qpos_rad=d.qpos.tolist(), nu=model.nu, nq=model.nq, neq=model.neq)
