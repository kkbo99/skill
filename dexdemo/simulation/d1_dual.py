"""Two BeingBeyond D1 arms clamped to the left and right table edges, an O6 hand on each, in the C1 scene.

The O6 hands, the table and every object stay exactly as the C1 scene defines them. Only the arms change.
The D1 model gives no mass-produced servo data, so drive gains are the C1 ones (simulation assumption).
"""
from copy import deepcopy
from functools import lru_cache
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_c1_tasks import competition_tasks
from dexdemo.planning.wa37_pickplace import CompetitionRig
from dexdemo.simulation.grasp_validation import bottom_height
from dexdemo.simulation.grasp_scene import descendants
from dexdemo.simulation.wa37_c1_scene import competition_xml

SIDES = ("left", "right")
TABLE_M = (1.2, 0.7, 0.75)
MIRROR = np.diag([1.0, -1.0, 1.0, 1.0])
CHAIN = ("link_base", "link_0", "link_1", "link_2", "link_3", "link_4", "link_5", "flange")
HEAD = ("link_head_base", "link_head_yaw", "link_head_pitch", "435", "stick")
SPEED = 0.65          # rad/s command limit
EFFORT = 10.0         # N m, from the D1 URDF; looks like a placeholder there


def text(values):
    return " ".join(f"{v:.9g}" for v in values)


def placed(element, name="origin"):
    origin = element.find(name)
    rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()]
    quat = np.roll(Rotation.from_euler("xyz", rpy).as_quat(), 1)
    return dict(pos=origin.get("xyz"), quat=text(quat))


def d1_urdf():
    root = Path(os.environ["DEXDEMO_D1_ROOT"])
    return root, ET.parse(root / "robot_right_hand.urdf").getroot()


def add_arm(world, side, base_xy, yaw, hand, urdf):
    """Build one D1 chain with the existing O6 hand on its flange. Returns the joint limits."""
    links = {e.get("name"): e for e in urdf.findall("link")}
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    bodies, limits = {}, []
    root = ET.SubElement(world, "body", name=f"{side}_d1_base", pos=text([*base_xy, TABLE_M[2]]),
                         quat=text([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    for link in (*CHAIN, *HEAD):
        if link == "link_base":
            body = root
        else:
            joint = joints[link]
            parent = bodies[joint.find("parent").get("link")]
            body = ET.SubElement(parent, "body", name=f"{side}_{link}", gravcomp="1", **placed(joint))
            if joint.get("type") == "revolute" and link in CHAIN:
                number = joint.get("name").removeprefix("joint_")
                low, high = (joint.find("limit").get(k) for k in ("lower", "upper"))
                ET.SubElement(body, "joint", name=f"{side}_j{number}", axis="0 0 1",
                              range=f"{low} {high}", damping="1.0", armature="0.1")
                limits.append((f"{side}_j{number}", low, high))
        bodies[link] = body
        inertial = links[link].find("inertial")
        tensor = inertial.find("inertia")
        ET.SubElement(body, "inertial", pos=inertial.find("origin").get("xyz"),
                      mass=inertial.find("mass").get("value"),
                      fullinertia=" ".join(tensor.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        ET.SubElement(body, "geom", name=f"{side}_{link}_col", type="mesh", mesh=f"d1_{link}",
                      **placed(links[link].find("collision")), contype="48", conaffinity="45",
                      group="3", condim="4", friction="1.2 .01 .0002", rgba=".8 .8 .82 1")
    mount = joints["ee"]
    hand.attrib.update(placed(mount))
    bodies["flange"].append(hand)
    return limits


def refine_left_palm(xml):
    """Mirror the reviewed right palm patches. The C1 left hand is an exact mirror of the right one."""
    meshes = xml.find("asset")
    palm = xml.find(".//body[@name='left_hand_base_link']")
    thumb = xml.find(".//body[@name='left_thumb_metacarpals']")
    palm_self = palm.find("geom[@mesh='wy_l_hand_base_col_hull'][@contype='32']")
    thumb_self = thumb.find("geom[@mesh='wy_l_thumb_metacarpals_col_hull'][@contype='32']")
    palm_self.set("contype", "64")
    thumb_self.set("contype", "128")
    thumb_self.set("conaffinity", "288")
    for mesh in list(meshes):
        name = mesh.get("name", "")
        if name.startswith("right_palm_thumb_patch_"):
            left = name.replace("right", "left")
            points = np.array(mesh.get("vertex").split(), dtype=float).reshape(-1, 3) * [1, -1, 1]
            ET.SubElement(meshes, "mesh", name=left, vertex=" ".join(format(v, ".17g") for v in points.ravel()))
            ET.SubElement(palm, "geom", {"class": palm_self.attrib["class"]}, name=left, mesh=left,
                          contype="256", conaffinity="0", mass="0", group="3", rgba="0 0 0 0")


@lru_cache(maxsize=4)
def dual_xml(left_xy, right_xy):
    root = Path(os.environ["DEXDEMO_WORKER_C_ROOT"])
    xml = deepcopy(competition_xml(root / "generated/scene.xml", competition_tasks()["scene_sha256"], False))
    model_root, urdf = d1_urdf()
    refine_left_palm(xml)
    assets, world, actuators = xml.find("asset"), xml.find("worldbody"), xml.find("actuator")
    for link in (*CHAIN, *HEAD):
        ET.SubElement(assets, "mesh", name=f"d1_{link}", file=str((model_root / "meshes" / f"{link}.stl").resolve()))
    hands = {s: xml.find(f".//body[@name='{s}_hand_base_link']") for s in SIDES}
    for name in ("wy_torso", "left_sdk_base", "right_sdk_base"):
        world.remove(world.find(f"body[@name='{name}']"))
    for item in list(actuators):
        if item.get("name", "")[:-1] in ("left_j", "right_j"):
            actuators.remove(item)
    for side, xy, yaw in (("left", left_xy, 0.0), ("right", right_xy, np.pi)):
        for name, low, high in add_arm(world, side, xy, yaw, hands[side], urdf):
            ET.SubElement(actuators, "position", name=name, joint=name, kp="800", kv="80",
                          ctrlrange=f"{low} {high}", forcerange=f"{-EFFORT} {EFFORT}")
    contact = xml.find("contact")
    if contact is None:
        contact = ET.SubElement(xml, "contact")
    for side in SIDES:          # adjacent links; MuJoCo does not filter a parent welded to the world
        ET.SubElement(contact, "exclude", body1=f"{side}_d1_base", body2=f"{side}_link_0")
    for key in xml.findall("keyframe/key"):
        key.attrib.pop("ctrl", None)
    return xml


@lru_cache(maxsize=4)
def dual_model(left_xy=(0.0, 0.25), right_xy=(1.2, 0.25)):
    m = mj.MjModel.from_xml_string(ET.tostring(dual_xml(left_xy, right_xy), encoding="unicode"))
    m.opt.timestep = 0.001
    hand = [i for i in range(m.nu) if m.actuator(i).name[:-1] not in ("left_j", "right_j")
            and m.actuator(i).name.startswith(SIDES)]
    m.actuator_forcelimited[hand] = True
    m.actuator_forcerange[hand] = [-4.0, 4.0]
    return m


def home(m):
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    for i in range(m.nu):
        d.ctrl[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    mj.mj_forward(m, d)
    return d


def mirrored(entry):
    """The same grasp made by the left hand, for an object symmetric about its own x-z plane."""
    entry = deepcopy(entry)
    entry["T_object_palm"] = (MIRROR @ np.asarray(entry["T_object_palm"]) @ MIRROR).tolist()
    for key in ("retreat_object",):
        entry[key] = (MIRROR[:3, :3] @ np.asarray(entry[key])).tolist()
    return entry


def turned(entry, axis_xy, degrees, rise_m=0.0):
    """The same grasp turned about the object's vertical axis. Only a half-turn at zero rise is exact for the carton."""
    entry, turn = deepcopy(entry), np.eye(4)
    turn[:3, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    centre = np.array([*axis_xy, 0.0])
    turn[:3, 3] = centre - turn[:3, :3] @ centre + [0, 0, rise_m]
    entry["T_object_palm"] = (turn @ np.asarray(entry["T_object_palm"])).tolist()
    entry["retreat_object"] = (turn[:3, :3] @ np.asarray(entry["retreat_object"])).tolist()
    return entry


class D1Rig(CompetitionRig):
    """One D1 arm of the pair, for the existing pick planner and the existing execution gates."""

    ik_restarts = 12

    def __init__(self, m, d, side, hand, instance, contact_geoms, receiver):
        self.model, self.data, self.side, self.hand = m, d, side, hand
        self.home = m.key("home").id
        self.tool = m.body(instance).id
        self.palm = self.flange = m.body(f"{side}_hand_base_link").id
        self.mount = np.eye(4)

        def geoms(body):
            mask = descendants(m, body)
            return set(np.flatnonzero(mask[m.geom_bodyid] & ((m.geom_contype | m.geom_conaffinity) != 0)))

        self.robot, self.hand_geoms = geoms(m.body(f"{side}_d1_base").id), geoms(self.palm)
        self.object_geoms = geoms(self.tool)
        self.allowed = {m.geom(n).id for n in contact_geoms}
        self.table = receiver == "tabletop"
        self.receiver = m.geom("tabletop" if self.table else receiver + "_floor").id
        self.interior = m.site(("wet_waste_bin" if self.table else receiver) + "_interior").id
        joint = m.body_jntadr[self.tool]
        if m.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE or m.body_gravcomp[self.tool]:
            raise ValueError("TargetMustBePassive")
        self.object_start = int(m.jnt_qposadr[joint])
        self.object_dofs = slice(m.jnt_dofadr[joint], m.jnt_dofadr[joint] + 6)
        arm = [m.joint(f"{side}_j{i}") for i in range(1, 7)]
        self.arm_q = np.array([j.qposadr[0] for j in arm])
        self.arm_dofs = np.array([j.dofadr[0] for j in arm])
        self.arm_ctrl = np.array([m.actuator(j.name).id for j in arm])
        self.limits = np.array([j.range.copy() for j in arm])
        self.hardware_velocity = np.full(6, 10.0)
        self.velocity = np.full(6, SPEED)

        def name(v):
            return f"{side}_" + v.removeprefix("rh_")

        self.qadr = [m.joint(name(hand.m.joint(i).name)).qposadr[0] for i in range(11)]
        self.drives = [m.actuator(name(n)).id for n in hand.names]
        self.target = d.xpos[self.tool].copy()
        self.delta = np.zeros(3)

    def fits(self, data):
        if not self.table:
            return super().fits(data)
        return bool(np.linalg.norm(data.xpos[self.tool][:2] - self.target[:2]) < 0.005)
