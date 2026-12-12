"""A replaceable planar base under the simulated arms, and where to park it for a palm pose.

Grasps stay in the object frame and know only the hand. This module is the robot-specific part.
"""
from copy import copy, deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import find_path, time_path
from dexdemo.planning.arm_ik import ArmIK, inset
from dexdemo.simulation.grasp_validation import bottom_height

ROBOT = Path(__file__).resolve().parents[2] / "config/life/robot.json"
AXES = ("base_x", "base_y", "base_yaw")
CLEARANCE = 0.010     # m kept to the scene while driving. Believed item poses are a few mm off.


def robot_config():
    return json.loads(ROBOT.read_text(encoding="utf-8"))


def add_mobile_base(xml):
    """Mount the configured world bodies on one driven planar base. Poses at zero are unchanged."""
    cfg = robot_config()
    world, actuators = xml.find("worldbody"), xml.find("actuator")
    x, y = cfg["origin_xy_m"]
    base = ET.SubElement(world, "body", name="mobile_base", pos=f"{x} {y} 0")
    for name, kind, axis, travel in zip(AXES, ("slide", "slide", "hinge"),
                                        ("1 0 0", "0 1 0", "0 0 1"), cfg["travel"]):
        ET.SubElement(base, "joint", name=name, type=kind, axis=axis,
                      range=f"{travel[0]} {travel[1]}")
        # Stiff and near critically damped: a braked base with about 1 mm of give at 100 N.
        ET.SubElement(actuators, "position", name=name, joint=name, kp="100000", kv="6500",
                      ctrlrange=f"{travel[0]} {travel[1]}")
    mass = cfg["mass_kg"]
    ET.SubElement(base, "inertial", pos="0 -0.25 0.4", mass=str(mass),
                  diaginertia=f"{mass / 8} {mass / 8} {mass / 12}")
    box = cfg["chassis"]
    ET.SubElement(base, "geom", name="mobile_base_chassis", type="box", mass="0", rgba=".3 .3 .35 1",
                  pos=" ".join(map(str, box["center_m"])), size=" ".join(map(str, box["half_m"])))
    for name in cfg["mounted_bodies"]:
        body = world.find(f"body[@name='{name}']")
        if body is None:
            raise ValueError("MissingRobotBody")
        world.remove(body)
        pos = np.array(body.get("pos").split(), dtype=float) - [x, y, 0.0]
        body.set("pos", " ".join(map(repr, map(float, pos))))
        base.append(body)
    for key in xml.findall("keyframe/key"):
        if key.get("qpos") or key.get("qvel"):
            raise ValueError("UnsupportedKeyframe")
        if key.get("ctrl"):
            key.set("ctrl", key.get("ctrl") + " 0 0 0")


def robot_only(xml):
    """The same robot without the scene, for fast inverse kinematics."""
    xml = deepcopy(xml)
    world = xml.find("worldbody")
    for item in list(world):
        if item.get("name") != "mobile_base":
            world.remove(item)
    for tag in ("equality", "contact", "sensor", "tendon"):
        for item in xml.findall(tag):
            xml.remove(item)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


class MobileBase:
    def __init__(self, model, data, reach_model):
        self.model, self.data = model, data
        joints = [model.joint(n) for n in AXES]
        self.q = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.ctrl = np.array([model.actuator(n).id for n in AXES])
        self.limits = np.array([j.range.copy() for j in joints])
        cfg = robot_config()
        self.speed = np.array(cfg["speed"])
        base = model.body("mobile_base").id
        on_base = np.zeros(model.nbody, dtype=bool)
        for body in range(1, model.nbody):
            on_base[body] = body == base or on_base[model.body_parentid[body]]
        self.geoms = set(np.flatnonzero(on_base[model.geom_bodyid]))
        self.reach = reach_model
        arm = [reach_model.joint(f"right_j{i}") for i in range(1, 8)]
        self.arm_limits = np.array([j.range.copy() for j in arm])
        self.arm_home = np.array([reach_model.qpos0[j.qposadr[0]] for j in arm])
        self.ik = ArmIK(reach_model, inset(self.arm_limits), reach_model.body("right_hand_base_link").id,
                        qpos=np.array([j.qposadr[0] for j in arm]),
                        dofs=np.array([j.dofadr[0] for j in arm]))
        self.reach_q = np.array([reach_model.joint(n).qposadr[0] for n in AXES])

    @property
    def pose(self):
        return self.data.qpos[self.q].copy()

    def collision(self, data, carried=frozenset()):
        """First pair where the robot, or an object it carries, penetrates the scene."""
        own = self.geoms | set(carried)
        for c in data.contact:
            pair = set(map(int, c.geom))
            if c.dist < -1e-5 and len(pair & own) == 1:
                return [self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name
                        if g >= 0 else "flex" for g in c.geom]
        return None

    def place(self, scratch, pose, carried=None):
        """Put the base at a pose in scratch data. A carried object, given by its rig, rides along."""
        body = self.model.body("mobile_base").id
        if carried:
            old = self.data.xmat[body].reshape(3, 3)
            tool = carried.tool
            local = old.T @ (self.data.xpos[tool] - self.data.xpos[body])
            turn = old.T @ self.data.xmat[tool].reshape(3, 3)
        scratch.qpos[self.q] = pose
        mj.mj_kinematics(self.model, scratch)
        if carried:
            new = scratch.xmat[body].reshape(3, 3)
            j = carried.object_start
            scratch.qpos[j:j + 3] = scratch.xpos[body] + new @ local
            mj.mju_mat2Quat(scratch.qpos[j + 3:j + 7], (new @ turn).ravel())
            mj.mj_kinematics(self.model, scratch)

    def scratch(self):
        scratch = mj.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        mj.mj_forward(self.model, scratch)
        return scratch

    def wide(self, carried=None):
        """A copy of the model that also reports near misses of the robot and what it carries."""
        model = copy(self.model)
        own = list(self.geoms | (carried.object_geoms if carried else set()))
        model.geom_margin[own] = np.maximum(model.geom_margin[own], CLEARANCE)
        return model

    def gaps(self, model, scratch, carried=None):
        """Smallest distance of every near pair between the scene and the robot or its load."""
        mj.mj_comPos(model, scratch)
        mj.mj_collision(model, scratch)
        own, near = self.geoms | (carried.object_geoms if carried else set()), {}
        for c in scratch.contact:
            pair = frozenset(map(int, c.geom))
            if len(pair & own) == 1:
                near[pair] = min(near.get(pair, np.inf), c.dist)
        return near

    def start_gaps(self, model, scratch, carried=None):
        """Pairs already closer than the clearance. They may not get any closer, but need not retreat."""
        return {pair: max(gap - 1e-4, -1e-5) for pair, gap in self.gaps(model, scratch, carried).items()}

    def free(self, model, scratch, pose, carried=None, start=None):
        self.place(scratch, pose, carried)
        return all(gap >= (start or {}).get(pair, CLEARANCE)
                   for pair, gap in self.gaps(model, scratch, carried).items())

    def reaches(self, pose, palms, seeds):
        """Whether one arm branch solves every palm pose in order from this base pose."""
        self.ik.data.qpos[self.reach_q] = pose
        for seed in seeds:
            q = seed
            try:
                for palm in palms:
                    q = self.ik.solve(palm, q)
            except ValueError:
                continue
            return True
        return False

    def candidates(self, palms, samples=600, seed=0, carried=None):
        """Collision-free base poses that reach every palm pose, nearest first."""
        rng = np.random.default_rng(seed)
        origin = np.array(robot_config()["origin_xy_m"])
        target = palms[0][:2, 3]
        seeds = [self.arm_home, *rng.uniform(*self.arm_limits.T, (2, 7))]
        scratch, model = self.scratch(), self.wide(carried)
        start = self.start_gaps(model, scratch, carried)
        found = []
        for _ in range(samples):
            angle, radius = rng.uniform(-np.pi, np.pi), rng.uniform(0.25, 0.8)
            xy = target + radius * np.array([np.cos(angle), np.sin(angle)])
            # The robot faces its own +Y. Turn it toward the target, plus a spread.
            yaw = np.arctan2(*(target - xy)[::-1]) - np.pi / 2 + rng.uniform(-1.2, 1.2)
            pose = np.r_[xy - origin, (yaw + np.pi) % (2 * np.pi) - np.pi]
            inside = np.all((pose >= self.limits[:, 0]) & (pose <= self.limits[:, 1]))
            if inside and self.free(model, scratch, pose, carried, start) and self.reaches(pose, palms, seeds):
                found.append(pose)
        here = self.pose
        return sorted(found, key=lambda p: np.abs(p - here) @ [1.0, 1.0, 0.3])

    def route(self, goal, carried=None):
        scratch, model = self.scratch(), self.wide(carried)
        start = self.start_gaps(model, scratch, carried)
        return find_path(self.pose, goal, self.limits,
                         lambda p: self.free(model, scratch, p, carried, start), budget=400)

    def timed(self, route):
        return time_path(route, self.speed, minimum_total=1.0)


def receiver_entries(model, data, base, rig, clearance, closure, turns=36, grid=9, most=8):
    """Landings where the hand can lower an object into the receiver, let go and leave, for any arm.

    The object is only turned about the vertical. Returns (position, rotation, release) at most once
    for each turn, those nearest the receiver's centre first. The release is how far back along the
    closure the fingers stop: 0 opens them fully, which may not fit between the receiver's walls.
    """
    # Moving the base moves the whole held hand, so shifting it vertically places the hand freely.
    model = copy(model)
    scratch = mj.MjData(model)
    scratch.qpos[:] = data.qpos
    mj.mj_forward(model, scratch)
    body, tool, j = model.body("mobile_base").id, rig.tool, rig.object_start
    centre, half = data.site_xpos[rig.interior], model.site_size[rig.interior, :2]
    axes = data.site_xmat[rig.interior].reshape(3, 3)
    now = data.xmat[tool].reshape(3, 3)
    floor = data.geom_xpos[rig.receiver, 2] + model.geom_size[rig.receiver, 2]
    rest = floor + data.xpos[tool, 2] - bottom_height(rig)
    arm = data.xpos[tool] - data.xpos[body]
    yaw = data.qpos[base.q[2]]
    own = rig.hand_geoms | rig.object_geoms
    start = model.body_pos[body].copy()
    offsets = [np.array([x, y]) for x in np.linspace(-1, 1, grid) for y in np.linspace(-1, 1, grid)]
    offsets.sort(key=lambda v: v @ v)

    def clear(target, turn, angle, height, hand=None):
        c, s = np.cos(angle), np.sin(angle)
        shift = target - np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ arm - data.xpos[body]
        pose = data.qpos[base.q] + [shift[0], shift[1], angle]
        model.body_pos[body] = start + [0, 0, shift[2] + height]
        scratch.qpos[base.q] = pose
        scratch.qpos[rig.qadr] = data.qpos[rig.qadr] if hand is None else rig.hand.expand(hand)
        scratch.qpos[j:j + 3] = target + [0, 0, height]
        mj.mju_mat2Quat(scratch.qpos[j + 3:j + 7], turn.ravel())
        mj.mj_kinematics(model, scratch)
        mj.mj_comPos(model, scratch)
        mj.mj_collision(model, scratch)
        if height == 0 and hand is None and not rig.fits(scratch):
            return False
        for contact in scratch.contact:
            pair = set(map(int, contact.geom))
            other = pair - own
            if len(other) == 1 and not other & base.geoms and contact.dist < -1e-5:
                return False
        return True

    found = []
    for angle in np.linspace(0, 2 * np.pi, turns, endpoint=False):
        c, s = np.cos(angle), np.sin(angle)
        turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ now
        for offset in offsets:
            target = centre + axes[:, :2] @ (offset * half)
            target[2] = rest
            if not all(clear(target, turn, angle, h) for h in np.linspace(0, clearance, 6)):
                continue
            release = next((r for r in (0.0, 0.25, 0.45, 0.6, 0.75)
                            if all(clear(target, turn, angle, 0, closure.at(u))
                                   for u in np.linspace(1, r, 5))
                            and all(clear(target, turn, angle, h, closure.at(r))
                                    for h in np.linspace(0, clearance, 6))), None)
            if release is not None:
                found.append((float(offset @ offset) + 4 * release, target, turn, release))
                break
    found.sort(key=lambda f: f[0])
    return [f[1:] for f in found[:most]]
