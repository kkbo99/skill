"""A replaceable planar base under the simulated arms, and where to park it for a palm pose.

Grasps stay in the object frame and know only the hand. This module is the robot-specific part.
"""
from copy import deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import ArmIK, find_path, time_path

ROBOT = Path(__file__).resolve().parents[2] / "config/life/robot.json"
AXES = ("base_x", "base_y", "base_yaw")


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
        self.ik = ArmIK(reach_model, self.arm_limits, reach_model.body("right_hand_base_link").id,
                        qpos=np.array([j.qposadr[0] for j in arm]),
                        dofs=np.array([j.dofadr[0] for j in arm]))
        self.reach_q = np.array([reach_model.joint(n).qposadr[0] for n in AXES])

    @property
    def pose(self):
        return self.data.qpos[self.q].copy()

    def collision(self, data, carried=frozenset()):
        """First pair where the robot penetrates the scene. A carried object may touch the robot."""
        for c in data.contact:
            pair = set(map(int, c.geom))
            on = pair & self.geoms
            if c.dist < -1e-5 and len(on) == 1 and not pair & carried:
                return [self.model.geom(g).name or self.model.body(self.model.geom_bodyid[g]).name
                        if g >= 0 else "flex" for g in c.geom]
        return None

    def free(self, scratch, pose):
        scratch.qpos[self.q] = pose
        mj.mj_kinematics(self.model, scratch)
        mj.mj_comPos(self.model, scratch)
        mj.mj_collision(self.model, scratch)
        return self.collision(scratch) is None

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

    def candidates(self, palms, samples=600, seed=0):
        """Collision-free base poses that reach every palm pose, nearest first."""
        rng = np.random.default_rng(seed)
        origin = np.array(robot_config()["origin_xy_m"])
        target = palms[0][:2, 3]
        seeds = [self.arm_home, *rng.uniform(*self.arm_limits.T, (2, 7))]
        scratch = mj.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        found = []
        for _ in range(samples):
            angle, radius = rng.uniform(-np.pi, np.pi), rng.uniform(0.25, 0.8)
            xy = target + radius * np.array([np.cos(angle), np.sin(angle)])
            # The robot faces its own +Y. Turn it toward the target, plus a spread.
            yaw = np.arctan2(*(target - xy)[::-1]) - np.pi / 2 + rng.uniform(-1.2, 1.2)
            pose = np.r_[xy - origin, (yaw + np.pi) % (2 * np.pi) - np.pi]
            inside = np.all((pose >= self.limits[:, 0]) & (pose <= self.limits[:, 1]))
            if inside and self.free(scratch, pose) and self.reaches(pose, palms, seeds):
                found.append(pose)
        here = self.pose
        return sorted(found, key=lambda p: np.abs(p - here) @ [1.0, 1.0, 0.3])

    def route(self, goal):
        scratch = mj.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        return find_path(self.pose, goal, self.limits, lambda p: self.free(scratch, p), budget=400)

    def drive(self, route, carried=frozenset()):
        """Follow the route with the base servos. Returns a failure code or None, and measurements."""
        m, d = self.model, self.data
        path = time_path(route, self.speed, minimum_total=1.0)
        steps = int(np.ceil(path.duration / m.opt.timestep))
        worst, hit = 0.0, None
        for i in range(steps + 300):
            d.ctrl[self.ctrl] = path.at(min(path.duration, (i + 1) * m.opt.timestep))
            mj.mj_step(m, d)
            worst = max(worst, float(np.max(abs(d.qpos[self.q] - d.ctrl[self.ctrl]))))
            hit = self.collision(d, carried)
            if hit or d.warning.number.any() or not np.isfinite(d.qpos).all():
                d.ctrl[self.ctrl] = d.qpos[self.q]
                break
        mj.mj_forward(m, d)
        error = float(np.max(abs(d.qpos[self.q] - route[-1])))
        stats = dict(steps=i + 1, tracking_error=worst, final_error=error, collision=hit)
        if hit:
            return "BaseCollision", stats
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            return "UnstableSimulation", stats
        return (None if error < 0.005 else "BaseTracking"), stats
