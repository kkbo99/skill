"""Observe the live C1 flex cloth and perform a bounded, held-cloth wiping stroke."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import edge_free, time_path
from dexdemo.planning.arm_ik import ArmIK
from dexdemo.simulation.arm_o6 import URDF
from dexdemo.simulation.grasp_scene import descendants
from dexdemo.simulation.o6_grasp import O6Grasp


class CleaningScene:
    def __init__(self, model):
        m = self.m = model
        self.flex = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, "cloth")
        if self.flex < 0:
            raise ValueError("MissingCloth")
        start = int(m.flex_vertadr[self.flex])
        self.vertices = slice(start, start + int(m.flex_vertnum[self.flex]))
        self.table = m.geom("tabletop").id
        self.mouth = m.site("debris_collector_interior").id
        self.floor = m.geom("debris_collector_floor").id
        self.palm = m.body("right_hand_base_link").id
        self.hand_geoms = set(np.flatnonzero(descendants(m, self.palm)[m.geom_bodyid]))
        self.robot = set(
            np.flatnonzero(descendants(m, m.body("right_sdk_base").id)[m.geom_bodyid])
        )
        self.debris = [
            g
            for g in range(m.ngeom)
            if m.body(m.geom_bodyid[g]).name.startswith(
                ("debris_bead_", "debris_flake_")
            )
        ]
        if not self.debris:
            raise ValueError("MissingDebris")
        joints = [m.joint(f"right_j{i}") for i in range(1, 8)]
        self.q = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.limits = np.array([j.range for j in joints])
        self.arm_ctrl = [m.actuator(j.name).id for j in joints]
        self.hardware_velocity = np.array(
            [
                float(j.find("limit").get("velocity"))
                for j in ET.parse(URDF).findall("joint")
            ]
        )
        self.hand = O6Grasp()
        names = [
            self.hand.m.joint(i).name.replace("rh_", "right_", 1) for i in range(11)
        ]
        self.hq = np.array([m.joint(n).qposadr[0] for n in names])
        self.hctrl = [
            m.actuator(n.replace("rh_", "right_", 1)).id for n in self.hand.names
        ]
        self.names = {g: m.body(m.geom_bodyid[g]).name for g in self.hand_geoms}

    def contact(self, d):
        force = np.zeros(6)
        directions, fingers = [], set()
        table, hand, penetration = 0.0, 0.0, 0.0
        collision = None
        for k, c in enumerate(d.contact):
            a, b = map(int, c.geom)
            if self.flex not in c.flex:
                if not self.robot.intersection((a, b)):
                    continue
                mj.mj_contactForce(self.m, d, k, force)
                if c.dist < -0.00001 or force[0] > 0.01:
                    collision = "UnexpectedRobotContact"
                continue
            mj.mj_contactForce(self.m, d, k, force)
            if force[0] <= 0.0001:
                continue
            if self.table in (a, b):
                table += force[0]
            hand_geom = a if a in self.hand_geoms else b
            if hand_geom not in self.hand_geoms:
                continue
            name = self.names[hand_geom].split("_")
            penetration = max(penetration, -float(c.dist))
            if len(name) < 2 or name[1] not in (
                "thumb",
                "index",
                "middle",
                "ring",
                "pinky",
            ):
                collision = "NonFingerClothContact"
                continue
            digit = name[1]
            normal = np.array(c.frame[:3]) * (1 if a == hand_geom else -1)
            fingers.add(digit)
            directions.append((digit, normal, float(force[0])))
            hand += force[0]
        opposed = any(
            a @ b <= -0.35
            for n, a, f in directions
            if n == "thumb" and f >= 0.01
            for k, b, h in directions
            if k != "thumb" and h >= 0.01
        )
        return dict(
            opposed=bool(opposed),
            fingers=sorted(fingers),
            hand_N=float(hand),
            table_N=float(table),
            penetration_m=penetration,
            collision=collision,
        )

    def collected(self, d):
        m = self.m
        axes = d.site_xmat[self.mouth].reshape(3, 3)
        pos = (d.geom_xpos[self.debris] - d.site_xpos[self.mouth]) @ axes
        extents = []
        for g in self.debris:
            size = m.geom_size[g]
            if m.geom_type[g] == mj.mjtGeom.mjGEOM_SPHERE:
                extents.append(np.full(3, size[0]))
            elif m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
                extents.append(abs(axes.T @ d.geom_xmat[g].reshape(3, 3)) @ size)
            else:
                raise ValueError("UnsupportedDebrisShape")
        return np.all(abs(pos) + extents <= m.site_size[self.mouth] + 1e-4, axis=1)

    def debris_at_rest(self, d):
        velocity = np.empty(6)
        for g in self.debris:
            mj.mj_objectVelocity(self.m, d, mj.mjtObj.mjOBJ_GEOM, g, velocity, 0)
            if np.linalg.norm(velocity[:3]) > 0.15 or np.linalg.norm(velocity[3:]) > 0.01:
                return False
        return True

    def limit_error(self, d):
        if np.any(d.warning.number) or not np.isfinite(d.qpos).all():
            return "UnstableSimulation"
        if np.any(abs(d.qvel[self.dofs]) > self.hardware_velocity + 0.0001):
            return "ArmVelocityLimit"
        if (d.qpos[self.q] < self.limits[:, 0] - 0.0001).any() or (
            d.qpos[self.q] > self.limits[:, 1] + 0.0001
        ).any():
            return "ArmLimit"
        joints = d.qpos[self.hq]
        if (
            np.max(
                abs(
                    joints[self.hand.passive]
                    - joints[self.hand.parents] * self.hand.ratios
                )
            )
            > 0.020
        ):
            return "HandLinkageLimit"
        if np.max(abs(d.actuator_force[self.hctrl])) > 4.000001:
            return "HandTorqueLimit"

    def target(self, d, delta):
        pose = np.eye(4)
        pose[:3, :3] = d.xmat[self.palm].reshape(3, 3)
        pose[:3, 3] = d.xpos[self.palm] + delta
        return pose

    def path(self, d, offsets):
        m = self.m
        ik = ArmIK(m, self.limits, self.palm, qpos=self.q, dofs=self.dofs, state=d.qpos)
        scratch = mj.MjData(m)
        scratch.qpos[:] = d.qpos

        def clear(q):
            scratch.qpos[self.q] = q
            mj.mj_kinematics(m, scratch)
            mj.mj_comPos(m, scratch)
            mj.mj_collision(m, scratch)
            return not any(
                self.robot.intersection(c.geom)
                and self.flex not in c.flex
                and c.dist < -0.00001
                for c in scratch.contact
            )

        points = [d.qpos[self.q].copy()]
        for offset in offsets:
            q = ik.solve(self.target(d, offset), points[-1])
            if not edge_free(points[-1], q, clear, step=0.012):
                raise ValueError("WipePathCollision")
            points.append(q)
        return time_path(
            points, np.minimum(self.hardware_velocity, 0.35), minimum_total=1.0
        )

    def step(self, d, path, require_hold):
        m = self.m
        trace = []
        for i in range(int(np.ceil(path.duration / m.opt.timestep))):
            d.ctrl[self.arm_ctrl] = path.at((i + 1) * m.opt.timestep)
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            obs = self.contact(d)
            trace.append(
                [
                    d.time,
                    obs["table_N"],
                    obs["hand_N"],
                    obs["penetration_m"],
                    int(obs["opposed"]),
                    *d.flexvert_xpos[self.vertices].mean(axis=0),
                    *d.ctrl[self.arm_ctrl],
                ]
            )
            why = self.limit_error(d) or obs["collision"]
            if obs["penetration_m"] > 0.002:
                why = "PenetrationLimit"
            if require_hold and (not obs["opposed"] or obs["table_N"] < 0.01):
                why = "LostSupportedClothContact"
            if why:
                return why, trace
        return None, trace


def wipe(model, data, output):
    """One stroke in the current world. Completion requires stable collection of every particle."""
    rig = CleaningScene(model)
    obs = rig.contact(data)
    inside = rig.collected(data)
    diagnostics = dict(
        time_s=float(data.time),
        contact=obs,
        debris_count=len(inside),
        inside_before=int(sum(inside)),
    )

    def result(ok, reason):
        return dict(ok=ok, reason_code=reason, diagnostics=diagnostics)

    if not obs["opposed"]:
        return result(False, "NoVerifiedClothGrasp")
    error = obs["collision"] or rig.limit_error(data)
    if error:
        return result(False, error)
    if not np.all(model.actuator_forcelimited[rig.hctrl]) or np.any(abs(model.actuator_forcerange[rig.hctrl]) > 4.000001):
        return result(False, "HandTorqueCapRequired")
    if obs["table_N"] < 0.01:
        return result(False, "ClothTableContactRequired")
    initial = data.flexvert_xpos[rig.vertices].mean(axis=0)
    if not np.all(inside):
        remaining = np.asarray(rig.debris)[~inside]
        points = data.geom_xpos[remaining]
        nearest = np.argmin(np.linalg.norm(points[:, :2] - initial[:2], axis=1))
        towards = points[nearest, :2] - initial[:2]
        if np.linalg.norm(towards) < 0.015:
            towards = data.site_xpos[rig.mouth, :2] - initial[:2]
        delta = np.r_[
            towards * min(1.0, 0.045 / max(np.linalg.norm(towards), 1e-9)), 0.0
        ]
        try:
            path = rig.path(data, [t * delta for t in np.linspace(0.2, 1, 5)])
        except ValueError as e:
            return result(False, str(e))
        problem, rows = rig.step(data, path, True)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / f"wipe-{data.time:.6f}.npz", samples=np.asarray(rows)
        )
        diagnostics.update(
            stroke_steps=len(rows),
            selected=model.geom(int(remaining[nearest])).name,
            inside_after=int(rig.collected(data).sum()),
            end_time_s=float(data.time),
        )
        if problem:
            return result(False, problem)
    if not np.all(rig.collected(data)):
        return result(False, "CollectionIncomplete")
    for _ in range(int(np.ceil(0.3 / model.opt.timestep))):
        mj.mj_step(model, data)
        mj.mj_forward(model, data)
        error = rig.limit_error(data) or rig.contact(data)["collision"]
        if error or not np.all(rig.collected(data)) or not rig.debris_at_rest(data):
            return result(False, error or "CollectionUnstable")
    return result(True, "AllDebrisContained")
