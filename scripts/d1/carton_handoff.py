"""Left D1 picks the milk carton, sets it mid-table, right D1 picks it and puts it in its bin.

Simulation only. The bin lid starts open, and poses are simulator truth unless an error is given.
Every stage runs the existing contact, slip, collision and release gates; the open-hand run must fail.
"""
from types import SimpleNamespace
import argparse
from copy import copy
from dataclasses import replace
from itertools import product
import json
import pickle
from pathlib import Path
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.arm_grasp import TimedPath, find_path, time_path
from dexdemo.planning.arm_ik import ArmIK
from dexdemo.planning.wa37_c1_tasks import competition_tasks
from dexdemo.planning.wa37_grasp import index_data, wrist_inputs
from dexdemo.planning.wa37_pickplace import plan_grasp
from dexdemo.planning.wa37_landing import receiver_envelope
from dexdemo.simulation.d1_dual import D1Rig, dual_model, home, mirrored, turned
from dexdemo.simulation.grasp_validation import bottom_height
from dexdemo.simulation.wa37_arm_execution import trial

CARTON = "milk_carton_1"
GRASP = "o6_task_settled/6bc379728ec7aff70bd34608"
AXIS_XY = (-0.0024, 0.0)
PRESHAPES = (0.0, 0.25, 0.5)
PACE = 3.0


def matrix(d, body):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = d.xmat[body].reshape(3, 3), d.xpos[body]
    return pose


def settled(path, seconds=.5):
    """Hold the last command until the arm's following lag has died out."""
    return TimedPath(np.vstack([path.positions, path.positions[-1]]), np.r_[path.times, path.times[-1] + seconds])


class Handoff:
    def __init__(self, left_xy, right_xy, output, bins_dx=0.0, squeeze=0.0, spot=None, aim=(0., 0.), error=None):
        self.error = error
        self.squeeze, self.spot, self.aim = squeeze, spot, aim
        self.output = output
        output.mkdir(parents=True, exist_ok=True)
        self.entry = index_data()["entries"][GRASP]["record"]
        _, self.hand, _, self.closure, _ = wrist_inputs(self.entry)
        self.rules = competition_tasks()
        self.bin = self.rules["receiver_by_instance"][CARTON]
        self.lid = self.rules["bin_lid_joints"][self.bin]
        m = self.model = dual_model(left_xy, right_xy)
        for name in ("dry_waste_bin", "wet_waste_bin"):
            m.body_pos[m.body(name).id, 0] += bins_dx
        d = self.data = home(m)
        d.qpos[m.joint(self.lid).qposadr[0]] = m.joint(self.lid).range[1]
        mj.mj_forward(m, d)
        for _ in range(500):
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        self.log = dict(left_xy_m=left_xy, right_xy_m=right_xy, bins_dx_m=bins_dx, squeeze_rad=squeeze, spot=spot, aim_m=list(aim), perception_error=error, bin=self.bin, stages=[])

    def rig(self, side, receiver, data=None):
        return D1Rig(self.model, data if data is not None else self.data, side, self.hand, CARTON,
                     self.entry["asset_ref"]["contact_geoms"], receiver)

    def grasps(self, side):
        entry = self.entry if side == "right" else mirrored(self.entry)
        return [turned(entry, AXIS_XY, angle, rise) for rise in (0.0, .01) for angle in (0, 180, 90, 270)]

    def plan_pick(self, side, receiver, data=None):
        failures = []
        for number, entry in enumerate(self.grasps(side)):
            for start in PRESHAPES:
                closure = self.closure if not start else replace(
                    self.closure, times=(0.0, 1.0),
                    positions=(tuple(self.closure.at(start)), tuple(self.closure.positions[-1])))
                rig, diagnostic = self.rig(side, receiver, data), dict(ik_seeds=0, pregrasp_ik=0)
                try:
                    plan = plan_grasp(rig, entry, closure, diagnostic, "cpu", pickup_only=True, pace=PACE)
                    self.variant = dict(turn_deg=(0, 180, 90, 270)[number % 4], rise_m=(0.0, .01)[number // 4], preshape=start)
                    return rig, plan, failures
                except ValueError as exc:
                    failures.append([number, start, diagnostic.get("rejections", [str(exc)]),
                                     diagnostic.get("last_collision") or diagnostic.get("initial_contact")])
        return None, None, failures

    def believed(self, side):
        """The scene with the carton where perception puts it: one recorded pose error per pick."""
        if not self.error:
            return None
        seen, j = copy(self.data), self.rig("left", "tabletop").object_start
        row = self.error[side]
        seen.qpos[j:j + 3] += row["offset_m"]
        turn = Rotation.from_rotvec(row["rotation_deg"], degrees=True) * Rotation.from_quat(np.roll(seen.qpos[j + 3:j + 7], -1))
        seen.qpos[j + 3:j + 7] = np.roll(turn.as_quat(), 1)
        mj.mj_forward(self.model, seen)
        return seen

    def pick(self, side, receiver):
        rig, plan, failures = self.plan_pick(side, receiver, self.believed(side))
        rig.data = self.data
        stage = dict(stage=f"{side}_pick", variant=getattr(self, "variant", None))
        self.log["stages"].append(stage)
        if plan is None:
            stage.update(ok=False, reason="NoPlan", failures=failures)
            return None
        plan["approach"] = settled(plan["approach"])
        control = copy(rig)
        control.data = copy(self.data)
        negative = trial(control, plan, self.output, f"{side}-negative", False, segment="pick", continuation={})
        context = {}
        result = trial(rig, plan, self.output, f"{side}-pick", True, segment="pick", continuation=context)
        stage.update(ok=bool(result["success"] and negative["failure"] == "ContactTimeout"),
                     failure=result["failure"], phase=result["final_phase"], open_hand=negative["failure"])
        print(json.dumps(stage), flush=True)
        return (rig, plan, context) if stage["ok"] else None

    def transport(self, rig, plan, target, drop=False):
        """Lift, joint-space carry, straight descent and open-hand withdrawal, all collision-checked."""
        m, d = self.model, self.data
        clearance = plan["carry_clearance"]
        palm, carton = matrix(d, rig.palm), matrix(d, rig.tool)
        relative = np.linalg.solve(carton, palm)
        held = np.linalg.inv(relative)
        ik = ArmIK(m, rig.limits, rig.palm, qpos=rig.arm_q, dofs=rig.arm_dofs, state=d.qpos)
        scratch = mj.MjData(m)
        scratch.qpos[:] = d.qpos
        grip = d.qpos[rig.qadr].copy()
        j = rig.object_start

        def up(pose, height):
            pose = pose.copy()
            pose[2, 3] += height
            return pose

        def check(q, placed=None, touching=False):
            scratch.qpos[rig.arm_q] = q
            scratch.qpos[rig.qadr] = grip if placed is None else rig.hand.expand(plan["opening"])
            mj.mj_kinematics(m, scratch)
            pose = matrix(scratch, rig.palm) @ held if placed is None else placed
            scratch.qpos[j:j + 3] = pose[:3, 3]
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, pose[:3, :3].ravel())
            scratch.qpos[j + 3:j + 7] = quat
            mj.mj_kinematics(m, scratch)
            mj.mj_comPos(m, scratch)
            mj.mj_collision(m, scratch)
            if rig.blocked(scratch, allow_grasp=True):
                return False
            if placed is None and not touching:
                for c in scratch.contact:
                    pair = set(map(int, c.geom))
                    if pair & rig.object_geoms and not pair & rig.robot and c.dist < -1e-4:
                        return False
            return True

        def line(start_q, poses, name, **how):
            path = [start_q]
            for pose in poses:
                q = ik.solve(pose, path[-1])
                steps = max(2, int(np.ceil(np.max(abs(q - path[-1])) / .02)) + 1)
                if not all(check(v, **how) for v in np.linspace(path[-1], q, steps)[1:]):
                    raise ValueError("Collision:" + name)
                path.append(q)
            return path

        result = {}
        q0 = d.qpos[rig.arm_q].copy()
        for rise in (clearance, clearance / 2, .02):
            try:
                raised = line(q0, [up(palm, h) for h in np.linspace(0, rise, 8)[1:]], "clear_rim", touching=True)
                break
            except ValueError:
                continue
        else:
            raised = [q0, q0]
        goal = target @ relative
        if rig.table:       # opening the fingers pushes the carton; the target itself is unchanged
            goal[:2, 3] += self.aim
        errors = []
        solve = self.solver(rig, 16)
        seeds = [raised[-1], *np.random.default_rng(9).uniform(*rig.limits.T, (16, 6))]
        for seed in seeds:
            try:
                if drop:
                    above = ik.solve(goal, seed)
                    if not check(above):
                        raise ValueError("Collision:above")
                    carry = find_path(raised[-1], above, rig.limits, check, budget=400)
                    slow = rig.velocity * .95
                    return dict(clear_rim=time_path(raised, slow, minimum_total=.3), carry=settled(time_path(carry, slow, minimum_total=1.5)))
                above = ik.solve(up(goal, clearance), seed)
                down = line(above, [up(goal, h) for h in np.linspace(clearance, 0, 11)[1:]], "place", touching=True)
                away = line(down[-1], [up(goal, h) for h in np.linspace(0, .105, 8)[1:]], "withdraw", placed=target)
                carry = find_path(raised[-1], above, rig.limits, check, budget=400)
            except ValueError as exc:
                errors.append(str(exc))
                continue
            slow = rig.velocity * .95
            return dict(clear_rim=time_path(raised, slow, minimum_total=.3), carry=time_path(carry, slow, minimum_total=1.5),
                        place=settled(time_path(down, slow, minimum_total=1.5)), withdraw=time_path(away, slow, minimum_total=2.0))
        raise ValueError("|".join(sorted(set(errors))))

    def placements(self, rig, plan, goals, limit):
        """Collision-checked ways to set the held carton down at the given object poses."""
        d = self.data
        start, tried = matrix(d, rig.tool), 0
        relative = np.linalg.solve(start, matrix(d, rig.palm))
        solve = self.solver(rig)
        for target in goals:
            if solve(target @ relative) is None:
                continue
            tried += 1
            if tried > limit:
                return
            print("placement try", tried, target[:3, 3].round(3).tolist(), flush=True)
            option = dict(plan, held_start=True, palm_target=matrix(d, rig.palm), target_xyz=target[:3, 3],
                          transfer_xyz=target[:3, 3] - start[:3, 3],
                          transfer_rotation_vector=Rotation.from_matrix(target[:3, :3] @ start[:3, :3].T).as_rotvec())
            rig.target = target[:3, 3].copy()
            try:
                option.update(self.transport(rig, option, target))
            except ValueError as exc:
                self.rejections.append([target[:3, 3].round(3).tolist(), str(exc), getattr(rig, "last_collision", None)])
                print(self.rejections[-1], flush=True)
                continue
            yield target, option

    def resting(self, rig, rotation, x, y, floor):
        scratch = mj.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        j = rig.object_start
        scratch.qpos[j:j + 3] = x, y, floor
        scratch.qpos[j + 3:j + 7] = np.roll(rotation.as_quat(), 1)
        mj.mj_kinematics(self.model, scratch)
        pose = np.eye(4)
        pose[:3, :3] = rotation.as_matrix()
        pose[:3, 3] = x, y, floor + floor - bottom_height(copy_with(rig, scratch))
        return pose

    def solver(self, rig, restarts=8):
        ik = ArmIK(self.model, rig.limits, rig.palm, qpos=rig.arm_q, dofs=rig.arm_dofs, state=self.data.qpos)
        seeds = [self.data.qpos[rig.arm_q].copy(), *np.random.default_rng(4).uniform(*rig.limits.T, (restarts, 6))]
        shoulder = self.data.xpos[self.model.body(f"{rig.side}_link_1").id].copy()

        def solve(*poses):
            """Joint solutions for a chain of palm poses in one arm branch, or None."""
            if max(np.linalg.norm(p[:3, 3] - shoulder) for p in poses) > .66:
                return None
            for seed in seeds:
                try:
                    q = seed
                    for pose in poses:
                        q = ik.solve(pose, q)
                    return q
                except ValueError:
                    continue
            return None
        return solve

    def mid_goals(self, rig):
        yaw0 = Rotation.from_matrix(matrix(self.data, rig.tool)[:3, :3]).as_euler("ZYX")[0]
        relative = np.linalg.solve(matrix(self.data, rig.tool), matrix(self.data, rig.palm))
        left, right = self.solver(rig), self.solver(self.rig("right", "tabletop"))
        rise = np.eye(4)
        rise[2, 3] = .105
        found, left_ok = [], 0
        spots = [tuple(self.spot[:2])] if self.spot else sorted(product(np.arange(.54, .70, .02), np.arange(.10, .44, .04)),
                       key=lambda p: 3 * abs(p[0] - .6) + abs(p[1] - .36))
        for (x, y), yaw in product(spots, [self.spot[2]] if self.spot else np.arange(0, 360, 15)):
            pose = self.resting(rig, Rotation.from_euler("z", yaw0 + np.deg2rad(yaw)), x, y, 0.75)
            if left(pose @ relative, rise @ pose @ relative) is None:
                continue
            left_ok += 1
            for entry in self.grasps("right")[:4]:
                palm = pose @ np.asarray(entry["T_object_palm"])
                before = palm.copy()
                before[:3, 3] += .105 * pose[:3, :3] @ np.asarray(entry["retreat_object"])
                if right(palm, before) is not None:
                    found.append(pose)
                    print("common", np.round([x, y, yaw], 3).tolist(), flush=True)
                    break
            if len(found) >= 4:
                break
        self.log["mid"] = dict(left_ok=left_ok, both=len(found))
        print("left ok", left_ok, "both", len(found), flush=True)
        return found

    def go_home(self, rig):
        m, d = self.model, self.data
        goal = np.zeros(6)
        scratch = mj.MjData(m)
        scratch.qpos[:] = d.qpos

        def free(q):
            scratch.qpos[rig.arm_q] = q
            mj.mj_kinematics(m, scratch)
            mj.mj_comPos(m, scratch)
            mj.mj_collision(m, scratch)
            return not rig.blocked(scratch, allow_grasp=False)

        path = time_path(find_path(d.qpos[rig.arm_q].copy(), goal, rig.limits, free), rig.velocity, minimum_total=2.0)
        hit = False
        for i in range(int(path.duration / m.opt.timestep) + 500):
            d.ctrl[rig.arm_ctrl] = path.at(min(path.duration, (i + 1) * m.opt.timestep))
            mj.mj_step(m, d)
            hit = hit or rig.blocked(d, allow_grasp=False, dynamic=True)
        mj.mj_forward(m, d)
        self.log["stages"].append(dict(stage=f"{rig.side}_home", ok=not hit, collision=getattr(rig, "last_collision", None) if hit else None))
        return not hit

    def right_can_pick(self, pose, left):
        data = copy(self.data)
        data.qpos[left.object_start:left.object_start + 3] = pose[:3, 3]
        data.qpos[left.object_start + 3:left.object_start + 7] = np.roll(Rotation.from_matrix(pose[:3, :3]).as_quat(), 1)
        data.qpos[left.arm_q] = 0
        data.qpos[left.qadr] = 0
        data.qvel[:] = 0
        mj.mj_forward(self.model, data)
        return self.plan_pick("right", "tabletop", data)

    def tighten(self, rig, plan, seconds=.3):
        """Squeeze a little more before carrying; the drive torque limit still applies."""
        m, d = self.model, rig.data
        start = d.ctrl[rig.drives].copy()
        goal = np.clip(start + self.squeeze * np.sign(np.asarray(plan["grip"]) - plan["opening"]),
                       *m.actuator_ctrlrange[rig.drives].T)
        steps = int(seconds / m.opt.timestep)
        for i in range(steps):
            d.ctrl[rig.drives] = start + (goal - start) * (i + 1) / steps
            mj.mj_step(m, d)
        mj.mj_forward(m, d)

    def place(self, rig, plan, context, target, option, name):
        rig.target = target[:3, 3].copy()
        closure, before = plan["finger_closure"], self.data.ctrl[rig.drives].copy()
        self.tighten(rig, plan)
        extra = self.data.ctrl[rig.drives] - before
        # release must start from the squeezed command, or the fingers jump
        option = dict(option, finger_closure=SimpleNamespace(at=lambda s: closure.at(s) + extra * s))
        result = trial(rig, option, self.output, name, True, segment="place", continuation=context)
        stage = dict(stage=name, ok=result["success"], failure=result["failure"], phase=result["final_phase"],
                     target=target[:3, 3].round(3).tolist(), error_mm=round(float(np.linalg.norm(self.data.xpos[rig.tool] - target[:3, 3]) * 1000), 2))
        self.log["stages"].append(stage)
        print(json.dumps(stage), flush=True)
        return result["success"]

    def drop_goals(self, rig):
        """Carton poses above the bin mouth, lowest first: the mouth is too small for hand and carton together."""
        x, y = self.data.site_xpos[rig.interior, :2]
        rim = self.data.site_xpos[rig.interior, 2] + self.model.site_size[rig.interior, 2]
        now = Rotation.from_matrix(matrix(self.data, rig.tool)[:3, :3])
        relative = np.linalg.solve(matrix(self.data, rig.tool), matrix(self.data, rig.palm))
        solve, tilts = self.solver(rig), [(0, 0), (20, 0), (-20, 0), (0, 20), (0, -20), (40, 0), (-40, 0), (0, 40), (0, -40)]
        for above, (a, b), yaw in product((.03, .06, .09, .12), tilts, range(0, 360, 15)):
            rotation = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("xy", (a, b), degrees=True) * now
            pose = self.resting(rig, rotation, x, y, rim + above)
            if solve(pose @ relative) is not None:
                yield above, pose

    def plan_drop(self, rig, plan, limit=40):
        for n, (above, pose) in enumerate(self.drop_goals(rig)):
            if n >= limit * 4:
                return None
            try:
                paths = self.transport(rig, plan, pose, drop=True)
                print("drop plan", n, above, pose[:3, 3].round(3).tolist(), flush=True)
                return above, pose, paths
            except ValueError as exc:
                self.rejections.append([above, pose[:3, 3].round(3).tolist(), str(exc), getattr(rig, "last_collision", None)])
        return None

    def drop(self, rig, plan, paths, name, *, release=True, until=1.0):
        """Carry the carton over the bin, let go and judge where it comes to rest."""
        m, d = self.model, rig.data
        closure, before = plan["finger_closure"], d.ctrl[rig.drives].copy()
        self.tighten(rig, plan)
        squeezed = d.ctrl[rig.drives] - before
        reference, rows, failure, phase = None, [], None, None
        steps = [("clear_rim", paths["clear_rim"], 1.0), ("carry", paths["carry"], until), ("release", None, .62), ("rest", None, 1.5)]
        for phase, path, amount in steps:
            count = int((path.duration * amount if path else amount) / m.opt.timestep)
            for i in range(count):
                if path:
                    d.ctrl[rig.arm_ctrl] = path.at((i + 1) * m.opt.timestep)
                elif phase == "release" and release:
                    s = max(0., 1. - (i + 1) / count)
                    d.ctrl[rig.drives] = closure.at(s) + squeezed * s
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
                relative = np.linalg.solve(matrix(d, rig.palm), matrix(d, rig.tool))
                reference = relative if reference is None else reference
                slip = np.linalg.norm(relative[:3, 3] - reference[:3, 3])
                twist = Rotation.from_matrix(relative[:3, :3].T @ reference[:3, :3]).magnitude()
                if rig.blocked(d, allow_grasp=True, dynamic=True):
                    failure = "Collision"
                elif d.warning.number.any() or not np.isfinite(d.qpos).all():
                    failure = "UnstableSimulation"
                elif np.any(abs(d.qvel[rig.arm_dofs]) > rig.hardware_velocity):
                    failure = "ArmLimit"
                elif path and (slip > .005 or twist > np.deg2rad(15)):
                    failure = "ContactOrSlip"
                if i % 10 == 0 or failure:
                    rows.append((phase, d.time, d.qpos.copy(), d.ctrl.copy(), d.xpos[rig.tool].copy(), slip))
                if failure:
                    break
            if failure:
                break
        others = {int(g) for c in d.contact if rig.object_geoms & set(map(int, c.geom)) for g in c.geom} - rig.object_geoms
        held = bool(others & rig.robot)
        touching = {m.geom(g).name or m.body(m.geom_bodyid[g]).name if g >= 0 else "flex" for g in others}
        speed = float(np.linalg.norm(d.qvel[rig.object_dofs]))
        # leaning on a wall penetrates it slightly, so the walls get the 2 mm the floor check already has
        low, high = receiver_envelope(m, d, rig.interior, rig.object_geoms)
        half = m.site_size[rig.interior]
        inside = bool(np.all(low >= -half - .002) and np.all(high <= half + [.002, .002, 1e-6]))
        if not failure and not (inside and speed <= .01 and not held):
            failure = "NotRestingInBin"
        np.savez_compressed(self.output / f"{name}.npz", phase=[r[0] for r in rows], time_s=[r[1] for r in rows],
                            qpos=[r[2] for r in rows], ctrl=[r[3] for r in rows], object_xyz=[r[4] for r in rows], slip_m=[r[5] for r in rows])
        stage = dict(stage=name, ok=failure is None, failure=failure, phase=phase, inside=inside, speed=round(speed, 4), held=held,
                     carton=d.xpos[rig.tool].round(3).tolist(), touching=sorted(touching))
        self.log["stages"].append(stage)
        print(json.dumps(stage), flush=True)
        return failure is None

    def run(self):
        try:
            return self._run()
        finally:
            (self.output / "log.json").write_text(json.dumps(self.log, indent=1, default=str))

    def _run(self):
        self.rejections = []
        held = self.pick("left", "tabletop")
        if not held:
            return "left_pick"
        rig, plan, context = held
        plan["carry_clearance"] = 0.10
        goals = self.mid_goals(rig)
        print("mid candidates", len(goals), flush=True)
        for target, option in self.placements(rig, plan, goals, 40):
            _, ahead, why = self.right_can_pick(target, rig)
            if ahead is not None:
                break
            self.rejections.append([target[:3, 3].round(3).tolist(), "right_cannot_pick", why])
            print("right cannot pick", why[0][2], flush=True)
        else:
            self.log["mid_rejections"] = self.rejections
            return "no_common_spot"
        if not self.place(rig, plan, context, target, option, "left_place"):
            return "left_place"
        if not self.go_home(rig):
            return "left_home"
        held = self.pick("right", "tabletop")
        if not held:
            return "right_pick"
        _, plan, context = held
        rig = self.rig("right", self.bin)
        plan["carry_clearance"] = .10
        state = {k: getattr(self.data, k).copy() for k in ("qpos", "qvel", "ctrl", "qacc_warmstart")}
        (self.output / "picked.pkl").write_bytes(pickle.dumps(dict(state=state, time=self.data.time, plan=plan, log=self.log)))
        return self.finish(rig, plan)

    def finish(self, rig, plan):
        self.rejections = []
        found = self.plan_drop(rig, plan)
        self.log["bin_rejections"] = self.rejections
        if found is None:
            return "no_drop_plan"
        above, pose, paths = found
        self.log["drop"] = dict(above_rim_m=above, carton=pose.tolist())
        for name, change in (("control_never_release", dict(release=False)), ("control_release_early", dict(until=.15))):
            self.drop(copy_with(rig, copy(self.data)), plan, paths, name, **change)
        return "complete" if self.drop(rig, plan, paths, "right_bin") else "right_bin"

    def resume(self, file):
        saved = pickle.loads(file.read_bytes())
        for key, value in saved["state"].items():
            getattr(self.data, key)[:] = value
        self.data.time = saved["time"]
        mj.mj_forward(self.model, self.data)
        self.log.update(saved["log"])
        try:
            return self.finish(self.rig("right", self.bin), saved["plan"])
        finally:
            (self.output / "log.json").write_text(json.dumps(self.log, indent=1, default=str))


def copy_with(rig, data):
    other = copy(rig)
    other.data = data
    return other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--left", type=float, nargs=2, default=[0., .25])
    parser.add_argument("--right", type=float, nargs=2, default=[1.2, .25])
    parser.add_argument("--bins-dx", type=float, default=0., help="shift both bins along x")
    parser.add_argument("--squeeze", type=float, default=0., help="extra finger command before carrying, rad")
    parser.add_argument("--spot", type=float, nargs=3, help="x, y, yaw of the mid-table spot")
    parser.add_argument("--aim", type=float, nargs=2, default=[0., 0.], help="hand offset that cancels the release push, m")
    parser.add_argument("--resume", type=Path, help="picked.pkl of an earlier run")
    parser.add_argument("--errors", type=Path, help="recorded perception errors")
    parser.add_argument("--error-rows", type=int, nargs=2, default=(0, 1), help="rows for the left and right pick")
    args = parser.parse_args()
    rows = json.loads(args.errors.read_text()) if args.errors else None
    error = {side: rows[i] for side, i in zip(("left", "right"), args.error_rows)} if rows else None
    started = time.monotonic()
    job = Handoff(tuple(args.left), tuple(args.right), args.output, args.bins_dx, args.squeeze, args.spot, args.aim, error)
    print("RESULT", job.resume(args.resume) if args.resume else job.run(), round(time.monotonic() - started, 1), flush=True)
    for stage in job.log["stages"]:
        print(json.dumps(stage, default=str)[:1500])
    for key in ("mid_rejections", "bin_rejections"):
        for row in job.log.get(key, [])[:12]:
            print(key, json.dumps(row, default=str)[:400])


if __name__ == "__main__":
    main()
