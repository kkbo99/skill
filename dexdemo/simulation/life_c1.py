"""The life mission on the C1 MuJoCo timeline. Skills fail here until their physics passes."""
from copy import copy
from dataclasses import replace

import mujoco as mj
import numpy as np

from dexdemo.life import MOTIONS, LifeTools
from dexdemo.planning.wa37_grasp import checked_entry, index_data, wrist_inputs
from dexdemo.planning.wa37_pickplace import CompetitionRig, fits_inside, plan_grasp
from dexdemo.simulation.competition_c1 import C1ControlSession
from dexdemo.simulation.grasp_scene import APPROACH, LIFT
from dexdemo.simulation.grasp_validation import contact_sample
from dexdemo.simulation.mobile_base import MobileBase, robot_only
from dexdemo.simulation.wa37_c1_scene import competition_xml
from dexdemo.simulation.wa37_cleaning import CleaningScene
from dexdemo.simulation.wa37_session import outcome
from dexdemo.toolbox import LocalTool

# How far the fingers close before the approach. Opening fully can strike a neighbouring object.
PRESHAPES = (0.0, 0.2, 0.3, 0.4)


def palm_goals(rig, entry):
    """World palm poses a grasp needs in order: pregrasp, grasp and lift."""
    world = np.eye(4)
    world[:3, :3] = rig.data.xmat[rig.tool].reshape(3, 3)
    world[:3, 3] = rig.data.xpos[rig.tool]
    palm = world @ np.asarray(entry["T_object_palm"])
    outward = world[:3, :3] @ np.asarray(entry["retreat_object"])
    goals = []
    for offset in (APPROACH * outward, np.zeros(3), np.array([0.0, 0.0, LIFT])):
        goals.append(palm.copy())
        goals[-1][:3, 3] += offset
    return goals


class LifeC1(LifeTools, C1ControlSession):
    mode = "simulation"
    evidence_level = "simulation_physics"
    operations = moving_operations = MOTIONS
    mobile_base = True
    pace = 3.0        # the arm servo lags about 0.1 s, too much for the tracking gate at full speed

    def __init__(self, output):
        C1ControlSession.__init__(self, output)
        self.registry.register("HangCloth", LocalTool(self.hang_cloth, moves=True))
        self.registry.register("MoveBase", LocalTool(self.move_base, moves=True))
        self.base = MobileBase(self.model, self.data, robot_only(
            competition_xml(self.scene, self.rules["scene_sha256"], True)))
        self.parking, self.preshapes = {}, {}
        self.cleaning = CleaningScene(self.model)
        self.setup_mission()

    def dispatch_motion(self, req, spec, plugin):
        return C1ControlSession.dispatch(self, req, spec, plugin)

    def pick_object(self, *, instance):
        """Pick one item with a wrist-validated grasp from the library, or verify a cloth pinch."""
        if instance == self.rules["cleaning_sequence"][0]["object"]:
            return super().pick_object(instance=instance)
        reason, item = self.grasp(instance)
        if reason:
            return outcome(reason)
        return super().pick_object(instance=instance, grasp_id=item["record"]["grasp_id"])

    def grasp(self, instance):
        """The next wrist-validated grasp for an item. It depends on the hand and object only."""
        try:
            entries = index_data()["entries"]
        except (KeyError, OSError):
            return "GraspLibraryUnavailable", None
        grasps = sorted(key for key, item in entries.items()
                        if item["record"]["asset_id"] == instance and item.get("validation"))
        if not grasps:
            return "NoValidatedGrasp", None
        return None, entries[grasps[self.failures[instance] % len(grasps)]]

    def preshape(self, instance, closure):
        """Keep the validated final grip but start from the hand opening that cleared the scene."""
        start = self.preshapes.get(instance, 0.0)
        if not start:
            return closure
        return replace(closure, times=(0.0, 1.0),
                       positions=(tuple(closure.at(start)), tuple(closure.positions[-1])))

    def plan_failure(self, pose, instance, rig, entry, closure):
        """Why a pick cannot be planned with the base at a pose, or None. Keeps the preshape that works."""
        trial = copy(rig)
        trial.data = copy(self.data)
        trial.data.qpos[self.base.q] = trial.data.ctrl[self.base.ctrl] = pose
        mj.mj_forward(self.model, trial.data)
        for start in PRESHAPES:
            self.preshapes[instance] = start
            diagnostic = dict(ik_seeds=0, pregrasp_ik=0)
            try:
                plan_grasp(trial, entry, self.preshape(instance, closure), diagnostic, "cpu",
                           pickup_only=True, pace=self.pace)
                return None
            except ValueError as exc:
                failed = diagnostic.get("rejections", [str(exc)])
        del self.preshapes[instance]
        return failed

    def assess_reach(self, instance):
        self.parking.pop(instance, None)
        if instance == self.rules["cleaning_sequence"][0]["object"]:
            return None, "ready"              # the cloth skill reports its own missing approach
        if self.held and self.held[0] == instance:
            return None, "ready"              # placement still plans from the current base
        reason, item = self.grasp(instance)
        if reason:
            return reason, None
        entry = item["record"]
        try:
            checked_entry(item)
            _, hand, _, closure, _ = wrist_inputs(entry)
            rig = CompetitionRig(entry["asset_ref"], self.rules["receiver_by_instance"][instance],
                                 hand, live=(self.model, self.data))
        except (KeyError, ValueError, OSError) as exc:
            return str(exc), None
        here = self.base.pose
        if self.plan_failure(here, instance, rig, entry, closure) is None:
            return None, "ready"
        poses = self.base.candidates(palm_goals(rig, entry))
        self.reach_report = dict(kinematic=len(poses), tried=[])
        for pose in poses[:6]:
            failed = self.plan_failure(pose, instance, rig, entry, closure)
            if failed is None:
                try:
                    self.parking[instance] = self.base.route(pose)
                    return None, "move"
                except ValueError as exc:
                    failed = str(exc)
            self.reach_report["tried"].append([pose.tolist(), failed])
        return "Unreachable" if not poses else "NoFeasibleBasePose", None

    def move_base(self, *, instance):
        """Drive the base to where the next pick or place of an item is within reach."""
        route = self.parking.pop(instance, None)
        if route is None or self.reach.get(instance) != "move":
            return outcome("ReachCheckRequired")
        carried = self.held[2].object_geoms if self.held else frozenset()
        reason, stats = self.base.drive(route, carried)
        if reason == "UnstableSimulation":
            self.world.holding = "unknown"
        return outcome(reason, base_pose=self.base.pose.tolist(), **stats)

    def physical_goal(self, name, args, prior_hold):
        if name != "MoveBase":
            return super().physical_goal(name, args, prior_hold)
        if np.max(abs(self.data.qvel[self.base.dofs])) > 0.01:
            return False
        if not self.held:
            return True
        digits, support, *_ = contact_sample(self.held[2], 0)
        if digits >= 2 and support <= 0.0001:
            return True
        self.world.holding = "unknown"        # the item was lost on the way
        return False

    def hang_cloth(self):
        """Hang the held cloth on its rack. The physical skill does not exist yet."""
        return outcome("SkillNotImplemented")

    def begin_mission(self, goals=None):
        super().begin_mission(goals)
        self.parking.clear()
        self.preshapes.clear()

    def touched(self, d):
        """Items and cloth in contact with any part of the robot, whatever the skills believe."""
        m, names = self.model, set()
        cloth = self.rules["cleaning_sequence"][0]["object"]
        flex = mj.mj_name2id(m, mj.mjtObj.mjOBJ_FLEX, cloth)
        for c in d.contact:
            geoms = set(map(int, c.geom))
            if geoms & self.base.geoms:
                names.update(m.body(m.geom_bodyid[g]).name for g in geoms - {-1})
                if flex in c.flex:
                    names.add(cloth)
        return sorted(names & {cloth, *self.rules["receiver_by_instance"]})

    def unstored(self, d, instance, receiver, touched):
        """Why an item does not count as stored, or None. Being inside the receiver is not enough."""
        m, body = self.model, self.model.body(instance)
        geoms = set(np.flatnonzero((m.geom_bodyid == body.id) & (m.geom_contype != 0)))
        if instance in touched:
            return "TouchedByRobot"
        if not fits_inside(m, d, m.site(receiver + "_interior").id, geoms):
            return "OutsideReceiver"
        floor, support, wrench = m.geom(receiver + "_floor").id, 0.0, np.zeros(6)
        for i, c in enumerate(d.contact):
            if floor in c.geom and geoms.intersection(map(int, c.geom)):
                mj.mj_contactForce(m, d, i, wrench)
                support += wrench[0]
        if support < 0.01:
            return "Unsupported"
        start = m.body_dofadr[body.id]
        if np.linalg.norm(d.qvel[start : start + 6]) > 0.01:
            return "Moving"
        return None

    def measure(self):
        m, d = self.model, copy(self.data)
        mj.mj_forward(m, d)                   # on a copy, so measuring never changes the timeline
        touched = self.touched(d)
        goals = self.rules["receiver_by_instance"]
        why = {name: self.unstored(d, name, goal, touched) for name, goal in goals.items()}
        at = {name: goal if why[name] is None else "hand" if name in touched else "table"
              for name, goal in goals.items()}
        why = {name: reason for name, reason in why.items() if reason}
        why["cloth_hung"] = "NotMeasurable"   # no detector yet, so never reported as done or failed
        if touched:
            why["hand_empty"] = "Touching " + ", ".join(touched)
        lids = {}
        for receiver, name in self.rules["bin_lid_joints"].items():
            joint = m.joint(name)
            lids[receiver] = bool(receiver in self.verified_open and
                                  joint.range[1] - d.qpos[joint.qposadr[0]] <= np.deg2rad(5))
        return dict(at=at, lids=lids, cloth_hung=None, hand=touched, why=why,
                    clean=bool(self.cleaning.collected(d).all() and self.cleaning.debris_at_rest(d)))
