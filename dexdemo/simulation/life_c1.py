"""The life mission on the C1 MuJoCo timeline. Skills fail here until their physics passes."""
from collections import Counter
from copy import copy
from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.adapters.mujoco import MuJoCoAdapter, SimulationConfig, simulation_gateway
from dexdemo.life import MOTIONS, LifeTools
from dexdemo.manipulation import Manipulator
from dexdemo.planning.wa37_grasp import checked_entry, index_data, wrist_inputs
from dexdemo.planning.wa37_pickplace import CompetitionRig, fits_inside, plan_grasp
from dexdemo.simulation.arm_o6 import URDF
from dexdemo.simulation.competition_c1 import C1ControlSession
from dexdemo.simulation.grasp_scene import APPROACH, LIFT
from dexdemo.simulation.grasp_validation import contact_sample
from dexdemo.simulation.mobile_base import AXES, MobileBase, receiver_entries, robot_only
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.wa37_arm_execution import Recorder, assess_pick, hand_object_gap
from dexdemo.simulation.wa37_c1_scene import competition_xml
from dexdemo.simulation.wa37_cleaning import CleaningScene
from dexdemo.simulation.wa37_session import outcome
from dexdemo.toolbox import LocalTool

HAND_SPEED = 2.0                 # rad/s, assumed until the real hand is measured
MIN_GRASP_EFFORT = 0.02          # N·m, simulated drives: at least 0.04 when holding, 0.002 when empty
URDF_SPEED = [float(j.find("limit").get("velocity")) for j in ET.parse(URDF).findall("joint")]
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
        self.parking, self.preshapes, self.selected, self.landing = {}, {}, {}, {}
        self.rejected = Counter()
        self.belief = {}
        self.adapter, self.manipulator = self.robot(self.data)
        self.cleaning = CleaningScene(self.model)
        self.setup_mission()

    def robot(self, data):
        """The simulated robot behind the same adapter, gateway and limits a real one would use."""
        m, sdk = self.model, O6Grasp()
        arm = {f"right_j{i}": f"right_j{i}" for i in range(1, 8)}
        hand = {n: "right_" + n.removeprefix("rh_") for n in sdk.names}
        base = {n: n for n in AXES}
        limits = {n: (*map(float, m.joint(n).range), float(v), 1e6)
                  for n, v in zip(arm, np.minimum(URDF_SPEED, 0.65))}
        limits.update({n: (*map(float, b), HAND_SPEED, 4.000001) for n, b in zip(sdk.names, sdk.bounds)})
        limits.update({n: (*map(float, m.joint(n).range), float(v), 1e6)
                       for n, v in zip(AXES, self.base.speed)})
        config = SimulationConfig({
            "arm": {"joints": list(arm), "position_tolerance": 0.02},
            "base": {"joints": list(base), "position_tolerance": 0.005},
            "hand": {"dof": 6, "position_tolerance": 0.1, "joints": list(hand), "actuated_joints": list(hand),
                     "grasp_sensing": {"thumb": [sdk.names[0]], "fingers": list(sdk.names[2:]),
                                       "min_effort": MIN_GRASP_EFFORT}},
            "limits": {"joints": {n: dict(zip(("lower", "upper", "velocity", "effort"), v))
                                  for n, v in limits.items()},
                       "workspace": {"min": [-1.0, -1.0, 0.75], "max": [2.2, 1.7, 2.0]},
                       "tcp_speed": 0.6},
            "safety": {"state_max_age_s": 0.3, "tool_slip_samples": 50,
                       "verified_skills": ["life_pick", "life_base"]}})
        adapter = MuJoCoAdapter(m, data, {"arm": arm, "hand": hand, "base": base}, "right_hand_base_link")
        return adapter, Manipulator(simulation_gateway(adapter, config), config)

    @staticmethod
    def watched(adapter, observer, action):
        adapter.observers = [observer]
        try:
            return action()
        finally:
            adapter.observers = []

    def place_object(self, **args):
        result = super().place_object(**args)
        if result["ok"]:                      # the hand let go on purpose
            self.manipulator.gw.tool_expected = False
        return result

    def execute_pick(self, rig, plan, name, close, context):
        """Pick through the shared control interface, then judge it by simulation truth."""
        live = rig.data is self.data
        adapter, manipulator = (self.adapter, self.manipulator) if live else self.robot(rig.data)
        recorder, gap = Recorder(rig), hand_object_gap(rig)
        up, palm = np.array([0.0, 0.0, LIFT]), plan["palm_target"][:3, 3]
        plan = dict(plan, tcp_targets={"transit": tuple(palm + APPROACH * plan["approach_outward"]),
                                       "approach": tuple(palm), "lift": tuple(palm + up)})
        recorder.sample("settle")
        feedback = self.watched(adapter, lambda: recorder.sample(manipulator.phase) and None,
                                 lambda: manipulator.pick(plan, close=close))
        path = self.attempt / f"{name}-{'closed' if close else 'open'}.npz"
        result, reference, bottom = assess_pick(rig, recorder, plan, gap, path)
        if not feedback["ok"] and (result["success"] or result["failure"] == "Incomplete"):
            result.update(success=False, failure=feedback["reason"])
        if result["success"]:
            context.update(reference=reference, initial_bottom=bottom)
        return dict(result, closed=close, feedback=feedback)

    def true_pose(self, instance):
        body, pose = self.model.body(instance).id, np.eye(4)
        pose[:3, :3], pose[:3, 3] = self.data.xmat[body].reshape(3, 3), self.data.xpos[body]
        return pose

    def perceive(self):
        """World poses of the items that can be located now. Perception replaces this simulated truth."""
        return {name: self.true_pose(name) for name in self.rules["receiver_by_instance"]}

    def look(self):
        """Refresh what the robot believes. Returns why that is not enough to plan with, or None."""
        self.belief.update(self.perceive())
        if self.held:
            self.belief.pop(self.held[0], None)
        missing = [n for n in self.rules["receiver_by_instance"]
                   if n not in self.belief and not (self.held and self.held[0] == n)]
        return "ObjectNotLocated " + ", ".join(missing) if missing else None

    def estimated(self):
        """The scene as the robot believes it: measured joints, looked-up items, and the held item where
        its grasp puts it. The furniture, lids and cloth are still simulation truth."""
        d, poses = copy(self.data), dict(self.belief)
        if self.held:
            instance, _, rig, _, context = self.held
            palm = np.eye(4)
            palm[:3, :3], palm[:3, 3] = d.xmat[rig.palm].reshape(3, 3), d.xpos[rig.palm]
            poses[instance] = palm @ np.linalg.inv(context["T_object_palm"])
        for name, pose in poses.items():
            q = self.model.jnt_qposadr[self.model.body_jntadr[self.model.body(name).id]]
            d.qpos[q:q + 3] = pose[:3, 3]
            mj.mju_mat2Quat(d.qpos[q + 3:q + 7], pose[:3, :3].ravel())
        mj.mj_forward(self.model, d)
        return d

    def planning_base(self, data):
        """The base planner working on the believed scene instead of the true one."""
        base = copy(self.base)
        base.data = data
        return base

    def dispatch_motion(self, req, spec, plugin):
        return C1ControlSession.dispatch(self, req, spec, plugin)

    def pick_object(self, *, instance):
        """Pick one item with a wrist-validated grasp from the library, or verify a cloth pinch."""
        if instance == self.rules["cleaning_sequence"][0]["object"]:
            return super().pick_object(instance=instance)
        reason, grasps = self.grasps(instance)
        reason = reason or self.look()
        if reason:
            return outcome(reason)
        grasp_id = self.selected.pop(instance, grasps[0]["record"]["grasp_id"])
        result = super().pick_object(instance=instance, grasp_id=grasp_id)
        if not result["ok"]:
            self.rejected[grasp_id] += 1
        return result

    def grasps(self, instance):
        """Wrist-validated grasps for an item, the least often failed first. They know no arm."""
        try:
            entries = index_data()["entries"]
        except (KeyError, OSError):
            return "GraspLibraryUnavailable", None
        grasps = sorted(key for key, item in entries.items()
                        if item["record"]["asset_id"] == instance and item.get("validation"))
        if not grasps:
            return "NoValidatedGrasp", None
        return None, [entries[key] for key in sorted(grasps, key=lambda key: self.rejected[key])]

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
        trial.data = copy(rig.data)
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
        # Where the hand itself strikes the scene, another base pose cannot help this grasp.
        return dict(reasons=failed, hand=getattr(trial, "hand_collision", False),
                    pair=getattr(trial, "last_collision", None))

    def assess_reach(self, instance):
        self.parking.pop(instance, None)
        if instance == self.rules["cleaning_sequence"][0]["object"]:
            return None, "ready"              # the cloth skill reports its own missing approach
        if self.held and self.held[0] == instance:
            return self.assess_placement(instance)
        reason, grasps = self.grasps(instance)
        reason = reason or self.look()
        if reason:
            return reason, None
        self.reach_report = dict(tried=[])
        believed = self.estimated()
        base = self.planning_base(believed)
        usable, reachable = [], False
        for item in grasps:
            entry = item["record"]
            try:
                checked_entry(item)
                _, hand, _, closure, _ = wrist_inputs(entry)
                rig = CompetitionRig(entry["asset_ref"], self.rules["receiver_by_instance"][instance],
                                     hand, live=(self.model, believed))
            except (KeyError, ValueError, OSError) as exc:
                reason = str(exc)
                continue
            usable.append((entry, closure, rig))
        if not usable:
            return reason, None
        # No drive at all beats any drive, so every grasp is tried from here first.
        for entry, closure, rig in usable:
            if self.plan_failure(base.pose, instance, rig, entry, closure) is None:
                self.selected[instance] = entry["grasp_id"]
                return None, "ready"
        for entry, closure, rig in usable:
            poses = base.candidates(palm_goals(rig, entry))
            reachable |= bool(poses)
            for pose in poses[:6]:
                failed = self.plan_failure(pose, instance, rig, entry, closure)
                if failed is None:
                    try:
                        self.parking[instance] = base.route(pose)
                        self.selected[instance] = entry["grasp_id"]
                        return None, "move"
                    except ValueError as exc:
                        failed = dict(reasons=[str(exc)], hand=False)
                self.reach_report["tried"].append([entry["grasp_id"], pose.tolist(), failed])
                if failed["hand"]:
                    break
        return "NoFeasibleBasePose" if reachable else "Unreachable", None

    def landings(self, instance):
        return self.landing.get(instance)

    def assess_placement(self, instance):
        """Whether the held item can be put down from here, or where the base must carry it first."""
        reason = self.look()
        if reason:
            return reason, None
        _, receiver, held, pickup, context = self.held
        d = self.estimated()
        base, rig = self.planning_base(d), copy(held)
        rig.data = d
        closure = pickup["finger_closure"]
        entries = receiver_entries(self.model, d, base, rig,
                                   pickup["carry_clearance"], closure)
        self.reach_report = dict(entries=len(entries), tried=[])
        if not entries:
            return "HandDoesNotFitReceiver", None

        def failure(pose, entry):
            test = copy(rig)
            test.data = copy(d)
            base.place(test.data, pose, rig)
            test.data.ctrl[self.base.ctrl] = pose
            mj.mj_forward(self.model, test.data)
            xyz, rotation, release = entry
            grip = replace(closure, times=(0.0, 1.0),
                           positions=(tuple(closure.at(release)), tuple(closure.positions[-1])))
            plan = dict(pickup, finger_closure=grip, opening=np.asarray(grip.positions[0]))
            diag = dict(rejections=[])
            if self.plan_placement(test, plan, [(xyz, rotation)], diag) is None:
                return diag["rejections"]
            self.landing[instance] = [(xyz, rotation)]
            self.held = (instance, receiver, held, plan, context)

        here = base.pose
        for entry in entries[:4]:
            if failure(here, entry) is None:
                return None, "ready"
        now = d.xmat[rig.tool].reshape(3, 3)
        palm_now = d.xmat[rig.palm].reshape(3, 3)
        options = []
        for entry in entries:
            xyz, rotation, _ = entry
            turn = rotation @ now.T
            palm = np.eye(4)
            palm[:3, :3] = turn @ palm_now
            palm[:3, 3] = xyz + turn @ (d.xpos[rig.palm] - d.xpos[rig.tool])
            high = palm.copy()
            high[2, 3] += pickup["carry_clearance"]
            poses = base.candidates([high, palm], samples=250, carried=rig)
            options += [(entry, pose) for pose in poses[:3]]
        options.sort(key=lambda o: np.abs(o[1] - here) @ [1.0, 1.0, 0.3])
        self.reach_report["kinematic"] = len(options)
        for entry, pose in options[:15]:
            failed = failure(pose, entry)
            if failed is None:
                try:
                    self.parking[instance] = base.route(pose, rig)
                    return None, "move"
                except ValueError as exc:
                    failed = [str(exc)]
            self.reach_report["tried"].append([pose.tolist(), failed])
        return "NoFeasibleBasePose" if options else "Unreachable", None

    def move_base(self, *, instance):
        """Drive the base to where the next pick or place of an item is within reach."""
        route = self.parking.pop(instance, None)
        if route is None or self.reach.get(instance) != "move":
            return outcome("ReachCheckRequired")
        carried = self.held[2].object_geoms if self.held else frozenset()

        def collided():
            pair = self.base.collision(self.data, carried)
            return f"BaseCollision {pair}" if pair else None

        result = self.watched(self.adapter, collided,
                               lambda: self.manipulator.drive(self.base.timed(route)))
        if "UnstableSimulation" in (result["reason"] or ""):
            self.world.holding = "unknown"
        error = float(np.max(abs(self.base.pose - route[-1])))
        return outcome(result["reason"], base_pose=self.base.pose.tolist(), final_error=error, **{
            k: result[k] for k in ("phase", "stopped")})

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
        self.belief.clear()
        for plans in (self.parking, self.preshapes, self.selected, self.landing, self.rejected):
            plans.clear()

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
