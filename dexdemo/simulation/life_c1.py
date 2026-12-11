"""The life mission on the C1 MuJoCo timeline. Skills fail here until their physics passes."""
from collections import Counter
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
from dexdemo.simulation.mobile_base import MobileBase, receiver_entries, robot_only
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
        self.cleaning = CleaningScene(self.model)
        self.setup_mission()

    def dispatch_motion(self, req, spec, plugin):
        return C1ControlSession.dispatch(self, req, spec, plugin)

    def pick_object(self, *, instance):
        """Pick one item with a wrist-validated grasp from the library, or verify a cloth pinch."""
        if instance == self.rules["cleaning_sequence"][0]["object"]:
            return super().pick_object(instance=instance)
        reason, grasps = self.grasps(instance)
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
        if reason:
            return reason, None
        self.reach_report = dict(tried=[])
        usable, reachable = [], False
        for item in grasps:
            entry = item["record"]
            try:
                checked_entry(item)
                _, hand, _, closure, _ = wrist_inputs(entry)
                rig = CompetitionRig(entry["asset_ref"], self.rules["receiver_by_instance"][instance],
                                     hand, live=(self.model, self.data))
            except (KeyError, ValueError, OSError) as exc:
                reason = str(exc)
                continue
            usable.append((entry, closure, rig))
        if not usable:
            return reason, None
        # No drive at all beats any drive, so every grasp is tried from here first.
        for entry, closure, rig in usable:
            if self.plan_failure(self.base.pose, instance, rig, entry, closure) is None:
                self.selected[instance] = entry["grasp_id"]
                return None, "ready"
        for entry, closure, rig in usable:
            poses = self.base.candidates(palm_goals(rig, entry))
            reachable |= bool(poses)
            for pose in poses[:6]:
                failed = self.plan_failure(pose, instance, rig, entry, closure)
                if failed is None:
                    try:
                        self.parking[instance] = self.base.route(pose)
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
        _, receiver, rig, pickup, context = self.held
        closure = pickup["finger_closure"]
        entries = receiver_entries(self.model, self.data, self.base, rig,
                                   pickup["carry_clearance"], closure)
        self.reach_report = dict(entries=len(entries), tried=[])
        if not entries:
            return "HandDoesNotFitReceiver", None

        def failure(pose, entry):
            test = copy(rig)
            test.data = copy(self.data)
            self.base.place(test.data, pose, rig)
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
            self.held = (instance, receiver, rig, plan, context)

        here, d = self.base.pose, self.data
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
            poses = self.base.candidates([high, palm], samples=250, carried=rig)
            options += [(entry, pose) for pose in poses[:3]]
        options.sort(key=lambda o: np.abs(o[1] - here) @ [1.0, 1.0, 0.3])
        self.reach_report["kinematic"] = len(options)
        for entry, pose in options[:15]:
            failed = failure(pose, entry)
            if failed is None:
                try:
                    self.parking[instance] = self.base.route(pose, rig)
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

    def measure(self):
        m, d = self.model, self.data
        at = {}
        for name, receiver in self.rules["receiver_by_instance"].items():
            geoms = set(np.flatnonzero((m.geom_bodyid == m.body(name).id) & (m.geom_contype != 0)))
            inside = fits_inside(m, d, m.site(receiver + "_interior").id, geoms)
            at[name] = ("hand" if self.held and self.held[0] == name else
                        receiver if inside else "table")
        lids = {}
        for receiver, name in self.rules["bin_lid_joints"].items():
            joint = m.joint(name)
            lids[receiver] = bool(receiver in self.verified_open and
                                  joint.range[1] - d.qpos[joint.qposadr[0]] <= np.deg2rad(5))
        return dict(at=at, lids=lids, cloth_hung=False,
                    clean=bool(self.cleaning.collected(d).all() and self.cleaning.debris_at_rest(d)))
