"""Operator-local C1 task execution on one continuous native simulation timeline."""

from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.arm_ik import ArmIK, inset
from dexdemo.planning.wa37_c1_tasks import competition_tasks
from dexdemo.planning.wa37_grasp import checked_entry, index_data, wrist_inputs
from dexdemo.planning.wa37_landing import receiver_goals
from dexdemo.planning.wa37_pickplace import CompetitionRig, fits_inside, plan_grasp
from dexdemo.simulation.wa37_arm_execution import placement_paths, trial
from dexdemo.simulation.wa37_c1_scene import competition_model
from dexdemo.toolbox import Toolbox


def outcome(code=None, **data):
    return dict(ok=code is None, reason_code=code, diagnostics=data)


class SimulationStop:
    """Latch this local simulation if recording a motion outcome becomes uncertain."""

    def __init__(self, session):
        self.session = session
        self.latched = None

    def stop(self, reason):
        self.latched = str(reason)
        self.session.faulted = True
        self.session.world.holding = "unknown"
        self.session.world.tool_id = None
        self.session.world.evidence_id = None
        self.session.cloth_hold = None
        self.session.held = None


class SimulationToolbox(Toolbox):
    mode = "simulation"
    mobile_base = False
    pace = 1.0
    open_hand_control = True      # repeat every pick with the hand kept open, which must not lift anything
    operations = moving_operations = frozenset(
        {"OpenLid", "PickObject", "PlaceObject", "WipeSurface"}
    )

    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(exist_ok=True, parents=True)
        self.output = Path(tempfile.mkdtemp(prefix="session-", dir=self.output))
        self.scene = Path(os.environ["DEXDEMO_WORKER_C_ROOT"]) / "generated/scene.xml"
        self.rules = competition_tasks()
        self.model = competition_model(
            self.scene, self.rules["scene_sha256"], self.mobile_base
        )
        arm_drives = {self.model.actuator(f"right_j{i}").id for i in range(1, 8)}
        hand_drives = [
            i
            for i in range(self.model.nu)
            if self.model.actuator(i).name.startswith("right_") and i not in arm_drives
        ]
        self.model.actuator_forcelimited[hand_drives] = True
        self.model.actuator_forcerange[hand_drives] = [-4.0, 4.0]
        self.data = mj.MjData(self.model)
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mj.mj_forward(self.model, self.data)
        self.held = None
        self.cloth_hold = None
        self.faulted = False
        self.gw = SimulationStop(self)
        self.verified_open = set()
        super().__init__(
            self.output / "operations.sqlite",
            [
                {
                    "OpenLid": self.open_lid,
                    "PickObject": self.pick_object,
                    "PlaceObject": self.place_object,
                    "WipeSurface": self.wipe_surface,
                }
            ],
        )

    def is_verified(self, name):
        return name in self.operations

    def snapshot(self):
        return dict(
            time_s=self.data.time,
            qpos=self.data.qpos.tolist(),
            qvel=self.data.qvel.tolist(),
            ctrl=self.data.ctrl.tolist(),
            force=self.data.actuator_force.tolist(),
            holding=self.world.holding,
            held_instance=self.held[0] if self.held else self.world.tool_id,
        )

    def dispatch(self, req, spec, plugin):
        self.attempt = self.output / req.request_id
        self.attempt.mkdir()
        before = self.snapshot()
        if self.faulted:
            result = dict(
                ok=False,
                status="failed",
                reason="SimulationStateUncertain",
                retryable=False,
                data=outcome("SimulationStateUncertain"),
            )
        else:
            result = super().dispatch(req, spec, plugin)
            result.setdefault("data", {})
            if result.get("reason") == "tool_error":
                self.gw.stop("simulation handler failed")
        after = self.snapshot()
        evidence = dict(
            skill=req.name, args=req.args, before=before, after=after, result=result
        )
        raw = json.dumps(evidence, allow_nan=False, indent=2).encode()
        (self.attempt / "operation.json").write_bytes(raw)
        result["data"].update(
            time_s=[before["time_s"], after["time_s"]],
            trace=self.attempt.name,
            trace_sha256=sha256(raw).hexdigest(),
        )
        return result

    def open_lid(self, *, receiver):
        from scripts.wa37_lid_audit import audit

        if receiver not in self.rules["bin_lid_joints"]:
            return outcome("UnknownBin")
        if self.world.holding != "nothing":
            return outcome("HandOccupied")
        joint = self.model.joint(self.rules["bin_lid_joints"][receiver])
        angle = self.data.qpos[joint.qposadr[0]]
        if angle < joint.range[0] - 1e-6 or angle > joint.range[1] + 1e-6:
            return outcome("MeasuredLidOutsideRange", angle_rad=float(angle))
        self.verified_open.discard(receiver)
        report = audit(
            self.scene,
            receiver,
            self.attempt,
            live=(self.model, self.data),
            screen_drives=receiver == "dry_waste_bin",
        )
        (self.attempt / "lid.json").write_text(json.dumps(report, allow_nan=False))
        dynamics = report["dynamics"]
        opened = (
            dynamics["reason"] == "PrefixEnded"
            and dynamics["loaded_steps"] > 0
            and dynamics["stable_unloaded_open"]
            and joint.range[1] - self.data.qpos[joint.qposadr[0]] <= np.deg2rad(5)
            and joint.range[1] - dynamics["no_motion_max_rad"] > np.deg2rad(5)
        )
        if opened:
            self.verified_open.add(receiver)
            return outcome(**dynamics)
        reason = dynamics["reason"]
        return outcome(
            "IncompleteLidOpening" if reason == "PrefixEnded" else reason, **dynamics
        )

    def estimated(self):
        """The simulation state that planning may use. A scene may return what the robot believes instead."""
        return self.data

    def preshape(self, instance, closure):
        """The finger motion for a pick. A scene may start it partly closed to clear neighbours."""
        return closure

    def execute_pick(self, rig, plan, name, close, context):
        return trial(
            rig, plan, self.attempt, name, close, segment="pick", continuation=context
        )

    def pick_object(self, *, instance, grasp_id=None):
        """Plan rigid C1 grasps or lift-verify a cloth pinch already present at the fingers."""
        diagnostic = dict(ik_seeds=0, pregrasp_ik=0)
        start_time = self.data.time
        try:
            if self.world.holding != "nothing":
                return outcome("HandOccupied")
            if instance == self.rules["cleaning_sequence"][0]["object"]:
                from .wa37_cloth_hold import verify_cloth

                reason, observation = verify_cloth(self.model, self.data, self.attempt)
                if reason is None:
                    self.cloth_hold = observation
                    self.world.holding = "object"
                    self.world.tool_id = instance
                    self.world.evidence_id = "ev_" + self.task.operation_id
                elif self.data.time != start_time:
                    self.world.holding = "unknown"
                return outcome(reason, **observation)
            item = index_data()["entries"].get(grasp_id)
            if not item or not item.get("validation"):
                return outcome("WristValidationRequired")
            entry = item["record"]
            if (
                entry["asset_id"] != instance
                or entry["grasp_id"] != grasp_id
                or entry["geometric_failures"]
            ):
                return outcome("CandidateBindingMismatch")
            checked_entry(item)
            diagnostic["validated_grasp"] = grasp_id
            _, hand, _, closure, _ = wrist_inputs(entry)
            receiver = self.rules["receiver_by_instance"][instance]
            rig = CompetitionRig(
                entry["asset_ref"], receiver, hand, live=(self.model, self.data)
            )
            closure = self.preshape(instance, closure)
            believed = copy(rig)
            believed.data = self.estimated()
            plan = plan_grasp(
                believed, entry, closure, diagnostic, "cpu", pickup_only=True, pace=self.pace
            )
            negative = None
            if self.open_hand_control:
                control = copy(rig)
                control.data = copy(self.data)
                negative = self.execute_pick(control, plan, "negative", False, {})
                diagnostic["negative"] = negative
            context = dict(T_object_palm=np.asarray(entry["T_object_palm"]))
            actual = self.execute_pick(rig, plan, "pickup", True, context)
            diagnostic["trial"] = actual
            if not actual["success"]:
                if actual["final_phase"] in ("close", "confirm", "lift", "hold"):
                    self.world.holding = "unknown"
                return outcome(actual["failure"], **diagnostic)
            if negative and negative["failure"] != "ContactTimeout":
                self.world.holding = "unknown"
                return outcome("OpenHandControlFailed", **diagnostic)
            self.world.holding = "object"
            self.held = (instance, receiver, rig, plan, context)
            return outcome(**diagnostic)
        except (KeyError, ValueError, OSError) as exc:
            if self.data.time != start_time:
                self.world.holding = "unknown"
            return outcome(str(exc), **diagnostic)

    def landings(self, instance):
        """Chosen world landings for a held item as (position, rotation), or None to search them."""
        return None

    def plan_placement(self, rig, pickup, landings, diag):
        """A collision-free placement plan for the held object from the state in rig.data, or None."""
        d = rig.data

        def transform(body):
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = d.xmat[body].reshape(3, 3), d.xpos[body]
            return pose

        plan = dict(pickup, held_start=True, palm_target=transform(rig.palm))
        now = transform(rig.tool)
        if landings is None:
            ik = ArmIK(self.model, inset(rig.limits), rig.palm, qpos=rig.arm_q,
                       dofs=rig.arm_dofs, state=d.qpos)
            goals = receiver_goals(rig, np.linalg.solve(now, plan["palm_target"]), ik, None, diag)
        else:
            goals = ((xyz, xyz - now[:3, 3], Rotation.from_matrix(r @ now[:3, :3].T).as_rotvec())
                     for xyz, r in landings)
        for target, offset, rotation in goals:
            plan.update(
                target_xyz=target,
                transfer_xyz=offset,
                transfer_rotation_vector=rotation,
            )
            try:
                plan.update(placement_paths(rig, plan))
                return plan
            except ValueError as exc:
                diag["rejections"].append(str(exc))
        return None

    def place_object(self, *, instance, receiver):
        if self.rules["receiver_by_instance"].get(instance) != receiver:
            return outcome("TaskReceiverMismatch")
        joint_name = self.rules["bin_lid_joints"].get(receiver)
        if joint_name:
            joint = self.model.joint(joint_name)
            angle = float(self.data.qpos[joint.qposadr[0]])
            if joint.range[1] - angle > np.deg2rad(5):
                return outcome(
                    "LidOpeningRequired", angle_rad=angle, holding=self.world.holding
                )
            if receiver not in self.verified_open:
                return outcome("LidOpeningUnverified", angle_rad=angle)
        if (
            self.world.holding != "object"
            or not self.held
            or self.held[:2] != (instance, receiver)
        ):
            return outcome("VerifiedPayloadRequired")
        _, _, rig, pickup, context = self.held
        diag = {"rejections": []}
        believed = copy(rig)
        believed.data = self.estimated()
        plan = self.plan_placement(believed, pickup, self.landings(instance), diag)
        if plan is not None:
            plan["lid_joint"] = joint_name
            result = trial(
                rig,
                plan,
                self.attempt,
                "placement",
                True,
                segment="place",
                continuation=context,
            )
            self.held = None
            self.world.holding = "nothing" if result["success"] else "unknown"
            return outcome(result["failure"], trial=result, **diag)
        return outcome("NoCollisionFreePlacementPath", **diag)

    def wipe_surface(self):
        """Wipe with a dynamically verified cloth after the required items reach their receivers."""
        owns_cloth = (
            self.cloth_hold is not None
            and self.world.tool_id == "cloth"
            and self.world.holding == "object"
        )
        if self.world.holding != "nothing" and not owns_cloth:
            return outcome("HandOccupied")
        m, d = self.model, self.data
        pending = []
        for obj, receiver in self.rules["receiver_by_instance"].items():
            body = m.body(obj).id
            geoms = set(np.flatnonzero((m.geom_bodyid == body) & (m.geom_contype != 0)))
            floor = m.geom(receiver + "_floor").id
            support = 0.0
            for i, c in enumerate(d.contact):
                if floor in c.geom and geoms.intersection(c.geom):
                    wrench = np.zeros(6)
                    mj.mj_contactForce(m, d, i, wrench)
                    support += wrench[0]
            if support < 0.01 or not fits_inside(
                m, d, m.site(receiver + "_interior").id, geoms
            ):
                pending.append(obj)
        if pending:
            return outcome("CleaningPrerequisitesIncomplete", pending=pending)
        if not owns_cloth:
            return outcome("NoVerifiedClothGrasp")
        from .wa37_cloth_hold import lower_cloth

        failure, descent = lower_cloth(
            m, d, self.attempt, self.cloth_hold["start_palm_m"]
        )
        if failure:
            self.world.holding = "unknown"
            self.cloth_hold = self.world.tool_id = self.world.evidence_id = None
            return outcome(failure, descent=descent)
        from dexdemo.simulation.wa37_cleaning import wipe
        result = wipe(m, d, self.attempt)
        result.setdefault("diagnostics", {})["descent"] = descent
        from .wa37_cleaning import CleaningScene

        if not CleaningScene(m).contact(d)["opposed"]:
            self.world.holding = "unknown"
            self.cloth_hold = self.world.tool_id = self.world.evidence_id = None
        return result
