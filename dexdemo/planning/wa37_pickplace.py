"""Offline PickPlace against the unmodified Worker C table and robot placement."""

from itertools import islice
import hashlib
import json
import os
from pathlib import Path
import tempfile

import mujoco as mj
import numpy as np

from .arm_grasp import edge_free, find_path, time_path
from .arm_ik import ArmIK, inset
from .wa37_assets import dish_asset
from .wa37_grasp import checked_entry, index_data, wrist_inputs
from .wa37_landing import allowed_angles, receiver_goals
from dexdemo.simulation.arm_grasp import fixed_closure_clear
from dexdemo.simulation.grasp_scene import APPROACH, LIFT, descendants
from dexdemo.simulation.grasp_validation import bottom_height
from dexdemo.simulation.wa37_arm_execution import execute_cases, placement_paths


def fits_inside(m, data, interior, object_geoms):
    from .wa37_landing import receiver_envelope

    lower, upper = receiver_envelope(m, data, interior, object_geoms)
    half = m.site_size[interior]
    return bool(
        np.all(lower >= -half - [1e-6, 1e-6, 0.002]) and np.all(upper <= half + 1e-6)
    )


class CompetitionRig:
    def __init__(self, asset, receiver, hand, *, live=None):
        root = Path(os.environ["DEXDEMO_WORKER_C_ROOT"])
        scene = root / "generated/scene.xml"
        if (
            asset != dish_asset(asset["instance"], asset["region"])
            or hashlib.sha256(scene.read_bytes()).hexdigest() != asset["version"]
        ):
            raise ValueError("StaleAsset")
        if receiver not in (
            "dry_waste_bin",
            "wet_waste_bin",
            "storage_box_blue",
            "storage_box_green",
            "storage_box_purple",
        ):
            raise ValueError("UnknownReceiver")
        from dexdemo.simulation.wa37_c1_scene import competition_model

        mobile = live is not None and mj.mj_name2id(live[0], mj.mjtObj.mjOBJ_JOINT, "base_x") >= 0
        m = competition_model(scene, asset["version"], mobile)
        self.home = m.key("home").id
        if live is None:
            d = mj.MjData(m)
            mj.mj_resetDataKeyframe(m, d, self.home)
            mj.mj_forward(m, d)
        else:
            if live[0] is not m:
                raise ValueError("SceneModelMismatch")
            d = live[1]
        self.model, self.data = m, d
        self.tool = m.body(asset["instance"]).id
        self.palm = self.flange = m.body("right_hand_base_link").id
        self.mount = np.eye(4)
        self.hand = hand

        def geoms(body):
            mask = descendants(m, body)
            return set(
                np.flatnonzero(
                    mask[m.geom_bodyid] & ((m.geom_contype | m.geom_conaffinity) != 0)
                )
            )

        self.robot = geoms(m.body("right_sdk_base").id)
        self.hand_geoms = geoms(self.palm)
        self.object_geoms = geoms(self.tool)
        self.allowed = {m.geom(n).id for n in asset["contact_geoms"]}
        self.receiver = m.geom(receiver + "_floor").id
        self.interior = m.site(receiver + "_interior").id
        j = m.body_jntadr[self.tool]
        if m.jnt_type[j] != mj.mjtJoint.mjJNT_FREE or m.body_gravcomp[self.tool]:
            raise ValueError("TargetMustBePassive")
        self.object_start = int(m.jnt_qposadr[j])
        self.object_dofs = slice(m.jnt_dofadr[j], m.jnt_dofadr[j] + 6)
        arm = [m.joint(f"right_j{i}") for i in range(1, 8)]
        self.arm_q = np.array([j.qposadr[0] for j in arm])
        self.arm_dofs = np.array([j.dofadr[0] for j in arm])
        self.arm_ctrl = np.array([m.actuator(j.name).id for j in arm])
        self.limits = np.array([j.range.copy() for j in arm])
        from dexdemo.simulation.arm_o6 import URDF
        from xml.etree import ElementTree as ET

        self.hardware_velocity = np.array(
            [
                float(j.find("limit").get("velocity"))
                for j in ET.parse(URDF).findall("joint")
            ]
        )
        self.velocity = np.minimum(self.hardware_velocity, 0.65)

        def name(v):
            return "right_" + v.removeprefix("rh_")

        self.qadr = [m.joint(name(hand.m.joint(i).name)).qposadr[0] for i in range(11)]
        self.drives = [m.actuator(name(n)).id for n in hand.names]
        if not np.all(m.actuator_gear[self.drives, 0] == 1):
            raise ValueError("UnexpectedTransmission")
        m.actuator_forcelimited[self.drives] = True
        m.actuator_forcerange[self.drives] = [-4.0, 4.0]
        self.target = d.site_xpos[self.interior].copy()
        self.target[2] = (
            d.geom_xpos[self.receiver, 2]
            + m.geom_size[self.receiver, 2]
            + d.xpos[self.tool, 2]
            - bottom_height(self)
        )
        self.delta = self.target - d.xpos[self.tool]

    def fits(self, data):
        return fits_inside(self.model, data, self.interior, self.object_geoms)

    def landed(self, data, *, allow_hand=False):
        if not self.fits(data):
            return False
        support = 0.0
        f = np.zeros(6)
        for i, c in enumerate(data.contact):
            if not self.object_geoms.intersection(c.geom):
                continue
            mj.mj_contactForce(self.model, data, i, f)
            if self.receiver in c.geom:
                support += f[0]
            elif allow_hand and self.hand_geoms.intersection(c.geom):
                continue
            elif f[0] > 0.0001:
                return False
        return support >= 0.01

    def blocked(self, data, *, allow_grasp, dynamic=False):
        for c in data.contact:
            a, b = map(int, c.geom)
            if not {a, b}.intersection(self.robot):
                continue
            if allow_grasp and (
                (a in self.allowed and b in self.hand_geoms)
                or (b in self.allowed and a in self.hand_geoms)
            ):
                continue
            if c.dist < -1e-5 or (
                dynamic
                and c.efc_address >= 0
                and data.efc_force[c.efc_address] > 0.0001
            ):
                self.last_collision = [
                    self.model.geom(g).name if g >= 0 else "flex" for g in (a, b)
                ]
                self.hand_collision = bool(self.hand_geoms.intersection((a, b)))
                return True
        return False

    def separation_bounds(self, data, pairs, distances):
        # A positive separation between projected containing boxes is a lower
        # bound on surface distance, including when GJK returns a zero margin.
        m = self.model
        ids = np.flatnonzero(abs(distances) < 0.001)
        result = np.full(len(pairs), -np.inf)
        for i in ids:
            a, b = pairs[i]
            axes = data.geom_xmat[[a, b]].reshape(2, 3, 3)
            centre = data.geom_xpos[[a, b]] + np.einsum(
                "ijk,ik->ij", axes, m.geom_aabb[[a, b], :3]
            )
            directions = np.vstack(
                (axes[0].T, axes[1].T, data.xmat[self.palm].reshape(3, 3).T)
            )
            half = m.geom_aabb[[a, b], 3:]
            extents = (
                abs(directions @ axes[0]) @ half[0]
                + abs(directions @ axes[1]) @ half[1]
            )
            result[i] = np.max(abs(directions @ (centre[1] - centre[0])) - extents)
            if result[i] < 0.001 and 256 in m.geom_contype[[a, b]]:
                from dexdemo.simulation.wa37_palm_parts import support_plane_bound

                result[i] = max(result[i], support_plane_bound(m, data, a, b))
        return result

    def closure_clear(self, data, a, b, *, query_budget, diagnostics=None):
        return fixed_closure_clear(
            self,
            data,
            a,
            b,
            lambda d: self.blocked(d, allow_grasp=True),
            query_budget=query_budget,
            diagnostics=diagnostics,
        )


def plan_grasp(
    rig,
    entry,
    closure,
    diagnostic,
    backend,
    placement_angles_deg=None,
    *,
    pickup_only=False,
    pace=1.0,
):
    m = rig.model
    scratch = mj.MjData(m)
    scratch.qpos[:] = rig.data.qpos
    mj.mj_forward(m, scratch)
    q0 = scratch.qpos[rig.arm_q].copy()
    opening, grip = np.asarray(closure.positions)[[0, -1]]
    if rig.blocked(rig.data, allow_grasp=False, dynamic=True):
        diagnostic["initial_contact"] = rig.last_collision
        raise ValueError("InitialCollision")
    home_hand = rig.data.ctrl[rig.drives].copy()
    diagnostic["home_hand_sweep"] = {}
    if not rig.closure_clear(
        scratch,
        home_hand,
        opening,
        query_budget=[1024],
        diagnostics=diagnostic["home_hand_sweep"],
    ):
        raise ValueError("InitialHandSweepRejected")
    world = np.eye(4)
    world[:3, :3] = rig.data.xmat[rig.tool].reshape(3, 3)
    world[:3, 3] = rig.data.xpos[rig.tool]
    palm = world @ np.asarray(entry["T_object_palm"])
    ik = ArmIK(m, inset(rig.limits), rig.palm, qpos=rig.arm_q, dofs=rig.arm_dofs, state=rig.data.qpos)
    rng = np.random.default_rng(0)
    axis = world[:3, :3] @ np.asarray(entry["retreat_object"])

    def solve(height, seed, approach=False):
        goal = palm.copy()
        goal[:3, 3] += height * (axis if approach else np.array([0.0, 0.0, 1.0]))
        return ik.solve(goal, seed)

    def clear(q, hand, allow, rise=0.0):
        scratch.qpos[rig.arm_q] = q
        scratch.qpos[rig.qadr] = rig.hand.expand(hand)
        scratch.qpos[rig.object_start + 2] = rig.data.qpos[rig.object_start + 2] + rise
        mj.mj_kinematics(m, scratch)
        mj.mj_comPos(m, scratch)
        mj.mj_collision(m, scratch)
        return not rig.blocked(scratch, allow_grasp=allow)

    landings = (
        []
        if pickup_only
        else list(
            islice(
                receiver_goals(
                    rig,
                    np.asarray(entry["T_object_palm"]),
                    ik,
                    placement_angles_deg,
                    diagnostic,
                ),
                8,
            )
        )
    )
    diagnostic["placement_paths"] = []
    scratch.qpos[:] = rig.data.qpos
    errors = []
    for seed in [q0, *rng.uniform(*rig.limits.T, (getattr(rig, "ik_restarts", 3), len(rig.limits)))]:
        try:
            diagnostic["ik_seeds"] += 1
            pre = solve(APPROACH, seed, True)
            diagnostic["pregrasp_ik"] += 1
            approach = [pre]
            for h in np.linspace(APPROACH, 0.0, 13)[1:]:
                q = solve(h, approach[-1], True)
                if not edge_free(approach[-1], q, lambda v: clear(v, opening, False)):
                    raise ValueError("ApproachCollision")
                approach.append(q)
            if backend == "curobo":
                from .wa37_c1_transit import curobo_transit

                transit = curobo_transit(
                    rig, q0, pre, lambda v: clear(v, opening, False)
                )
            else:
                transit = find_path(
                    q0, pre, rig.limits, lambda v: clear(v, opening, False), budget=128
                )
            clear(q, opening, True)
            if not all(
                rig.closure_clear(
                    scratch, np.asarray(a), np.asarray(b), query_budget=[256]
                )
                for a, b in zip(closure.positions, closure.positions[1:])
            ):
                raise ValueError("ClosureCollision")
            lift = [q]
            for h in np.linspace(0, LIFT, 12)[1:]:
                q = solve(h, lift[-1])
                if not edge_free(lift[-1], q, lambda v: clear(v, grip, True, h)):
                    raise ValueError("LiftCollision")
                lift.append(q)
            if not pickup_only and not diagnostic["receiver_fit_at_requested_pose"]:
                raise ValueError("ReceiverVolumeMismatch")
            if not pickup_only and not diagnostic["receiver_ik"]:
                raise ValueError("ReceiverIKUnreachable")
            plan = dict(
                approach_outward=axis,
                # A slower pace also lets the lagging servo reach the pregrasp before it is judged.
                transit=time_path(transit, rig.velocity / min(pace, 2.0), minimum_total=1.0),
                approach=time_path(approach, rig.velocity, minimum_total=0.95 * pace),
                lift=time_path(lift, rig.velocity, minimum_total=0.88 * pace),
                opening=opening,
                grip=grip,
                finger_closure=closure,
                palm_target=palm,
                carry_clearance=2 * m.site_size[rig.interior, 2] + 0.025,
                mass_kg=float(m.body_subtreemass[rig.tool]),
            )
            if pickup_only:
                return plan
            for target, displacement, rotation in landings:
                plan.update(
                    transfer_xyz=displacement, transfer_rotation_vector=rotation
                )
                try:
                    placement_paths(rig, plan)
                except ValueError as exc:
                    diagnostic["placement_paths"].append(
                        dict(
                            target=target.tolist(),
                            rotation=rotation.tolist(),
                            failure=str(exc),
                        )
                    )
                    continue
                rig.target, rig.delta = target, displacement
                return plan
            raise ValueError("NoCollisionFreePlacementPath")
        except ValueError as exc:
            errors.append(str(exc))
    diagnostic["rejections"] = errors
    diagnostic["last_collision"] = getattr(rig, "last_collision", None)
    raise ValueError("NoJointPlan")


def pick_place(
    *,
    asset_ref,
    grasp_id,
    receiver=None,
    scene_version,
    task_spec=None,
    backend="cpu",
    placement_angles_deg=None,
):
    from scripts.wa37_replay import replay

    diagnostic = dict(ik_seeds=0, pregrasp_ik=0)
    try:
        if backend not in ("cpu", "curobo"):
            raise ValueError("UnknownBackend")
        if scene_version != asset_ref["version"]:
            raise ValueError("StaleScene")
        from dexdemo.core.task_spec import TaskSpec

        from .wa37_c1_tasks import competition_tasks

        rules = None
        if receiver is None:
            rules = competition_tasks()
            receiver = rules["receiver_by_instance"][asset_ref["instance"]]
        task = TaskSpec.model_validate(
            task_spec
            if task_spec is not None
            else dict(
                id="wa37-pick-place",
                action="rigid",
                timeout_s=120.0,
                goals=[
                    dict(
                        kind="inside",
                        subject=asset_ref["instance"],
                        reference=receiver,
                        unit="bool",
                    )
                ],
            )
        )
        if (
            task.action != "rigid"
            or task.preconditions
            or len(task.goals) != 1
            or (task.goals[0].kind, task.goals[0].subject, task.goals[0].reference)
            != ("inside", asset_ref["instance"], receiver)
        ):
            raise ValueError("TaskRegionMismatch")
        diagnostic["task_id"] = task.id
        angles = allowed_angles(placement_angles_deg)
        item = index_data()["entries"][grasp_id]
        entry = item["record"]
        if entry["grasp_id"] != grasp_id:
            raise ValueError("CandidateBindingMismatch")
        if entry["asset_ref"] != asset_ref:
            raise ValueError("CandidateAssetMismatch")
        if not item.get("validation"):
            raise ValueError("WristValidationRequired")
        checked_entry(item)
        if entry["geometric_failures"]:
            raise ValueError("CandidateGeometryRejected")
        _, hand, _, closure, _ = wrist_inputs(entry)
        rules = rules or competition_tasks()
        if rules["scene_sha256"] != scene_version:
            raise ValueError("StaleScene")
        expected = rules["receiver_by_instance"].get(asset_ref["instance"])
        diagnostic.update(
            rule_status=rules["rule_status"],
            expected_receiver=expected,
            layout_sha256=rules["layout_sha256"],
        )
        if expected != receiver:
            raise ValueError("TaskReceiverMismatch")
        rig = CompetitionRig(asset_ref, receiver, hand)
        if receiver in rules["bin_lid_joints"]:
            joint = rig.model.joint(rules["bin_lid_joints"][receiver])
            angle = float(rig.data.qpos[joint.qposadr[0]])
            diagnostic["lid"] = dict(
                joint=joint.name, angle_rad=angle, open_stop_rad=float(joint.range[1])
            )
            if joint.range[1] - angle > np.deg2rad(5):
                raise ValueError("LidOpeningRequired")
        plan = plan_grasp(rig, entry, closure, diagnostic, backend, angles)
        plan["timeout_s"] = task.timeout_s
        dest = Path(os.environ["WA37_GRASP_RUNS"]) / "pickplace"
        dest.mkdir(exist_ok=True)
        run = Path(tempfile.mkdtemp(dir=dest))
        diagnostic["run"] = run.name
        trials = execute_cases(rig, plan, run, "trial")
        checks = [replay(run / "arm.mjb", run / t["trace"]) for t in trials]
        ok = (
            trials[0]["success"]
            and checks[0].get("stable_receiver_release", False)
            and trials[1]["failure"] == "ContactTimeout"
        )
        return dict(
            ok=bool(ok),
            reason_code="Placed" if ok else "PhysicalGateFailed",
            diagnostics=diagnostic,
            trials=trials,
            replays=checks,
        )
    except (ValueError, KeyError, OSError, TypeError) as exc:
        return dict(ok=False, reason_code=str(exc), diagnostics=diagnostic)
