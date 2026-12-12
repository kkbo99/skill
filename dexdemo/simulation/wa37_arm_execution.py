"""Offline seven-axis MuJoCo execution. Only actuator commands change during a trial."""

from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.arm_grasp import pose_error, time_path
from dexdemo.planning.arm_ik import ArmIK, inset
from .arm_grasp import ARM_LIMITS, arm_verdict, phase_palm_target
from .contact_execution import ContactExecution, oracle
from .grasp_scene import APPROACH, LIFT
from .grasp_validation import bottom_height, contact_sample

TRANSFER = 0.070
# A held object is lowered from above to below where the floor is believed to be, until it pushes back.
LOWER_M, LOWER_SPEED, TOUCH_N = 0.008, 0.006, 5.0


def placement_paths(rig, plan):
    """Solve and screen held-object transport, support landing and open withdrawal in scratch data."""
    m = rig.model
    arm_q = getattr(rig, "arm_q", slice(0, 7))
    delta_goal = np.asarray(plan.get("transfer_xyz", [TRANSFER, 0.0, 0.0]))
    ik = ArmIK(
        m,
        inset(getattr(rig, "limits", ARM_LIMITS)),
        rig.flange,
        qpos=arm_q,
        dofs=getattr(rig, "arm_dofs", slice(0, 7)),
        state=rig.data.qpos,
    )
    data = mj.MjData(m)
    inverse = np.linalg.inv(rig.mount)
    held = plan.get("held_start", False)
    # A held start continues from the last command. Measured joints lag it, which would jump the servo.
    arm_ctrl = getattr(rig, "arm_ctrl", slice(0, 7))
    q = rig.data.ctrl[arm_ctrl].copy() if held else plan["lift"].positions[-1]
    previous = np.zeros(3) if held else np.array([0.0, 0.0, LIFT])
    turn = np.asarray(plan.get("transfer_rotation_vector", np.zeros(3)))
    initial = m.qpos0[rig.object_start : rig.object_start + 7].copy()
    if held:
        data.qpos[:] = rig.data.qpos
        initial = data.qpos[rig.object_start : rig.object_start + 7].copy()
    elif hasattr(rig, "home"):
        mj.mj_resetDataKeyframe(m, data, rig.home)
        initial = data.qpos[rig.object_start : rig.object_start + 7].copy()
    mj.mj_forward(m, data)
    start_object = Rotation.from_quat(np.roll(initial[3:], -1))
    palm_offset = plan["palm_target"][:3, 3] - initial[:3]
    previous_fraction = 0.0
    result = {}
    steps = (
        ("carry", delta_goal + [0, 0, LIFT], plan["grip"]),
        ("place", delta_goal, plan["grip"]),
        ("withdraw", delta_goal + [0, 0, APPROACH], plan["opening"]),
    )
    if "carry_clearance" in plan:
        clearance = max(LIFT, plan["carry_clearance"])
        steps = (
            ("clear_rim", np.array([0.0, 0.0, clearance]), plan["grip"]),
            ("carry", delta_goal + [0.0, 0.0, clearance], plan["grip"]),
            *steps[1:],
        )
    if held:
        up = np.array([0.0, 0.0, LOWER_M])
        carried = [s for s in steps if s[0] not in ("place", "withdraw")]
        steps = (*carried, ("place", delta_goal + up, plan["grip"]),
                 ("lower", delta_goal - up, plan["grip"]), steps[-1])
    for name, offset, hand in steps:
        if name == "withdraw":
            if held:
                # The hand opens near the believed floor, then backs up the way it came.
                lowered = result["lower"].positions
                data.qpos[arm_q] = lowered[10]
                q, previous = lowered[0], delta_goal + up
            else:
                data.qpos[arm_q] = q
            data.qpos[rig.object_start : rig.object_start + 3] = (
                initial[:3] + delta_goal
            )
            if np.any(turn):
                data.qpos[rig.object_start + 3 : rig.object_start + 7] = np.roll(
                    (Rotation.from_rotvec(turn) * start_object).as_quat(), 1
                )
            keyframes = np.asarray(plan["finger_closure"].positions)[::-1]
            if not all(
                rig.closure_clear(data, a, b, query_budget=[4096])
                for a, b in zip(keyframes, keyframes[1:])
            ):
                raise ValueError("ReleaseSweepCollision")
            if held:
                for joints in lowered[:11]:
                    data.qpos[arm_q] = joints
                    data.qpos[rig.qadr] = rig.hand.expand(hand)
                    mj.mj_kinematics(m, data)
                    mj.mj_comPos(m, data)
                    mj.mj_collision(m, data)
                    if rig.blocked(data, allow_grasp=True):
                        raise ValueError("PlacementPathCollision:raise")
        positions = [q]
        fractions = np.linspace(previous_fraction, float(name != "clear_rim"), 21)[1:]
        for delta, fraction in zip(np.linspace(previous, offset, 21)[1:], fractions):
            pose = plan["palm_target"].copy()
            pose[:3, 3] += delta
            if np.any(turn):
                rotation = Rotation.from_rotvec(fraction * turn)
                pose[:3, :3] = rotation.as_matrix() @ pose[:3, :3]
                pose[:3, 3] += rotation.apply(palm_offset) - palm_offset
            next_q = ik.solve(pose @ inverse, q)
            n = max(2, int(np.ceil(np.max(abs(next_q - q)) / 0.008)) + 1)
            for joints, displacement, blend in zip(
                np.linspace(q, next_q, n),
                np.linspace(previous, delta, n),
                np.linspace(previous_fraction, fraction, n),
            ):
                data.qpos[arm_q] = joints
                data.qpos[rig.qadr] = rig.hand.expand(hand)
                data.qpos[rig.object_start : rig.object_start + 3] = initial[:3]
                payload_offset = delta_goal if name == "withdraw" else displacement
                data.qpos[rig.object_start : rig.object_start + 3] += payload_offset
                if np.any(turn):
                    data.qpos[rig.object_start + 3 : rig.object_start + 7] = np.roll(
                        (Rotation.from_rotvec(blend * turn) * start_object).as_quat(), 1
                    )
                mj.mj_kinematics(m, data)
                mj.mj_comPos(m, data)
                mj.mj_collision(m, data)
                below = name == "lower" and displacement[2] < delta_goal[2] - 1e-9
                if rig.blocked(data, allow_grasp=True) and not below:
                    raise ValueError("PlacementPathCollision:" + name)
                for c in data.contact:
                    if below:             # pressing into the believed floor is the point
                        break
                    if set(c.geom) & rig.object_geoms and not set(c.geom) & rig.robot:
                        if c.dist < -0.0001:
                            raise ValueError("PayloadPathCollision:" + name)
            positions.append(next_q)
            q, previous, previous_fraction = next_q, delta, fraction
        result[name] = time_path(positions, rig.velocity, minimum_total=(
            2 * LOWER_M / LOWER_SPEED if name == "lower" else 1.2))
    return result


def vertical_load(rig):
    """Vertical force on the palm, estimated from the arm's own joint positions and torques, in N."""
    m, d = rig.model, rig.data
    linear, angular = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mj.mj_jacBody(m, d, linear, angular, rig.palm)
    jacobian = np.vstack((linear, angular))[:, rig.arm_dofs]
    return float((np.linalg.pinv(jacobian.T) @ d.qfrc_actuator[rig.arm_dofs])[2])


def execute_cases(rig, plan, output, candidate):
    plan.update(placement_paths(rig, plan))
    if not np.isclose(rig.model.body_subtreemass[rig.tool], plan.get("mass_kg", 0.05)):
        raise ValueError("PayloadMassMismatch")
    mj.mj_saveModel(rig.model, str(Path(output) / "arm.mjb"), None)
    return [trial(rig, plan, output, candidate, close) for close in (True, False)]


class Recorder:
    """Physical truth of a grasp, sampled once per step for an independent judgement."""

    KEYS = (
        "phase",
        "time_s",
        "qpos",
        "qvel",
        "ctrl",
        "digits",
        "support_N",
        "hand_N",
        "depth_m",
        "forbidden",
        "coupling_rad",
        "bottom_m",
        "relative_m",
        "relative_wxyz",
        "hand_torque_nm",
        "palm_m",
        "warnings",
        "object_xyz",
    )

    def __init__(self, rig):
        self.rig, self.rows, self.contacts, self.observations = rig, [], [], []
        if hasattr(rig, "receiver"):
            self.own = set(rig.robot) | set(rig.object_geoms)

    def sample(self, stage):
        rig, rows, contacts = self.rig, self.rows, self.contacts
        m, d = rig.model, rig.data
        digits, support, load, depth, forbidden, records = contact_sample(
            rig, len(rows)
        )
        forbidden += int(
            rig.blocked(
                d,
                allow_grasp=stage not in ("settle", "transit", "approach"),
                dynamic=True,
            )
        )
        # A full scene has hundreds of resting contacts each step. Keep those of the robot and object.
        contacts.extend(r for r in records if not hasattr(rig, "receiver")
                        or not self.own.isdisjoint(r[1:3]))
        coupling = np.max(
            abs(
                d.qpos[rig.qadr][rig.hand.passive]
                - d.qpos[rig.qadr][rig.hand.parents] * rig.hand.ratios
            )
        )
        relative = d.xmat[rig.palm].reshape(3, 3).T @ (
            d.xpos[rig.tool] - d.xpos[rig.palm]
        )
        inverse, rotation = np.empty(4), np.empty(4)
        mj.mju_negQuat(inverse, d.xquat[rig.palm])
        mj.mju_mulQuat(rotation, inverse, d.xquat[rig.tool])
        obs = oracle(rig, records, relative, rotation, coupling, forbidden)
        rows.append(
            (
                stage,
                d.time,
                d.qpos.copy(),
                d.qvel.copy(),
                d.ctrl.copy(),
                digits,
                support,
                load,
                depth,
                forbidden,
                coupling,
                bottom_height(rig),
                relative.copy(),
                rotation.copy(),
                obs.torque.copy(),
                d.xpos[rig.palm].copy(),
                int(d.warning.number.sum()),
                d.xpos[rig.tool].copy(),
            )
        )
        self.observations.append(obs)
        return obs

    def arrays(self):
        arrays = dict(zip(self.KEYS, map(np.asarray, zip(*self.rows))))
        arrays["contacts"] = np.asarray(self.contacts).reshape(-1, 16)
        return arrays


def step_failure(rig, row, obs, limits):
    """The checks every step of a grasp must pass, whatever its phase."""
    if row[8] > 0.002 or row[9] or obs.coupling > 0.020 or max(abs(obs.torque)) > 4.000001:
        return "CollisionOrDriveLimit"
    if row[16] or not np.isfinite(row[2]).all():
        return "UnstableSimulation"
    q = row[2][getattr(rig, "arm_q", slice(0, 7))]
    v = row[3][getattr(rig, "arm_dofs", slice(0, 7))]
    if (
        np.any(abs(v) > rig.hardware_velocity + 0.0001)
        or np.any(q < limits[:, 0] - 0.0001)
        or np.any(q > limits[:, 1] + 0.0001)
    ):
        return "ArmLimit"
    return None


def held_failure(row, obs, reference, initial_bottom, stage):
    """Whether a held object slipped, or is not really lifted."""
    failure = None
    if (
        row[5] < 2
        or np.linalg.norm(obs.relative - reference.relative) > 0.005
        or abs(np.dot(obs.rotation, reference.rotation)) < np.cos(np.deg2rad(15) / 2)
    ):
        failure = "ContactOrSlip"
    if stage in ("hold", "clear_rim", "carry") and (row[11] - initial_bottom < 0.020 or row[6] > 0.0001):
        failure = "LiftOrSupport"
    return failure


def hand_object_gap(rig):
    return min(
        mj.mj_geomDistance(rig.model, rig.data, a, b, 0.7, None)
        for a in rig.hand_geoms
        for b in rig.object_geoms
    )


def assess_pick(rig, recorder, plan, initial_gap, path):
    """Judge a recorded pick by the same physical gates as trial(), and save its evidence."""
    rows, observations = recorder.rows, recorder.observations
    gate, reference = ContactExecution("C"), None
    confirm = held = 0
    failure = "InitialSeparation" if initial_gap < 0.020 else None
    final_phase = rows[-1][0]
    for row, obs in zip(rows, observations):
        if failure:
            break
        final_phase = row[0]
        failure = step_failure(rig, row, obs, rig.limits)
        if failure:
            continue
        if row[0] == "confirm" and reference is None:
            gate.observe(1400 + confirm, obs)
            confirm += 1
            failure = gate.abort
            if gate.lift is not None:
                reference = obs
        elif row[0] in ("lift", "hold"):
            held += 1
            failure = (
                held_failure(row, obs, reference, rows[0][11], row[0])
                if reference is not None
                else "ContactTimeout"
            )
    if failure is None and reference is None:
        failure = "ContactTimeout" if confirm else "Incomplete"
    arrays = recorder.arrays()
    arrays.update(
        initial_gap_m=np.array(initial_gap),
        approach_outward=plan["approach_outward"],
        palm_target=plan["palm_target"],
    )
    arrays["forbidden_count"] = arrays.pop("forbidden")
    np.savez_compressed(path, **arrays)
    gates = []
    if failure is None:
        gates = check_original_gates(rig, arrays) if rows[-1][0] == "hold" else ["Incomplete"]
        failure = ",".join(gates) or None
    result = dict(
        success=failure is None,
        failure=failure,
        final_phase=final_phase,
        samples=len(rows),
        trace=Path(path).name,
        original_gate_failures=gates,
    )
    return result, reference, rows[0][11]


def trial(rig, plan, output, candidate, close, *, segment=None, continuation=None):
    if segment not in (None, "pick", "place"):
        raise ValueError("UnknownExecutionSegment")
    m, d = rig.model, rig.data
    arm_q = getattr(rig, "arm_q", slice(0, 7))
    arm_ctrl = getattr(rig, "arm_ctrl", slice(0, 7))
    limits = getattr(rig, "limits", ARM_LIMITS)
    delta_goal = np.asarray(plan.get("transfer_xyz", [TRANSFER, 0.0, 0.0]))
    if segment is None:
        if hasattr(rig, "home"):
            mj.mj_resetDataKeyframe(m, d, rig.home)
        else:
            mj.mj_resetData(m, d)
    if segment is None and not hasattr(rig, "home"):
        d.qpos[arm_q] = plan["transit"].positions[0]
        d.qpos[rig.qadr] = rig.hand.expand(plan["opening"])
        d.ctrl[arm_ctrl], d.ctrl[rig.drives] = d.qpos[arm_q], plan["opening"]
    initial_hand = d.ctrl[rig.drives].copy()
    mj.mj_forward(m, d)
    gate = ContactExecution("C")
    stages = [
        ("settle", 0.25),
        ("transit", plan["transit"].duration),
        ("approach", plan["approach"].duration),
        ("close", 0.55),
        ("confirm", 0.501),
        ("lift", plan["lift"].duration),
        ("hold", 3.15),
        ("carry", plan["carry"].duration if "carry" in plan else 0),
        ("place", plan["place"].duration if "place" in plan else 0),
        ("release", 0.62),
        ("withdraw", plan["withdraw"].duration if "withdraw" in plan else 0),
        ("settled", 0.45),
    ]
    if "clear_rim" in plan:
        stages.insert(
            next(i for i, item in enumerate(stages) if item[0] == "carry"),
            ("clear_rim", plan["clear_rim"].duration),
        )
    if hasattr(rig, "receiver"):
        stages.insert(
            next(i for i, item in enumerate(stages) if item[0] == "release"),
            ("support_confirm", 0.5),
        )
        stages[-1] = ("settled", 1.95)
    if "lower" in plan:
        def insert(before, *new):
            at = next(i for i, item in enumerate(stages) if item[0] == before)
            stages[at:at] = new
        insert("support_confirm", ("hover", 0.5), ("lower", plan["lower"].duration))
        insert("withdraw", ("raise", plan["lower"].duration))
    lowered, loads = 0.0, []
    if segment in ("pick", "place"):
        split = next(i for i, pair in enumerate(stages) if pair[0] == "hold") + 1
        stages = stages[:split] if segment == "pick" else stages[split:]
    if sum(
        np.ceil(seconds / m.opt.timestep) * m.opt.timestep for _, seconds in stages
    ) > plan.get("timeout_s", float("inf")):
        raise ValueError("TaskDurationExceeded")
    failure = None
    reference = None
    target = d.qpos[rig.object_start : rig.object_start + 3].copy() + delta_goal
    goal_quat = None
    if "transfer_rotation_vector" in plan:
        start = Rotation.from_quat(np.roll(d.xquat[rig.tool], -1))
        goal_quat = np.roll(
            (Rotation.from_rotvec(plan["transfer_rotation_vector"]) * start).as_quat(),
            1,
        )

    recorder = Recorder(rig)
    rows, sample = recorder.rows, recorder.sample

    initial_obs = sample("hold" if segment == "place" else "settle")
    initial_bottom = rows[-1][11]
    initial_gap = hand_object_gap(rig)
    if segment == "place":
        reference = continuation["reference"]
        initial_bottom = continuation["initial_bottom"]
        target = plan["target_xyz"]
        if (
            rows[-1][5] < 2
            or rows[-1][6] > 0.0001
            or rows[-1][9]
            or np.linalg.norm(initial_obs.relative - reference.relative) > 0.005
            or abs(initial_obs.rotation @ reference.rotation)
            < np.cos(np.deg2rad(15) / 2)
        ):
            failure = "ContactOrSlip"
    elif initial_gap < 0.020:
        failure = "InitialSeparation"
    for stage, seconds in stages:
        if failure:
            break
        stable_samples = 0
        if stage == "raise":
            seconds = lowered
        for i in range(int(np.ceil(seconds / m.opt.timestep))):
            if segment == "place" and plan.get("lid_joint"):
                joint = m.joint(plan["lid_joint"])
                if joint.range[1] - d.qpos[joint.qposadr[0]] > np.deg2rad(5):
                    failure = "LidOpeningRequired"
                    break
            if stage in (
                "transit",
                "approach",
                "lift",
                "clear_rim",
                "carry",
                "place",
                "lower",
                "withdraw",
            ):
                d.ctrl[arm_ctrl] = plan[stage].at((i + 1) * m.opt.timestep)
            if stage == "raise":
                d.ctrl[arm_ctrl] = plan["lower"].at(max(0.0, lowered - (i + 1) * m.opt.timestep))
            if stage == "settle" and hasattr(rig, "home"):
                t = min(1.0, (i + 1) * m.opt.timestep / seconds)
                d.ctrl[rig.drives] = initial_hand + (
                    plan["opening"] - initial_hand
                ) * t * t * (3 - 2 * t)
            if stage == "close" and close:
                d.ctrl[rig.drives] = plan["finger_closure"].at(min(1.0, (i + 1) / 550))
            if stage == "release":
                d.ctrl[rig.drives] = plan["finger_closure"].at(
                    max(0.0, 1.0 - (i + 1) / 620)
                )
            if segment is not None and np.any(
                abs(d.ctrl[arm_ctrl] - rows[-1][4][arm_ctrl]) / m.opt.timestep
                > rig.velocity + 1e-6
            ):
                d.ctrl[arm_ctrl] = rows[-1][4][arm_ctrl]
                failure = "ArmCommandVelocity"
                break
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            obs = sample(stage)
            row = rows[-1]
            failure = step_failure(rig, row, obs, limits)
            if failure:
                pass
            elif stage == "confirm":
                gate.observe(1400 + i, obs)
                failure = gate.abort
                if gate.lift is not None:
                    reference = obs
                    break
            elif stage in ("lift", "hold", "clear_rim", "carry", "place", "hover", "lower"):
                failure = held_failure(row, obs, reference, initial_bottom, stage)
            elif stage == "support_confirm":
                stable_samples = (
                    stable_samples + 1 if rig.landed(d, allow_hand=True) else 0
                )
                if stable_samples >= 50:
                    break
                if i + 1 >= int(np.ceil(seconds / m.opt.timestep)):
                    failure = "ReceiverSupportTimeout"
            elif stage == "settled" and hasattr(rig, "receiver"):
                stable = (
                    rig.landed(d)
                    and (
                        goal_quat is None
                        or abs(d.xquat[rig.tool] @ goal_quat)
                        >= np.cos(np.deg2rad(15) / 2)
                    )
                    and np.linalg.norm(d.qvel[rig.object_dofs]) <= 0.01
                    and np.linalg.norm(row[-1] - target) <= 0.005
                    and row[7] <= 0.0001
                )
                stable_samples = stable_samples + 1 if stable else 0
                if i >= 449 and stable_samples >= 300:
                    break
                if i + 1 >= int(np.ceil(seconds / m.opt.timestep)):
                    failure = "UnstableRelease"
            elif stage == "settled" and i >= 150:
                if (
                    (hasattr(rig, "landed") and not rig.landed(d))
                    or row[6] < 0.01
                    or row[7] > 0.0001
                    or np.linalg.norm(
                        d.qvel[getattr(rig, "object_dofs", slice(-6, None))]
                    )
                    > 0.01
                    or np.linalg.norm(row[-1] - target) > 0.005
                ):
                    failure = "UnstableRelease"
            if failure:
                break
            if stage == "hover":
                loads.append(vertical_load(rig))
            elif stage == "lower":
                lowered = (i + 1) * m.opt.timestep
                if np.mean(loads[-100:]) - vertical_load(rig) > TOUCH_N:
                    break
    path = Path(output) / f"{candidate}-{'closed' if close else 'open'}.npz"
    arrays = recorder.arrays()
    arrays["initial_gap_m"] = np.array(initial_gap)
    arrays["target_xyz"] = target
    if goal_quat is not None:
        arrays["target_wxyz"] = goal_quat
    if hasattr(rig, "receiver"):
        arrays.update(
            receiver_geom=np.array(m.geom(rig.receiver).name),
            object_body=np.array(m.body(rig.tool).name),
            receiver_site=np.array(m.site(rig.interior).name),
            object_joint=np.array(m.joint(m.body_jntadr[rig.tool]).name),
        )
    if "approach_outward" in plan:
        arrays["approach_outward"] = plan["approach_outward"]
    arrays["palm_target"] = plan["palm_target"]
    arrays["forbidden_count"] = arrays.pop("forbidden")
    np.savez_compressed(path, **arrays)
    original_gates = []
    if failure is None and segment != "place":
        original_gates = check_original_gates(rig, arrays)
        if original_gates:
            failure = ",".join(original_gates)
    if segment == "pick" and failure is None:
        continuation.update(reference=reference, initial_bottom=initial_bottom)
    return dict(
        closed=close,
        success=failure is None,
        failure=failure,
        final_phase=rows[-1][0],
        samples=len(rows),
        trace=path.name,
        original_gate_failures=original_gates,
    )


def check_original_gates(rig, arrays):
    phases = arrays["phase"]

    def first(stage):
        return int(np.flatnonzero(phases == stage)[0])

    # State immediately before the first command in each phase.
    indices = [first(stage) - 1 for stage in ("approach", "close", "lift", "hold")]
    end = first("carry") if "carry" in phases else len(phases)
    prefix = {k: v[:end] for k, v in arrays.items() if v.ndim and len(v) == len(phases)}
    prefix["time_s"] = prefix["time_s"] - prefix["time_s"][0]
    prefix["initial_gap_m"] = arrays["initial_gap_m"]
    prefix["qpos"] = prefix["qpos"][:, getattr(rig, "arm_q", slice(0, 7))]
    prefix["qvel"] = prefix["qvel"][:, getattr(rig, "arm_dofs", slice(0, 7))]
    if "approach_outward" in arrays:
        prefix["approach_outward"] = arrays["approach_outward"]
    verdict = arm_verdict(
        prefix, indices, rig.hardware_velocity, getattr(rig, "limits", ARM_LIMITS)
    )
    failures = list(verdict.failures)
    scratch = mj.MjData(rig.model)
    for idx, height in (
        (indices[0], APPROACH),
        (indices[1], 0.0),
        (indices[3] + 130, LIFT),
    ):
        scratch.qpos[:] = arrays["qpos"][idx]
        mj.mj_kinematics(rig.model, scratch)
        err = pose_error(
            scratch,
            rig.palm,
            phase_palm_target(
                arrays["palm_target"],
                height,
                arrays.get("approach_outward") if idx == indices[0] else None,
            ),
        )
        if np.linalg.norm(err[:3]) > 0.005 or np.linalg.norm(err[3:]) > 0.035:
            failures.append("ArmPalmTracking")
            break
    if np.any(
        abs(np.diff(arrays["ctrl"][:, getattr(rig, "arm_ctrl", slice(0, 7))], axis=0))
        / 0.001
        > rig.velocity + 1e-6
    ):
        failures.append("ArmCommandVelocity")
    return failures
