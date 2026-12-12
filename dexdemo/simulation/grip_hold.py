"""Hold-phase grip regulation on the vertical O6 wrist rig, and the feedback an Agent reads afterwards.

Evidence level: Oracle wrist-rig MuJoCo. The "tactile" reading is simulated contact force and palm-frame
object slip taken from the simulator; it is not an O6 sensor, whose readable feedback is unconfirmed.

The trial is the ``validate_grasp`` lift-hold run with the frozen drive and closure that
``scripts/hand_grasp_verify.py`` uses, followed by the unchanged ``wa37_release.release``. With no
controller it reproduces ``validate_grasp`` value for value (tests/test_grip_hold.py). The controller may
only add squeeze, from lift onwards, inside the grip range measured by ``scripts/grip_range_verify.py``,
and never while any drive is near the 3.6 N·m gate. Judging stays with the unchanged ``evaluate_trace``,
``evaluate_release`` and fresh-model replay.
"""
from dataclasses import dataclass, field

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import GraspCandidate

from .grasp_scene import APPROACH, LIFT, GraspModel
from .grasp_validation import (CLOSE_START, END, FINGERS, HOLD_START, LIFT_START, LOAD_EPS, WristDrive,
                               bottom_height, contact_sample, evaluate_trace, finger_id, ramp)
from .wa37_release import release

CAP_NM = 4.0              # frozen per-drive cap, as in hand_grasp_search.CAP_NM
DRIVE_MARGIN_NM = 3.6     # frozen admission gate on the drive peak, as in hand_grasp_verify
SHIFTS_M = {"nominal": (0, 0, 0), "x+2mm": (.002, 0, 0), "x-2mm": (-.002, 0, 0),
            "y+2mm": (0, .002, 0), "y-2mm": (0, -.002, 0)}
SENSOR = "simulated_contact_oracle"


def drive_gains(hand):
    """Position gain of each O6 drive in SDK order, N·m/rad, from the hand model."""
    m = hand.m
    by_joint = {int(m.actuator_trnid[a, 0]): float(m.actuator_gainprm[a, 0]) for a in range(m.nu)}
    return np.array([by_joint[int(j)] for j in hand.drivers])


def squeeze_direction(hand, opening, goal):
    """Unit closing sense on each drive. The thumb yaw only places the thumb and is never squeezed."""
    sense = np.sign(np.asarray(goal, float) - np.asarray(opening, float))
    sense[[i for i, n in enumerate(hand.names) if "yaw" in n]] = 0.0
    return sense


def with_offset(raw, offset_nm, hand):
    """A search grasp whose final grip aims past the validated one by what gives ``offset_nm`` when blocked."""
    opening, goal = np.asarray(raw["opening"], float), np.asarray(raw["goal"], float)
    shifted = goal + squeeze_direction(hand, opening, goal) * float(offset_nm) / drive_gains(hand)
    return dict(raw, goal=np.clip(shifted, *hand.bounds.T).tolist())


def candidate(raw, hand, shift=(0, 0, 0), index=0):
    """The GraspCandidate and closure that hand_grasp_verify builds from a search grasp."""
    quat = Rotation.from_rotvec(raw["rotvec"]).as_quat()
    opening, goal = map(np.asarray, (raw["opening"], raw["goal"]))
    closure = FingerClosure((0.0, 1.0), (opening, goal), channels=hand.names)
    c = GraspCandidate(index, tuple(np.add(raw["position"], shift)), tuple(quat), tuple(goal),
                       tuple(hand.expand(goal)), tuple(opening), (), None, 0.0, 0.0, (), tuple(raw["axis"]))
    return c, closure


@dataclass
class Reading:
    step: int
    loads_N: np.ndarray        # normal load per digit on allowed regions
    friction_use: np.ndarray   # tangential / (mu * normal) per digit, 0 when unloaded
    slip_m: float              # palm-frame object displacement since lift
    torque_Nm: np.ndarray      # drive torque, SDK order


class TactileSensor:
    """Simulated contact as a stand-in for touch. Reads the live rig; never writes to it."""

    source = SENSOR

    def read(self, rig, step, reference):
        m, d = rig.model, rig.data
        loads, tangent = np.zeros(5), np.zeros(5)
        mu = np.full(5, np.inf)
        f = np.zeros(6)
        for k, con in enumerate(d.contact):
            a, b = map(int, con.geom)
            hand = a if a in rig.hand_geoms else b if b in rig.hand_geoms else None
            other = b if hand == a else a
            if hand is None or other not in rig.allowed:
                continue
            who = finger_id(rig, hand)
            mj.mj_contactForce(m, d, k, f)
            if who is None or f[0] <= LOAD_EPS:
                continue
            loads[who] += f[0]
            tangent[who] += np.hypot(f[1], f[2])
            mu[who] = min(mu[who], con.friction[0])
        use = np.where(loads > LOAD_EPS, tangent / (np.where(np.isfinite(mu), mu, 1.0) * np.maximum(loads, 1e-12)), 0.0)
        r = d.xmat[rig.palm].reshape(3, 3)
        relative = r.T @ (d.xpos[rig.tool] - d.xpos[rig.palm])
        return Reading(step, loads, use, float(np.linalg.norm(relative - reference)),
                       d.actuator_force[rig.drives].copy())


class FaultySensor(TactileSensor):
    """Negative control: from ``at_step`` the reading is NaN, frozen (stale), or missing."""

    def __init__(self, mode, at_step):
        if mode not in ("nan", "stale", "missing"):
            raise ValueError("unknown sensor fault")
        self.mode, self.at_step, self.last = mode, at_step, None

    def read(self, rig, step, reference):
        if step < self.at_step:
            self.last = super().read(rig, step, reference)
            return self.last
        if self.mode == "missing":
            return None
        if self.mode == "stale":
            return self.last
        bad = super().read(rig, step, reference)
        bad.slip_m = float("nan")
        return bad


@dataclass
class HoldController:
    """Tighten when the object starts to slide during the hold.

    Every ``PERIOD`` ms from lift to the end of hold it reads the sensor; an invalid or stale reading latches
    ``FeedbackFault``, after which adjustment stops and the last validated command is held. From
    ``ACTIVE_FROM`` (the start of the hold) it adds ``STEP_NM`` of squeeze when slip grew by more than
    ``SLIP_TRIGGER_M`` over the last ``WINDOW`` readings, a loaded digit uses more than ``FRICTION_USE`` of its
    friction cone, or fewer than two digits carry load. It never loosens below the Agent's grip, never passes
    the measured upper edge ``hi_nm``, and only tightens while every drive reads at most ``GUARD_NM``.

    v2 (docs/GRIP-01.md). The frozen v1 tightened from lift with a 3.5 N·m guard. Its run showed that the
    object settles in the hand by up to 1.8 mm per 50 ms during lift even in held grasps, so v1 squeezed to
    the range edge, and that one step can overshoot the drive reading by 0.27 N·m past the 3.6 N·m gate.
    """

    base_nm: float
    hi_nm: float
    sensor: TactileSensor = field(default_factory=TactileSensor)
    PERIOD = 10
    STEP_NM = 0.1
    WINDOW = 5
    SLIP_TRIGGER_M = 1e-4
    FRICTION_USE = 0.9
    GUARD_NM = 3.0
    STALE_LIMIT = 3
    ACTIVE_FROM = HOLD_START

    def __post_init__(self):
        if not (np.isfinite([self.base_nm, self.hi_nm]).all() and self.base_nm <= self.hi_nm):
            raise ValueError("grip outside its validated range")
        self.added_nm = 0.0
        self.status = "active"
        self.history, self.events = [], []
        self.refusals = {}
        self.stale = 0

    def refuse(self, reason, step):
        self.refusals[reason] = self.refusals.get(reason, 0) + 1
        if self.refusals[reason] == 1:
            self.events.append(dict(step=step, refused=reason))

    def update(self, step, rig, reference, hand, controls, sense, gains):
        """Squeeze to add, in drive radians, for this step's command."""
        if self.status != "active" or step < LIFT_START or (step - LIFT_START) % self.PERIOD:
            return sense * self.added_nm / gains
        reading = self.sensor.read(rig, step, reference)
        valid = (reading is not None and all(np.isfinite(np.atleast_1d(v)).all() for v in vars(reading).values()))
        if valid and self.history and reading.step <= self.history[-1].step:
            self.stale += 1          # no fresh sample: keep the command, and give up after a few
            if self.stale >= self.STALE_LIMIT:
                valid = False
            else:
                return sense * self.added_nm / gains
        if not valid:
            self.status = "FeedbackFault"
            self.events.append(dict(step=step, fault="FeedbackUnavailable"))
            return sense * self.added_nm / gains
        self.stale = 0
        self.history.append(reading)
        if step < self.ACTIVE_FROM:
            return sense * self.added_nm / gains
        past = self.history[-1 - self.WINDOW] if len(self.history) > self.WINDOW else self.history[0]
        sliding = reading.slip_m - past.slip_m > self.SLIP_TRIGGER_M
        straining = bool((reading.friction_use > self.FRICTION_USE).any())
        thin = np.count_nonzero(reading.loads_N > LOAD_EPS) < 2
        if sliding or straining or thin:
            want = self.added_nm + self.STEP_NM
            trial = controls + sense * want / gains
            if np.max(abs(reading.torque_Nm)) > self.GUARD_NM:
                self.refuse("DriveNearGate", step)
            elif self.base_nm + want > self.hi_nm + 1e-12:
                self.refuse("ValidatedRangeEdge", step)
            elif (trial < hand.bounds[:, 0]).any() or (trial > hand.bounds[:, 1]).any():
                self.refuse("JointLimit", step)
            else:
                self.added_nm = want
                self.events.append(dict(step=step, added_nm=round(want, 6),
                                        trigger="slip" if sliding else "friction" if straining else "digits"))
        return sense * self.added_nm / gains


def run_trial(scene, hand, c, closure, *, close=True, controller=None, release_after=True):
    """The hand_grasp_verify lift-hold-release trial, with an optional hold controller."""
    drive = WristDrive(1.0, CAP_NM, 550)
    rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
    m, d = rig.model, rig.data
    ids = rig.drives
    if not np.all(abs(m.actuator_gear[ids, 0]) == 1):
        raise ValueError("wrist drive recording expects unit hinge transmissions")
    m.actuator_forcelimited[ids] = True
    m.actuator_forcerange[ids] = [-drive.torque_cap_nm, drive.torque_cap_nm]
    m.actuator_gainprm[ids, 0] *= drive.gain_scale
    m.actuator_biasprm[ids, 1] *= drive.gain_scale
    m.actuator_biasprm[ids, 2] *= np.sqrt(drive.gain_scale)
    active_dofs = rig.qadr[hand.drivers]
    gains = m.actuator_gainprm[ids, 0].copy()
    opening, goal = np.asarray(c.opening), np.clip(np.asarray(c.controls), *hand.bounds.T)
    closure.validate(opening, goal, hand.bounds, hand.names)
    sense = squeeze_direction(hand, opening, goal)
    observed_hand, observed_support = set(), set()
    rig.initialize_hand(opening, APPROACH)
    gap = min(mj.mj_geomDistance(m, d, a, b, .5, None) for a in rig.hand_geoms for b in rig.object_geoms)
    cols = ("time_s", "qpos", "qvel", "ctrl", "relative_m", "relative_wxyz", "object_z_m",
            "bottom_m", "wrist_m", "digits", "support_N", "hand_N", "depth_m", "forbidden_count", "coupling_rad",
            "warnings", "drive_tracking_error", "drive_velocity", "drive_accel", "drive_position_force",
            "drive_damping_force", "drive_force", "joint_actuator_load", "coupling_load")
    trace = {name: [] for name in cols}
    digit_load = []
    contacts = []
    pair_parameters = {
        tuple(sorted((int(m.pair_geom1[i]), int(m.pair_geom2[i])))): (m.pair_dim[i], m.pair_friction[i])
        for i in range(m.npair)} if scene.independent_friction else {}
    reference = None
    sensor = TactileSensor()
    for index in range(END + 1):
        digits, support, load, depth, forbidden, records = contact_sample(rig, index)
        contacts.extend(records)
        if scene.support_friction is not None:
            for contact in d.contact:
                a, b = map(int, contact.geom)
                if (a in rig.object_geoms) == (b in rig.object_geoms):
                    continue
                other = b if a in rig.object_geoms else a
                if scene.independent_friction and (other in rig.hand_geoms or other in rig.support_geoms):
                    dim, friction = pair_parameters[tuple(sorted((a, b)))]
                    if contact.dim != dim or not np.allclose(contact.friction, friction, rtol=0., atol=1e-9):
                        raise RuntimeError("realized contact disagrees with explicit pair")
                if other in rig.hand_geoms:
                    observed_hand.add(float(contact.friction[0]))
                elif other in rig.support_geoms:
                    observed_support.add(float(contact.friction[0]))
        rotation = d.xmat[rig.palm].reshape(3, 3)
        relative = rotation.T @ (d.xpos[rig.tool] - d.xpos[rig.palm])
        quat = np.empty(4)
        mj.mju_negQuat(quat, d.xquat[rig.palm])
        mj.mju_mulQuat(quat, quat.copy(), d.xquat[rig.tool])
        q = d.qpos[rig.qadr]
        coupling = np.max(abs(q[hand.passive] - q[hand.parents] * hand.ratios))
        position = m.actuator_gainprm[ids, 0] * d.ctrl[ids] + m.actuator_biasprm[ids, 0]
        position += m.actuator_biasprm[ids, 1] * d.actuator_length[ids]
        damping = m.actuator_biasprm[ids, 2] * d.actuator_velocity[ids]
        equality_force = np.where(d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY, d.efc_force, 0.)
        coupling_load = np.zeros(m.nv)
        mj.mj_mulJacTVec(m, d, coupling_load, equality_force)
        values = (d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), relative, quat,
                  d.xpos[rig.tool, 2], bottom_height(rig), d.qpos[rig.wrist], digits, support, load, depth,
                  forbidden, coupling, d.warning.number.sum(),
                  d.ctrl[ids] - q[hand.drivers], d.qvel[active_dofs], d.qacc[active_dofs],
                  position, damping, d.actuator_force[ids], d.qfrc_actuator[rig.qadr], coupling_load[rig.qadr])
        for name, value in zip(cols, values):
            trace[name].append(value)
        if index == LIFT_START:
            reference = relative.copy()
        digit_load.append(sensor.read(rig, index, relative).loads_N if index >= LIFT_START else np.zeros(5))
        if index == END:
            break
        height = APPROACH * (1 - ramp(index, 150, 650)) + LIFT * ramp(index, LIFT_START, 650)
        controls = closure.at((index - CLOSE_START) / drive.closing_steps if close else 0.)
        if controller is not None and close:
            controls = controls + controller.update(index, rig, reference, hand, controls, sense, gains)
        rig.command(controls, height)
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
    trace = {key: np.asarray(values) for key, values in trace.items()}
    trace["contacts"] = np.asarray(contacts).reshape(-1, 16)
    trace["geom_names"] = np.array([m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)])
    trace["initial_gap_m"] = np.asarray(gap)
    if scene.support_friction is not None:
        trace["measured_hand_mu"] = np.array(sorted(observed_hand))
        trace["measured_support_mu"] = np.array(sorted(observed_support))
        if (not np.allclose(trace["measured_hand_mu"], scene.friction, rtol=0, atol=1e-9)
                or not np.allclose(trace["measured_support_mu"], scene.support_friction, rtol=0, atol=1e-9)):
            raise RuntimeError("observed contact friction disagrees with wrist policy")
    trace["digit_load_N"] = np.asarray(digit_load)
    gate = evaluate_trace(trace, gap)
    out = dict(gate=gate, trace=trace, release=None)
    if close and release_after:
        extra = release(rig, c)
        out["release"] = extra["result"]
        trace.update(extra["trace"])
    return out


def replay(scene, hand, c, trace):
    """Replay only the recorded commands, lift-hold then release, in a fresh model. Largest state error."""
    rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
    m, d = rig.model, rig.data
    m.actuator_forcelimited[rig.drives] = True
    m.actuator_forcerange[rig.drives] = [-CAP_NM, CAP_NM]
    d.qpos[:] = trace["qpos"][0]
    d.ctrl[:] = trace["ctrl"][0]
    mj.mj_forward(m, d)
    worst = 0.0
    for i in range(1, len(trace["qpos"])):
        d.ctrl[:] = trace["ctrl"][i]
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        worst = max(worst, float(np.max(abs(d.qpos - trace["qpos"][i]))))
    if "release_ctrl" in trace:
        # The release starts from the state recorded at END; its first command follows that state.
        for ctrl, qpos in zip(trace["release_ctrl"], trace["release_qpos"]):
            d.ctrl[:] = ctrl
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
            worst = max(worst, float(np.max(abs(d.qpos - qpos))))
    return worst


def case_passed(result):
    """The hand_grasp_verify success rule for one closed case."""
    trace = result["trace"]
    peak = float(abs(trace["drive_force"][1500:]).max())
    return bool(result["gate"].success and result["release"] and result["release"]["success"]
                and peak < DRIVE_MARGIN_NM), peak


def summarize(result, *, gesture_id=None, offset_nm=0.0, controller=None, replay_error=None):
    """What the Agent reads after a trial: held or not, slip, load per digit, torque headroom, loop status."""
    gate, trace = result["gate"], result["trace"]
    passed, peak = case_passed(result)
    hold = trace["digit_load_N"][HOLD_START:]
    mean = hold.mean(axis=0)
    total = float(mean.sum())
    loop = dict(status="off")
    if controller is not None:
        loop = dict(status=controller.status, added_nm=round(controller.added_nm, 6),
                    adjustments=sum("added_nm" in e for e in controller.events),
                    refusals=dict(controller.refusals), events=controller.events[:20])
    return dict(
        held=passed, gesture_id=gesture_id, grip_offset_nm=offset_nm,
        failures=list(gate.failures) + (result["release"]["failures"] if result["release"] else ["NoRelease"])
        + ([] if peak < DRIVE_MARGIN_NM else ["DrivePeakAtGate"]),
        slip_mm=round(1000 * gate.max_slip_m, 3), rotation_deg=round(float(np.degrees(gate.max_rotation_rad)), 3),
        min_hold_digits=gate.min_hold_digits,
        finger_load_N={f: round(float(v), 4) for f, v in zip(FINGERS, mean)},
        finger_share={f: round(float(v) / total, 4) if total > 0 else 0.0 for f, v in zip(FINGERS, mean)},
        drive_peak_nm=round(peak, 4), margin_to_cap_nm=round(CAP_NM - peak, 4),
        margin_to_gate_nm=round(DRIVE_MARGIN_NM - peak, 4),
        closed_loop=loop, replay_max_qpos_error=replay_error,
        sensor=SENSOR, evidence_level="oracle_wrist_mujoco")
