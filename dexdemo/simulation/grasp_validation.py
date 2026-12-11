"""Independent continuous MuJoCo lift trials on the vertical O6 wrist rig."""
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import FingerClosure

from .grasp_scene import APPROACH, LIFT, GraspModel


CLOSE_START, LIFT_START, HOLD_START, END = 850, 1500, 2200, 5200
LOAD_EPS = 1e-4
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class GraspValidation:
    success: bool
    failures: tuple[str, ...]
    separation_m: float
    hold_height_m: float
    max_slip_m: float
    max_rotation_rad: float
    min_hold_digits: int
    max_penetration_m: float
    max_coupling_rad: float


@dataclass(frozen=True)
class WristDrive:
    """Simulation-only settings in the O6 actuator transmission coordinates."""

    gain_scale: float
    torque_cap_nm: float
    closing_steps: int = 550

    def __post_init__(self):
        if (not np.isfinite([self.gain_scale, self.torque_cap_nm]).all()
                or min(self.gain_scale, self.torque_cap_nm) <= 0
                or type(self.closing_steps) is not int
                or not 1 <= self.closing_steps <= LIFT_START - CLOSE_START):
            raise ValueError("invalid finite wrist drive limits or closing duration")


def ramp(index, start, duration):
    t = np.clip((index-start)/duration, 0, 1)
    return t*t*(3-2*t)


def finger_id(rig, geom):
    """Index of the O6 digit on a wrist-rig or C1 hand collision geom."""
    body = rig.model.body(rig.model.geom_bodyid[geom]).name.split("_")
    if len(body) > 1 and body[1] in FINGERS:
        return FINGERS.index(body[1])
    return None


def contact_sample(rig, index):
    m, d = rig.model, rig.data
    digits, records, forbidden = set(), [], set()
    support = depth = hand_load = 0.
    for number, contact in enumerate(d.contact):
        a, b = map(int, contact.geom)
        object_hand = False
        force = np.zeros(6)
        mj.mj_contactForce(m, d, number, force)
        depth = max(depth, -contact.dist)
        if a in rig.hand_geoms or b in rig.hand_geoms:
            other = b if a in rig.hand_geoms else a
            hand_geom = a if a in rig.hand_geoms else b
            if other not in rig.allowed and (contact.dist < -1e-5 or force[0] > LOAD_EPS):
                forbidden.add((a, b))
            if other in rig.object_geoms:
                object_hand = True
                hand_load += force[0]
                if other in rig.allowed and force[0] > LOAD_EPS:
                    digit = finger_id(rig, hand_geom)
                    if digit is not None:
                        digits.add(digit)
        if not object_hand and (a in rig.object_geoms) != (b in rig.object_geoms):
            other = b if a in rig.object_geoms else a
            if m.geom(other).name.startswith("obstacle_") and (contact.dist < -1e-5 or force[0] > LOAD_EPS):
                forbidden.add((a, b))
            support += force[0]
        records.append((index, a, b, *contact.pos, *contact.frame[:3], *force, contact.dist))
    return len(digits), support, hand_load, depth, len(forbidden), records


def bottom_height(rig):
    """Lowest collision point over the complete free object, including tool tips."""
    model, data = rig.model, rig.data
    lowest = []
    for geom in rig.object_geoms:
        up = data.geom_xmat[geom].reshape(3, 3)[2]
        z = data.geom_xpos[geom, 2]
        size = model.geom_size[geom]
        kind = model.geom_type[geom]
        if kind == mj.mjtGeom.mjGEOM_BOX:
            extent = abs(up) @ size
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            extent = size[0] + abs(up[2])*size[1]
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            extent = np.linalg.norm(up[:2])*size[0] + abs(up[2])*size[1]
        elif kind == mj.mjtGeom.mjGEOM_SPHERE:
            extent = size[0]
        elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
            extent = np.linalg.norm(up*size)
        elif kind == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[start:start+model.mesh_vertnum[mesh]]
            extent = -min(vertices @ up)
        else:
            raise ValueError("unsupported object collision geometry")
        lowest.append(z - extent)
    return min(lowest)


def validate_grasp(scene, hand, candidate, *, close=True, preload=.025, drive=None, closure=None,
                   execution=None, after_hold=None):
    """Run from a fresh separated initial state. Update only actuator targets."""
    if execution is not None and after_hold is not None:
        raise ValueError("release continuation requires the standalone lift trial")
    if not np.isfinite(preload) or not 0 <= preload <= .15:
        raise ValueError("invalid preload in radians")
    rig = GraspModel(scene, hand, candidate.position, candidate.xyzw,
                     approach_axis=candidate.approach_axis)
    m, d = rig.model, rig.data
    drive_columns = ("drive_tracking_error", "drive_velocity", "drive_accel",
                     "drive_position_force", "drive_damping_force", "drive_force",
                     "joint_actuator_load", "coupling_load")
    if drive is not None:
        ids = rig.drives
        gear = m.actuator_gear[ids, 0]
        if not np.all(abs(gear) == 1):
            raise ValueError("wrist drive recording expects unit hinge transmissions")
        m.actuator_forcelimited[ids] = True
        m.actuator_forcerange[ids] = [-drive.torque_cap_nm, drive.torque_cap_nm]
        m.actuator_gainprm[ids, 0] *= drive.gain_scale
        m.actuator_biasprm[ids, 1] *= drive.gain_scale
        m.actuator_biasprm[ids, 2] *= np.sqrt(drive.gain_scale)
        active_dofs = rig.qadr[hand.drivers]
    observed_hand, observed_support = set(), set()
    opening = np.asarray(candidate.opening)
    target = np.asarray(candidate.controls)
    goal = np.clip(target + preload*np.sign(target-opening), *hand.bounds.T)
    if closure is not None:
        if not isinstance(closure, FingerClosure):
            raise ValueError("invalid fixed-palm closure")
        closure.validate(opening, goal, hand.bounds, hand.names)
    rig.initialize_hand(opening, APPROACH)
    gap = min(mj.mj_geomDistance(m, d, a, b, .5, None)
              for a in rig.hand_geoms for b in rig.object_geoms)
    cols = ("time_s", "qpos", "qvel", "ctrl", "relative_m", "relative_wxyz", "object_z_m",
            "bottom_m", "wrist_m", "digits", "support_N", "hand_N", "depth_m", "forbidden_count", "coupling_rad", "warnings")
    if drive is not None:
        cols += drive_columns
    trace = {name: [] for name in cols}
    contacts = []
    if execution is not None:
        from .contact_execution import oracle, WAIT
        if drive is None or drive.closing_steps != 550 or closure is None:
            raise ValueError("CTRL-01 requires the frozen drive and closure")
    pair_parameters = {
        tuple(sorted((int(m.pair_geom1[i]), int(m.pair_geom2[i])))):
        (m.pair_dim[i], m.pair_friction[i])
        for i in range(m.npair)
    } if scene.independent_friction else {}
    progressive = hasattr(execution,"observe_rig")
    for index in range(END + (WAIT if execution is not None else 0) + (350 if progressive else 0) + 1):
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
        coupling = np.max(abs(q[hand.passive]-q[hand.parents]*hand.ratios))
        values = (d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), relative, quat,
                  d.xpos[rig.tool, 2], bottom_height(rig), d.qpos[rig.wrist], digits, support, load, depth,
                  forbidden, coupling, d.warning.number.sum())
        if drive is not None:
            position = m.actuator_gainprm[ids, 0]*d.ctrl[ids] + m.actuator_biasprm[ids, 0]
            position += m.actuator_biasprm[ids, 1]*d.actuator_length[ids]
            damping = m.actuator_biasprm[ids, 2]*d.actuator_velocity[ids]
            equality_force = np.where(d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY, d.efc_force, 0.)
            coupling_load = np.zeros(m.nv)
            mj.mj_mulJacTVec(m, d, coupling_load, equality_force)
            values += (d.ctrl[ids] - q[hand.drivers], d.qvel[active_dofs], d.qacc[active_dofs],
                       position, damping, d.actuator_force[ids], d.qfrc_actuator[rig.qadr],
                       coupling_load[rig.qadr])
        for name, value in zip(cols, values):
            trace[name].append(value)
        lift_start = LIFT_START
        if execution is not None:
            obs = oracle(rig,records,relative,quat,coupling,forbidden or depth>.002)
            if progressive:
                execution.observe_rig(index,obs,rig,support)
            else:
                execution.observe(index,obs)
            if close:
                execution.adjust(index,obs,rig,opening,goal,preload,closure)
            if execution.abort:
                break
            lift_start = execution.lift if execution.lift is not None else END+WAIT+1
        if index == lift_start + END-LIFT_START:
            break
        closing_steps = 550 if drive is None else drive.closing_steps
        progress = ramp(index, CLOSE_START, closing_steps) if close else 0.
        height = APPROACH*(1-ramp(index, 150, 650)) + LIFT*ramp(index, lift_start, 650)
        if progressive and execution.micro is not None:
            height = .003*ramp(index,execution.micro,200)+(LIFT-.003)*ramp(index,lift_start,650)
        if closure is None:
            controls = opening + progress*(goal-opening)
        else:
            controls = closure.at((index-CLOSE_START)/closing_steps if close else 0.)
        if execution is not None:
            controls = controls + execution.command_offset(index)
        rig.command(controls, height)
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
    trace = {key: np.asarray(values) for key, values in trace.items()}
    trace["contacts"] = np.asarray(contacts).reshape(-1, 16)
    trace["geom_names"] = np.array([m.geom(i).name or m.body(m.geom_bodyid[i]).name
                                    for i in range(m.ngeom)])
    trace["initial_gap_m"] = np.asarray(gap)
    if scene.support_friction is not None:
        trace["measured_hand_mu"] = np.array(sorted(observed_hand))
        trace["measured_support_mu"] = np.array(sorted(observed_support))
        if (not np.allclose(trace["measured_hand_mu"], scene.friction, rtol=0, atol=1e-9)
                or not np.allclose(trace["measured_support_mu"], scene.support_friction, rtol=0, atol=1e-9)):
            raise RuntimeError("observed contact friction disagrees with wrist policy")
    if execution is not None:
        trace["contact_observations"] = np.asarray(execution.samples)
        if execution.abort:
            return None, trace
        phases = (CLOSE_START, execution.lift, execution.lift+HOLD_START-LIFT_START)
        execution.enter("Verify",index)
        return evaluate_trace(trace,gap,phases=phases),trace
    result = evaluate_trace(trace, gap)
    if after_hold is not None:
        after_hold(rig)
    return result, trace


def evaluate_trace(trace, gap, *, phases=(CLOSE_START, LIFT_START, HOLD_START),
                   approach_start=0, displacement=None, joint_limits=None, joint_speed=None):
    """Recompute the acceptance gates from the full 1 ms trajectory."""
    close_start, lift_start, hold_start = phases
    hold = slice(hold_start, None)
    loaded = slice(lift_start, None)
    if displacement is None:
        displacement = trace["wrist_m"]
    slip = np.linalg.norm(trace["relative_m"][loaded]-trace["relative_m"][lift_start], axis=1)
    dot = trace["relative_wxyz"][loaded] @ trace["relative_wxyz"][lift_start]
    angle = 2*np.arccos(np.clip(abs(dot), 0, 1))
    height = trace["bottom_m"][hold] - trace["bottom_m"][close_start]
    minimum_digits = int(trace["digits"][hold].min())
    failures = []
    if (gap < .020 or np.any(trace["hand_N"][:close_start] > LOAD_EPS)
            or not np.any(trace["support_N"][100:150] > LOAD_EPS)
            or displacement[approach_start] - displacement[close_start] < .080):
        failures.append("InitialSeparationOrSupport")
    if trace["forbidden_count"].any() or trace["depth_m"].max() > .002:
        failures.append("CollisionDetected")
    if trace["digits"][lift_start] < 2 or minimum_digits < 2 or not trace["digits"][loaded].all():
        failures.append("InsufficientContactForce")
    if (height.min() < .020 or displacement[hold_start] - displacement[lift_start] < .020
            or np.any(trace["support_N"][hold] > LOAD_EPS)
            or slip.max() > .005 or angle.max() > np.deg2rad(15)):
        failures.append("ObjectSlip")
    if trace["coupling_rad"].max() > .020:
        failures.append("JointConstraintViolation")
    if joint_limits is not None:
        q = trace["qpos"][:, :len(joint_limits)]
        if np.any((q < joint_limits[:, 0] - 1e-4) | (q > joint_limits[:, 1] + 1e-4)):
            failures.append("ArmJointLimit")
        if np.any(abs(trace["qvel"][:, :len(joint_speed)]) > joint_speed + 1e-4):
            failures.append("ArmJointVelocity")
    samples = len(trace["time_s"])
    if (samples-hold_start < 3001 or trace["warnings"].any() or not np.isfinite(trace["qpos"]).all()
            or not np.isfinite(trace["qvel"]).all()
            or not np.allclose(trace["time_s"], np.arange(samples)*.001, rtol=0, atol=1e-9)):
        failures.append("UnstableSimulation")
    return GraspValidation(not failures, tuple(failures), float(gap), float(height.min()),
                           float(slip.max()), float(angle.max()), minimum_digits,
                           float(trace["depth_m"].max()), float(trace["coupling_rad"].max()))
