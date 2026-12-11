"""Compose a passive grasp fixture with the P4 seven-axis collision model."""
from dataclasses import replace
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import ArmIK, FingerClosure, edge_free, find_path, pose_error, time_path
from scripts.p4a3_arm.adapter import LIMITS, SDK_DEG, SIGN
from scripts.p4a3_arm.collision import build_xml
from .arm_o6 import URDF
from .grasp_scene import APPROACH, LIFT, PALM, GraspModel, numbers
from .grasp_validation import LOAD_EPS, bottom_height, contact_sample, evaluate_trace

BASE_M = (-.273197, -.674377, 0.)
ARM_LIMITS = np.sort(np.deg2rad(SDK_DEG)*SIGN[:, None], axis=1)
ARM_LIMITS = np.c_[np.maximum(ARM_LIMITS[:, 0], LIMITS[:, 0]),
                    np.minimum(ARM_LIMITS[:, 1], LIMITS[:, 1])]
P4_IK_SEED = np.array([-1.336789, -1.341315, 2.354493, -1.194652, 2.79394, -.347435, -.632446])


WORLD_UP = np.array([0., 0., 1.])


def phase_palm_target(pose, distance, outward=None):
    axis = WORLD_UP if outward is None else np.asarray(outward, dtype=float)
    if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1.) or axis[2] <= 0:
        raise ValueError("expected unit approach axis with positive vertical component")
    target = np.array(pose, copy=True)
    target[:3, 3] += distance * axis
    return target


def certify_sweep(distances, travel_bound, *, clearance=0., max_depth=12):
    """Certify each subinterval with a midpoint distance and a displacement bound."""
    pending = [(0., 1., 0)]
    while pending:
        left, right, depth = pending.pop()
        mid = (left + right) / 2
        measured = distances(mid)
        if not np.isfinite(measured).all() or np.any(measured < clearance):
            return False
        if np.all(measured - (right - left) / 2 * travel_bound >= clearance):
            continue
        if depth == max_depth:
            return False
        pending.extend(((mid, right, depth + 1), (left, mid, depth + 1)))
    return True


def fixed_closure_clear(rig, scratch, opening, grip, blocked, *, diagnostics=None, query_budget=None):
    m = rig.model
    # Sum bounds for serial hinge rotations. Downstream link offsets and the
    # local geom bounding sphere cover every vertex for every intermediate pose.
    changes = dict(zip(rig.qadr, abs(rig.hand.expand(grip) - rig.hand.expand(opening))))
    travel = np.zeros(m.ngeom)
    for geom in rig.hand_geoms:
        body = m.geom_bodyid[geom]
        radius = m.geom_rbound[geom] + np.linalg.norm(m.geom_pos[geom])
        while body:
            for joint in range(m.body_jntadr[body], m.body_jntadr[body] + m.body_jntnum[body]):
                change = changes.get(m.jnt_qposadr[joint], 0.)
                if change:
                    if m.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE:
                        raise ValueError("ClosureNonHinge")
                    travel[geom] += change * (radius + np.linalg.norm(m.jnt_pos[joint]))
                # A downstream hinge at a nonzero local anchor also moves
                # the body origin by at most twice the anchor offset.
                if m.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE:
                    radius += 2 * np.linalg.norm(m.jnt_pos[joint])
            radius += np.linalg.norm(m.body_pos[body])
            body = m.body_parentid[body]

    excluded = set(m.exclude_signature)
    explicit = {tuple(sorted(pair)) for pair in zip(m.pair_geom1, m.pair_geom2)}
    parent_filter = not (m.opt.disableflags & mj.mjtDisableBit.mjDSBL_FILTERPARENT)
    pairs, bounds = [], []
    for a in sorted(rig.hand_geoms):
        for b in range(m.ngeom):
            if (b in rig.hand_geoms and b <= a) or b in rig.allowed:
                continue
            bound = travel[a] + travel[b]
            if not bound:
                continue
            pair = tuple(sorted((a, b)))
            body_a, body_b = map(int, m.geom_bodyid[[a, b]])
            weld_a, weld_b = map(int, m.body_weldid[[body_a, body_b]])
            lo, hi = sorted((body_a, body_b))
            if pair not in explicit:
                masks = ((m.geom_contype[a] & m.geom_conaffinity[b])
                         or (m.geom_contype[b] & m.geom_conaffinity[a]))
                parents = weld_a and weld_b and (
                    m.body_weldid[m.body_parentid[weld_a]] == weld_b
                    or m.body_weldid[m.body_parentid[weld_b]] == weld_a)
                if not masks or weld_a == weld_b or (lo << 16 | hi) in excluded or (parent_filter and parents):
                    continue
            pairs.append(pair)
            bounds.append(bound)

    def distances(t):
        if query_budget is not None:
            if query_budget[0] <= 0:
                return np.full(len(pairs) or 1, -np.inf)
            query_budget[0] -= 1
        if diagnostics is not None:
            diagnostics["closure_queries"] = diagnostics.get("closure_queries", 0) + 1
        scratch.qpos[rig.qadr] = rig.hand.expand((1 - t) * opening + t * grip)
        mj.mj_forward(m, scratch)
        values = np.array([mj.mj_geomDistance(m, scratch, a, b, .1, None) for a, b in pairs])
        if hasattr(rig, "separation_bounds") and len(values):
            values=np.maximum(values,rig.separation_bounds(scratch,pairs,values))
        if diagnostics is not None and len(values):
            index = int(np.argmin(values))
            margin = float(values[index])
            if margin < diagnostics.get("closure_distance_m", float("inf")):
                diagnostics["closure_distance_m"] = margin
                diagnostics["closure_nearest_pair"] = [
                    m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in pairs[index]
                ]
        if blocked(scratch):
            return np.full(len(pairs) or 1, -np.inf)
        return values

    return certify_sweep(distances, np.asarray(bounds), clearance=-1e-5)


class ArmGraspScene:
    def __init__(self, scene, hand, *, base=BASE_M, gains=(4000., 180.)):
        root = ET.fromstring(build_xml())
        rig_xml = ET.fromstring(scene.fixture_xml)
        root.find("option").set("timestep", ".001")
        world = root.find("worldbody")
        world.find("body[@name='base_link']").set("pos", numbers(base))
        world.extend(rig_xml.find("worldbody"))
        if rig_xml.find("asset") is not None:
            root.find("asset").extend(rig_xml.find("asset"))
        flange = world.find(".//body[@name='joint7_Link']")
        spacer = ET.SubElement(flange, "body", name="arm_spacer")
        ET.SubElement(spacer, "geom", name="mount_proxy", type="cylinder", size=".018 .05",
                      pos="0 0 -.05", mass=".08")
        for box in scene.obstacles:
            ET.SubElement(world, "geom", name="obstacle_"+box.name, type="box",
                          pos=numbers(box.center), size=numbers(box.half_size))
        if len(gains) != 2 or not np.isfinite(gains).all() or min(gains) <= 0:
            raise ValueError("invalid simulation actuator gains")
        for motor in list(root.find("actuator"))[:7]:
            motor.attrib.update(kp=str(gains[0]), kv=str(gains[1]))
        if scene.independent_friction:
            from .grasp_scene import descendants as body_mask
            for index, geom in enumerate(root.findall(".//worldbody//geom")):
                if "name" not in geom.attrib:
                    geom.set("name", f"arm_phy_geom_{index}")
            draft = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=dict(scene.assets))
            scene._add_contact_pairs(root, draft, body_mask(draft, draft.body("tool").id),
                                     robot_bodies=body_mask(draft, draft.body("base_link").id))
        self.model = m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"),
                                                   assets=dict(scene.assets))
        self.data = mj.MjData(m)
        self.hand = hand
        self.fixture = scene
        if m.nu != 13 or m.neq != 5 or not np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT):
            raise ValueError("invalid joint drive or coupling topology")
        self.palm, self.tool = m.body(PALM).id, m.body("tool").id
        free = m.joint("tool_free")
        self.object_start = int(free.qposadr[0])
        if (free.type[0] != mj.mjtJoint.mjJNT_FREE or m.jnt_bodyid[free.id] != self.tool
                or np.any(m.body_gravcomp[m.body_rootid == self.tool])):
            raise ValueError("target must have a passive free joint")
        self.flange = m.body("joint7_Link").id
        self.mount = np.eye(4)
        mount_rotation = np.empty(9)
        mj.mju_quat2Mat(mount_rotation, m.body_quat[self.palm])
        self.mount[:3, :3], self.mount[:3, 3] = mount_rotation.reshape(3, 3), m.body_pos[self.palm]
        self.qadr = [m.joint(hand.m.joint(i).name).qposadr[0] for i in range(11)]
        self.drives = [m.actuator(name+"_drive").id for name in hand.names]
        self.allowed = {m.geom(name).id for name in scene.allowed_regions}

        def descendants(body):
            nodes = {body}
            for i, parent in enumerate(m.body_parentid):
                if parent in nodes:
                    nodes.add(i)
            return {int(g) for g in np.flatnonzero(m.geom_contype | m.geom_conaffinity)
                    if m.geom_bodyid[g] in nodes}

        self.hand_geoms = descendants(self.palm)
        self.object_geoms = descendants(self.tool)
        self.robot = descendants(m.body("base_link").id)
        if not self.allowed <= self.object_geoms:
            raise ValueError("grasp regions must belong to the target")
        speed = np.array([float(j.find("limit").get("velocity")) for j in ET.parse(URDF).findall("joint")])
        self.velocity = np.minimum(speed, .65)
        self.hardware_velocity = speed

    def blocked(self, data, *, allow_grasp, dynamic=False):
        for i, contact in enumerate(data.contact):
            a, b = map(int, contact.geom)
            if not (a in self.robot or b in self.robot):
                continue
            if ((a in self.hand_geoms and b in self.allowed) or
                    (b in self.hand_geoms and a in self.allowed)) and allow_grasp:
                continue
            # The fixture ground is an external plane and the robot base is stationary.
            names = {self.model.body(self.model.geom_bodyid[g]).name for g in (a, b)}
            if names == {"base_link", "world"} and any(
                    self.model.geom_type[g] == mj.mjtGeom.mjGEOM_PLANE for g in (a, b)):
                continue
            force = np.zeros(6)
            if dynamic:
                mj.mj_contactForce(self.model, data, i, force)
            if contact.dist < -1e-5 or force[0] > LOAD_EPS:
                return True
        return False

    def closure_clear(self, scratch, opening, grip, *, diagnostics=None, query_budget=None):
        return fixed_closure_clear(self, scratch, opening, grip,
                                   lambda data: self.blocked(data, allow_grasp=True),
                                   diagnostics=diagnostics, query_budget=query_budget)

    def plan(self, candidate, start, *, current_hand=None, preload=.004, seed=0, diagnostics=None,
             closure_fractions=None, closure_budget=None):
        start = np.asarray(start, dtype=float)
        if start.shape != (7,) or not np.isfinite(start).all() or np.any(
                (start < ARM_LIMITS[:, 0]) | (start > ARM_LIMITS[:, 1])):
            raise ValueError("InitialJointLimit")
        if candidate.failures:
            raise ValueError("UnsupportedOrRejectedCandidate")
        if not np.isfinite(preload) or not 0 <= preload <= .15:
            raise ValueError("InvalidPreload")
        m = self.model
        scratch = mj.MjData(m)
        # The object follows physics in this separate oracle settling run. The
        # sampled collision model alone transports the settled geometry during lift.
        oracle = GraspModel(self.fixture, self.hand, (0., 0., .35), (0., 0., 0., 1.))
        oracle.initialize_hand(self.hand.bounds[:, 0], APPROACH)
        mj.mj_step(oracle.model, oracle.data, nstep=250)
        oracle_adr = oracle.model.joint("tool_free").qposadr[0]
        settled = oracle.data.qpos[oracle_adr:].copy()
        scratch.qpos[self.object_start:] = settled
        opening, target = np.asarray(candidate.opening), np.asarray(candidate.controls)
        current = opening if current_hand is None else np.asarray(current_hand, dtype=float)
        self.hand.expand(current)
        grip = np.clip(target+preload*np.sign(target-opening), *self.hand.bounds.T)
        closure = None
        if closure_fractions is not None:
            fractions = np.asarray(closure_fractions, dtype=float)
            if fractions.shape != (6,) or not np.all((0 <= fractions) & (fractions <= 1)):
                raise ValueError("invalid six-channel closure fractions")
            closure = FingerClosure((0., .5, 1.), (opening, opening+fractions*(grip-opening), grip),
                                    channels=self.hand.names)
            closure.validate(opening, grip, self.hand.bounds, self.hand.names)
        quat = np.roll(candidate.xyzw, 1)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, quat)
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rotation.reshape(3, 3), candidate.position
        outward = candidate.approach_axis
        pregrasp = phase_palm_target(pose, APPROACH, outward)
        inverse_mount = np.linalg.inv(self.mount)
        ik = ArmIK(m, ARM_LIMITS, self.flange)

        def collision_free(q, hand=opening, grasp=False, object_rise=0.):
            scratch.qpos[:7] = q
            scratch.qpos[self.qadr] = self.hand.expand(hand)
            scratch.qpos[self.object_start+2] = settled[2] + object_rise
            mj.mj_forward(m, scratch)
            return not self.blocked(scratch, allow_grasp=grasp)

        if not all(collision_free(start, u) for u in np.linspace(current, opening, 18)):
            raise ValueError("InitialCollision")
        errors = []
        diagnostics = {} if diagnostics is None else diagnostics
        diagnostics.update(ik_seeds=0, ik_calls=0, first_approach_ik_passes=0,
                           approach_ik_passes=0, closure_checks=0, closure_rejections=0,
                           path_searches=0)
        rng = np.random.default_rng(seed)
        for guess in [start, P4_IK_SEED, *rng.uniform(*ARM_LIMITS.T, (10, 7))]:
            try:
                targets = []
                q = guess
                diagnostics["ik_seeds"] += 1
                for u in np.linspace(1., 0., 22):
                    goal = pose.copy()
                    goal[:3, 3] += u * (pregrasp[:3, 3] - pose[:3, 3])
                    diagnostics["ik_calls"] += 1
                    q = ik.solve(goal@inverse_mount, q)
                    targets.append(q)
                    if len(targets) == 1:
                        diagnostics["first_approach_ik_passes"] += 1
                diagnostics["approach_ik_passes"] += 1
                if not all(edge_free(a, b, collision_free) for a, b in zip(targets, targets[1:])):
                    raise ValueError("ApproachCollision")
                closed = targets[-1]
                collision_free(closed)
                diagnostics["closure_checks"] += 1
                if closure is None:
                    segments = ((opening, grip),)
                else:
                    segments = zip(closure.positions, closure.positions[1:])
                if not all(self.closure_clear(scratch, np.asarray(a), np.asarray(b),
                                              diagnostics=diagnostics if closure_budget is not None else None,
                                              query_budget=closure_budget) for a, b in segments):
                    diagnostics["closure_rejections"] += 1
                    raise ValueError("ClosureCollision")
                lift = [closed]
                q = closed
                for h in np.linspace(0., LIFT, 14)[1:]:
                    goal = phase_palm_target(pose, h)
                    diagnostics["ik_calls"] += 1
                    q = ik.solve(goal@inverse_mount, q)
                    previous_h = h-LIFT/13
                    subdivisions = max(2, int(np.ceil(np.max(abs(q-lift[-1]))/.016))+1)
                    for qs, rise in zip(np.linspace(lift[-1], q, subdivisions),
                                        np.linspace(previous_h, h, subdivisions)):
                        if not collision_free(qs, grip, True, rise):
                            raise ValueError("LiftCollision")
                    lift.append(q)
                diagnostics["path_searches"] += 1
                transit = find_path(start, targets[0], ARM_LIMITS, collision_free, seed=seed)
                return dict(transit=time_path(transit, self.velocity, minimum_total=1.0),
                            approach=time_path(targets, self.velocity, minimum_total=.95),
                            lift=time_path(lift, self.velocity, minimum_total=.88),
                            opening=opening, initial_hand=current, grip=grip, palm_target=pose,
                            **({"finger_closure": closure} if closure is not None else {}),
                            **({"approach_outward": np.asarray(outward)} if outward is not None else {}))
            except ValueError as exc:
                errors.append(str(exc))
                if str(exc) == "KinematicUnreachable" and closure_budget is not None:
                    residual = ik.failure_residual
                    metric = np.linalg.norm(residual[:3]) + .05*np.linalg.norm(residual[3:])
                    if metric < diagnostics.get("ik_residual_metric", float("inf")):
                        diagnostics["ik_residual_metric"] = float(metric)
                        diagnostics["ik_residual_m_rad"] = residual.tolist()
        raise ValueError("NoJointPlan:"+",".join(dict.fromkeys(errors)))

    def run(self, plan, *, close=True, grasp_settle_s=.10, telemetry=False):
        if not np.isfinite(grasp_settle_s) or grasp_settle_s < 0:
            raise ValueError("invalid grasp settling duration")
        closure = plan.get("finger_closure")
        if closure is not None:
            if not isinstance(closure, FingerClosure):
                raise ValueError("invalid fixed-palm closure")
            closure.validate(plan["opening"], plan["grip"], self.hand.bounds, self.hand.names)
        m, d = self.model, self.data
        mj.mj_resetData(m, d)
        d.qpos[:7] = plan["transit"].positions[0]
        d.qpos[self.qadr] = self.hand.expand(plan["initial_hand"])
        d.ctrl[:7], d.ctrl[self.drives] = d.qpos[:7], plan["initial_hand"]
        mj.mj_forward(m, d)
        gap = min(mj.mj_geomDistance(m, d, a, b, .7, None)
                  for a in self.hand_geoms for b in self.object_geoms)
        # Prefix transit, then preserve A's phase thresholds through a time-indexed view.
        transit_end = .25+plan["transit"].duration
        close_t = transit_end+plan["approach"].duration+.1
        lift_t = close_t+.62+grasp_settle_s
        hold_t = lift_t+plan["lift"].duration+.13
        phases = np.ceil(np.array([transit_end, close_t, lift_t, hold_t])*1000).astype(int)
        transit_i, close_i, lift_i, hold_i = phases
        end = hold_i+3000
        trace_fields = ("time_s", "qpos", "qvel", "ctrl", "relative_m", "relative_wxyz", "bottom_m",
                        "palm_m", "digits", "support_N", "hand_N", "depth_m", "forbidden_count",
                        "coupling_rad", "warnings")
        if telemetry:
            trace_fields += ("hand_error_rad", "hand_force_nm", "hand_force_margin_nm")
            limited = m.actuator_forcelimited[self.drives].astype(bool)
            force_range = m.actuator_forcerange[self.drives][limited]
        trace = {key: [] for key in trace_fields}
        contacts = []
        for i in range(end+1):
            digits, support, load, depth, forbidden, records = contact_sample(self, i)
            contacts.extend(records)
            forbidden += self.blocked(d, allow_grasp=i >= close_i, dynamic=True)
            relative = d.xmat[self.palm].reshape(3, 3).T@(d.xpos[self.tool]-d.xpos[self.palm])
            quat = np.empty(4)
            mj.mju_negQuat(quat, d.xquat[self.palm])
            mj.mju_mulQuat(quat, quat.copy(), d.xquat[self.tool])
            q = d.qpos[self.qadr]
            coupling = max(abs(q[self.hand.passive]-q[self.hand.parents]*self.hand.ratios))
            values = (d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), relative, quat,
                      bottom_height(self), d.xpos[self.palm].copy(), digits, support, load, depth,
                      forbidden, coupling, sum(d.warning.number))
            if telemetry:
                force = d.actuator_force[self.drives]
                values += (d.ctrl[self.drives] - d.actuator_length[self.drives], force.copy(),
                           np.minimum(force[limited]-force_range[:, 0], force_range[:, 1]-force[limited]))
            for key, value in zip(trace_fields, values):
                trace[key].append(value)
            if i == end:
                break
            if i < transit_i:
                arm = plan["transit"].at(i/1000-.25)
            elif i < lift_i:
                arm = plan["approach"].at((i-transit_i)/1000)
            else:
                arm = plan["lift"].at((i-lift_i)/1000)
            t = np.clip((i-close_i)/620, 0., 1.) if close else 0.
            d.ctrl[:7] = arm
            if i < 250:
                u = i/250
                d.ctrl[self.drives] = plan["initial_hand"]+u*u*(3-2*u)*(plan["opening"]-plan["initial_hand"])
            elif closure is None:
                d.ctrl[self.drives] = plan["opening"]+t*t*(3-2*t)*(plan["grip"]-plan["opening"])
            else:
                d.ctrl[self.drives] = closure.at(t)
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
        trace = {key: np.asarray(values) for key, values in trace.items()}
        trace.update(contacts=np.asarray(contacts).reshape(-1, 16), phases=phases,
                     geom_names=np.array([m.geom(i).name or m.body(m.geom_bodyid[i]).name
                                          for i in range(m.ngeom)]), initial_gap_m=np.array(gap))
        # Use reached palm SE(3), not command endpoints, to verify the
        # pregrasp, closure and lift targets.
        scratch = mj.MjData(m)
        errors = []
        for index, height in ((transit_i, APPROACH), (close_i, 0.), (hold_i, LIFT)):
            outward = plan.get("approach_outward") if index == transit_i else None
            target = phase_palm_target(plan["palm_target"], height, outward)
            scratch.qpos[:] = trace["qpos"][index]
            mj.mj_kinematics(m, scratch)
            error = pose_error(scratch, self.palm, target)
            errors.append([np.linalg.norm(error[:3]), np.linalg.norm(error[3:])])
        if "approach_outward" in plan:
            trace["approach_outward"] = np.asarray(plan["approach_outward"])
        trace["phase_pose_error_m_rad"] = np.array(errors)
        return self.verdict(trace), trace

    def verdict(self, trace):
        # Use the same numerical lift/hold gates on the entire 1 ms trajectory,
        # with the actual joint-driven phase indices.
        transit, close, lift, hold = trace["phases"]
        result = arm_verdict(trace, (transit, close, lift, hold), self.hardware_velocity)
        failures = list(result.failures)
        if np.any(trace["phase_pose_error_m_rad"] > [.005, .035]):
            failures.append("ArmPalmTracking")
        if np.any(np.max(abs(np.diff(trace["ctrl"][:, :7], axis=0)), axis=0)/.001 > self.velocity + 1e-6):
            failures.append("ArmCommandVelocity")
        return replace(result, success=not failures, failures=tuple(failures))


def arm_verdict(trace, phases, velocity, joint_limits=ARM_LIMITS):
    transit, close, lift, hold = phases
    displacement = trace["palm_m"][:, 2].copy()
    if "approach_outward" in trace:
        displacement[:close + 1] = trace["palm_m"][:close + 1] @ trace["approach_outward"]
    return evaluate_trace(trace, trace["initial_gap_m"], phases=(close, lift, hold),
                          approach_start=transit, displacement=displacement,
                          joint_limits=joint_limits, joint_speed=velocity)
