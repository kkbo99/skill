"""Geometry-seeded, bounded O6 grasp synthesis for the offline wrist rig."""
from dataclasses import dataclass, replace
from itertools import product

import mujoco as mj
import numpy as np

from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from dexdemo.simulation.o6_grasp import O6Grasp


@dataclass(frozen=True)
class Contact:
    link: str
    region: str
    point: tuple[float, ...]
    inward: tuple[float, ...]


@dataclass(frozen=True)
class GraspCandidate:
    index: int
    position: tuple[float, ...]
    xyzw: tuple[float, ...]
    controls: tuple[float, ...]
    joints: tuple[float, ...]
    opening: tuple[float, ...]
    contacts: tuple[Contact, ...]
    wrench_residual: float | None
    clearance: float
    score: float
    failures: tuple[str, ...]
    approach_axis: tuple[float, ...] | None = None


def contact_balance(contacts, center, weight, friction):
    """Nonnegative friction-pyramid QP; return dimensionless wrench residual."""
    if not contacts:
        return None
    columns = []
    scale = max(.015, max(np.linalg.norm(c.point - center) for c in contacts))
    for contact in contacts:
        n = np.array(contact.inward)
        t = np.cross(n, np.eye(3)[np.argmin(abs(n))])
        t /= np.linalg.norm(t)
        b = np.cross(n, t)
        for tangent in (t, -t, b, -b):
            force = n + friction*tangent
            columns.append(np.r_[force, np.cross(contact.point-center, force)/scale])
    matrix = np.array(columns).T
    goal = np.array([0., 0., 1., 0., 0., 0.])
    step = 1 / np.linalg.norm(matrix, 2)**2
    x = y = np.zeros(matrix.shape[1])
    for iteration in range(1, 401):
        update = np.maximum(0, y - step*(matrix.T @ (matrix @ y - goal)))
        y = update + (iteration-1)/(iteration+2)*(update-x)
        x = update
    # This cap is an assumed load bound, not an actuator torque model.
    if np.max(x.reshape(-1, 4).sum(axis=1))*weight > 10:
        return float(np.linalg.norm(matrix @ x - goal) + 1)
    return float(np.linalg.norm(matrix @ x - goal))


def dexonomy_contact_balance(contacts, center, weight, friction):
    """Optional upstream ContactQP screen for use in its pinned research environment."""
    from dexonomy.qp.qp_single import ContactQP

    if not contacts:
        return None
    solver = ContactQP(miu_coef=[friction, .02])
    gravity = np.array([0., 0., -weight, 0., 0., 0.])
    forces, _ = solver.solve(np.array([c.point for c in contacts]),
                             np.array([c.inward for c in contacts]), gravity, center)
    if forces is None or forces.shape != (len(contacts), 6) or not np.isfinite(forces).all():
        return None
    lever = max(.015, max(np.linalg.norm(c.point - center) for c in contacts))
    balance = forces.sum(axis=0) + gravity
    return float(np.linalg.norm(np.r_[balance[:3], balance[3:]/lever])/weight)


def least_squares(residual, seed, lo, hi):
    """Projected, damped Gauss-Newton in normalized joint and translation coordinates."""
    span = hi-lo
    x = np.clip((seed-lo)/span, 0, 1)
    current = residual(lo+span*x)
    damping = 1e-5
    for _ in range(45):
        steps = np.where(x < .5, 2e-5, -2e-5)
        jac = np.column_stack([(residual(lo+span*(x+delta))-current)/step
                               for delta, step in zip(np.diag(steps), steps)])
        update = np.linalg.solve(jac.T@jac + damping*np.eye(len(x)), -jac.T@current)
        trial = np.clip(x+update, 0, 1)
        values = residual(lo+span*trial)
        if values@values < current@current:
            improvement = current@current - values@values
            x, current = trial, values
            damping = max(1e-10, damping/2)
            if improvement < 1e-12:
                break
        else:
            damping *= 4
    return lo+span*x


class DexterousGraspPlanner:
    def __init__(self, *, contact_solver=contact_balance):
        self.hand = O6Grasp()
        self.contact_solver = contact_solver

    def plan(self, scene, budget=12, seed=0, *, current_controls=None, orientation_search="vertical"):
        candidates = (proposal[0] for proposal in self.proposals(
            scene, budget, seed, current_controls=current_controls, orientation_search=orientation_search))
        return sorted(candidates, key=lambda candidate: (bool(candidate.failures), candidate.score, candidate.index))

    def proposals(self, scene, budget, seed=0, *, current_controls=None, orientation_search="multi_direction",
                  strategy="fixed", priors=(), terminal_preloads=(), tracking_lag=None):
        """Yield one debited proposal at a time. Send its measured feedback to continue."""
        if terminal_preloads and (strategy != "fixed" or orientation_search != "vertical"
                                  or not np.all(np.isin(terminal_preloads, [.004,.012,.025]))):
            raise ValueError("unsupported terminal preload experiment")
        if strategy not in ("fixed", "random", "guided"):
            raise ValueError("unknown grasp search strategy")
        if type(budget) is not int or budget < 1:
            raise ValueError("positive integer candidate budget required")
        if orientation_search not in ("vertical", "multi_direction", "side_access"):
            raise ValueError("invalid orientation search")
        if current_controls is not None:
            self.hand.expand(current_controls)
        oracle = GraspModel(scene, self.hand, (0., 0., .35), (0., 0., 0., 1.))
        oracle.initialize_hand(self.hand.bounds[:, 0], APPROACH)
        mj.mj_step(oracle.model, oracle.data, nstep=250)
        mj.mj_forward(oracle.model, oracle.data)
        pose = oracle.data.body("tool").xmat.reshape(3, 3)
        center = np.mean(oracle.data.geom_xpos[list(oracle.allowed)], axis=0)
        # Use the most horizontal object axis with the greatest projection.
        planar = pose[:2]
        axis = planar[:, np.argmax(np.linalg.norm(planar, axis=0))]
        angle = np.arctan2(axis[1], axis[0])
        com_offset = (oracle.data.subtree_com[oracle.tool] - center).copy()
        com_offset[2] = 0.
        com_offset *= min(1., .025/max(np.linalg.norm(com_offset), 1e-9))
        rng = np.random.default_rng(seed)
        seen = set()
        parents = []
        priors = tuple(priors)
        for index in range(budget):
            prior = index if strategy == "fixed" else int(rng.integers(0, 64))
            family = self._family(prior)
            yaw = angle + (prior % 8)*np.pi/4
            if prior >= 56:
                yaw += rng.uniform(-.24, .24)
            lateral = np.array([-np.sin(yaw), np.cos(yaw), 0.])
            down = np.array([0., 0., -1.])
            approach_axis = None
            if orientation_search != "vertical":
                angles = ((0., 25., -25., 40., -40.) if orientation_search == "multi_direction"
                          else (48., -48., 68., -68., 80., -80.))
                tilt = np.deg2rad(angles[prior % len(angles)])
                if tilt:
                    down = np.cos(tilt)*down + np.sin(tilt)*np.cross(lateral, down)
                    approach_axis = tuple(-down)
            rotation = np.column_stack([down, lateral, np.cross(down, lateral)])
            q = np.empty(4)
            mj.mju_mat2Quat(q, rotation.ravel())
            reach = (.080, .096, .113, .118)[family]
            side = .012 if family == 3 else 0.
            bias = (0., .28, .36, .48)[(prior-24)//8] if 24 <= prior < 56 else 0.
            guess = center + bias*com_offset - rotation @ [(.048, .048, .049, .057)[family], side, reach]
            if prior >= 56:
                guess += rotation @ rng.uniform(-.008, .008, 3)
            control_seed = None
            closure = None
            ancestry = None
            if strategy != "fixed":
                delta_pos = rng.normal(0., .006, 3)
                delta_rot = rng.normal(0., .10, 3)
                closure = np.clip(rng.normal(.5, .20, 6), .08, .92)
                sweep_prior = priors[(index//2) % len(priors)] if priors and index % 2 == 0 else None
                if sweep_prior is not None:
                    prior = sweep_prior.index
                    delta_pos[:] = 0.
                    delta_rot[:] = 0.
                elif strategy == "guided" and parents and rng.random() >= .30:
                    ranks = np.array([item[0] for item in parents])
                    weights = np.exp(-(ranks-ranks.min()))
                    _, parent, parent_closure, previous = parents[rng.choice(len(parents), p=weights/weights.sum())]
                    quat = np.roll(parent.xyzw, 1)
                    raw = np.empty(9)
                    mj.mju_quat2Mat(raw, quat)
                    rotation = raw.reshape(3, 3)
                    guess = np.array(parent.position)
                    prior = previous["prior"]
                    control_seed = np.array(parent.controls)
                    closure = np.asarray(parent_closure).copy()
                    mode = previous.get("stage", "geometry")
                    ik = np.asarray(previous.get("ik_residual_m_rad", [0.]*6))
                    if mode == "ik":
                        delta_pos -= np.clip(ik[:3], -.022, .022)
                        delta_rot -= np.clip(rotation.T @ ik[3:], -.30, .30)
                    elif mode == "closure":
                        margin = previous.get("closure_distance_m")
                        severity = np.clip(abs(margin)/.004, .15, 1.) if margin is not None else .5
                        weights = np.full(6, .25)
                        if any("thumb" in name.lower() for name in previous.get("closure_nearest_pair", ())):
                            weights[:2] = 1.
                        closure += rng.normal(0., .30*severity, 6)*weights
                        delta_pos *= .25
                        delta_rot *= .25
                    elif mode in ("contact", "load", "dynamics"):
                        deficit = max(0., -previous.get("load_margin_nm", 0.))
                        error = previous.get("tracking_error_rad", 0.)
                        slip = previous.get("slip_m", 0.)
                        scale = np.clip(.15 + deficit/4 + error/.25 + slip/.025
                                        + (parent.wrench_residual or 0.), .15, 1.)
                        control_seed += rng.normal(0., .18*scale, 6)
                        closure += rng.normal(0., .24*scale, 6)
                        if mode == "load":
                            control_seed -= np.sign(control_seed - parent.opening)*rng.uniform(0., .06*scale, 6)
                        delta_rot *= 1. + scale
                    ancestry = parent.index
                closure = np.clip(closure, .04, .96)
                increment = np.empty(4)
                norm = np.linalg.norm(delta_rot)
                mj.mju_axisAngle2Quat(increment, delta_rot/max(norm, 1e-12), norm)
                local = np.empty(9)
                mj.mju_quat2Mat(local, increment)
                rotation = rotation @ local.reshape(3, 3)
                if rotation[2, 0] > -.12:
                    rotation = rotation @ local.reshape(3, 3).T
                    delta_rot[:] = 0.
                mj.mju_mat2Quat(q, rotation.ravel())
                guess += delta_pos
                approach_axis = tuple(-rotation[:, 0])
            if strategy != "fixed" and sweep_prior is not None:
                candidate = replace(sweep_prior, index=index)
                approach_axis = candidate.approach_axis
            else:
                rig = GraspModel(scene, self.hand, guess, np.roll(q, -1), approach_axis=approach_axis)
                data = rig.data
                # Scratch FK only. Reuse the settled oracle object state while varying the hand.
                adr = rig.model.joint(scene.target_joint).qposadr[0]
                data.qpos[adr:] = oracle.data.qpos[adr:]
                candidate = self._candidate(rig, scene, index, guess, q, rng, current_controls,
                                            approach_axis, prior=prior, control_seed=control_seed,
                                            preload_clearance=strategy != "fixed",
                                            tracking_lag=tracking_lag, preload=terminal_preloads[index % len(terminal_preloads)] if terminal_preloads else None)
            metadata = {"prior": prior, "parent": ancestry}
            if strategy != "fixed":
                quat = np.asarray(candidate.xyzw)
                quat *= 1 if quat[np.argmax(abs(quat))] >= 0 else -1
                axis = [0., 0., 1.] if approach_axis is None else approach_axis
                key = tuple(np.rint(np.r_[np.array(candidate.position)/.002, quat/.025,
                                           np.array(axis)/.04, np.array(candidate.controls)/.04,
                                           closure/.10]).astype(int))
                metadata.update(delta_position_m=delta_pos.tolist(), delta_rotation_rad=delta_rot.tolist(),
                                duplicate=key in seen)
                seen.add(key)
            feedback = yield candidate, closure, metadata
            if strategy == "guided" and feedback is not None and not metadata["duplicate"]:
                # Rank normalized observations. Missing modalities do not add a fictitious zero.
                quality = [abs(candidate.clearance)/.005]
                if candidate.wrench_residual is not None:
                    quality.append(candidate.wrench_residual/.30)
                for name, scale in (("ik_residual_metric", .025), ("tracking_error_rad", .25), ("slip_m", .025)):
                    if name in feedback:
                        quality.append(abs(feedback[name])/scale)
                if "closure_distance_m" in feedback:
                    quality.append(max(0., -feedback["closure_distance_m"])/.004)
                if "load_margin_nm" in feedback:
                    quality.append(max(0., -feedback["load_margin_nm"])/4.)
                parents.append((float(np.mean(quality)), candidate, closure, {"prior": prior, **feedback}))

    def _candidate(self, rig, scene, index, guess, quat, rng, current_controls, approach_axis,
                   *, prior, control_seed, preload_clearance, preload=None, tracking_lag=None):
        m, d = rig.model, rig.data
        hand = self.hand
        targets = [i for i, geom in enumerate(rig.hand_geoms)
                   if m.body(m.geom_bodyid[geom]).name.endswith("distal")]
        profiles = ([.36, .94, .62, .62, .59, .55], [.70, .82, .40, .44, .36, .24],
                    [.58, .92, .48, .48, .40, .28], [.70, .93, .43, .44, .16, .19])
        family = self._family(prior)
        fractions = np.asarray(profiles[family])
        if 32 <= prior < 56:
            fractions = fractions.copy()
            fractions[1] = (.95, .97, .95)[(prior-32)//8]
        elif prior >= 56:
            fractions = np.clip(fractions + rng.uniform(-.15, .15, 6), 0, 1)
        controls = hand.bounds[:, 0] + np.ptp(hand.bounds, axis=1)*fractions
        if control_seed is not None:
            controls = np.clip(control_seed, *hand.bounds.T)
        pairs = list(product(rig.hand_geoms, rig.allowed))

        def position(x, height=0.):
            m.body_pos[rig.palm] = x[6:9]
            if preload is not None:
                rotation = quat.copy()
                mj.mju_quatIntegrate(rotation, np.ascontiguousarray(x[9:]), 1.)
                m.body_quat[rig.palm] = rotation
                mat = np.empty(9)
                mj.mju_quat2Mat(mat, rotation)
                m.jnt_axis[m.joint("vertical").id] = mat.reshape(3,3)[2]
            d.qpos[rig.qadr] = hand.expand(x[:6])
            d.qpos[rig.wrist] = height
            mj.mj_forward(m, d)

        def distances(x):
            position(x)
            return np.array([mj.mj_geomDistance(m, d, a, b, .25, None) for a, b in pairs])

        initial = np.r_[controls, guess]
        wanted = targets[: (5, 3, 3, 3)[family]]
        nominal_open = None if family == 3 else .25
        closing = np.array([0, 2, 3, 4, 5])
        support_pairs = list(product((rig.hand_geoms[i] for i in targets), rig.support_geoms))

        def pregrasp(control, scale):
            if current_controls is not None:
                return np.asarray(current_controls)
            opening = control.copy()
            if scale is None:
                # Precision opposition opens the three grasping digits by a small
                # fraction of their own ranges while leaving the spare fingers idle.
                opening -= np.ptp(hand.bounds, axis=1)*[.012, 0., .022, .022, 0., 0.]
                return np.maximum(opening, hand.bounds[:, 0])
            opening[closing] *= scale
            return opening

        def terminal(x):
            if preload is None:
                return x
            opening = pregrasp(x[:6], nominal_open)
            grip = np.clip(x[:6]+preload*np.sign(x[:6]-opening), *hand.bounds.T)
            return np.r_[grip, x[6:]]

        def residual(x):
            gaps = distances(terminal(x)).reshape(len(rig.hand_geoms), -1).min(axis=1)
            # Ignore tool/support contacts when penalizing geometry penetration.
            forbidden = [c.dist for c in d.contact if self._forbidden(rig, c.geom)]
            pre = []
            for height in (0., .012, .032):
                position(np.r_[pregrasp(x[:6], nominal_open), x[6:]], height)
                pre.append(min([0., *[c.dist for c in d.contact
                                      if any(geom in rig.hand_geoms for geom in c.geom)]]))
            target_gap = -.00017 if family == 3 else .00025
            preload_gap = []
            if preload_clearance or preload is not None:
                opening = pregrasp(x[:6], nominal_open)
                grip = np.clip(x[:6]+(.004 if preload is None else preload)*np.sign(x[:6]-opening), *hand.bounds.T)
                position(np.r_[grip, x[6:]])
                support_gaps = [mj.mj_geomDistance(m, d, a, b, .05, None) for a, b in support_pairs]
                preload_gap = 4*np.minimum(np.asarray(support_gaps)-.0005, 0.)
            tracking_gaps = []
            if tracking_lag is not None:
                predicted = terminal(x).copy()
                predicted[:6] = np.clip(predicted[:6]-tracking_lag, *hand.bounds.T)
                predicted_gaps = distances(predicted).reshape(len(rig.hand_geoms),-1).min(axis=1)
                tracking_gaps = 2*(predicted_gaps[wanted]+.00012)
            return np.r_[tracking_gaps, preload_gap, gaps[wanted]-target_gap, 7*np.minimum(gaps+.00030, 0), 4*np.asarray(pre),
                         7*min([0., *forbidden]), .006*(x[:6]-initial[:6]),
                         (.45 if family == 3 else .16)*(x[6:]-initial[6:])]

        lo = np.r_[hand.bounds[:, 0], guess-[.053, .053, .020]]
        hi = np.r_[hand.bounds[:, 1], guess+[.053, .053, .045]]
        if preload is not None:
            initial, lo, hi = np.r_[initial, np.zeros(3)], np.r_[lo, [-.16]*3], np.r_[hi, [.16]*3]
        x = least_squares(residual, initial, lo, hi)
        final_gap = distances(terminal(x))
        final_quat = m.body_quat[rig.palm].copy() if preload is not None else quat
        contacts = []
        for (a, b), distance in zip(pairs, final_gap):
            if not 0 < distance <= .002:
                continue
            segment = np.empty(6)
            mj.mj_geomDistance(m, d, a, b, .25, segment)
            direction = segment[3:] - segment[:3]
            norm = np.linalg.norm(direction)
            if norm > 1e-9:
                contacts.append(self._contact(rig, a, b, segment[3:], direction/norm))
        for c in d.contact:
            a, b = map(int, c.geom)
            if (a, b) in pairs or (b, a) in pairs:
                source, target, sign = (a, b, 1) if (a, b) in pairs else (b, a, -1)
                contacts.append(self._contact(rig, source, target, c.pos, sign*c.frame[:3]))
        mass = m.body_subtreemass[rig.tool]
        center = d.subtree_com[rig.tool]
        if scene.screen_load_kg is not None:
            center = np.mean(d.geom_xpos[list(rig.allowed)], axis=0)
            mass = scene.screen_load_kg
        balance = self.contact_solver(contacts, center, mass*9.81, scene.friction)
        closed_clearance = min([0., *[c.dist for c in d.contact if self._forbidden(rig, c.geom)]])
        clearance = -1.
        opening = None
        for scale in (nominal_open, .25, .45, .65, .8, .94, .98, .0) if current_controls is None and preload is None else (nominal_open,):
            trial_opening = pregrasp(x[:6], scale)
            trial_clearance = closed_clearance
            for height in np.linspace(APPROACH, 0, 22):
                position(np.r_[trial_opening, x[6:]], height)
                trial_clearance = min(trial_clearance, *[c.dist for c in d.contact
                                                        if any(g in rig.hand_geoms for g in c.geom)], 0.)
            if trial_clearance > clearance:
                opening, clearance = trial_opening, trial_clearance
            if clearance == 0:
                break
        failures = []
        if clearance < -1e-5 or final_gap.min() < -.002:
            failures.append("CollisionDetected")
        if len({c.link for c in contacts}) < 2 or balance is None or balance > .30:
            failures.append("InsufficientContactForce")
        score = 2*(balance if balance is not None else 1.) + 500*abs(clearance) + 10*np.linalg.norm(residual(x))
        return GraspCandidate(index, tuple(x[6:9]), tuple(np.roll(final_quat, -1)), tuple(x[:6]),
                              tuple(hand.expand(x[:6])), tuple(opening), tuple(contacts), balance,
                              float(clearance), float(score), tuple(failures), approach_axis)

    @staticmethod
    def _family(index):
        return 3 if 24 <= index < 56 else (index//8) % 4

    @staticmethod
    def _contact(rig, source, target, point, normal):
        # A convex object's geometry center lies inside the contact tangent plane.
        toward_center = rig.data.geom_xpos[target] - point
        if normal @ toward_center < 0:
            normal = -normal
        link = rig.model.body(rig.model.geom_bodyid[source]).name
        return Contact(link, rig.model.geom(target).name, tuple(point), tuple(normal))

    @staticmethod
    def _forbidden(rig, geoms):
        a, b = map(int, geoms)
        return (a in rig.hand_geoms and b not in rig.allowed
                or b in rig.hand_geoms and a not in rig.allowed)
