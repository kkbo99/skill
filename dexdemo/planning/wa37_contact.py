"""Task-conditioned O6 initializations and geometric screening on passive C1 assets."""
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from .dexterous_grasp import DexterousGraspPlanner, contact_balance, least_squares
from .wa37_grasp import digest, file_hash, source_record, wrist_inputs
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel


FAMILIES = {
    "enveloping": (0, (.36, .94, .62, .62, .59, .55), .080),
    "opposed": (16, (.58, .92, .48, .48, .40, .28), .113),
    "precision": (24, (.70, .93, .43, .44, .16, .19), .118),
}


def task_records(context, budget):
    """Choose grasp family, target patch and approach from the requested surface."""
    scene, hand = context["scene"], context["hand"]
    asset = context["asset"]["instance"]
    order = (("precision", "opposed", "enveloping") if asset.startswith(("plate", "spoon", "bowl"))
             else ("enveloping", "opposed", "precision"))
    planner = DexterousGraspPlanner()
    oracle = GraspModel(scene, hand, (0., 0., .4), (0., 0., 0., 1.))
    oracle.initialize_hand(hand.bounds[:, 0], APPROACH)
    mj.mj_step(oracle.model, oracle.data, nstep=250)
    mj.mj_forward(oracle.model, oracle.data)
    allowed = sorted(oracle.allowed)
    centers = oracle.data.geom_xpos[allowed]
    center = np.mean(centers, axis=0)
    orientation = oracle.data.xmat[oracle.tool].reshape(3, 3)
    rng = np.random.default_rng(context["seed"])
    version = file_hash(Path(__file__))
    for i in range(budget):
        family = order[i % 3]
        prior, fractions, reach = FAMILIES[family]
        # R5 cup anchor yaw 180 degrees first; then its reachable 135 degree sector.
        yaw = np.deg2rad((180, 135, 225, 90, 270, 45, 315, 0)[(i // 3) % 8])
        angle = yaw + np.arctan2(orientation[1, 0], orientation[0, 0])
        lateral = np.array([-np.sin(angle), np.cos(angle), 0.])
        down = np.array([0., 0., -1.])
        target = center.copy()
        if family == "precision" and len(allowed) > 1:
            # Pinch one local wall between thumb and index. Keep all other walls collidable.
            patch = np.argmax((centers - center) @ np.cross(lateral, down))
            target = centers[patch].copy()
            target[2] += min(.012, oracle.model.geom_size[allowed[patch], 2] / 2)
        tilt = np.deg2rad({"enveloping": 0., "opposed": 18., "precision": 10.}[family])
        down = np.cos(tilt)*down + np.sin(tilt)*np.cross(lateral, down)
        rot = np.column_stack([down, lateral, np.cross(down, lateral)])
        guess = target - rot @ [.057 if family == "precision" else .048,
                                .012 if family == "precision" else 0., reach]
        q = np.empty(4)
        mj.mju_mat2Quat(q, rot.ravel())
        rig = GraspModel(scene, hand, guess, np.roll(q, -1), approach_axis=-down)
        adr = rig.model.joint(scene.target_joint).qposadr[0]
        rig.data.qpos[adr:] = oracle.data.qpos[adr:]
        seed = hand.bounds[:, 0] + np.ptp(hand.bounds, axis=1)*fractions
        preload = (.012, .025, .004)[(i // 24) % 3]
        c = planner._candidate(rig, scene, i, guess, q, rng, None, tuple(-down),
                               prior=prior, control_seed=seed, preload_clearance=True,
                               preload=preload)
        c = fit_opposition(scene, hand, c, family, preload)
        key = digest([version, context["asset"], context["revision"], context["object_pose"],
                      context["seed"], i, family])
        row = source_record(c, grasp_id=f"o6_task/{key[:20]}/{i}", backend="o6_task",
                            version=version, evidence={}, preload=preload, **context)
        yield dict(row, hand_prior=family, target_patch_world_m=target.tolist(),
                   approach_tilt_deg=float(np.rad2deg(tilt)))


def fit_opposition(scene, hand, c, family, preload):
    """Fit signed contact gaps from a margin-expanded FK query, never integrated."""
    rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
    m, d = rig.model, rig.data
    rig.initialize_hand(c.opening, APPROACH)
    mj.mj_step(m, d, nstep=250)
    # Extra broadphase margin is only used to request positive distances/normals.
    # No integration occurs after changing this scratch model.
    m.geom_margin[list(rig.hand_geoms)] = .035
    names = {g: m.body(m.geom_bodyid[g]).name.split("_")[1] for g in rig.hand_geoms}
    digits = ("thumb", "index", "middle") if family != "enveloping" else ("thumb", "index", "middle", "ring")
    start = np.r_[c.controls, c.position]
    open_delta = np.asarray(c.controls) - c.opening
    # Give the fingers room to clear the wall before moving into their patches.
    open_delta[[0, 2, 3]] = np.maximum(open_delta[[0, 2, 3]], [.04, .09, .09])
    def measurements(x, open_hand, height=0.):
        m.body_pos[rig.palm] = x[6:]
        offset = -open_delta if open_hand else preload*np.sign(open_delta)
        u = np.clip(x[:6] + offset, *hand.bounds.T)
        rig.initialize_hand(u, height)
        gaps = dict.fromkeys(digits, .035)
        invalid, object_gap = .035, .035
        for ct in d.contact:
            a, b = map(int, ct.geom)
            if a not in names and b not in names:
                continue
            finger, other = (a, b) if a in names else (b, a)
            if other in rig.allowed:
                object_gap = min(object_gap, ct.dist)
                digit = names[finger]
                if digit in gaps:
                    gaps[digit] = min(gaps[digit], ct.dist)
            else:
                invalid = min(invalid, ct.dist)
        return np.asarray(list(gaps.values())), invalid, object_gap
    def residual(x):
        g, invalid, deepest = measurements(x, False)
        swept = [measurements(x, True, height)[1:] for height in (0., .008, .025)]
        return np.r_[g + .00030, 5*min(invalid-.00020, 0.), 3*min(deepest+.00065, 0.),
                     4*np.minimum(np.asarray(swept).ravel()-.00035, 0.),
                     .0018*(x[:6]-start[:6]), .06*(x[6:]-start[6:])]
    lo = np.r_[hand.bounds[:, 0], start[6:]-.018]
    hi = np.r_[hand.bounds[:, 1], start[6:]+.018]
    x = least_squares(residual, start, lo, hi)
    return replace(c, controls=tuple(x[:6]), joints=tuple(hand.expand(x[:6])),
                   opening=tuple(np.clip(x[:6]-open_delta, *hand.bounds.T)), position=tuple(x[6:]))


def contact_screen(entry):
    """Probe open approach, interpolated closure and opposing load paths in scratch FK."""
    scene, hand, c, closure, _ = wrist_inputs(entry)
    rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
    m, d = rig.model, rig.data
    rig.initialize_hand(c.opening, APPROACH)
    mj.mj_step(m, d, nstep=250)
    mj.mj_forward(m, d)
    approach = clearance = .25
    obstacles = [g for g in range(m.ngeom) if m.geom(g).name.startswith("obstacle_")]
    forbidden = tuple(set(rig.object_geoms) - set(rig.allowed)) + rig.support_geoms + tuple(obstacles)
    def gap(others):
        return min(mj.mj_geomDistance(m, d, a, b, .25, None)
                   for a, b in product(rig.hand_geoms, others))
    for height in np.linspace(APPROACH, 0, 22):
        rig.initialize_hand(c.opening, height)
        approach = min(approach, gap(rig.object_geoms))
        clearance = min(clearance, gap(forbidden))
    for t in np.linspace(0., 1., 12):
        rig.initialize_hand(closure.at(t), 0.)
        clearance = min(clearance, gap(forbidden))
        for ct in d.contact:
            if all(int(g) in rig.hand_geoms for g in ct.geom):
                clearance = min(clearance, ct.dist)
    # MuJoCo can return a zero signed geomDistance with separated witness
    # endpoints on box/mesh pairs. Use actual collision narrowphase witnesses.
    m.geom_margin[list(rig.hand_geoms)] = .025
    mj.mj_forward(m, d)
    contacts = []
    nearest = {m.body(m.geom_bodyid[g]).name: .025 for g in rig.hand_geoms}
    penetration = 0.
    for ct in d.contact:
        a, b = map(int, ct.geom)
        if a in rig.allowed and b in rig.hand_geoms:
            a, b, normal = b, a, -ct.frame[:3]
        elif b in rig.allowed and a in rig.hand_geoms:
            normal = ct.frame[:3]
        else:
            continue
        link = m.body(m.geom_bodyid[a]).name
        nearest[link] = min(nearest[link], ct.dist)
        penetration = max(penetration, -ct.dist)
        if ct.dist <= .001 and "hand_base" not in link:
            contacts.append(DexterousGraspPlanner._contact(rig, a, b, ct.pos, normal))
    thumb = [c for c in contacts if "_thumb_" in c.link]
    fingers = [c for c in contacts if "_thumb_" not in c.link]
    dots = [float(np.dot(t.inward, f.inward)) for t, f in product(thumb, fingers)]
    load_digits = sorted({c.link.split("_")[1] for c in contacts})
    wrench = contact_balance(contacts, d.subtree_com[rig.tool], m.body_subtreemass[rig.tool]*9.81, scene.friction)
    failures = []
    if not thumb or not fingers or min(dots, default=1.) > -.35:
        failures.append("ThumbOppositionMissing")
    if len(load_digits) < 2 or wrench is None or wrench > .30:
        failures.append("InsufficientPredictedLoad")
    if approach < -1e-5 or clearance < -1e-5 or penetration > .002:
        failures.append("SweepOrPenetration")
    # Distance to the requested surface at the solved bounded six-channel pose.
    reach = min((v for k, v in nearest.items() if "thumb" in k), default=.25)
    finger_reach = min((v for k, v in nearest.items() if "thumb" not in k and "hand_base" not in k), default=.25)
    if max(reach, finger_reach) > .001:
        failures.append("TargetSurfaceOutOfReach")
    return dict(ok=not failures, failures=failures, contact_frame="wrist_fixture_world",
                predicted_contacts=[asdict(c) for c in contacts], load_digits=load_digits,
                opposition_dot=min(dots, default=None), wrench_residual=wrench,
                nearest_surface_m=nearest, open_object_gap_m=approach, forbidden_gap_m=clearance,
                peak_target_penetration_m=penetration, thumb_reach_gap_m=reach, finger_reach_gap_m=finger_reach)
