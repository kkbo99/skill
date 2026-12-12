"""Physics-in-the-loop O6 grasp search in the object frame. Independent of any arm or base.

Candidates come from random hand geometry, are rolled out on a fixed wrist and refined around the best
rollouts. Frozen friction: 0.8 hand-object, 1.0 object-table. 4 N·m per hand drive.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_assets import dish_asset, dish_fixture
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from dexdemo.simulation.grasp_validation import LOAD_EPS, bottom_height, contact_sample, finger_id
from dexdemo.simulation.o6_grasp import O6Grasp

REGION = {"spoon_1": "handle", "milk_carton_1": "body"}
CAP_NM = 4.0
W = {}


def oracle_scene(instance, root=None):
    asset = dish_asset(instance, REGION.get(instance, "wall"), root=root)
    z = 0.0
    for _ in range(2):  # place the lowest collision point 0.3 mm above the support
        pose = dict(frame="world", position=[0.0, 0.0, z], xyzw=[0.0, 0.0, 0.0, 1.0])
        scene = dish_fixture(asset, pose, root=root)
        rig = GraspModel(scene, O6Grasp(), (0, 0, 0.6), (0, 0, 0, 1))
        mj.mj_forward(rig.model, rig.data)
        z += 0.0003 - bottom_height(rig)
    return asset, pose, scene


def setup(instance):
    asset, pose, scene = oracle_scene(instance)
    hand = O6Grasp()
    rig = GraspModel(scene, hand, (0, 0, 0.6), (0, 0, 0, 1))
    m = rig.model
    m.actuator_forcelimited[rig.drives] = True
    m.actuator_forcerange[rig.drives] = [-CAP_NM, CAP_NM]
    mj.mj_forward(m, rig.data)
    b = m.geom_aabb[list(rig.object_geoms)]
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g, box in zip(rig.object_geoms, b):
        r = rig.data.geom_xmat[g].reshape(3, 3)
        c = rig.data.geom_xpos[g] + r @ box[:3]
        e = abs(r) @ box[3:]
        lo, hi = np.minimum(lo, c - e), np.maximum(hi, c + e)
    names = hand.names
    W.update(rig=rig, hand=hand, lo=lo, hi=hi, instance=instance,
             thumb_yaw=[i for i, n in enumerate(names) if "yaw" in n],
             thumb=[i for i, n in enumerate(names) if "thumb" in n and "yaw" not in n],
             fingers=[i for i, n in enumerate(names) if "thumb" not in n],
             tips={f: [g for g in rig.hand_geoms if m.body(m.geom_bodyid[g]).name.endswith(f + "_distal")]
                   for f in ("thumb", "index", "middle", "ring", "pinky")})


def pads(u):
    """Distal mesh point farthest from the palm for each digit, in the palm frame."""
    rig, m, d = W["rig"], W["rig"].model, W["rig"].data
    d.qpos[rig.qadr] = W["hand"].expand(u)
    mj.mj_kinematics(m, d)
    r, p = d.xmat[rig.palm].reshape(3, 3), d.xpos[rig.palm]
    out = {}
    for f, gs in W["tips"].items():
        c = [d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ m.geom_aabb[g, :3] for g in gs]
        out[f] = r.T @ (np.mean(c, 0) - p)
    return out


def sample(rng):
    lo, hi = W["hand"].bounds.T
    u = lo + (hi - lo) * rng.uniform(0.1, 0.9, 6)
    flex = rng.uniform(0.1, 0.9)
    u[W["fingers"]] = (lo + (hi - lo) * np.clip(flex + rng.uniform(-0.06, 0.06, 6), 0.02, 0.98))[W["fingers"]]
    u[W["thumb_yaw"]] = (lo + (hi - lo) * rng.uniform(0.0, 1.0, 6))[W["thumb_yaw"]]
    p = pads(u)
    n = rng.choice([1, 2, 2, 3])
    finger = np.mean([p[f] for f in ("index", "middle", "ring")[:n]], 0)
    g = finger - p["thumb"]
    width = np.linalg.norm(g)
    centre, g = (finger + p["thumb"]) / 2, g / width
    size = W["hi"] - W["lo"]
    phi = rng.uniform(0, 2 * np.pi)
    if W["instance"] == "spoon_1":
        mode, phi = "across", rng.choice([0, np.pi]) + rng.normal(0, 0.2)
        target = np.array([0, rng.uniform(-0.035, 0.015), (W["lo"] + W["hi"])[2] / 2])
        goal_width = 0.008
    elif rng.random() < (0.6 if W["instance"] == "plate_1" else 0.35):
        mode = "rim"
        rad = size[0] / 2 * rng.uniform(0.80, 1.0)
        target = np.array([rad * np.cos(phi), rad * np.sin(phi), W["hi"][2] - rng.uniform(0, 0.02)])
        goal_width = 0.006
        if rng.random() < 0.5:
            phi += np.pi
    else:
        mode = "across"
        target = np.array([0, 0, W["lo"][2] + size[2] * rng.uniform(0.35, 0.95)]) + rng.normal(0, 0.004, 3)
        goal_width = min(size[:2])
    if abs(width - goal_width - 0.018) > (0.06 if W["instance"] == "plate_1" else 0.030):
        return None
    G = np.array([np.cos(phi), np.sin(phi), rng.normal(0, 0.6 if W["instance"] == "plate_1" else 0.25)])
    G /= np.linalg.norm(G)
    z = np.array([0.0, 0.0, 1.0]) - g[2] * g
    if np.linalg.norm(z) < 0.2:
        return None
    z /= np.linalg.norm(z)
    down = np.array([0, 0, -1.0]) + G[2] * G
    down /= np.linalg.norm(down)
    tilt = rng.uniform(-1.4, 1.4)
    down = Rotation.from_rotvec(G * tilt).apply(down)
    A = np.column_stack((g, z, np.cross(g, z)))
    B = np.column_stack((G, down, np.cross(G, down)))
    R = B @ A.T
    axis = -R[:, 2] * rng.uniform(0.3, 1.0) + [0, 0, rng.uniform(0, 1.0)]
    if np.linalg.norm(axis) < 0.1 or axis[2] / np.linalg.norm(axis) < 0.2:
        return None
    opening, goal = u.copy(), u.copy()
    back = rng.uniform(0.15, 0.8)
    push = rng.uniform(0.1, 0.6)
    active = W["fingers"] + W["thumb"]
    k = np.where(np.isin(range(6), W["thumb"]), rng.uniform(0.2, 1.0), 1.0)
    opening[active] -= (back * k)[active]
    goal[active] += (push * k)[active]
    return dict(mode=mode, tilt=float(np.degrees(np.arccos(np.clip(R[2, 2] * -1, -1, 1)))),
                position=(target - R @ centre), rotvec=Rotation.from_matrix(R).as_rotvec(),
                axis=axis / np.linalg.norm(axis), opening=np.clip(opening, lo, hi), goal=np.clip(goal, lo, hi))


def jitter(c, rng, s):
    lo, hi = W["hand"].bounds.T
    out = dict(c)
    out["position"] = c["position"] + rng.normal(0, 0.006 * s, 3)
    out["rotvec"] = (Rotation.from_rotvec(rng.normal(0, 0.12 * s, 3)) * Rotation.from_rotvec(c["rotvec"])).as_rotvec()
    axis = c["axis"] + rng.normal(0, 0.1 * s, 3)
    out["axis"] = axis / np.linalg.norm(axis)
    if out["axis"][2] < 0.2:
        out["axis"] = c["axis"]
    out["opening"] = np.clip(c["opening"] + rng.normal(0, 0.1 * s, 6), lo, hi)
    out["goal"] = np.clip(c["goal"] + rng.normal(0, 0.12 * s, 6), lo, hi)
    return out


def soften(c, torque):
    """Aim past where the fingers stop by only what gives this torque, so that no drive saturates."""
    rig = W["rig"]
    if rollout(c) < 6:
        return None
    goal = np.asarray(c["goal"])
    stop = W["stop"]
    squeeze = torque / rig.model.actuator_gainprm[rig.drives, 0]
    return dict(c, goal=np.clip(stop + np.clip(goal - stop, -squeeze, squeeze), *W["hand"].bounds.T))


def loaded_digits(rig):
    """Digits that press on an allowed region, with the mean contact point of each."""
    m, d, f, out = rig.model, rig.data, np.zeros(6), {}
    for i, con in enumerate(d.contact):
        a, b = map(int, con.geom)
        hand, other = (a, b) if a in rig.hand_geoms else (b, a)
        if hand not in rig.hand_geoms or other not in rig.allowed:
            continue
        mj.mj_contactForce(m, d, i, f)
        who = finger_id(rig, hand)
        if f[0] > LOAD_EPS and who is not None:
            out.setdefault(who, []).append(con.pos.copy())
    return {k: np.mean(v, 0) for k, v in out.items()}


def steepest(rig):
    """Largest vertical part of a loaded contact normal: 0 for a side pinch, 1 for pressing on top."""
    m, d, f, worst = rig.model, rig.data, np.zeros(6), 0.0
    for i, con in enumerate(d.contact):
        a, b = map(int, con.geom)
        if (a in rig.hand_geoms) != (b in rig.hand_geoms) and (a in rig.object_geoms or b in rig.object_geoms):
            mj.mj_contactForce(m, d, i, f)
            if f[0] > LOAD_EPS:
                worst = max(worst, abs(con.frame[2]))
    return worst


def describe(rig, share, points):
    """Gesture key: the digits that carry the object, where the thumb opposes them, and the palm tilt."""
    digits = tuple(k for k in range(5) if share.get(k, 0) > 0.5)
    r = rig.data.xmat[rig.palm].reshape(3, 3)
    tilt = np.degrees(np.arccos(np.clip(-r[2, 2], -1, 1)))
    if 0 not in points or len(points) < 2:
        return digits, "other", int(tilt // 30)
    centre = rig.data.xipos[rig.tool][:2]
    thumb = points[0][:2] - centre
    finger = np.mean([v for k, v in points.items() if k], 0)[:2] - centre
    if thumb @ finger < 0:
        grip = "across"
    else:
        grip = "thumb_in" if np.linalg.norm(thumb) < np.linalg.norm(finger) else "thumb_out"
    return digits, grip, int(tilt // 30)


def rollout(c):
    """Score in [0, 11.5). Staged: clear approach, loaded digits, lifted, held without slip, more digits."""
    W["key"] = None
    rig = W["rig"]
    m, d = rig.model, rig.data
    R = Rotation.from_rotvec(c["rotvec"])
    m.body_pos[rig.palm] = c["position"]
    m.body_quat[rig.palm] = np.roll(R.as_quat(), 1)
    m.jnt_axis[m.joint("vertical").id] = R.inv().apply(c["axis"])
    mj.mj_resetData(m, d)
    d.qpos[rig.qadr] = W["hand"].expand(c["opening"])
    # Deepest wrong contact first at the grasp pose, then along the approach. Guides refinement.
    depth = 0.0
    for h in np.linspace(0.0, APPROACH, 9):
        d.qpos[rig.wrist] = h
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        for k in d.contact:
            if (int(k.geom[0]) in rig.hand_geoms) != (int(k.geom[1]) in rig.hand_geoms):
                depth = max(depth, 1e-4 - k.dist)
        if depth > 0.01:
            break
    if depth:
        return -min(1.0, depth / 0.02)
    # The wrist gate wants 20 mm clear at the start of the approach. The last pose above is that start.
    if any(mj.mj_geomDistance(m, d, g, o, 0.05, None) < 0.0205 for g in rig.hand_geoms for o in rig.object_geoms):
        return -0.001
    rig.initialize_hand(c["opening"], 0.0)

    def smooth(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    ref = None
    strain = 0.0
    good = held = 0
    share = {}
    slip = turn = 0.0
    for i in range(1900):
        rig.command(c["opening"] + (c["goal"] - c["opening"]) * smooth(i / 550), 0.065 * smooth((i - 650) / 650))
        mj.mj_step(m, d)
        if i % 10 or i < 550:
            continue
        digits, support, load, depth, bad, _ = contact_sample(rig, i)
        if bad or depth > 0.002 or d.warning.number.any():
            return 0.2 + 0.2 * min(i, 650) / 650 + good / 400    # later is better
        r = d.xmat[rig.palm].reshape(3, 3)
        rel = r.T @ (d.xpos[rig.tool] - d.xpos[rig.palm])
        rot = r.T @ d.xmat[rig.tool].reshape(3, 3)
        if i >= 600:
            # A drive at its 4 N·m cap fails the C1 lift gate. Stiff drives reach it within milliradians.
            lag = np.max(abs(d.ctrl[rig.drives] - d.actuator_length[rig.drives]))
            strain = max(strain, lag / 0.10, np.max(abs(d.actuator_force[rig.drives])) / 3.0)
        if i == 650:
            W["stop"] = d.actuator_length[rig.drives].copy()
            ref = rel, rot
            steep = steepest(rig)
            start_z, rise = d.xpos[rig.tool][2], 0.0
            moved = np.linalg.norm(d.xpos[rig.tool][:2] - m.qpos0[-7:-5])
            if digits < 2:
                gap = {}
                for g in rig.hand_geoms:
                    who = finger_id(rig, g)
                    near = min(mj.mj_geomDistance(m, d, g, o, 0.1, None) for o in rig.object_geoms)
                    gap[who] = min(gap.get(who, 1.0), max(near, 0.0))
                thumb = gap[0]
                return 0.1 * digits + 0.15 * np.exp(-(thumb + min(v for k, v in gap.items() if k)) / 0.02)
        if i > 650:
            slip = max(slip, np.linalg.norm(rel - ref[0]))
            turn = max(turn, np.arccos(np.clip((np.trace(rot @ ref[1].T) - 1) / 2, -1, 1)))
            good += digits >= 2
            rise = max(rise, d.xpos[rig.tool][2] - start_z)
            if slip > 0.03:
                return 0.4 + good / 400 + 0.2 * min(1.0, rise / 0.03) + 0.3 * (1 - steep)
        if i > 1350:
            held += digits >= 2 and support <= 1e-4
            points = loaded_digits(rig)
            for k in points:
                share[k] = share.get(k, 0) + 1 / 54
    gentle = 1.0 if strain <= 1 else np.exp(1 - strain)
    W["strain"] = strain
    W["key"] = key = describe(rig, share, points)
    return (1 + 2 * held / 54 + (3 if held >= 54 else 0) + 2 * gentle + 1.5 * np.exp(-slip / 0.004)
            + np.exp(-turn / 0.2) + 1.5 * np.exp(-moved / 0.004)
            + (0.5 * max(0, len(key[0]) - 2) if held >= 54 else 0))


def work(job):
    seed, count, parents, s = job
    rng = np.random.default_rng(seed)
    out, tries = [], 0
    while tries < count:
        c = jitter(parents[rng.integers(len(parents))], rng, s) if parents else sample(rng)
        if c is not None and parents and rng.random() < 0.5:
            c = soften(c, rng.uniform(0.8, 3.5))
        tries += 1 if c is not None or parents else 0
        if c is not None:
            out.append((rollout(c), c))
    out.sort(key=lambda v: -v[0])
    return out[:12], [v[0] for v in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("instance")
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, default=6000)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--each", type=int, default=1200)
    p.add_argument("--start", type=Path, nargs="*", default=[], help="earlier results to refine")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    best, history = [], []
    for path in a.start:
        best += [(v["score"], {k: np.array(x) if isinstance(x, list) else x for k, x in v.items() if k != "score"})
                 for v in json.loads(path.read_text())["candidates"][:24]]
    warm = bool(best)
    with Pool(a.workers, setup, (a.instance,)) as pool:
        for r in range(a.rounds + 1):
            if warm and not r:
                continue
            total = a.each if r else a.first
            chunk = 50
            parents = [c for _, c in best[:24 * max(1, len(a.start)) if r == 1 else 24]] if r else []
            jobs = [(np.random.SeedSequence([a.seed, r, i]).generate_state(1)[0], chunk, parents, 0.75 ** (r - 1))
                    for i in range(total // chunk)]
            scores = []
            for top, every in pool.imap_unordered(work, jobs):
                best += top
                scores += every
            if warm and r == 1:
                best = best[24 * len(a.start):]    # earlier scores used another scale
            best.sort(key=lambda v: -v[0])
            del best[60:]
            scores = np.array(scores)
            history.append(dict(round=r, rollouts=len(scores), clear=int((scores >= 0).sum()),
                                loaded=int((scores >= 0.5).sum()), lifted=int((scores >= 1).sum()),
                                held=int((scores >= 6).sum()), gentle=int((scores >= 8).sum()), best=float(scores.max())))
            print(json.dumps(history[-1]), flush=True)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / f"{a.instance}{'-s%d' % a.seed if a.seed else ''}.json").write_text(json.dumps(dict(
        instance=a.instance, seed=a.seed, history=history,
        candidates=[dict(score=s, **{k: v.tolist() if hasattr(v, "tolist") else v for k, v in c.items()})
                    for s, c in best]), indent=1))


if __name__ == "__main__":
    main()
