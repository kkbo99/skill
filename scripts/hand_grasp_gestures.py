"""Search for several different O6 grasps of one object.

Fingertips are placed on sampled surface points by inverse kinematics, then scored by the rollout of
hand_grasp_search. Refinement keeps the best grasps of every gesture instead of one overall best.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.simulation.grasp_scene import APPROACH, LIFT
from dexdemo.simulation.grasp_validation import contact_sample, ramp
from scripts import hand_grasp_search as hs
from scripts.hand_grasp_search import W

FINGERS = ("index", "middle", "ring", "pinky")
KEEP = 6          # grasps kept for each gesture
STRONG = 7.0      # a score from which the ±2 mm shifts are rolled out as well


def surface(rig, rng, count=6000):
    """Points and outward normals on the exposed part of the allowed geoms."""
    m, d = rig.model, rig.data
    pts, nrm = [], []
    for g in rig.allowed:
        size, kind = m.geom_size[g], m.geom_type[g]
        n = count // len(rig.allowed)
        if kind == mj.mjtGeom.mjGEOM_BOX:
            area = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
            axis = rng.choice(3, n, p=area / area.sum())
            sign = rng.choice([-1.0, 1.0], n)
            p = rng.uniform(-1, 1, (n, 3)) * size
            p[np.arange(n), axis] = sign * size[axis]
            v = np.zeros((n, 3))
            v[np.arange(n), axis] = sign
            # A third lie on an edge, where a contact normal may be anything between the two faces.
            row = np.flatnonzero(rng.random(n) < 0.35)
            other = (axis[row] + rng.integers(1, 3, len(row))) % 3
            way, blend = rng.choice([-1.0, 1.0], len(row)), rng.uniform(0.15, np.pi / 2 - 0.15, len(row))
            p[row, other] = way * size[other]
            v[row] *= np.cos(blend)[:, None]
            v[row, other] = way * np.sin(blend)
        else:    # round geoms: normals of the ellipsoid that bounds them
            half = {mj.mjtGeom.mjGEOM_CYLINDER: size[[0, 0, 1]], mj.mjtGeom.mjGEOM_CAPSULE:
                    np.array([size[0], size[0], size[0] + size[1]])}.get(kind, size)
            v = rng.normal(size=(n, 3))
            v /= np.linalg.norm(v, axis=1)[:, None]
            p = v * half
            v = p / half**2
            v /= np.linalg.norm(v, axis=1)[:, None]
        r = d.geom_xmat[g].reshape(3, 3)
        pts.append(p @ r.T + d.geom_xpos[g])
        nrm.append(v @ r.T)
    pts, nrm = np.concatenate(pts), np.concatenate(nrm)
    keep = pts[:, 2] > 0.001
    for g in rig.object_geoms:
        q = (pts + 1e-4 * nrm - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
        size = m.geom_size[g]
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
            keep &= ~(abs(q) < size).all(1)
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER:
            keep &= ~((np.hypot(q[:, 0], q[:, 1]) < size[0]) & (abs(q[:, 2]) < size[1]))
        elif m.geom_type[g] == mj.mjtGeom.mjGEOM_ELLIPSOID:
            keep &= ~(((q / size)**2).sum(1) < 1)
    return pts[keep], nrm[keep]


def setup(instance, noslip=0):
    hs.setup(instance)
    rig = W["rig"]
    m, d = rig.model, rig.data
    mj.mj_resetData(m, d)
    mj.mj_forward(m, d)
    W["cloud"] = surface(rig, np.random.default_rng(0))
    mesh = {}
    for g in rig.hand_geoms:
        a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
        mesh[g] = m.mesh_vert[a:a + n].astype(float)
    W["tip_mesh"] = {f: (g, mesh[g]) for f, (g,) in W["tips"].items()}
    W["flex"] = {}     # joints that one drive turns, with their ratios
    hand = W["hand"]
    for f in FINGERS:
        parent = hand.m.joint(f"rh_{f}_mcp_pitch").id
        W["flex"][f] = [(m.joint(f"rh_{f}_mcp_pitch").id, 1.0)] + [
            (m.joint(hand.m.joint(c).name).id, r)
            for c, q, r in zip(hand.passive, hand.parents, hand.ratios) if q == parent]
    W["flat"] = W["cloud"][0][:, 2].max() < 0.006
    W["pinch"] = pinches(np.random.default_rng(1))
    W["low_mesh"] = [(g, v[::max(1, len(v) // 60)]) for g, v in mesh.items()]


def place(x):
    """Hand kinematics at palm position, rotation vector and the six drives."""
    rig, m, d = W["rig"], W["rig"].model, W["rig"].data
    m.body_pos[rig.palm] = x[:3]
    m.body_quat[rig.palm] = np.roll(Rotation.from_rotvec(x[3:6]).as_quat(), 1)
    d.qpos[rig.wrist] = 0
    d.qpos[rig.qadr] = W["hand"].expand(np.clip(x[6:], *W["hand"].bounds.T))
    mj.mj_kinematics(m, d)


def world(g, v):
    d = W["rig"].data
    return v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def centre(f):
    g, v = W["tip_mesh"][f]
    return world(g, v.mean(0))


def pinches(rng, count=15000):
    """Postures in which the thumb faces each finger, with the free width between the two tips."""
    lo, hi = W["hand"].bounds.T
    found = {f: ([], []) for f in FINGERS}
    for _ in range(count):
        u = lo + (hi - lo) * rng.random(6)
        u[W["fingers"]] = np.clip(u[W["fingers"]].mean() + rng.normal(0, 0.15, 4), 0, 1.6)
        place(np.r_[np.zeros(6), u])
        thumb = world(*W["tip_mesh"]["thumb"])
        for f in FINGERS:
            tip = world(*W["tip_mesh"][f])
            g = tip.mean(0) - thumb.mean(0)
            g /= np.linalg.norm(g)
            width = (tip @ g).min() - (thumb @ g).max()
            if width > 0.001:
                found[f][0].append(u)
                found[f][1].append(width)
    return {f: (np.array(u), np.array(w)) for f, (u, w) in found.items()}


def lowest():
    """Height of the lowest point of the hand."""
    d = W["rig"].data
    return min((v @ d.geom_xmat[g].reshape(3, 3)[2]).min() + d.geom_xpos[g, 2] for g, v in W["low_mesh"])


def touch(f, normal):
    """The point of this fingertip that meets a surface with that outward normal."""
    v = world(*W["tip_mesh"][f])
    h = v @ normal
    return np.average(v, axis=0, weights=np.exp(-(h - h.min()) / 0.0007))


def contacts(rng):
    """Opposed surface points: one for the thumb and one for each of up to four fingers."""
    pts, nrm = W["cloud"]
    flat = W["flat"]    # only the upper edges of such an object can be reached above the table
    if flat:
        top = (pts[:, 2] > 0.002) & (nrm[:, 2] > 0.2) & (nrm[:, 2] < 0.6)
        pts, nrm = pts[top], nrm[top]
    i = rng.integers(len(pts))
    d = pts - pts[i]
    dist = np.linalg.norm(d, axis=1)
    u = d / np.maximum(dist, 1e-9)[:, None]
    ok = (-(u @ nrm[i]) > 0.45) & ((u * nrm).sum(1) > 0.45) & (dist > 0.002) & (dist < 0.14)
    if not ok.any():
        return None
    idx = np.flatnonzero(ok)
    thin = dist[idx] < 0.02
    if thin.any() and not thin.all():
        idx = idx[thin == (rng.random() < 0.5)]
    j = rng.choice(idx)
    k = rng.choice([1, 2, 3, 4], p=[0.6, 0.3, 0.1, 0] if flat else [0.15, 0.25, 0.35, 0.25])
    first = rng.integers(0, 3 - k + 1) if flat and k < 3 else rng.integers(0, 5 - k)
    side = np.cross(u[j], rng.normal(size=3) if rng.random() < 0.3 else (nrm[j] + [0, 0, 1.0]))
    if np.linalg.norm(side) < 1e-3:
        return None
    side /= np.linalg.norm(side)
    same = np.flatnonzero(nrm @ nrm[j] > 0.5)
    out = {"thumb": (pts[i], nrm[i])}
    for n in range(k):
        goal = pts[j] + side * 0.0195 * (n - (k - 1) / 2)
        near = same[np.argmin(np.linalg.norm(pts[same] - goal, axis=1))]
        if np.linalg.norm(pts[near] - goal) < 0.012:
            out[FINGERS[first + n]] = (pts[near], nrm[near])
    return out if len(out) > 1 else None


def reach(target, rng):
    """Palm pose and drives that put each fingertip on its point, or None."""
    lo, hi = W["hand"].bounds.T
    names = list(target)
    n = 3 * len(names)
    drive = [W["hand"].names.index(f"rh_{f}_mcp_pitch") for f in names[1:]] + W["thumb"]
    back = np.zeros(6)
    back[drive] = rng.uniform(0.04, 0.2) if W["flat"] else rng.uniform(0.1, 0.6)

    gap = np.linalg.norm(target[names[1]][0] - target["thumb"][0])
    posture, sep = W["pinch"][names[1]]
    near = np.argsort(abs(sep - gap) + rng.uniform(0, 0.004, len(sep)))[:200]

    def start():
        """A hand posture with about the right opening, turned so that its pinch lines up."""
        u = posture[rng.choice(near)].copy()
        place(np.r_[np.zeros(6), u])
        y = target[names[1]][0] - target["thumb"][0]
        y /= np.linalg.norm(y)
        x = centre(names[1]) - centre("thumb")
        x /= np.linalg.norm(x)
        R = Rotation.from_rotvec(y * rng.uniform(0, 2 * np.pi)) * Rotation.align_vectors([y], [x])[0]
        mid = (target[names[1]][0] + target["thumb"][0]) / 2
        return np.r_[mid - R.apply((centre(names[1]) + centre("thumb")) / 2), R.as_rotvec(), u]

    steer = 2.0 * (rng.random() < 0.5)    # half of the solves leave the bending direction to the final check

    def bend(f):
        """How far bending this digit moves its tip along the outward normal, -1 to 1. Negative presses."""
        d, p = W["rig"].data, touch(f, target[f][1])
        v = sum(ratio * np.cross(d.xaxis[j], p - d.xanchor[j]) for j, ratio in W["flex"][f])
        return v @ target[f][1] / np.linalg.norm(v)

    # A low object leaves almost no room between the table and tips that bulge over it.
    fine, room = (0.0007, 0.0004) if W["flat"] else (0.002, 0.0007)

    def residual(x):
        place(x)
        tips = np.concatenate([touch(f, target[f][1]) - target[f][0] for f in names]) / fine
        turn = [steer * max(0, bend(f) + 0.5) for f in names[1:]]
        low = lowest()
        place(np.r_[x[:6], np.clip(x[6:] - back, lo, hi)])
        return np.r_[tips, min(0, low - room) / 0.0005, min(0, lowest() - room) / 0.001,
                     (x[6:] - u) * 0.1, turn]

    u, x, least = None, None, np.inf
    for _ in range(40):
        y = start()
        u = y[6:]
        cost = np.sum(residual(y)**2)
        if cost < least:
            x, least = y, cost
    u = x[6:].copy()

    step = np.r_[np.full(3, 1e-5), np.full(9, 1e-4)]
    lower, upper = np.r_[np.full(6, -9.0), lo], np.r_[np.full(6, 9.0), hi]
    r, lam, slow = residual(x), 1e-2, 0
    for _ in range(100):
        J = np.column_stack([(residual(x + e) - r) / s for e, s in zip(np.diag(step), step)])
        A = J.T @ J
        y = np.clip(x - np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-6), J.T @ r), lower, upper)
        q = residual(y)
        if q @ q < r @ r:
            slow = slow + 1 if q @ q > 0.99 * (r @ r) else 0
            x, r, lam = y, q, lam * 0.4
            if slow > 4 or abs(r[:n + 2]).max() < 0.1:
                break
        else:
            lam *= 5
            if lam > 1e4:
                break
    place(x)
    if np.abs(r[:n]).max() > 1.5 or r[n] < -1.0 or r[n + 1] < -1.0 or max(bend(f) for f in names[1:]) > -0.2:
        return None
    rig = W["rig"]    # the digits must not meet each other, and nothing but the fingertips may meet the object
    mj.mj_comPos(rig.model, rig.data)
    mj.mj_collision(rig.model, rig.data)
    for c in rig.data.contact:
        pair = [int(v) in rig.hand_geoms for v in c.geom]
        if all(pair) or any(pair) and c.dist < -0.003:
            return None
    return x, back


def proposal(rng):
    target = contacts(rng)
    found = reach(target, rng) if target else None
    if found is None:
        return []
    x, retreat = found
    lo, hi = W["hand"].bounds.T
    R, u = Rotation.from_rotvec(x[3:6]).as_matrix(), np.clip(x[6:], lo, hi)
    idle = [W["hand"].names.index(f"rh_{f}_mcp_pitch") for f in FINGERS if f not in target]
    out = []
    for _ in range(12):
        axis = -R[:, 2] * rng.uniform(0.0, 1.0) + [0, 0, rng.uniform(0, 1.0)] + rng.normal(0, 0.15, 3)
        axis /= np.linalg.norm(axis)
        if axis[2] < 0.2:
            continue
        back = retreat * rng.uniform(0.5, 1.5, 6)
        if rng.random() < 0.5:
            back[W["fingers"]] = retreat[W["fingers"]]
        push = np.where(np.isin(range(6), W["thumb_yaw"]), rng.uniform(0, 0.2), rng.uniform(0.05, 0.4))
        push = push * (rng.choice([0.02, 0.05, 0.1, 0.2]) if W["flat"] else rng.choice([0.15, 0.4, 1.0]))
        if rng.random() < 0.4:    # a still thumb, against which the fingers press
            push[W["thumb"] + W["thumb_yaw"]] = 0.0
        opening, goal = u - back, u + push
        if rng.random() < 0.5:    # keep the idle fingers out of the way
            opening[idle] = goal[idle] = rng.choice([0.02, 1.5]) if rng.random() < 0.3 else u[idle]
        out.append(dict(mode="contact", tilt=float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1)))),
                        position=x[:3].copy(), rotvec=x[3:6].copy(), axis=axis,
                        opening=np.clip(opening, lo, hi), goal=np.clip(goal, lo, hi)))
    return out


def clear_depth(c):
    """Cheap test of the approach alone, as in rollout: deepest wrong contact, 0 when clear."""
    rig = W["rig"]
    m, d = rig.model, rig.data
    R = Rotation.from_rotvec(c["rotvec"])
    m.body_pos[rig.palm] = c["position"]
    m.body_quat[rig.palm] = np.roll(R.as_quat(), 1)
    m.jnt_axis[m.joint("vertical").id] = R.inv().apply(c["axis"])
    mj.mj_resetData(m, d)
    d.qpos[rig.qadr] = W["hand"].expand(c["opening"])
    worst = 0.0
    for h in (0.0, 0.01, 0.03, 0.06):
        d.qpos[rig.wrist] = h
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_collision(m, d)
        for k in d.contact:
            if (int(k.geom[0]) in rig.hand_geoms) != (int(k.geom[1]) in rig.hand_geoms):
                worst = max(worst, 1e-4 - k.dist)
    return worst


def seeds(job):
    """Contact-seeded rollouts."""
    seed, tries = job
    rng = np.random.default_rng(seed)
    out, stats = [], dict(tries=tries, reached=0, clear=0)
    for _ in range(tries):
        options = proposal(rng)
        stats["reached"] += bool(options)
        if not options:
            continue
        depth = [clear_depth(c) for c in options]
        c = options[int(np.argmin(depth))]
        stats["clear"] += min(depth) == 0
        if min(depth) < 0.01:
            s = hs.rollout(c)
            out.append((s, W["key"], c))
    return out, stats


def recruit(c, rng):
    """Press with one more drive, or with one drive harder."""
    lo, hi = W["hand"].bounds.T
    i = rng.choice(W["fingers"])
    out = dict(c, opening=np.array(c["opening"]), goal=np.array(c["goal"]))
    out["goal"][i] = np.clip(out["goal"][i] + rng.uniform(0.05, 0.8), lo[i], hi[i])
    out["opening"][i] = np.clip(out["opening"][i] + rng.normal(0, 0.3), lo[i], out["goal"][i])
    return out


def released(c):
    """Continue the last rollout as the wrist gate does: lower, open, retreat. True when the object stays."""
    rig = W["rig"]
    m, d = rig.model, rig.data
    squeeze = d.ctrl[rig.drives].copy()
    for i in range(2100):
        height = LIFT * (1 - ramp(i, 0, 650)) + APPROACH * ramp(i, 1250, 650)
        rig.command(squeeze + (c["opening"] - squeeze) * ramp(i, 650, 550), height)
        mj.mj_step(m, d)
        if i % 20 == 0:
            _, _, _, depth, bad, _ = contact_sample(rig, i)
            if bad or depth > 0.002:
                return False
    return (np.linalg.norm(d.xpos[rig.tool] - m.qpos0[-7:-4]) < 0.0045
            and not any(int(g) in rig.hand_geoms for k in d.contact for g in k.geom))


def robust(c, score, key):
    """Also demand what the wrist gate demands: drive margin, release, and the four ±2 mm positions."""
    if score < STRONG:
        return score, key
    total = []
    for shift in ((0, 0, 0), (.002, 0, 0), (-.002, 0, 0), (0, .002, 0), (0, -.002, 0)):
        moved = dict(c, position=np.add(c["position"], shift))
        v = hs.rollout(moved) if any(shift) else score
        if v < 6:
            total.append(v - 2)
            continue
        soft = W["strain"] <= 1.1        # 3.3 N·m, below the 3.6 of the gate
        total.append(v - 2 + soft + released(moved))
    return STRONG - 2 + (np.mean(total) - STRONG + 2 if min(total) >= STRONG - 2 else 0.1 * len(
        [v for v in total if v >= STRONG - 2])), key


def refine(job):
    seed, count, parents, s = job
    rng = np.random.default_rng(seed)
    out, scores = [], []
    for _ in range(count):
        c = hs.jitter(parents[rng.integers(len(parents))], rng, s * rng.choice([0.05, 0.15, 0.4] if W["flat"] else [0.3, 1.0]))
        if rng.random() < 0.3:
            c = recruit(c, rng)
        if rng.random() < 0.5:
            c = hs.soften(c, rng.uniform(0.8, 3.0))
        if c is None:
            continue
        c["tilt"] = float(np.degrees(np.arccos(np.clip(-Rotation.from_rotvec(c["rotvec"]).as_matrix()[2, 2], -1, 1))))
        score, key = robust(c, hs.rollout(c), W["key"])
        scores.append(score)
        out.append((score, key, c))
    out.sort(key=lambda v: -v[0])
    return out[:20], scores


def archive(rows):
    """Best rows of every gesture. Grasps that never lifted share one group."""
    groups = {}
    for row in sorted(rows, key=lambda v: -v[0]):
        key = row[1] if row[1] is not None and row[0] >= 5 else None
        groups.setdefault(key, []).append(row)
    for key in groups:
        groups[key] = groups[key][:40 if key is None else KEEP]
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("instance")
    p.add_argument("output", type=Path)
    p.add_argument("--tries", type=int, default=20000, help="contact seeds")
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--each", type=int, default=2400)
    p.add_argument("--start", type=Path, nargs="*", default=[], help="earlier results to refine as well")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows, history = [], []

    def save():
        (a.output / f"{a.instance}-g{a.seed}.json").write_text(json.dumps(dict(
            instance=a.instance, seed=a.seed, history=history,
            candidates=[dict(score=s, gesture=k, **{n: v.tolist() if hasattr(v, "tolist") else v for n, v in c.items()})
                        for s, k, c in sorted(rows, key=lambda v: -v[0])]), indent=1))

    with Pool(a.workers, setup, (a.instance,)) as pool:
        total, scores = dict(tries=0, reached=0, clear=0), []
        jobs = [(np.random.SeedSequence([a.seed, 0, i]).generate_state(1)[0], 40) for i in range(a.tries // 40)]
        for out, stats in pool.imap_unordered(seeds, jobs):
            rows += out
            scores += [s for s, _, _ in out]
            total = {k: total[k] + stats[k] for k in total}
        scores = np.array(scores or [0.0])
        for path in a.start:
            for v in json.loads(path.read_text())["candidates"]:
                c = {k: np.array(x) if isinstance(x, list) else x for k, x in v.items() if k not in ("score", "gesture")}
                key = v.get("gesture")     # earlier scores may be on another scale, so they rank last
                rows.append((5.0, (tuple(key[0]), *key[1:]), c) if key else (0.0, None, c))
        for r in range(a.rounds + 1):
            groups = archive(rows)
            rows = [v for g in groups.values() for v in g]
            history.append(dict(round=r, **(total if not r else {}), rollouts=len(scores),
                                loaded=int((scores >= 0.5).sum()), held=int((scores >= 6).sum()),
                                strong=int((scores >= STRONG + 0.5).sum()), best=float(scores.max()),
                                gestures={str(k): round(float(g[0][0]), 2) for k, g in groups.items() if k is not None}))
            print(json.dumps(history[-1]), flush=True)
            save()
            if r == a.rounds:
                break
            keys = [k for k in groups if k is not None]
            # Held gestures share the parents equally. Grasps that never held fill the rest.
            parents = [c for k in keys for _, _, c in (groups[k] * KEEP)[:KEEP]]
            if len(keys) < 4:
                parents += [c for _, _, c in groups.get(None, [])]
            jobs = [(np.random.SeedSequence([a.seed, r + 1, i]).generate_state(1)[0], 30, parents, max(0.3, 0.85**r))
                    for i in range(a.each // 30)]
            scores = []
            for out, every in pool.imap_unordered(refine, jobs):
                rows += out
                scores += every
            scores = np.array(scores or [0.0])


if __name__ == "__main__":
    main()
