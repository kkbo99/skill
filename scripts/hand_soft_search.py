"""O6 gathering pinches for the two soft C1 objects, the banana peel and the cloth, on the fixed wrist.

Both are simulated as C1 defines them. They are not registered wrist assets, so nothing here enters the
grasp library. Sliding friction is 0.8 between hand and object, 1.0 between peel and table.
"""
import argparse
from hashlib import sha256
import json
from multiprocessing import Pool
import os
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_assets import HAND_FRICTION, SUPPORT_FRICTION
from dexdemo.simulation.grasp_scene import APPROACH, PALM, descendants, numbers
from dexdemo.simulation.grasp_validation import FINGERS, LOAD_EPS, ramp
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts import hand_grasp_gestures as gestures
from scripts import hand_grasp_search as hs

CAP_NM, MARGIN_NM = 4.0, 3.6
LIFT = {"banana_peel_1": 0.065, "cloth": 0.25}     # the cloth has to hang clear of the table
SHIFTS_M = {"nominal": (0, 0, 0), "x+2mm": (.002, 0, 0), "x-2mm": (-.002, 0, 0),
            "y+2mm": (0, .002, 0), "y-2mm": (0, -.002, 0)}
CLOSE, RAISE, HOLD, END = 850, 1500, 2200, 5200
W = {}


def build(name):
    source = Path(os.environ["DEXDEMO_WORKER_C_ROOT"], "generated/scene.xml").read_bytes()
    tree = ET.fromstring(source)
    xml = ET.parse(ROOT / "o6_right.xml").getroot()
    xml.find("compiler").set("assetdir", str(ROOT))
    xml.find("option").set("timestep", ".001")
    xml.append(tree.find("extension"))
    for geom in xml.iter("geom"):       # the upstream hand carries 4.0, which would win every contact
        geom.set("friction", f"{HAND_FRICTION} .005 .0001")
    palm = xml.find("worldbody/body")
    ET.SubElement(palm, "joint", name="vertical", type="slide", axis="0 0 1", armature=".25")
    ET.SubElement(xml.find("actuator"), "position", joint="vertical", name="wrist", kp="12000", kv="200")
    world = xml.find("worldbody")
    ET.SubElement(world, "geom", name="support", type="plane", size="1 1 .02",
                  friction=f"{SUPPORT_FRICTION} .005 .0001")
    if name == "cloth":
        item = tree.find(".//flexcomp[@name='cloth']")
        item.attrib.pop("material")
        item.set("pos", "0 0 .0025")
        item.find("contact").set("friction", f"{HAND_FRICTION} .005 .0001")
    else:
        defaults = tree.find("./default/geom").attrib
        item = tree.find(f".//body[@name='{name}']")
        item.set("pos", "-.03 0 .0018")
        item.set("quat", "1 0 0 0")
        for geom in item.iter("geom"):
            geom.attrib = defaults | geom.attrib | {"friction": f"{HAND_FRICTION} .005 .0001"}
        for part in item.iter("composite"):
            for skin in part.findall("skin"):
                part.remove(skin)
    world.append(item)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), sha256(source).hexdigest()


class Rig:
    def __init__(self, name):
        self.m, self.scene_sha256 = build(name)
        m, self.name, self.hand = self.m, name, O6Grasp()
        self.d = mj.MjData(m)
        self.palm = m.body(PALM).id
        self.wrist = m.joint("vertical").qposadr[0]
        self.lift = m.actuator("wrist").id
        self.qadr = np.array([m.joint(self.hand.m.joint(i).name).qposadr[0] for i in range(11)])
        self.drives = np.array([m.actuator(n + "_drive").id for n in self.hand.names])
        m.actuator_forcelimited[self.drives] = True
        m.actuator_forcerange[self.drives] = [-CAP_NM, CAP_NM]
        part = descendants(m, self.palm)
        self.hand_geoms = {int(g) for g in np.flatnonzero(m.geom_contype | m.geom_conaffinity) if part[m.geom_bodyid[g]]}
        self.table = m.geom("support").id
        self.who = {}
        for g in self.hand_geoms:
            word = m.body(m.geom_bodyid[g]).name.split("_")[1]
            self.who[g] = FINGERS.index(word) if word in FINGERS else None
        self.soft = name == "cloth"
        if not self.soft:
            body = descendants(m, m.body(name).id)
            self.item = [int(g) for g in np.flatnonzero(m.geom_contype | m.geom_conaffinity) if body[m.geom_bodyid[g]]]
            self.bodies = np.flatnonzero(body)
        # Settle the object once, with the hand far above it.
        self.mount(np.array([0, 0, 0.5]), Rotation.identity(), np.array([0, 0, 1.0]))
        mj.mj_resetData(m, self.d)
        for _ in range(600):
            mj.mj_step(m, self.d)
        self.rest = self.d.qpos.copy()
        self.low = self.points()[:, 2].min()

    def mount(self, position, rotation, axis):
        m = self.m
        m.body_pos[self.palm] = position
        m.body_quat[self.palm] = np.roll(rotation.as_quat(), 1)
        m.jnt_axis[m.joint("vertical").id] = rotation.inv().apply(axis)

    def points(self):
        """Cloth vertices, or peel segment centres."""
        return self.d.flexvert_xpos.copy() if self.soft else self.d.xpos[self.bodies].copy()

    def contacts(self):
        """Pressing digits with summed force vectors, table load on the object, wrong contact, depth, touched points."""
        m, d, f = self.m, self.d, np.zeros(6)
        push, table, wrong, depth, near = {}, 0.0, None, 0.0, []
        for i, c in enumerate(d.contact):
            a, b = map(int, c.geom)
            hand = a if a in self.hand_geoms else b if b in self.hand_geoms else None
            mj.mj_contactForce(m, d, i, f)
            flexible = max(c.flex) >= 0
            other = b if hand == a else a
            if hand is None:
                if self.table in (a, b):
                    table += f[0]
                continue
            if not flexible and (self.soft or other not in self.item):
                if c.dist < -1e-5 or f[0] > LOAD_EPS:
                    wrong = f"{m.geom(other).name or m.body(m.geom_bodyid[other]).name}|{m.body(m.geom_bodyid[hand]).name}"
                continue
            depth = max(depth, -c.dist)
            if f[0] > LOAD_EPS and self.who[hand] is not None:
                n = np.array(c.frame[:3]) * (1 if hand == a else -1)
                push[self.who[hand]] = push.get(self.who[hand], 0) + f[0] * n
                near.append(c.pos.copy())
        return push, table, wrong, depth, near


def simulate(rig, c, *, shift=(0, 0, 0), close=True, full=False, record=False):
    """full runs the wrist sequence of grasp_validation and a release. Otherwise a short screening."""
    m, d = rig.m, rig.d
    R = Rotation.from_rotvec(c["rotvec"])
    rig.mount(np.add(c["position"], shift), R, c["axis"])
    mj.mj_resetData(m, d)
    d.qpos[:] = rig.rest
    start = 0 if full else CLOSE
    d.qpos[rig.wrist] = APPROACH if full else 0.0
    d.qpos[rig.qadr] = rig.hand.expand(c["opening"])
    d.ctrl[rig.drives], d.ctrl[rig.lift] = c["opening"], d.qpos[rig.wrist]
    mj.mj_forward(m, d)
    top = LIFT[rig.name]
    end = END + 2400 if full and close else END if full else HOLD + 500
    out = dict(reason=None, peak=0.0, depth=0.0, coupling=0.0, digits=9, carried=None, score=0.0, slip=0.0)
    kept, states, held, pinched, top_share = None, [], 0, 0, 0.0
    for i in range(start, end):
        progress = ramp(i, CLOSE, 550) if close else 0.0
        u = c["opening"] + progress * (c["goal"] - c["opening"])
        h = APPROACH * (1 - ramp(i, 150, 650)) * full + top * ramp(i, RAISE, 650)
        if i >= END:      # release: lower, open, retreat
            k = i - END
            u = c["goal"] + ramp(k, 650, 550) * (c["opening"] - c["goal"])
            h = top * (1 - ramp(k, 0, 650)) + APPROACH * ramp(k, 1250, 650)
        d.ctrl[rig.drives], d.ctrl[rig.lift] = u, h
        mj.mj_step(m, d)
        if record:
            states.append(d.qpos.copy())
        if not full and i % 5:
            continue
        mj.mj_forward(m, d)
        push, table, wrong, depth, near = rig.contacts()
        out["depth"] = max(out["depth"], depth)
        q = d.qpos[rig.qadr]
        out["coupling"] = max(out["coupling"], float(np.max(abs(q[rig.hand.passive] - q[rig.hand.parents] * rig.hand.ratios))))
        if i >= RAISE and i < END:
            out["peak"] = max(out["peak"], float(abs(d.actuator_force[rig.drives]).max()))
        if wrong:
            out["reason"] = "Touched " + wrong
        elif d.warning.number.any() or not np.isfinite(d.qpos).all():
            out["reason"] = "UnstableSimulation"
        elif out["depth"] > 0.002:
            out["reason"] = "PenetrationLimit"
        elif out["coupling"] > 0.020:
            out["reason"] = "HandLinkageLimit"
        elif i < CLOSE and push:
            out["reason"] = "TouchedBeforeClosing"
        if out["reason"]:
            out["score"] = 0.5 * min(1.0, (i - start) / (END - start)) + 0.1 * len(push)
            break
        if i >= CLOSE + 300:
            pinched += len(push) >= 2
        if RAISE <= i < END:
            p = rig.points()
            top_share = max(top_share, float((p[:, 2] > rig.low + 0.005).mean()))
            if i >= HOLD or not full and i >= RAISE + 650:
                out["digits"] = min(out["digits"], len(push))
                held += len(push) >= 2
                rise = p[:, 2].min() - rig.low
                if len(push) < 2:
                    out["reason"] = "LostPinch"
                elif table > LOAD_EPS:
                    out["reason"] = "StillOnTable"
                elif rise < 0.020:
                    out["reason"] = "LowClearance"
                rot = d.xmat[rig.palm].reshape(3, 3)
                local = (p - d.xpos[rig.palm]) @ rot
                if kept is None and near:
                    # the part of the object that lies between the fingers
                    which = np.argsort(np.linalg.norm(p - np.mean(near, 0), axis=1))[:3]
                    kept = which, local[which]
                if kept is not None:
                    out["slip"] = float(np.linalg.norm(local[kept[0]] - kept[1], axis=1).max())
                    if out["slip"] > 0.005 and not out["reason"]:
                        out["reason"] = "ObjectSlip"
                if out["reason"]:
                    grip = len(push)
                    share = float((p[:, 2] > rig.low + 0.02).mean())
                    out["score"] = 1 + 0.3 * grip + share + held / 1000 + top_share + min(0.5, pinched / 400)
                    break
    else:
        out["score"] = 4 + 0.5 * (out["digits"] - 2) + np.exp(-out["slip"] / 0.002) + (out["peak"] < 3.3)
        if full and close:
            push, table, _, _, _ = rig.contacts()
            if push or table < 0.01:
                out["reason"] = "ReleaseUnsettled"
        if out["reason"] is None and close and out["peak"] >= MARGIN_NM:
            out["reason"] = "DriveMargin"
    out.update(success=out["reason"] is None, steps=i + 1)
    if record:
        out["states"] = np.array(states)
    return out


def sample(rng):
    """Thumb and one to three fingers on both sides of a spot of the flat object, to be drawn together."""
    name = W["rig"].name
    if name == "cloth":
        spot = np.r_[rng.uniform(-0.085, 0.085), rng.uniform(-0.115, 0.115)]
        wide = rng.uniform(0.015, 0.06)
        slope = np.radians(rng.uniform(35, 80))
    else:
        spot = np.r_[rng.uniform(-0.045, 0.045), rng.uniform(-0.025, 0.025)]
        wide = rng.uniform(0.012, 0.05)
        slope = np.radians(rng.uniform(10, 45))
    phi = rng.uniform(0, 2 * np.pi)
    e = np.array([np.cos(phi), np.sin(phi), 0.0])
    side = np.array([-e[1], e[0], 0.0])
    z = 0.0045 if name == "cloth" else 0.0025
    mid = np.r_[spot, z]
    k = rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
    first = rng.integers(0, 4 - k)
    up = np.array([0, 0, np.sin(slope)])
    target = {"thumb": (mid + e * wide / 2, e * np.cos(slope) + up)}
    for n in range(k):
        target[gestures.FINGERS[first + n]] = (mid - e * wide / 2 + side * 0.0195 * (n - (k - 1) / 2),
                                               -e * np.cos(slope) + up)
    found = gestures.reach(target, rng)
    if found is None:
        return None
    x, back = found
    lo, hi = W["rig"].hand.bounds.T
    u = np.clip(x[6:], lo, hi)
    R = Rotation.from_rotvec(x[3:6])
    axis = -R.as_matrix()[:, 2] * rng.uniform(0, 1) + [0, 0, rng.uniform(0.2, 1.0)]
    axis /= np.linalg.norm(axis)
    if axis[2] < 0.3:
        return None
    push = np.zeros(6)
    used = [W["rig"].hand.names.index(f"rh_{f}_mcp_pitch") for f in target if f != "thumb"]
    push[used] = rng.uniform(0.1, 0.8)
    push[hs.W["thumb"]] = rng.uniform(0, 0.4)
    push[hs.W["thumb_yaw"]] = rng.uniform(-0.2, 0.3)
    return dict(position=x[:3] + [0, 0, rng.uniform(0, 0.003)], rotvec=x[3:6].copy(), axis=axis,
                opening=np.clip(u - back, lo, hi), goal=np.clip(u + push, lo, hi), digits=list(target))


def setup(name):
    hs.setup("spoon_1")
    gestures.setup("spoon_1")       # only its hand and table are used, for the fingertip solver
    W["rig"] = Rig(name)


def work(job):
    seed, count, parents, s = job
    rng, rig, out, tries = np.random.default_rng(seed), W["rig"], [], 0
    while tries < count:
        tries += 1
        if parents:
            c = hs.jitter(parents[rng.integers(len(parents))], rng, s * rng.choice([0.1, 0.3, 0.8]))
            if rng.random() < 0.3:
                c = gestures.recruit(c, rng)
        else:
            c = sample(rng)
        if c is None:
            continue
        r = simulate(rig, c)
        out.append((r["score"], c, r["reason"]))
    return out, tries


def family(c):
    return len(c["digits"]), int(np.degrees(np.arccos(np.clip(-Rotation.from_rotvec(c["rotvec"]).as_matrix()[2, 2], -1, 1))) // 30)


def verify(job):
    name, index, c, output = job
    rig, cases, hashes = Rig(name), {}, {}
    for case, shift in SHIFTS_M.items():
        r = simulate(rig, c, shift=shift, full=True, record=True)
        states = r.pop("states")
        if r["success"]:
            r["replay_max_error"] = float(abs(simulate(Rig(name), c, shift=shift, full=True, record=True)["states"] - states).max())
        cases[case] = r
        if case == "nominal":
            path = output / f"{name}-{index:02d}.npz"
            np.savez_compressed(path, qpos=states.astype(np.float32))
            hashes[path.name] = sha256(path.read_bytes()).hexdigest()
            if not r["success"]:
                break
    else:
        cases["open"] = simulate(rig, c, full=True, close=False)
    ok = (len(cases) == 6 and all(cases[n]["success"] and cases[n]["replay_max_error"] == 0 for n in SHIFTS_M)
          and not cases["open"]["success"])
    return dict(index=index, ok=ok, grasp=c, cases=cases, sha256=hashes, scene_sha256=rig.scene_sha256)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("object", choices=list(LIFT))
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, default=4000)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--each", type=int, default=600)
    p.add_argument("--top", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows, history = [], []
    with Pool(a.workers, setup, (a.object,)) as pool:
        for r in range(a.rounds + 1):
            parents = [c for _, c, _ in rows[:24]]
            total, chunk = (a.each, 10) if r else (a.first, 25)
            jobs = [(np.random.SeedSequence([a.seed, r, i]).generate_state(1)[0], chunk, parents if r else [], 0.85**(r - 1))
                    for i in range(total // chunk)]
            new, tries = [], 0
            for out, n in pool.imap_unordered(work, jobs):
                new += out
                tries += n
            groups = {}
            for row in sorted(rows + new, key=lambda v: -v[0]):
                groups.setdefault(family(row[1]), []).append(row)
            rows = sorted((v for g in groups.values() for v in g[:8]), key=lambda v: -v[0])
            reasons = {}
            for _, _, why in new:
                reasons[why or "success"] = reasons.get(why or "success", 0) + 1
            history.append(dict(round=r, tries=tries, rollouts=len(new), best=rows[0][0] if rows else None,
                                families={str(k): round(g[0][0], 2) for k, g in groups.items()}, reasons=reasons))
            print(json.dumps(history[-1]), flush=True)
            if not rows:
                break
        jobs = [(a.object, i, c, a.output) for i, (v, c, _) in enumerate(rows[:a.top]) if v >= 4]
        checked = pool.map(verify, jobs, chunksize=1)
    (a.output / f"{a.object}.json").write_text(json.dumps(dict(
        friction=dict(hand_object=HAND_FRICTION, object_table=SUPPORT_FRICTION), drive_cap_nm=CAP_NM,
        history=history, passed=sum(v["ok"] for v in checked), tried=len(checked),
        best=[dict(score=v, reason=why, **{k: x.tolist() if hasattr(x, "tolist") else x for k, x in c.items()})
              for v, c, why in rows[:24]],
        candidates=[dict(v, grasp={k: x.tolist() if hasattr(x, "tolist") else x for k, x in v["grasp"].items()})
                    for v in checked]), indent=1))
    print("passed", sum(v["ok"] for v in checked), "/", len(checked))
    for v in checked:
        print(v["index"], v["ok"], v["grasp"]["digits"], {n: x["reason"] or "ok" for n, x in v["cases"].items()})


if __name__ == "__main__":
    main()
