"""Non-prehensile O6 gestures that open a hinged bin lid: press a fingertip on a lid face and lift by friction.

Independent of any arm. The palm follows a planned path on position drives. The lid has no actuator.
Friction is 0.8 between hand and lid, and each hand drive is capped at 4 N·m.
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
from dexdemo.simulation.grasp_scene import PALM, GraspScene, descendants, numbers
from dexdemo.simulation.grasp_validation import FINGERS, ramp
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp

CAP_NM, MARGIN_NM = 4.0, 3.6
OPEN_RAD = np.radians(85.0)          # within 5 degrees of the hinge stop, as LifeC1 OpenLid demands
STOP_RAD = np.radians(93.0)
PRESS, ARC, LEAVE, REST, END = 600, 900, 3600, 4100, 4700     # 1 ms steps
SHIFTS_M = {"nominal": (0, 0, 0), "x+2mm": (.002, 0, 0), "x-2mm": (-.002, 0, 0),
            "y+2mm": (0, .002, 0), "y-2mm": (0, -.002, 0)}
W = {}


def build(target, stiffness=12000):
    """Both C1 bins on the table, the lid of one on its passive hinge, and the hand on a position-driven palm."""
    source = Path(os.environ["DEXDEMO_WORKER_C_ROOT"], "generated/scene.xml").read_bytes()
    tree = ET.fromstring(source)
    defaults = tree.find("./default/geom").attrib
    fixture = ET.Element("mujoco")
    world = ET.SubElement(fixture, "worldbody")
    ET.SubElement(world, "geom", name="support", type="plane", size="1 1 .02")
    centre = np.fromstring(tree.find(f".//body[@name='{target}']").get("pos"), sep=" ")
    for name in ("dry_waste_bin", "wet_waste_bin"):
        body = tree.find(f".//body[@name='{name}']")
        for node in list(body.iter()):
            for child in list(node):
                if child.tag == "site" or child.tag == "geom" and child.get("contype") == "0":
                    node.remove(child)
        for geom in body.iter("geom"):
            geom.attrib = defaults | geom.attrib
        body.set("pos", numbers(np.fromstring(body.get("pos"), sep=" ") - centre))
        lid = body.find("body")
        if name == target:
            lid.set("name", "tool")
            lid.find("joint").set("name", "lid")
        else:
            lid.remove(lid.find("joint"))
        world.append(body)
    panel = target + "_lid_panel"
    scene = GraspScene(ET.tostring(fixture, encoding="unicode"), (panel,), HAND_FRICTION, target_joint="lid",
                       screen_load_kg=.09, support_friction=SUPPORT_FRICTION, independent_friction=True)
    xml = ET.parse(ROOT / "o6_right.xml").getroot()
    xml.find("compiler").set("assetdir", str(ROOT))
    xml.find("option").set("timestep", ".001")
    palm = xml.find("worldbody/body")
    for i, name in enumerate("xyz"):
        ET.SubElement(palm, "joint", name="palm_" + name, type="slide", axis=numbers(np.eye(3)[i]), armature=".25")
        ET.SubElement(xml.find("actuator"), "position", joint="palm_" + name, name="palm_" + name, kp=str(stiffness), kv="200")
    ET.SubElement(palm, "joint", name="palm_roll", type="hinge", axis="1 0 0", armature=".02")
    ET.SubElement(xml.find("actuator"), "position", joint="palm_roll", name="palm_roll", kp="600", kv="15")
    xml.find("worldbody").extend(world)
    for i, geom in enumerate(xml.findall(".//worldbody//geom")):
        geom.attrib.setdefault("name", f"phy_geom_{i}")
    m = mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    scene._add_contact_pairs(xml, m, descendants(m, m.body("tool").id))
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode")), panel, sha256(source).hexdigest()


class Rig:
    def __init__(self, target, stiffness=12000):
        self.m, panel, self.scene_sha256 = build(target, stiffness)
        m, self.hand = self.m, O6Grasp()
        self.d = mj.MjData(m)
        self.palm, self.panel = m.body(PALM).id, m.geom(panel).id
        self.lid = m.joint("lid")
        self.qadr = np.array([m.joint(self.hand.m.joint(i).name).qposadr[0] for i in range(11)])
        self.drives = np.array([m.actuator(n + "_drive").id for n in self.hand.names])
        names = ("palm_x", "palm_y", "palm_z", "palm_roll")
        self.slide = np.array([m.joint(n).qposadr[0] for n in names])
        self.move = np.array([m.actuator(n).id for n in names])
        m.actuator_forcelimited[self.drives] = True
        m.actuator_forcerange[self.drives] = [-CAP_NM, CAP_NM]
        part = descendants(m, self.palm)
        self.hand_geoms = {int(g) for g in np.flatnonzero(m.geom_contype) if part[m.geom_bodyid[g]]}
        self.tips, self.digit = {}, {}
        for g in self.hand_geoms:
            name = m.body(m.geom_bodyid[g]).name
            if name.endswith("_distal"):
                a, n = m.mesh_vertadr[m.geom_dataid[g]], m.mesh_vertnum[m.geom_dataid[g]]
                self.tips[name.split("_")[1]] = (g, m.mesh_vert[a:a + n].astype(float))
                self.digit[g] = name.split("_")[1]

    def turn(self, rotation):
        """Mount the hand at this starting orientation. The palm joints keep to the world axes."""
        m = self.m
        m.body_pos[self.palm] = 0
        m.body_quat[self.palm] = np.roll(rotation.as_quat(), 1)
        for i, name in enumerate(("palm_x", "palm_y", "palm_z")):
            m.jnt_axis[m.joint(name).id] = rotation.inv().apply(np.eye(3)[i])
        m.jnt_axis[m.joint("palm_roll").id] = rotation.inv().apply([1, 0, 0])

    def tip_points(self, u, digits):
        """Vertices of the pressing fingertips in the palm frame."""
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[self.qadr] = self.hand.expand(u)
        mj.mj_kinematics(m, d)
        r, p = d.xmat[self.palm].reshape(3, 3), d.xpos[self.palm]
        return {f: ((self.tips[f][1] @ d.geom_xmat[self.tips[f][0]].reshape(3, 3).T
                     + d.geom_xpos[self.tips[f][0]]) - p) @ r for f in digits}


def face(c):
    """Contact point and outward normal on the closed lid, in the bin frame."""
    if c["face"] == "front":
        return np.array([c["along"], -0.075, 0.155 + c["high"]]), np.array([0.0, -1.0, 0.0])
    side = 1.0 if c["face"] == "right" else -1.0
    return np.array([0.07 * side, c["along"], 0.155 + c["high"]]), np.array([side, 0.0, 0.0])


def path(rig, c, shift=(0, 0, 0), away=0.0):
    """Palm x, y, z and roll for every step. The fingertips keep to one spot of the turning lid."""
    hinge = np.array([0.0, 0.075, 0.155])
    R0 = Rotation.from_rotvec(c["rotvec"])
    tips = rig.tip_points(c["u"], c["digits"])
    spot, normal = face(c)

    def pose(angle, gap):
        turn = Rotation.from_rotvec([-angle, 0, 0])
        n = turn.apply(normal)
        R = Rotation.from_rotvec([-angle * c["follow"], 0, 0]) * R0
        touch = []
        for v in tips.values():
            w = R.apply(v)
            h = w @ n
            touch.append(np.average(w, axis=0, weights=np.exp(-(h - h.min()) / 0.0007)))
        touch = np.array(touch)
        point = touch.mean(0)
        point = point + n * ((touch @ n).min() - point @ n)       # the foremost tip sets the distance
        return np.r_[hinge + turn.apply(spot - hinge) - point + n * gap + shift, -angle * c["follow"]]

    knots = np.linspace(0, np.radians(c["angle"]), 60)
    arc = np.array([pose(a, away - c["press"]) for a in knots])
    i = np.arange(END)
    at = ramp(i, ARC, LEAVE - ARC - 200) * knots[-1]
    out = np.column_stack([np.interp(at, knots, arc[:, k]) for k in range(4)])
    start, end = pose(0.0, 0.05 + away), pose(knots[-1], 0.05 + away)
    contact = pose(0.0, 0.005 + away)      # stay clear of the lid under every ±2 mm shift
    a, b, e = ramp(i, 0, PRESS - 50)[:, None], ramp(i, PRESS, ARC - PRESS - 50)[:, None], ramp(i, LEAVE, 400)[:, None]
    lead = start + (contact - start) * a + (arc[0] - contact) * b
    out = np.where((i < ARC)[:, None], lead, out)
    return np.where((i >= LEAVE)[:, None], arc[-1] + (end - arc[-1]) * e, out)


def simulate(rig, c, *, shift=(0, 0, 0), away=0.0, record=False, controls=None):
    m, d = rig.m, rig.d
    rig.turn(Rotation.from_rotvec(c["rotvec"]))
    way = path(rig, c, shift, away) if controls is None else controls
    mj.mj_resetData(m, d)
    d.qpos[rig.qadr] = rig.hand.expand(c["u"])
    d.qpos[rig.slide] = way[0]
    d.ctrl[rig.drives] = c["u"]
    q = rig.lid.qposadr[0]
    f = np.zeros(6)
    out = dict(reason=None, opened=0.0, depth=0.0, peak=0.0, load=0.0, digits=[], coupling=0.0)
    digits, states, angles, touching = set(), [], [], []
    for i in range(END):
        d.ctrl[rig.move] = way[i]
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
        load = 0.0
        for k, con in enumerate(d.contact):
            a, b = map(int, con.geom)
            hand = [g for g in (a, b) if g in rig.hand_geoms]
            if not hand:
                continue
            other = b if a in rig.hand_geoms else a
            if len(hand) == 2 or other != rig.panel or hand[0] not in rig.digit:
                out["reason"] = f"Touched {m.geom(other).name or m.body(m.geom_bodyid[other]).name}"
                break
            mj.mj_contactForce(m, d, k, f)
            out["depth"] = max(out["depth"], -con.dist)
            load += f[0]
            if f[0] > 1e-4:
                digits.add(rig.digit[hand[0]])
        hq = d.qpos[rig.qadr]
        out["coupling"] = max(out["coupling"], np.max(abs(hq[rig.hand.passive] - hq[rig.hand.parents] * rig.hand.ratios)))
        out["load"] = max(out["load"], load)
        out["peak"] = max(out["peak"], float(np.max(abs(d.actuator_force[rig.drives]))))
        angles.append(float(d.qpos[q]))
        touching.append(load)
        if record:
            states.append(np.r_[d.qpos, d.ctrl])
        if out["reason"] is None and out["depth"] > 0.002:
            out["reason"] = "PenetrationLimit"
        if out["reason"] is None and out["coupling"] > 0.020:
            out["reason"] = "HandLinkageLimit"
        if out["reason"] is None and d.warning.number.any():
            out["reason"] = "UnstableSimulation"
        if out["reason"] is None and i < PRESS - 50 and load > 1e-4:
            out["reason"] = "TouchedBeforePress"
        if out["reason"]:
            break
    out.update(opened=max(angles), digits=sorted(digits, key=FINGERS.index), steps=len(angles), final=angles[-1])
    if out["reason"] is None:
        tail = slice(REST + 200, None)
        if min(angles[tail]) < OPEN_RAD:
            out["reason"] = "LidNotOpen"
        elif max(touching[tail]) > 1e-4:
            out["reason"] = "LidStillHeld"
        elif out["opened"] > STOP_RAD:
            out["reason"] = "PushedPastStop"
        elif out["peak"] >= MARGIN_NM:
            out["reason"] = "DriveMargin"
    out["success"] = out["reason"] is None
    if record:
        out["states"] = np.array(states)
        out["way"] = way
        out["force"] = np.array(touching)
    return out


def score(r):
    """Angle reached, then every gate, then little force."""
    s = r["opened"] / (np.pi / 2) + 0.2 * r["steps"] / END
    if r["steps"] == END:
        s += 0.5 + min(1.0, r["final"] / OPEN_RAD)
    return s + (2 + 0.5 * np.exp(-r["load"] / 20) if r["success"] else 0)


GROUPS = (("index",), ("middle",), ("thumb",), ("index", "middle"), ("middle", "ring"),
          ("index", "middle", "ring"), ("index", "middle", "ring", "pinky"))


def sample(rng, rig):
    lo, hi = rig.hand.bounds.T
    digits = GROUPS[rng.integers(len(GROUPS))]
    u = lo + (hi - lo) * rng.random(6)
    bent = rng.uniform(0.0, 1.5)
    for i, n in enumerate(rig.hand.names):
        if "thumb" not in n:
            f = n.split("_")[1]
            u[i] = bent if f in digits or "thumb" in digits else rng.choice([bent, 1.5])
    c = dict(face=str(rng.choice(["front", "front", "left", "right"])), digits=list(digits), u=np.clip(u, lo, hi),
             high=rng.uniform(-0.002, 0.003), press=rng.uniform(0.001, 0.005), follow=float(rng.choice([0.0, 0.5, 1.0])),
             angle=rng.uniform(86, 92))
    c["along"] = rng.uniform(-0.05, 0.05) if c["face"] == "front" else rng.uniform(-0.072, -0.03)
    tips = {f: v.mean(0) for f, v in rig.tip_points(c["u"], digits).items()}
    n = face(c)[1]
    if len(tips) > 1:      # lay the row of fingertips level along the face
        row = tips[digits[-1]] - tips[digits[0]]
        line = np.cross(n, [0, 0, 1.0]) * rng.choice([-1.0, 1.0])
        R = Rotation.align_vectors([line], [row / np.linalg.norm(row)])[0]
        R = Rotation.from_rotvec(line * rng.uniform(0, 2 * np.pi)) * R
    else:
        R = Rotation.random(random_state=int(rng.integers(2**31)))
    middle = R.apply(np.mean(list(tips.values()), 0))
    if middle @ n > -0.02:            # the palm must stay in front of the face
        return None
    c["rotvec"] = R.as_rotvec()
    return c


def jitter(c, rng, rig, s):
    lo, hi = rig.hand.bounds.T
    out = dict(c)
    out["u"] = np.clip(c["u"] + rng.normal(0, 0.08 * s, 6), lo, hi)
    out["rotvec"] = (Rotation.from_rotvec(rng.normal(0, 0.12 * s, 3)) * Rotation.from_rotvec(c["rotvec"])).as_rotvec()
    out["along"] = c["along"] + rng.normal(0, 0.005 * s)
    out["high"] = float(np.clip(c["high"] + rng.normal(0, 0.001 * s), -0.003, 0.0035))
    out["press"] = float(np.clip(c["press"] + rng.normal(0, 0.001 * s), 0.0005, 0.006))
    out["follow"] = float(np.clip(c["follow"] + rng.normal(0, 0.1 * s), 0, 1))
    out["angle"] = float(np.clip(c["angle"] + rng.normal(0, 1.5 * s), 84, 94))
    return out


def setup(target):
    W["rig"] = Rig(target)


def key(c):
    return c["face"], len(c["digits"]), "thumb" in c["digits"], int(round(c["follow"] * 2))


def work(job):
    seed, count, parents, s = job
    rng, rig, out = np.random.default_rng(seed), W["rig"], []
    while len(out) < count:
        c = jitter(parents[rng.integers(len(parents))], rng, rig, s) if parents else sample(rng, rig)
        if c is not None:
            r = simulate(rig, c)
            v = score(r)
            if v > 3.5:        # the four shifts as well
                v += sum(simulate(rig, c, shift=x)["success"] for n, x in SHIFTS_M.items() if n != "nominal")
            out.append((v, c, r["reason"]))
    return out


def verify(job):
    target, index, c, output = job
    rig, cases, hashes, soft = Rig(target), {}, {}, None
    for name, shift in SHIFTS_M.items():
        r = simulate(rig, c, shift=shift, record=True)
        states, way, force = r.pop("states"), r.pop("way"), r.pop("force")
        if r["success"]:
            again = simulate(Rig(target), c, record=True, controls=way)
            r["replay_max_error"] = float(abs(again["states"] - states).max())
        cases[name] = r
        if name == "nominal":
            file = output / f"{target}-{index:02d}.npz"
            np.savez_compressed(file, states=states, palm_path=way, force=force)
            hashes[file.name] = sha256(file.read_bytes()).hexdigest()
            if not r["success"]:
                break
    else:
        cases["no_contact"] = simulate(rig, c, away=0.03)
        soft = simulate(Rig(target, 2000), c)      # reported only: a palm six times softer presses less
    ok = (len(cases) == 6 and all(cases[n]["success"] and cases[n]["replay_max_error"] == 0 for n in SHIFTS_M)
          and cases["no_contact"]["opened"] < 0.01)
    return dict(index=index, ok=ok, gesture=c, cases=cases, soft_palm=soft, sha256=hashes, scene_sha256=rig.scene_sha256)


def plain(c):
    return {k: v.tolist() if hasattr(v, "tolist") else v for k, v in c.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bin", choices=["dry_waste_bin", "wet_waste_bin"])
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, default=6000)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--each", type=int, default=800)
    p.add_argument("--per", type=int, default=2, help="verified candidates for each gesture")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rows, history = [], []
    with Pool(a.workers, setup, (a.bin,)) as pool:
        for r in range(a.rounds + 1):
            parents = [c for g in groups.values() for _, c, _ in g] if r else []
            total = a.each if r else a.first
            jobs = [(np.random.SeedSequence([a.seed, r, i]).generate_state(1)[0], 20, parents, 0.8**(r - 1))
                    for i in range(total // 20)]
            new = [v for out in pool.imap_unordered(work, jobs) for v in out]
            rows = sorted(rows + new, key=lambda v: -v[0])
            groups = {}
            for row in rows:
                groups.setdefault(key(row[1]), []).append(row)
            groups = {k: g[:5] for k, g in groups.items()}
            rows = sorted((v for g in groups.values() for v in g), key=lambda v: -v[0])
            reasons = {}
            for _, _, why in new:
                reasons[why or "success"] = reasons.get(why or "success", 0) + 1
            history.append(dict(round=r, rollouts=len(new), reasons=reasons,
                                best={str(k): round(g[0][0], 2) for k, g in groups.items()}))
            print(json.dumps(history[-1]), flush=True)
        jobs = [(a.bin, i, c, a.output) for i, c in enumerate(
            c for g in groups.values() for v, c, _ in g[:a.per] if v > 3.5)]
        checked = pool.map(verify, jobs, chunksize=1)
    (a.output / f"{a.bin}.json").write_text(json.dumps(dict(
        friction=HAND_FRICTION, drive_cap_nm=CAP_NM, drive_margin_nm=MARGIN_NM, shifts_m=SHIFTS_M,
        open_deg=85, history=history, passed=sum(v["ok"] for v in checked), tried=len(checked),
        candidates=[dict(v, gesture=plain(v["gesture"])) for v in checked]), indent=1))
    print("passed", sum(v["ok"] for v in checked), "/", len(checked))
    for v in checked:
        c = v["gesture"]
        print(v["index"], v["ok"], c["face"], c["digits"], "palm turns", round(90 * c["follow"]),
              {n: x["reason"] or "ok" for n, x in v["cases"].items()}, "peak", round(v["cases"]["nominal"]["peak"], 2))


if __name__ == "__main__":
    main()
