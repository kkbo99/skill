"""Offline audit of R5 sweep rejections against C1's original OBJ triangles.

Requires python-fcl 0.7 and the licensed C1/O6 assets. Distances are in metres.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import fcl
import mujoco as mj
import numpy as np
import trimesh

from dexdemo.planning.wa37_pickplace import CompetitionRig, dish_asset
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SurfacePair:
    def __init__(self, root, kind, names):
        suffix = {"collision": "col", "visual": "vis"}[kind]
        self.names = names
        self.objects = []
        self.hashes = {}
        for name in names:
            rel = Path("meshes") / kind / f"rh_{name}_{suffix}.obj"
            path = root / rel
            if digest(path) != digest(ROOT / rel):
                raise ValueError("O6/C1 surface mismatch")
            self.hashes[str(rel)] = digest(path)
            mesh = trimesh.load(path, force="mesh", process=False)
            bvh = fcl.BVHModel()
            bvh.beginModel(len(mesh.faces), len(mesh.vertices))
            bvh.addSubModel(mesh.vertices, mesh.faces)
            bvh.endModel()
            self.objects.append(fcl.CollisionObject(bvh))
            self.radius = float(np.max(np.linalg.norm(mesh.vertices, axis=1)))

    def distance(self, data):
        for obj, name in zip(self.objects, self.names):
            b = data.body("right_" + name)
            obj.setTransform(fcl.Transform(b.xmat.reshape(3, 3), b.xpos))
        result = fcl.DistanceResult()
        distance = fcl.distance(*self.objects, fcl.DistanceRequest(enable_nearest_points=True), result)
        return distance, np.asarray(result.nearest_points).tolist()


def audit(r5, output, check_gate):
    output.mkdir(parents=True, exist_ok=True)
    scene = Path(os.environ["DEXDEMO_WORKER_C_ROOT"])
    root = scene / "assets/robot/o6"
    hand = O6Grasp()
    rig = CompetitionRig(dish_asset("cup_1", "wall"), "storage_box_blue", hand)
    m, d = rig.model, rig.data
    index = json.loads((r5 / "capped-library/index.json").read_text())["entries"]
    matrix = json.loads((r5 / "task-matrix/results.json").read_text())
    names = ["hand_base_link", "thumb_metacarpals"]
    surfaces = {kind: SurfacePair(root, kind, names) for kind in ["collision", "visual"]}
    home = d.ctrl[rig.drives].copy()
    output_rows = []
    thumb = m.body("right_thumb_metacarpals").id
    pitch = hand.names.index("rh_thumb_cmc_pitch")
    yaw = hand.names.index("rh_thumb_cmc_yaw")
    for row in matrix:
        result = row["result"]
        diag = result["data"]["diagnostics"].get("home_hand_sweep", {})
        if result["reason"] != "InitialHandSweepRejected" or not any(
                "thumb_metacarpals" in n for n in diag.get("closure_nearest_pair", [])):
            continue
        key = row["input"]["grasp_id"]
        angles = np.array([index[key]["record"]["u_pregrasp"][n] for n in hand.names])
        # Palm fixed; the moving metacarpal is upstream of the passive thumb IP.
        # Each vertex traces at most radius * angle about each of its two hinges.
        radius = surfaces["visual"].radius
        delta = abs(angles - home)
        travel = radius * delta[pitch] + (radius + np.linalg.norm(m.body_pos[thumb])) * delta[yaw]
        samples = {}

        def sample(t):
            if t not in samples:
                d.qpos[rig.qadr] = hand.expand(home * (1 - t) + angles * t)
                mj.mj_kinematics(m, d)
                samples[t] = {k: s.distance(d) for k, s in surfaces.items()}
            return samples[t]

        for t in [0., 1.]:
            sample(t)
        pending = [(0., 1.)]
        lower = float("inf")
        while pending:
            lo, hi = pending.pop()
            mid = (lo + hi) / 2
            gap = sample(mid)["visual"][0]
            lb = gap - travel * (hi - lo) / 2
            if lb < min(0.0001, gap / 2) and gap > 0 and hi-lo > 2**-14:
                pending.extend([(lo, mid), (mid, hi)])
            else:
                lower = min(lower, lb)
        t = min(samples, key=lambda t: samples[t]["visual"][0])
        proxy = min(samples, key=lambda t: samples[t]["collision"][0])
        zero = any(s["visual"][0] <= 0 for s in samples.values())
        classification = ("source_surface_contact" if zero else
                          "convex_proxy_overlap" if lower > 0 and samples[proxy]["collision"][0] <= 0
                          else "unresolved")
        item = dict(id=key, dish=row["input"]["asset_ref"]["instance"], home=home.tolist(),
                    opening=angles.tolist(), r5=diag, classification=classification,
                    source_sweep_lower_m=lower, variation_bound_m=travel,
                    nearest_fraction=t, proxy_fraction=proxy, samples=[
                        dict(t=k, visual_m=v["visual"][0], collision_m=v["collision"][0])
                        for k, v in sorted(samples.items())],
                    nearest_source_world_m=samples[t]["visual"][1])
        if check_gate:
            scratch = mj.MjData(m)
            mj.mj_resetDataKeyframe(m, scratch, rig.home)
            item["full_scene_diagnostics"] = {}
            item["full_scene_sweep"] = rig.closure_clear(
                scratch, home, angles, query_budget=[1024], diagnostics=item["full_scene_diagnostics"])
        output_rows.append(item)
        (output / "rows.json").write_text(json.dumps(output_rows, indent=2))
        print(key, classification, lower, item.get("full_scene_sweep"), flush=True)
    hashes = {k:v for s in surfaces.values() for k,v in s.hashes.items()}
    linkages = []
    for child, parent, ratio in zip(hand.passive, hand.parents, hand.ratios):
        def c1_joint(i):
            return m.joint("right_" + hand.m.joint(i).name.removeprefix("rh_"))
        c, p = c1_joint(child), c1_joint(parent)
        matches = np.flatnonzero((m.eq_obj1id == c.id) & (m.eq_obj2id == p.id)
                                 & (m.eq_type == mj.mjtEq.mjEQ_JOINT))
        if (len(matches) != 1 or not m.eq_active0[matches[0]]
                or not np.allclose(m.eq_data[matches[0], :5], [0, ratio, 0, 0, 0])):
            raise ValueError("C1/O6 linkage mismatch")
        linkages.append(dict(child=c.name, parent=p.name, ratio=ratio))
    metadata = dict(mesh_hashes=hashes, c1_linkages=linkages, scene_sha256=digest(scene / "generated/scene.xml"),
                    sdk_channel_order=hand.names, equality_ratios=hand.ratios.tolist(),
                    mujoco=mj.__version__, fcl=fcl.__version__,
                    matrix_sha256=digest(r5 / "task-matrix/results.json"))
    (output / "source.json").write_text(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("r5", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--check-gate", action="store_true")
    args = parser.parse_args()
    audit(args.r5, args.output, args.check_gate)
