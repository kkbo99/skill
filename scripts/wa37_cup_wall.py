"""Fit thumb outside and index inside one C1 cup wall under a fixed four-attempt budget."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_contact import contact_screen
from dexdemo.planning.wa37_grasp import digest, file_hash, source_record, wrist_inputs
from dexdemo.simulation.grasp_scene import GraspModel, APPROACH
from dexdemo.simulation.grasp_validation import validate_grasp
from dexdemo.simulation.wa37_release import release


def vertices(rig, geom):
    m, d = rig.model, rig.data
    mesh = m.geom_dataid[geom]
    start = m.mesh_vertadr[mesh]
    local = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
    return local @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]


def unit(x):
    return x / np.linalg.norm(x)


def frame(axis, down):
    side = unit(np.cross(axis, down))
    return np.column_stack((axis, side, np.cross(axis, side)))


def patch_faces(m, d, tool, patch_name, depth, handle):
    patch = m.geom(patch_name).id
    if m.geom_type[patch] != mj.mjtGeom.mjGEOM_BOX:
        raise ValueError("PatchRequiresBoxFaces")
    mat = d.geom_xmat[patch].reshape(3, 3)
    pos = d.geom_xpos[patch]
    if handle:
        # The spoon is on the table. Target left/right edges, inset from its free end.
        normal = mat[:, 0]
        center = pos - mat[:, 1] * (m.geom_size[patch, 1] - depth)
        half_thickness = m.geom_size[patch, 0]
    else:
        radial = pos - d.xpos[tool]
        normal = mat[:, 1] * np.sign(mat[:, 1] @ np.r_[radial[:2], 0.])
        top = np.sign(mat[2, 2]) * mat[:, 2]
        center = pos + top * (m.geom_size[patch, 2] - depth)
        half_thickness = m.geom_size[patch, 1]
    return center, normal, np.array([center + normal*half_thickness, center - normal*half_thickness])


def fit(parent, depth, tilt, *, patch_name="cup_1_wall_12", handle=False):
    sc, hand, original, _, _ = wrist_inputs(parent)
    rig = GraspModel(sc, hand, (0., 0., 0.), (0., 0., 0., 1.))
    m, d = rig.model, rig.data
    controls = np.array([.38, 1.32, .78, .70, .48, .4])
    rig.initialize_hand(controls, 0.)
    digits = [next(g for g in rig.hand_geoms if m.body(m.geom_bodyid[g]).name == f"rh_{k}_distal")
              for k in ("thumb", "index")]
    thumb, index = [vertices(rig, g) for g in digits]
    gap, which = cKDTree(index).query(thumb)
    a = int(np.argmin(gap))
    axis = unit(index[which[a]]-thumb[a])
    pinch = .5*(index[which[a]]+thumb[a])
    if m.geom(patch_name).id not in rig.allowed:
        raise ValueError("TargetOutsideAllowedRegion")
    center, normal, faces = patch_faces(m, d, rig.tool, patch_name, depth, handle)
    desired_down = Rotation.from_rotvec(-normal*np.deg2rad(tilt)).apply([0., 0., -1.])
    rot = frame(-normal, desired_down) @ frame(axis, unit(pinch)).T
    palm = center-rot@pinch
    start = np.r_[controls, palm, np.zeros(3)]
    m.geom_margin[list(rig.hand_geoms)] = .008
    def configure(x, opening=False):
        matrix = Rotation.from_rotvec(x[9:]).as_matrix() @ rot
        q = Rotation.from_matrix(matrix).as_quat()
        m.body_pos[rig.palm] = x[6:9]
        m.body_quat[rig.palm] = np.roll(q, 1)
        u = x[:6] - (np.array([.09, 0., .12, .1, 0., 0.]) if opening else 0.)
        rig.initialize_hand(np.clip(u, *hand.bounds.T), 0.)
        return q, u
    def residual(x):
        configure(x)
        errors = []
        for j, geom in enumerate(digits):
            verts = vertices(rig, geom)
            nearest = verts[np.argmin(np.linalg.norm(verts-faces[j], axis=1))]
            errors.extend(nearest-faces[j])
        invalid = min([0., *[ct.dist for ct in d.contact if
                      any(int(g) in rig.hand_geoms for g in ct.geom) and
                      not any(int(g) in rig.allowed for g in ct.geom)]])
        deepest = min([0., *[ct.dist for ct in d.contact if any(int(g) in rig.allowed for g in ct.geom)
                      and any(int(g) in rig.hand_geoms for g in ct.geom)]])
        configure(x, True)
        open_gap = min([0., *[ct.dist for ct in d.contact if any(int(g) in rig.hand_geoms for g in ct.geom)]])
        return np.r_[errors, 6*invalid, 4*min(deepest+.0004, 0.), 5*open_gap,
                     .002*(x[:6]-start[:6]), .04*(x[6:9]-palm), .004*x[9:]]
    lower = np.r_[hand.bounds[:, 0], palm-.030, [-.35]*3]
    upper = np.r_[hand.bounds[:, 1], palm+.030, [.35]*3]
    solution = least_squares(residual, start, bounds=(lower, upper), max_nfev=60)
    x = solution.x
    q, opened = configure(x, True)
    c = replace(original, position=tuple(x[6:9]), xyzw=tuple(q), controls=tuple(x[:6]),
                joints=tuple(hand.expand(x[:6])), opening=tuple(np.clip(opened, *hand.bounds.T)),
                approach_axis=(0., 0., 1.))
    key = digest([parent["grasp_id"], patch_name, depth, tilt, file_hash(Path(__file__))])
    backend = "o6_cup_wall" if parent["asset_id"] == "cup_1" else "o6_dish_patch"
    row = source_record(c, grasp_id=backend+"/"+key[:20], scene=sc, hand=hand, asset=parent["asset_ref"],
                        region=parent["region_ref"], revision=parent["scene_revision"], profile=parent["physics_profile"],
                        object_pose=parent["object_pose"], backend=backend, version=file_hash(Path(__file__)),
                        seed=0, evidence={"parent_record":digest(parent)}, preload=.012)
    screen = contact_screen(row)
    wanted = []
    for digit, direction in zip(("thumb", "index"), (-normal, normal)):
        matches = [ct for ct in screen["predicted_contacts"] if ct["link"] == f"rh_{digit}_distal" and
                   ct["region"] == patch_name and np.dot(ct["inward"], direction) > .75]
        wanted.append(bool(matches))
    if not all(wanted):
        screen["ok"] = False
        screen["failures"].append("AssignedWallFaceMissing")
    row.update(contact_precheck=screen, local_fit=dict(patch=patch_name, targets_world_m=faces.tolist(), outward=normal.tolist(),
               assigned_faces_reached=wanted, inset_from_patch_edge_m=depth, tilt_deg=tilt, optimizer_evaluations=solution.nfev))
    return row


def run(parent, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for depth, tilt in ((.004, 0.), (.007, 0.), (.004, 25.), (.007, 25.)):
        row = fit(parent, depth, tilt)
        folder = output/row["grasp_id"].split("/")[-1]
        folder.mkdir()
        (folder/"record.json").write_text(json.dumps(row, indent=2))
        sc, h, c, cl, drive = wrist_inputs(row)
        results = {}
        for name, close in (("nominal", True), ("perturbed", True), ("open", False)):
            trial = replace(c, position=tuple(np.asarray(c.position)+[.0002, 0., 0.])) if name == "perturbed" else c
            extra = {}
            def finish(rig):
                extra.update(release(rig, trial))
            gate, trace = validate_grasp(sc, h, trial, close=close, preload=.012, drive=drive, closure=cl,
                                         after_hold=finish if close else None)
            np.savez_compressed(folder/(name+".npz"), **trace, **extra.get("trace", {}))
            results[name] = asdict(gate)
            if close:
                results[name+"_release"] = extra["result"]
        physical = (all(results[k]["success"] for k in ("nominal", "perturbed", "nominal_release", "perturbed_release"))
                    and "ObjectSlip" in results["open"]["failures"])
        report = dict(ok=physical, precheck=row["contact_precheck"]["ok"], grasp_id=row["grasp_id"],
                      perturbation_world_m=[.0002, 0., 0.], record_sha256=digest(row), results=results,
                      evidence_hashes={path.name:file_hash(path) for path in folder.glob("*.npz")})
        (folder/"report.json").write_text(json.dumps(report, indent=2))
        rows.append(report)
        (output/"results.json").write_text(json.dumps(rows, indent=2))
        print(row["grasp_id"], row["contact_precheck"]["failures"], results["nominal"]["failures"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    parent = json.loads(args.index.read_text())["entries"]["o6_geometric/5efaa6fc33f820a9f27c/4"]["record"]
    run(parent, args.output)
