"""Fetch or verify assets, run Oracle candidate search and archive all physics trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.simulation.asset_registry import AssetRegistry, MANIFEST
from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.grasp_validation import contact_sample, validate_grasp, ramp
from dexdemo.simulation.real_asset_scene import (PreparedScan, Placement, TableWorkspace,
                                                  articulated_workspace, preparation_inputs, prepare_scan)
from dexdemo.simulation.scene import Box


def prepare(registry, prepared, name):
    folder = prepared/name
    metadata = folder/"metadata.json"
    if metadata.is_file():
        meta = json.loads(metadata.read_text())
        registry.fetch(name)
        if meta.get("preparation") != preparation_inputs(registry.entries[name]):
            raise ValueError("prepared mesh source or conversion inputs mismatch; prepare into a new path")
        meshes = tuple((key, (folder/key).read_bytes()) for key in meta["sha256"])
        if any(sha256(raw).hexdigest() != meta["sha256"][key] for key, raw in meshes):
            raise ValueError("prepared mesh digest mismatch")
        return PreparedScan(registry.entries[name], meshes, meta)
    scan = prepare_scan(registry, name)
    folder.mkdir(parents=True, exist_ok=True)
    for key, raw in scan.meshes:
        (folder/key).write_bytes(raw)
    metadata.write_text(json.dumps(scan.metadata, indent=2))
    return scan


def on_surface(scan, height, xy=(0., 0.), xyzw=(0., 0., 0., 1.)):
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, np.roll(xyzw, 1))
    up = rotation.reshape(3, 3)[2]
    lowest = min(np.fromstring(line[2:], sep=" ")@up for _, model in scan.meshes
                 for line in model.decode().splitlines() if line.startswith("v "))
    return Placement(scan, (*xy, height-lowest+.0006), xyzw)


def save_trace(root, name, trace):
    path = root/f"{name}.npz"
    np.savez_compressed(path, **trace)
    return dict(trace=path.name, sha256=sha256(path.read_bytes()).hexdigest())


def commissioning(scene, hand, asset):
    rig = GraspModel(scene, hand, (0., 0., .80), (0., 0., 0., 1.))
    m, d = rig.model, rig.data
    rig.initialize_hand(hand.bounds[:, 0], .105)
    root = d.xpos[rig.tool].copy()
    rotation = d.xquat[rig.tool].copy()
    q0 = d.qpos.copy()
    mj.mj_step(m, d, nstep=1000)
    mj.mj_forward(m, d)
    angle = 2*np.arccos(np.clip(abs(rotation@d.xquat[rig.tool]), 0, 1))
    out = dict(nq=m.nq, model_dofs=m.nv, robot_drives=m.nu, object_mass_kg=float(m.body_subtreemass[rig.tool]),
               body_inertia_kg_m2=m.body_inertia[rig.tool].tolist(), body_com_local_m=m.body_ipos[rig.tool].tolist(),
               rest_drift_m=float(np.linalg.norm(d.xpos[rig.tool]-root)), rest_rotation_rad=float(angle),
               finite=bool(np.isfinite(d.qpos).all()), solver_warnings=int(d.warning.number.sum()),
               visual_geoms=int((m.geom_group==1).sum()), target_collision_geoms=len(rig.object_geoms),
               asset_physics=asset.physical)
    if scene.target_joint != "tool_free":
        joint = m.joint(scene.target_joint)
        idx = joint.qposadr[0]
        passive = mj.MjData(m)
        passive.qpos[:] = q0
        # A displaced initial state for a motorless commissioning trial.
        passive.qpos[idx] = float(np.mean(joint.range))
        mj.mj_forward(m, passive)
        rows = []
        for i in range(2001):
            rows.append((passive.time, passive.qpos[idx], passive.qvel[m.jnt_dofadr[joint.id]]))
            if i < 2000:
                mj.mj_step(m, passive)
        response = np.asarray(rows)
        out["joint"] = dict(name=joint.name, range_rad=joint.range.tolist(), axis=joint.axis.tolist(),
                            damping=float(m.dof_damping[joint.dofadr[0]]),
                            armature=float(m.dof_armature[joint.dofadr[0]]),
                            frictionloss=float(m.dof_frictionloss[joint.dofadr[0]]),
                            stiffness=float(m.jnt_stiffness[joint.id]),
                            passive_initial_rad=float(response[0, 1]), passive_final_rad=float(response[-1, 1]),
                            passive_range_respected=bool(np.all((response[:, 1] >= joint.range[0]-.002)
                                                        & (response[:, 1] <= joint.range[1]+.002))),
                            direct_target_motor=bool(np.any(m.actuator_trnid[:, 0] == joint.id)))
        return out, {"passive_time_q_qvel": response}
    return out, {}


def hinge_trial(scene, hand, candidate, preload, *, close=True):
    rig = GraspModel(scene, hand, candidate.position, candidate.xyzw,
                     approach_axis=candidate.approach_axis, planar_wrist=True)
    m, d = rig.model, rig.data
    hinge = m.joint(scene.target_joint)
    idx = hinge.qposadr[0]
    opening, target = np.asarray(candidate.opening), np.asarray(candidate.controls)
    grip = np.clip(target+preload*np.sign(target-opening), *hand.bounds.T)
    rig.initialize_hand(opening, .105)
    gap = min(mj.mj_geomDistance(m, d, a, b, .50, None)
              for a in rig.hand_geoms for b in rig.object_geoms)
    pivot, lever = d.xanchor[hinge.id].copy(), d.geom_xpos[rig.allowed[0]].copy()-d.xanchor[hinge.id]
    if not np.allclose(d.xaxis[hinge.id], [0., 0., 1.], atol=1e-8):
        raise ValueError("this commissioning arc requires a world Z hinge")
    planar = [m.actuator("planar_x").id, m.actuator("planar_y").id]
    contacts, rows, states, actions = [], [], [], []
    for i in range(3001):
        n, _, load, depth, forbidden, points = contact_sample(rig, i)
        rows.append([d.time, d.qpos[idx], n, load, depth, forbidden,
                     np.max(abs(d.qpos[rig.qadr][hand.passive]-
                                d.qpos[rig.qadr][hand.parents]*hand.ratios)),
                     int(d.warning.number.sum())])
        states.append(d.qpos.copy())
        actions.append(d.ctrl.copy())
        contacts.extend(points)
        if i == 3000:
            break
        fraction = ramp(i, 850, 550) if close else 0.
        rig.command(opening + fraction*(grip-opening), .105*(1-ramp(i, 150, 650)))
        angle = -.16*ramp(i, 1550, 700)
        x, y = lever[:2]
        d.ctrl[planar] = [x*(np.cos(angle)-1)-y*np.sin(angle), x*np.sin(angle)+y*(np.cos(angle)-1)]
        mj.mj_step(m, d)
        mj.mj_forward(m, d)
    a = np.array(rows)
    failures = []
    if gap < .020:
        failures.append("InitialSeparation")
    if np.any(a[:850, 3] > 1e-4):
        failures.append("PrematureContact")
    if a[:, 5].any() or a[:, 4].max() > .002:
        failures.append("CollisionDetected")
    if a[1550, 2] < 2 or np.min(a[2350:, 2]) < 2:
        failures.append("InsufficientContactForce")
    if np.min(-a[2350:, 1]+a[1550, 1]) < .10:
        failures.append("HingeTargetNotReached")
    if a[:, 6].max() > .020:
        failures.append("JointConstraintViolation")
    if (a[:, 7].any() or not np.isfinite(states).all() or a[:, 1].min() < hinge.range[0]-.002
            or a[:, 1].max() > hinge.range[1]+.002):
        failures.append("PassiveJointOrNumericalViolation")
    return dict(success=not failures, failures=failures, hinge_range_rad=hinge.range.tolist(),
                initial_hinge_rad=float(a[850, 1]), final_hinge_rad=float(a[-1, 1]),
                min_hold_digits=int(a[2350:, 2].min()), peak_hand_load_N=float(a[:, 3].max()),
                max_penetration_m=float(a[:, 4].max()), hinge_anchor_m=pivot.tolist(),
                separation_m=float(gap), robot_drives=m.nu, target_actuated=bool(hinge.id in m.actuator_trnid[:,0])), dict(
                samples=a, qpos=np.asarray(states), ctrl=np.asarray(actions),
                contacts=np.asarray(contacts).reshape(-1, 16),
                geom_names=np.array([m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]))


def scene_for(registry, source, name, pose="upright"):
    asset = registry.entries[name]
    if asset.kind == "revolute":
        return articulated_workspace(registry, name), None
    scan = prepare(registry, source, name)
    table = TableWorkspace()
    quat = (2**-.5, 0., 0., 2**-.5) if pose == "laid" else (0., 0., 0., 1.)
    return table.grasp(on_surface(scan, table.height_m, xyzw=quat)), scan


def run(registry_cache, prepared, output, name, budget, orientation_search, pose):
    registry = AssetRegistry(registry_cache)
    asset = registry.entries[name]
    scene, scan = scene_for(registry, prepared, name, pose)
    directory = output/name
    directory.mkdir()
    planner = DexterousGraspPlanner()
    if orientation_search == "side_access" and asset.kind != "revolute":
        raise ValueError("high-angle side access is reserved for fixed articulated targets")
    probe, extra = commissioning(scene, planner.hand, asset)
    for key, value in extra.items():
        np.save(directory/f"{key}.npy", value)
    start = perf_counter()
    candidates = planner.plan(scene, budget=budget, seed=20261209, orientation_search=orientation_search)
    elapsed = perf_counter()-start
    feasible = [candidate for candidate in candidates if not candidate.failures]
    attempts = []
    submitted = feasible[:4]
    # Record the physical behavior of one collision-clear static rejection
    # separately, without promoting it into the accepted candidate list.
    diagnostic = not submitted and asset.kind == "revolute"
    if diagnostic:
        submitted = [c for c in candidates if "CollisionDetected" not in c.failures][:1]
    for candidate in submitted:
        for preload in (.004, .019):
            if asset.kind == "revolute":
                result, trace = hinge_trial(scene, planner.hand, candidate, preload)
            else:
                outcome, trace = validate_grasp(scene, planner.hand, candidate, preload=preload)
                result = asdict(outcome)
            attempts.append(dict(diagnostic=diagnostic, candidate=candidate.index, preload_rad=preload,
                                 **result, **save_trace(directory, f"{candidate.index:02}_{preload:.3f}", trace)))
            if result["success"]:
                if asset.kind == "revolute":
                    control, arrays = hinge_trial(scene, planner.hand, candidate, preload, close=False)
                    if control["success"]:
                        raise RuntimeError("opening without gripping passed")
                    attempts[-1]["open_hand_control"] = {
                        **control, **save_trace(directory, f"{candidate.index:02}_open", arrays)}
                break
        if attempts[-1]["success"]:
            break
    return dict(asset=name, split=asset.split, source=scene.source, pose=pose, physical_validation=probe,
                orientation_search=orientation_search, geometry=scan.metadata if scan else asset.geometry, planning_seconds=elapsed,
                candidates=[asdict(c) for c in candidates], static_passed=len(feasible), attempts=attempts,
                success=bool(attempts and attempts[-1]["success"] and not diagnostic),
                no_candidate_reason=None if feasible else "NoFeasibleStaticCandidate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--asset", action="append")
    parser.add_argument("--pose", choices=("upright", "laid"), default="upright")
    parser.add_argument("--orientation-search", default="multi_direction",
                        choices=("vertical", "multi_direction", "side_access"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    assets = AssetRegistry(args.cache).entries
    with ProcessPoolExecutor(args.workers) as executor:
        jobs = [executor.submit(run, args.cache, args.prepared, args.output, name, args.budget,
                                args.orientation_search, args.pose) for name in (args.asset or assets)]
        rows = [job.result() for job in jobs]
    report = dict(host=platform.node(), mujoco=mj.__version__, numpy=np.__version__,
                  manifest_sha256=sha256(MANIFEST.read_bytes()).hexdigest(),
                  budget=args.budget, perception="oracle_simulation", rows=rows)
    (args.output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for row in rows:
        print(row["asset"], f"static {row['static_passed']}/{len(row['candidates'])}", row["success"],
              [(a["candidate"], a["failures"]) for a in row["attempts"]])


if __name__ == "__main__":
    main()
