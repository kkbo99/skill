"""Reintegrate wrist commands and independently measure the physical gates."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from dexdemo.planning.wa37_grasp import digest, file_hash, physics_version, wrist_inputs
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from dexdemo.simulation.grasp_validation import END, LOAD_EPS, bottom_height, contact_sample, evaluate_trace
from dexdemo.simulation.wa37_release import evaluate_release


def compare(name, measured, recorded):
    a, b = np.asarray(measured), np.asarray(recorded)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"InvalidReplayArray: {name}")
    error = float(np.max(np.abs(a - b), initial=0.))
    if error > 1e-8:
        raise ValueError(f"IndependentReplayMismatch: {name} error={error}")
    return error


def run_case(rig, c, case, saved, output, checker, drive):
    m, d = rig.model, rig.data
    if drive:
        ids = rig.drives
        m.actuator_forcelimited[ids] = True
        m.actuator_forcerange[ids] = [-drive.torque_cap_nm, drive.torque_cap_nm]
        m.actuator_gainprm[ids, 0] *= drive.gain_scale
        m.actuator_biasprm[ids, 1] *= drive.gain_scale
        m.actuator_biasprm[ids, 2] *= np.sqrt(drive.gain_scale)
    mj.mj_saveModel(m, str(output / (case + ".mjb")), None)
    rig.initialize_hand(c.opening, APPROACH)
    gap = min(mj.mj_geomDistance(m, d, a, b, .5, None)
              for a in rig.hand_geoms for b in rig.object_geoms)
    errors = {"initial_gap_m": compare("initial_gap_m", gap, saved["initial_gap_m"])}
    if len(saved["ctrl"]) != END + 1:
        raise ValueError("IncompleteLiftTrace")
    keys = ("qpos", "qvel", "ctrl")
    controls = saved["ctrl"]
    lifting = len(controls)
    if case != "open":
        controls = np.concatenate([controls, saved["release_ctrl"]])
        if len(controls) != lifting + 2400:
            raise ValueError("IncompleteReleaseTrace")
    elif not np.allclose(controls[:, rig.drives], c.opening, rtol=0, atol=1e-12):
        raise ValueError("OpenControlClosedHand")
    trace = defaultdict(list)
    states = defaultdict(list)
    loaded = {}
    contacts = []
    release = []
    peak_torque = 0.
    for i, command in enumerate(controls):
        if i:
            d.ctrl[:] = command
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
        digits, _, load, depth, forbidden, records = contact_sample(rig, i)
        # Only named support / payload pairs supply support for this gate.
        support = 0.
        for record in records:
            _, a, b = record[:3]
            if a in rig.object_geoms or b in rig.object_geoms:
                other = b if a in rig.object_geoms else a
                if other in rig.support_geoms:
                    support += record[9]
                elif other not in rig.hand_geoms and other not in rig.object_geoms:
                    forbidden += int(record[9] > LOAD_EPS or record[-1] < -1e-5)
        release_step = i >= lifting
        for name in keys:
            states[("release_" if release_step else "") + name].append(getattr(d, name).copy())
        peak_torque = max(peak_torque, float(np.max(np.abs(d.actuator_force[rig.drives]))))
        if release_step:
            release.append([d.time, support, load, depth, forbidden, digits, *d.xpos[rig.tool],
                            np.linalg.norm(d.qvel[-6:]), d.warning.number.sum()])
            continue
        contacts.extend(records)
        rotation = d.xmat[rig.palm].reshape(3, 3)
        orientation = np.empty(4)
        mj.mju_negQuat(orientation, d.xquat[rig.palm])
        mj.mju_mulQuat(orientation, orientation.copy(), d.xquat[rig.tool])
        q = d.qpos[rig.qadr]
        values = dict(time_s=d.time, wrist_m=d.qpos[rig.wrist],
                      relative_m=rotation.T @ (d.xpos[rig.tool] - d.xpos[rig.palm]),
                      relative_wxyz=orientation, bottom_m=bottom_height(rig),
                      digits=digits, hand_N=load, support_N=support, depth_m=depth,
                      forbidden_count=forbidden, warnings=d.warning.number.sum(),
                      coupling_rad=np.max(abs(q[rig.hand.passive] - rig.hand.ratios*q[rig.hand.parents])))
        if "drive_force" in saved:
            values["drive_force"] = d.actuator_force[rig.drives].copy()
        for name, value in values.items():
            trace[name].append(value)
        if i in (1450, 1500, 2200, 5200):
            loaded[i] = []
            for row in records:
                a, b = row[1:3]
                if a in rig.hand_geoms and b in rig.object_geoms:
                    finger, target, normal = a, b, np.asarray(row[6:9])
                elif b in rig.hand_geoms and a in rig.object_geoms:
                    finger, target, normal = b, a, -np.asarray(row[6:9])
                else:
                    continue
                if row[9] > LOAD_EPS:
                    loaded[i].append(dict(link=m.body(m.geom_bodyid[finger]).name, region=m.geom(target).name,
                                          position_m=list(row[3:6]), inward=normal.tolist(), normal_N=row[9]))
    for name, values in {**states, **trace, "contacts": np.asarray(contacts).reshape(-1, 16)}.items():
        errors[name] = compare(name, values, saved[name])
    trace = {k: np.asarray(v) for k, v in trace.items()}
    trace.update(qpos=np.asarray(states["qpos"]), qvel=np.asarray(states["qvel"]))
    lift = evaluate_trace(trace, gap)
    release_gate = None
    if release:
        errors["release_samples"] = compare("release_samples", release, saved["release_samples"])
        release_gate = checker(np.asarray(release), m.qpos0[-7:-4])
    if drive and peak_torque > drive.torque_cap_nm + 1e-8:
        raise ValueError("DriveTorqueExceeded")
    with mj.Renderer(m, height=400, width=480) as renderer:
        for label, frame in (("closure", 1500), ("hold", 3600)):
            d.qpos[:] = trace["qpos"][frame]
            mj.mj_forward(m, d)
            cam = mj.MjvCamera()
            mj.mjv_defaultFreeCamera(m, cam)
            cam.lookat[:] = d.xpos[rig.tool] + [0., 0., .035]
            cam.distance, cam.azimuth, cam.elevation = .23, 145, -18
            renderer.update_scene(d, camera=cam)
            Image.fromarray(renderer.render()).save(output / f"{case}-{label}.png")
    return dict(reintegration=dict(samples=len(controls), max_abs_error=max(errors.values()),
                                   errors=errors), lift=asdict(lift), release=release_gate,
                loaded_contacts=loaded, torque_peak_Nm=peak_torque,
                support_at_hold_max_N=float(trace["support_N"][2200:].max()))


def audit(entry, source, output, *, validation=None):
    output.mkdir(parents=True, exist_ok=False)
    path = source / "report.json"
    report = json.loads(path.read_text())
    if report["ok"] and (not validation or validation["run_id"] != source.name
                         or file_hash(path) != validation["report_sha256"]):
        raise ValueError("ReportHashMismatch")
    if (report["record_sha256"] != digest(entry) or report["source_hashes"] != entry["evidence_hashes"]
            or report["physics_version"] != physics_version(entry["physics_profile"])
            or report["grasp_id"] != entry["grasp_id"] or report["scene_ref"] != entry["scene_revision"]
            or report["perturbation_world_m"] != [.0002, 0., 0.] or report["seed"] != 0):
        raise ValueError("StaleWristReport")
    checker = evaluate_release
    if entry.get("release_profile"):
        from dexdemo.simulation.wa37_supported_release import PROFILE, check
        if entry["release_profile"] != PROFILE or entry["asset_id"] != "milk_carton_1":
            raise ValueError("UnsupportedReleaseProfile")
        checker = check
    scene, hand, candidate, _, drive = wrist_inputs(entry)
    rows = {}
    for case in ("nominal", "perturbed", "open"):
        trace = source / (case + ".npz")
        if file_hash(trace) != report["evidence_hashes"][trace.name]:
            raise ValueError("TraceHashMismatch")
        c = candidate
        if case == "perturbed":
            c = replace(c, position=tuple(np.asarray(c.position) + report["perturbation_world_m"]))
        rig = GraspModel(scene, hand, c.position, c.xyzw, approach_axis=c.approach_axis)
        with np.load(trace, allow_pickle=False) as t:
            rows[case] = run_case(rig, c, case, t, output, checker, drive)
        # Compare each verdict and its numerical gate metrics, including on a
        # rejected run where the aggregate boolean alone is not discriminating.
        if json.loads(json.dumps(rows[case]["lift"])) != report["results"][case]:
            raise ValueError("IndependentLiftVerdictMismatch")
        if case != "open" and rows[case]["release"] != report["results"][case + "_release"]:
            raise ValueError("IndependentReleaseVerdictMismatch")
    ok = all(rows[k]["lift"]["success"] and rows[k]["release"]["success"] for k in ("nominal", "perturbed"))
    ok = bool(ok and "ObjectSlip" in rows["open"]["lift"]["failures"])
    if ok != report["ok"]:
        raise ValueError("IndependentVerdictMismatch")
    result = dict(grasp_id=entry["grasp_id"], accepted_wrist=ok, cases=rows,
                  source_report_sha256=file_hash(path), audit_source_sha256=file_hash(Path(__file__)))
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = json.loads((args.run / "report.json").read_text())
    item = json.loads(args.index.read_text())["entries"][report["grasp_id"]]
    audit(item["record"], args.run, args.output, validation=item.get("validation"))
