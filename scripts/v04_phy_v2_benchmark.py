"""Compare frozen wrist rollouts with certified multi-channel closure in MuJoCo."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from scipy.optimize import linprog

from dexdemo.planning.arm_grasp import FingerClosure
from dexdemo.planning.dexterous_grasp import Contact, GraspCandidate
from dexdemo.simulation.arm_grasp import fixed_closure_clear
from dexdemo.simulation.grasp_scene import APPROACH, GraspModel
from dexdemo.simulation.grasp_validation import CLOSE_START, LIFT_START, LOAD_EPS, WristDrive, validate_grasp
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.v04_grasp_benchmark import fixture

PAIRS = ((18, 1.), (18, .5), (18, .25), (20, 1.), (20, .5), (20, .25), (16, .5), (16, .25))
CAP_NM = 4.
HAND_MU, SUPPORT_MU = .8, 1.
PRELOAD = .025
CLOSING_STEPS = 550
QUERY_LIMIT = 512
KEYFRAME_FRACTIONS = ((.15, .15, .65, .65, .65, .65), (.3, .3, .65, .65, .65, .65),
                      (.65, .65, .3, .3, .3, .3), (.5, .5, .55, .4, .65, .35))


def projected_load(scene, hand, candidate, cap):
    """Fit static gravity wrench with contact rays under projected drive limits."""
    if not candidate.contacts:
        return dict(solver_feasible=False, reason="no contacts")
    rig = GraspModel(scene, hand, candidate.position, candidate.xyzw, approach_axis=candidate.approach_axis)
    rig.initialize_hand(candidate.controls, 0.)
    model, data = rig.model, rig.data
    coupling = np.zeros((len(rig.qadr), len(hand.names)))
    coupling[hand.drivers] = np.eye(len(hand.names))
    coupling[hand.passive] = coupling[hand.parents] * hand.ratios[:, None]
    center = data.subtree_com[rig.tool]
    gravity = -model.body_subtreemass[rig.tool] * model.opt.gravity
    weight = np.linalg.norm(gravity)
    lever = max(.015, max(np.linalg.norm(c.point-center) for c in candidate.contacts))
    wanted = np.r_[gravity/weight, [0., 0., 0.]]
    wrench_columns, load_columns = [], []
    for contact in candidate.contacts:
        normal = np.asarray(contact.inward)
        tangent = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
        tangent /= np.linalg.norm(tangent)
        bitangent = np.cross(normal, tangent)
        jac = np.zeros((3, model.nv))
        point = np.asarray(contact.point)
        mj.mj_jac(model, data, jac, None, point, model.body(contact.link).id)
        projected = jac[:, rig.qadr] @ coupling
        for direction in (tangent, -tangent, bitangent, -bitangent):
            force = normal + scene.friction*direction
            wrench_columns.append(np.r_[force, np.cross(point-center, force)/lever]/weight)
            load_columns.append(projected.T @ force)
    wrench, load = np.array(wrench_columns).T, np.array(load_columns).T
    bias = coupling.T @ (data.qfrc_bias-data.qfrc_passive)[rig.qadr]
    per_contact = np.repeat(np.eye(len(candidate.contacts)), 4, axis=1)
    lhs = np.vstack((np.c_[wrench, -np.ones(6)], np.c_[-wrench, -np.ones(6)],
                     np.c_[load, np.zeros(6)], np.c_[-load, np.zeros(6)],
                     np.c_[per_contact, np.zeros(len(per_contact))]))
    # 10 N/ray group is a simulation regularization bound from the frozen load projection.
    rhs = np.r_[wanted, -wanted, cap-bias, cap+bias, np.full(len(per_contact), 10.)]
    result = linprog(np.r_[np.zeros(load.shape[1]), 1.], A_ub=lhs, b_ub=rhs, method="highs")
    if not result.success:
        return dict(solver_feasible=False, reason=result.message)
    force = load @ result.x[:-1] + bias
    residual = float(np.linalg.norm(wrench @ result.x[:-1] - wanted))
    return dict(solver_feasible=True, screen_pass=residual <= .30, wrench_l2=residual,
                drive_nm=force.tolist(), min_margin_nm=float((cap-abs(force)).min()))


def staged_closure(scene, hand, candidate):
    rig = GraspModel(scene, hand, candidate.position, candidate.xyzw, approach_axis=candidate.approach_axis)
    opening, target = np.asarray(candidate.opening), np.asarray(candidate.controls)
    grip = np.clip(target + PRELOAD*np.sign(target-opening), *hand.bounds.T)
    rig.initialize_hand(opening, APPROACH)
    mj.mj_step(rig.model, rig.data, nstep=250)
    rig.initialize_hand(opening, 0.)
    scratch = rig.data

    def blocked(data):
        return any(contact.dist < -1e-5
                   and any(g in rig.hand_geoms for g in contact.geom)
                   and any(g not in rig.allowed for g in contact.geom)
                   for contact in data.contact)

    remaining = [QUERY_LIMIT]
    diagnostics = []
    best = None
    for fractions in KEYFRAME_FRACTIONS:
        trial = dict(fractions=fractions)
        diagnostics.append(trial)
        middle = opening + np.asarray(fractions)*(grip-opening)
        closure = FingerClosure((0., .5, 1.), (opening, middle, grip), channels=hand.names)
        closure.validate(opening, grip, hand.bounds, hand.names)
        trial["certified"] = all(
            fixed_closure_clear(rig, scratch, start, end, blocked, diagnostics=trial, query_budget=remaining)
            for start, end in ((opening, middle), (middle, grip))
        )
        if trial["certified"]:
            # Prefer higher observed clearance, then lower largest joint command increment.
            rank = (trial.get("closure_distance_m", 0.), -float(np.max(abs(np.diff(closure.positions, axis=0)))))
            if best is None or rank > best[0]:
                best = (rank, closure)
    return None if best is None else best[1], diagnostics


def run(output, candidates_path):
    candidates_bytes = candidates_path.read_bytes()
    candidates = {row["index"]: GraspCandidate(**{**row, "contacts": tuple(Contact(**c) for c in row["contacts"])})
                  for row in json.loads(candidates_bytes)}
    manifest = dict(pairs=PAIRS, hand_friction=HAND_MU, support_friction=SUPPORT_MU,
                    preload_rad=PRELOAD, closing_steps=CLOSING_STEPS, torque_cap_nm=CAP_NM,
                    candidate_archive_sha256=sha256(candidates_bytes).hexdigest(),
                    keyframe_fractions=KEYFRAME_FRACTIONS, closure_query_limit=QUERY_LIMIT,
                    plant="MuJoCo wrist", mujoco=mj.__version__, source="simulation assumptions")
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    scene = replace(fixture("box"), friction=HAND_MU, support_friction=SUPPORT_MU)
    hand = O6Grasp()
    closure = {}
    rows = []
    for index, gain in PAIRS:
        candidate = candidates[index]
        if index not in closure:
            closure[index] = staged_closure(scene, hand, candidate)
        staged, diagnostics = closure[index]
        row = dict(candidate=index, gain_scale=gain, sweep=diagnostics,
                   load_screen=projected_load(scene, hand, candidate, CAP_NM))
        for arm, plan in (("sync", None), ("staged", staged)):
            if arm == "staged" and plan is None:
                row[arm] = {"skipped": "no certified fixed-palm closure"}
                continue
            drive = WristDrive(gain, CAP_NM, CLOSING_STEPS)
            row[arm] = record(output, index, gain, arm, scene, hand, candidate, drive, plan)
            if row[arm]["success"]:
                row[arm]["replicate"] = record(output, index, gain, arm+"-replicate",
                                               scene, hand, candidate, drive, plan)
                row[arm]["open"] = record(output, index, gain, arm+"-open",
                                          scene, hand, candidate, drive, plan, close=False)
        rows.append(row)
        (output/"report.json").write_text(json.dumps(dict(manifest=manifest, rows=rows), indent=2, allow_nan=False)+"\n")
        print(index, gain, row["sync"]["failures"], row["staged"].get("failures", row["staged"].get("skipped")),
              flush=True)
    if not any(trial.get("open") for row in rows for trial in (row["sync"], row["staged"])):
        index, gain = PAIRS[0]
        negative = record(output, index, gain, "frozen-open", scene, hand, candidates[index],
                          WristDrive(gain, CAP_NM, CLOSING_STEPS), None, close=False)
        (output/"report.json").write_text(json.dumps(dict(manifest=manifest, rows=rows, open_control=negative),
                                                       indent=2, allow_nan=False)+"\n")


def record(output, index, gain, arm, scene, hand, candidate, drive, closure, *, close=True):
    started = perf_counter()
    verdict, trace = validate_grasp(scene, hand, candidate, close=close, preload=PRELOAD, drive=drive,
                                    closure=closure)
    path = output/f"{index}-{gain}-{arm}.npz"
    np.savez_compressed(path, **trace)
    phase = slice(CLOSE_START, LIFT_START)
    free = trace["hand_N"][phase] <= LOAD_EPS
    force = abs(trace["drive_force"][phase])
    saturation = force >= CAP_NM-1e-6
    return dict(**asdict(verdict), file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                closure=None if closure is None else asdict(closure), seconds=perf_counter()-started,
                peak_drive_nm=float(np.max(abs(trace["drive_force"]))),
                saturating_fraction=float(saturation.mean()),
                free_closing_samples=int(free.sum()),
                free_saturating_fraction=float(saturation[free].mean()) if free.any() else None,
                peak_tracking_rad=float(np.max(abs(trace["drive_tracking_error"][phase]))),
                observed_hand_mu=trace["measured_hand_mu"].tolist(),
                observed_support_mu=trace["measured_support_mu"].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidate_archive", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    run(args.output, args.candidate_archive)


if __name__ == "__main__":
    main()
