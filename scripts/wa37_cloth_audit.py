"""Bounded C1 seven-axis fingertip-to-cloth contact probe, with a matched stationary control."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import ArmIK, find_path, time_path
from dexdemo.simulation.wa37_c1_scene import competition_model
from dexdemo.simulation.wa37_cleaning import CleaningScene, wipe


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    scene = Path(os.environ["DEXDEMO_WORKER_C_ROOT"]) / "generated/scene.xml"
    digest = sha256(scene.read_bytes()).hexdigest()
    m = competition_model(scene, digest)
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    rig = CleaningScene(m)
    m.actuator_forcelimited[rig.hctrl] = True
    m.actuator_forcerange[rig.hctrl] = [-4.0, 4.0]
    mj.mj_forward(m, d)
    bounds = rig.vertices
    before = d.flexvert_xpos[bounds].copy()
    rows = []
    report = dict(
        scene_sha256=digest,
        node_count=len(before),
        debris=len(rig.debris),
        stroke_m=0.025,
        scope="single_finger_contact_diagnostic",
        precondition=wipe(m, d, output),
        candidates=rows,
    )
    q0 = d.qpos[rig.q].copy()
    palm = d.xpos[rig.palm].copy()
    lowest = np.full(3, np.inf)
    for g in rig.hand_geoms:
        if m.geom_contype[g] != 16 or m.geom_dataid[g] < 0:
            continue
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        world = (
            m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            @ d.geom_xmat[g].reshape(3, 3).T
            + d.geom_xpos[g]
        )
        pos = world[np.argmin(world[:, 2])]
        if pos[2] < lowest[2]:
            lowest = pos
            report["probe_body"] = rig.names[g]
    ik = ArmIK(m, rig.limits, rig.palm, qpos=rig.q, dofs=rig.dofs)
    seeds = [q0, *np.random.default_rng(37).uniform(*rig.limits.T, (3, 7))]
    scratch = mj.MjData(m)
    scratch.qpos[:] = d.qpos

    def clear(q):
        scratch.qpos[rig.q] = q
        mj.mj_kinematics(m, scratch)
        mj.mj_comPos(m, scratch)
        mj.mj_collision(m, scratch)
        return not any(
            rig.robot.intersection(c.geom) and c.dist < -0.00001
            for c in scratch.contact
        )

    path = None
    for frac in ((0.5, 0.35), (0.35, 0.5), (0.65, 0.5), (0.5, 0.65)):
        goal = before.min(0) + (before.max(0) - before.min(0)) * [*frac, 0]
        goal[2] = d.geom_xpos[rig.table, 2] + m.geom_size[rig.table, 2] + 0.0032
        pre = goal + [0, 0, 0.024]
        pose = rig.target(d, pre - lowest)
        r = dict(target_world_m=goal.tolist(), failures=[])
        rows.append(r)
        for seed in seeds:
            try:
                pre_q = ik.solve(pose, seed)
                route = find_path(q0, pre_q, rig.limits, clear, budget=48, seed=37)
                path = time_path(
                    route, np.minimum(rig.hardware_velocity, 0.40), minimum_total=1.0
                )
                break
            except ValueError as exc:
                r["failures"].append(str(exc))
        if path is not None:
            break
    if path is None:
        report["stop"] = "NoSafePrecontactPath"
    else:
        report["chosen_target"] = goal.tolist()
        all_rows = []

        def drive(label, path):
            reason, samples = rig.step(d, path, False)
            all_rows.extend(samples)
            report[label] = dict(
                reason=reason,
                steps=len(samples),
                peak_cloth_hand_N=max(x[2] for x in samples),
            )
            return reason

        err = drive("approach", path)
        if not err:
            try:
                approach_delta = goal - pre
                press = rig.path(
                    d, [approach_delta * t for t in (0.25, 0.5, 0.75, 1.0)]
                )
                err = drive("press", press)
                # Compensate bounded fingertip tracking error while reading real contact each step.
                for increment in range(1, 7):
                    if err or rig.contact(d)["hand_N"] >= 0.01:
                        break
                    err = drive(f"probe_{increment}", rig.path(d, [[0, 0, -0.001]]))
                if not err and rig.contact(d)["hand_N"] >= 0.01:
                    slide = rig.path(
                        d, [[-0.025 * t, 0, 0] for t in (0.25, 0.5, 0.75, 1.0)]
                    )
                    err = drive("tangential", slide)
                elif not err:
                    err = "NoSustainedFingerClothContact"
            except ValueError as exc:
                err = str(exc)
        report["stop"] = err or "StrokeEnded"
        trace = np.array(all_rows)
        np.savez_compressed(output / "contact-control.npz", samples=trace)
        report["trace_columns"] = [
            "time",
            "table_N",
            "hand_N",
            "penetration_m",
            "opposed",
            "cloth_x",
            "cloth_y",
            "cloth_z",
            *[f"right_j{i}_ctrl" for i in range(1, 8)],
        ]
        report["cloth_centre_delta_m"] = (
            d.flexvert_xpos[bounds].mean(0) - before.mean(0)
        ).tolist()
        # Independently integrate exactly the same 7 commands. Do not copy data.qpos from the trial.
        repeat = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, repeat, m.key("home").id)
        mj.mj_forward(m, repeat)
        passive = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, passive, m.key("home").id)
        mj.mj_forward(m, passive)
        peak = passive_hand_N = 0.0
        for row in trace:
            repeat.ctrl[rig.arm_ctrl] = row[8:15]
            mj.mj_step(m, repeat)
            mj.mj_forward(m, repeat)
            obs = rig.contact(repeat)
            measured = [
                repeat.time,
                obs["table_N"],
                obs["hand_N"],
                obs["penetration_m"],
                int(obs["opposed"]),
                *repeat.flexvert_xpos[bounds].mean(0),
            ]
            peak = max(peak, float(np.max(np.abs(measured - row[:8]))))
            mj.mj_step(m, passive)
            mj.mj_forward(m, passive)
            passive_hand_N = max(passive_hand_N, rig.contact(passive)["hand_N"])
        report["independent_replay_max_error"] = peak
        report["passive_hand_peak_N"] = passive_hand_N
        report["cloth_relative_to_passive_m"] = (
            (d.flexvert_xpos[bounds] - passive.flexvert_xpos[bounds]).mean(0).tolist()
        )
        report["collected"] = int(rig.collected(d).sum())
        if peak > 1e-8:
            raise ValueError("ReplayMismatch")
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["stop"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    run(p.parse_args().output)
