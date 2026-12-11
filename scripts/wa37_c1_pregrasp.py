"""Run a bounded, collision-screened physical approach prefix on the complete C1 model."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.arm_grasp import ArmIK, find_path, time_path, pose_error
from dexdemo.planning.wa37_grasp import index_data, wrist_inputs
from dexdemo.planning.wa37_pickplace import CompetitionRig
from dexdemo.simulation.grasp_scene import APPROACH
from scripts.wa37_replay import replay


def run(matrix, output):
    output.mkdir(parents=True, exist_ok=False)
    entries = index_data()["entries"]
    reports = []
    for row in json.loads(matrix.read_text()):
        diag = row["result"].get("data", {}).get("diagnostics", {})
        if not diag.get("pregrasp_ik"):
            continue
        key = row["input"]["grasp_id"]
        entry = entries[key]["record"]
        _, hand, c, _, _ = wrist_inputs(entry)
        rig = CompetitionRig(entry["asset_ref"], row["input"]["receiver"], hand)
        m, d = rig.model, rig.data
        start = d.qpos[rig.arm_q].copy()
        initial = d.ctrl[rig.drives].copy()
        opening = np.asarray(c.opening)
        scratch = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, scratch, rig.home)
        goal = np.eye(4)
        goal[:3, :3] = d.xmat[rig.tool].reshape(3, 3)
        goal[:3, 3] = d.xpos[rig.tool]
        axis = goal[:3, :3] @ entry["retreat_object"]
        goal = goal @ np.asarray(entry["T_object_palm"])
        goal[:3, 3] += APPROACH * axis
        ik = ArmIK(m, rig.limits, rig.palm, qpos=rig.arm_q, dofs=rig.arm_dofs)
        r = dict(grasp_id=key, seeds=[], scope="pregrasp_only")
        reports.append(r)

        def free(q):
            scratch.qpos[rig.arm_q] = q
            scratch.qpos[rig.qadr] = hand.expand(opening)
            mj.mj_kinematics(m, scratch)
            mj.mj_comPos(m, scratch)
            mj.mj_collision(m, scratch)
            return not rig.blocked(scratch, allow_grasp=False)

        for seed in [start, *np.random.default_rng(0).uniform(*rig.limits.T, (3, 7))]:
            try:
                q = ik.solve(goal, seed)
                path = find_path(start, q, rig.limits, free, seed=0, budget=128)
                curve = time_path(path, rig.velocity, minimum_total=1.0)
                r["seeds"].append("path_found")
                break
            except ValueError as exc:
                r["seeds"].append(str(exc))
        else:
            continue
        records = []
        stop = None
        elapsed = int(np.ceil((0.25 + curve.duration + 0.20) / m.opt.timestep))
        for step in range(elapsed + 1):
            records.append((d.time, d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
            angles = d.qpos[rig.qadr]
            if (
                rig.blocked(d, allow_grasp=False, dynamic=True)
                or np.any(d.warning.number)
                or not np.isfinite(d.qpos).all()
                or np.max(abs(d.actuator_force[rig.drives])) > 4.000001
                or np.max(
                    abs(angles[hand.passive] - angles[hand.parents] * hand.ratios)
                )
                > 0.020
                or np.any(abs(d.qvel[rig.arm_dofs]) > rig.hardware_velocity + 0.0001)
                or np.any(d.qpos[rig.arm_q] < rig.limits[:, 0] - 0.0001)
                or np.any(d.qpos[rig.arm_q] > rig.limits[:, 1] + 0.0001)
            ):
                stop = "SafetyGate"
                break
            if step == elapsed:
                break
            t = (step + 1) * m.opt.timestep
            u = min(1.0, t / 0.25)
            d.ctrl[rig.drives] = initial + (opening - initial) * u * u * (3 - 2 * u)
            d.ctrl[rig.arm_ctrl] = curve.at(t - 0.25)
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
        errors = pose_error(d, rig.palm, goal)
        r.update(
            stop=stop,
            steps=len(records),
            pose_error_m=float(np.linalg.norm(errors[:3])),
            pose_error_rad=float(np.linalg.norm(errors[3:])),
            collision=getattr(rig, "last_collision", None) if stop else None,
        )
        r["reached"] = (
            not stop and r["pose_error_m"] <= 0.005 and r["pose_error_rad"] <= 0.035
        )
        model = output / "scene.mjb"
        mj.mj_saveModel(m, str(model), None)
        trace = output / "approach.npz"
        np.savez_compressed(
            trace,
            **dict(
                zip(("time_s", "qpos", "qvel", "ctrl"), map(np.asarray, zip(*records)))
            ),
            camera_name="third_oblique",
        )
        if len(records) > 1:
            r["replay"] = replay(model, trace, output / "approach.mp4")
        break
    (output / "report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("matrix", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.matrix, a.output)
