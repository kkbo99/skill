"""Bounded release timing experiment on an archived held cylinder, with unchanged gates."""

import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from dexdemo.planning.wa37_grasp import generate_grasps, wrist_inputs
from dexdemo.simulation.grasp_scene import APPROACH, LIFT
from dexdemo.simulation.grasp_validation import validate_grasp, contact_sample, ramp
from dexdemo.simulation.wa37_release import evaluate_release


def run(output, thumb_delays=(), stable_wait=False):
    output.mkdir(parents=True, exist_ok=False)
    batch = generate_grasps(
        asset_ref="cylinder",
        region_ref="surface",
        robot_version="o6_right",
        templates=["v04_a"],
        budget=1,
        seed=0,
    )
    candidate = batch["candidates"][0]
    scene, hand, c, closure, drive = wrist_inputs(candidate)
    rows = []
    schedules = (
        ("baseline", 650, 650, 550, 1250),
        ("settle", 800, 1050, 550, 1660),
        ("slow_open", 650, 800, 850, 1700),
    )
    if thumb_delays:
        schedules = [(f"thumb_{delay}", 650, 800, 850, 1850) for delay in thumb_delays]
    if stable_wait:
        schedules = [
            ("nominal", 650, 800, 850, 1850),
            ("perturbed", 650, 800, 850, 1850),
            ("open", 650, 800, 850, 1850),
        ]
    for name, down, open_start, opening_time, retreat in schedules:

        def continuation(rig):
            controls = rig.data.ctrl[rig.drives].copy()
            samples = []
            states = {k: [] for k in ("qpos", "qvel", "ctrl")}
            for i in range(3900 if stable_wait else 2400):
                h = LIFT * (1 - ramp(i, 0, down)) + APPROACH * ramp(
                    i, retreat, 450 if name != "baseline" else 650
                )
                alpha = np.full(6, ramp(i, open_start, opening_time))
                if stable_wait or name.startswith("thumb_"):
                    delay = -13 if stable_wait else int(name.split("_")[1])
                    for j, joint in enumerate(hand.names):
                        if "thumb" in joint:
                            alpha[j] = ramp(i, open_start + delay, opening_time)
                rig.command(controls + (np.asarray(c.opening) - controls) * alpha, h)
                mj.mj_step(rig.model, rig.data)
                mj.mj_forward(rig.model, rig.data)
                digits, support, load, depth, forbidden, _ = contact_sample(rig, i)
                samples.append(
                    [
                        rig.data.time,
                        support,
                        load,
                        depth,
                        forbidden,
                        digits,
                        *rig.data.xpos[rig.tool],
                        np.linalg.norm(rig.data.qvel[-6:]),
                        sum(rig.data.warning.number),
                    ]
                )
                for k in states:
                    states[k].append(getattr(rig.data, k).copy())
            extra.update(
                release_samples=np.array(samples),
                **{"release_" + k: np.array(v) for k, v in states.items()},
            )
            mj.mj_saveModel(
                rig.model,
                str(output / (name + ".mjb" if stable_wait else "cylinder.mjb")),
                None,
            )

        extra = {}
        from dataclasses import replace

        test = (
            replace(c, position=tuple(np.asarray(c.position) + [0.0002, 0.0, 0.0]))
            if name == "perturbed"
            else c
        )
        verdict, t = validate_grasp(
            scene,
            hand,
            test,
            close=name != "open",
            closure=closure,
            drive=drive,
            preload=candidate["preload_rad"],
            after_hold=continuation,
        )
        samples = extra["release_samples"]
        gate = evaluate_release(samples[-2400:], t["qpos"][0, -7:-4])
        if (
            not np.isfinite(samples).all()
            or samples[:, 10].any()
            or samples[:, 4].any()
            or np.max(samples[:, 3]) > 0.002
        ):
            gate.update(
                success=False, failures=[*gate["failures"], "FullReleaseTraceViolation"]
            )
        gate["tail_speed_max"] = float(samples[-300:, 9].max())
        np.savez_compressed(output / (name + ".npz"), **t, **extra)
        rows.append(
            dict(
                case=name,
                lift=bool(verdict.success),
                lift_failures=verdict.failures,
                release=gate,
                full_pass=bool(verdict.success and gate["success"]),
            )
        )
    (output / "report.json").write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--thumb-delays", nargs="+", type=int, choices=range(-150, 151))
    p.add_argument("--stable-wait", action="store_true")
    a = p.parse_args()
    print(run(a.output, a.thumb_delays, a.stable_wait))
