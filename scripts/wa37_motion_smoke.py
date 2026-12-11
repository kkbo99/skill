"""Two fixed offline seven-axis queries for the real Worker A planner."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from dexdemo.planning.wa37_motion import plan_motion
from dexdemo.simulation.arm_grasp import P4_IK_SEED
from scripts.v04_arm_gpu_benchmark import model
from scripts.v04_b1_benchmark import STARTS


def run(backend):
    rig = model()
    start = P4_IK_SEED + STARTS["start_1"]
    state = dict(positions=start.tolist(), joint_names=[rig.model.joint(i).name for i in range(7)])
    hand = dict(joint_names=list(rig.hand.names), positions=[.11, 1.19, .38, .40, .32, .28])
    data = mj.MjData(rig.model)
    data.qpos[:7] = start + [.025, 0., 0., 0., 0., 0., 0.]
    mj.mj_forward(rig.model, data)
    goal = dict(frame="world", position=data.xpos[rig.palm].tolist(),
                xyzw=np.roll(data.xquat[rig.palm], -1).tolist())
    query = dict(start_state=state, goalset_ref=[dict(candidate_id="reachable", palm_pose_ref=goal,
                                                       hand_shape_ref=hand)], phase="transit",
                 budget=1, backend=backend)
    blocker = dict(name="guard", center=goal["position"], half_size=[.05]*3)
    cases = {}
    for name, obstacles in (("free", []), ("guard", [blocker])):
        scene = dict(scene_revision=1, fixture="nominal_box", obstacles=obstacles)
        cases[name] = plan_motion(collision_scene_ref=scene, **query)
    return dict(backend_requested=backend, cases=cases,
                passed=(cases["free"]["ok"] and cases["guard"]["reason_code"] == "support_collision"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "curobo"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.backend)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: [v["ok"], v["reason_code"]] for k, v in report["cases"].items()}))
    raise SystemExit(0 if report["passed"] else 1)
