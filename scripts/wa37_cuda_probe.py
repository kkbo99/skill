"""Offline seven-axis CUDA proposals using assets already present on the compute host."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json
import os

import mujoco as mj
import numpy as np

from dexdemo.planning.curobo_arm import CuRoboTransit, ExportedArm, write_arm_proxy
from dexdemo.simulation.arm_o6 import URDF
from scripts.p4a3_arm.collision import build


START_RAD = [-1.156789, -1.251315, 2.174493, -.994652, 2.64394, -.227435, -.492446]


def run(directory, memory_mib, *, refined=True):
    import torch
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or torch.cuda.device_count() != 1:
        raise ValueError("probe expects only GPU 0 visible")
    if not 0 < memory_mib <= 4096:
        raise ValueError("allocator budget must fit the probe limit")
    torch.cuda.set_per_process_memory_fraction(memory_mib * 2**20 / torch.cuda.get_device_properties(0).total_memory, 0)
    torch.manual_seed(0)
    directory.mkdir(parents=True, exist_ok=False)
    model = build()
    data = mj.MjData(model)
    flange = model.body("joint7_Link").id
    rig = SimpleNamespace(model=model, flange=flange, robot=np.flatnonzero(model.geom_contype | model.geom_conaffinity),
                          mount=np.eye(4), velocity=np.full(7, .65))
    # This deliberately small query window is independent of any real SDK limit.
    # Both returned paths and goals are rechecked on the host with the complete rig.
    start = np.array(START_RAD)
    target_q = start.copy()
    target_q[0] += .025
    write_arm_proxy(rig, URDF, directory, np.c_[start-.15, start+.15],
                    cover_poses=[start, target_q] if refined else None)
    exported = ExportedArm.load(directory)
    data.qpos[:7] = target_q
    mj.mj_forward(model, data)
    target = np.eye(4)
    target[:3, 3] = data.xpos[flange]
    target[:3, :3] = data.xmat[flange].reshape(3, 3)
    from curobo.types.robot import JointState
    planner = CuRoboTransit(exported, [], ik_seeds=12)
    p, wxyz = planner.fk([target_q])
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, wxyz[0].astype(float))
    error_m = float(np.linalg.norm(p[0] - target[:3, 3]))
    error_rad = float(np.arccos(np.clip((np.trace(rotation.reshape(3, 3).T @ target[:3,:3])-1)/2, -1., 1.)))
    report = dict(scope="seven_axis_arm_only_proposal", start=start.tolist(), target_q=target_q.tolist(),
                  cover=json.loads((directory/"arm.json").read_text())["cover_diagnostics"],
                  fk_position_error_m=error_m, fk_angle_error_rad=error_rad, cases={})
    for label, configuration in (("start", start), ("goal", target_q)):
        joints = JointState.from_position(planner.device.to_device(configuration), joint_names=list(exported.names))
        valid, status = planner.planner.check_start_state(joints)
        report[label + "_proxy_check"] = {"valid": bool(valid), "status": str(status)}
    (directory/"result.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    for name, delta in (("reachable", 0.), ("unreachable", 5.)):
        goal = target.copy()
        goal[0, 3] += delta
        paths, metrics = planner.plan(np.array([start]), np.array([goal]))
        report["cases"][name] = dict(path=paths[0].tolist() if paths[0] is not None else None,
                                     metrics=metrics)
        (directory/"result.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    return (report["start_proxy_check"]["valid"] and report["goal_proxy_check"]["valid"]
            and error_m < 1e-4 and error_rad < 1e-3 and report["cases"]["reachable"]["path"] is not None
            and report["cases"]["unreachable"]["path"] is None)


def check_on_host(directory):
    """Rebuild the palm/arm scene independently from the trusted local SDK limits."""
    from dexdemo.planning.curobo_arm import checked_path
    from dexdemo.simulation.scene import Box
    from scripts.v04_arm_gpu_benchmark import model
    report = json.loads((directory / "result.json").read_text())
    path = report["cases"]["reachable"]["path"]
    if path is None:
        return False
    rig = model()
    q = np.array(START_RAD)
    q[0] += .025
    data = mj.MjData(rig.model)
    data.qpos[:7] = q
    mj.mj_kinematics(rig.model, data)
    goal = np.eye(4)
    goal[:3, 3] = data.xpos[rig.flange]
    goal[:3, :3] = data.xmat[rig.flange].reshape(3, 3)
    hand = [.11, 1.19, .38, .40, .32, .28]
    valid = checked_path(rig, path, hand, flange_target=goal, start=START_RAD)
    data.qpos[:7] = START_RAD
    mj.mj_kinematics(rig.model, data)
    obstacle = Box("flange_blocker", tuple(data.xpos[rig.flange]), (.085, .085, .085))
    crossed_blocker = checked_path(model([obstacle]), path, hand, flange_target=goal, start=START_RAD)
    summary = dict(sampled_cpu_path_passed=bool(valid), blocked_path_rejected=not crossed_blocker,
                   waypoints=len(path),
                   scope="seven-axis, fixed O6, nominal scene, unloaded")
    (directory / "cpu-review.json").write_text(json.dumps(summary, indent=2))
    return valid and not crossed_blocker


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--memory-mib", type=int, default=4096)
    parser.add_argument("--bounding-spheres", action="store_true", help="replay the original proxy")
    parser.add_argument("--check-on-host", action="store_true")
    args = parser.parse_args()
    passed = check_on_host(args.directory) if args.check_on_host else run(args.directory, args.memory_mib, refined=not args.bounding_spheres)
    raise SystemExit(0 if passed else 1)
