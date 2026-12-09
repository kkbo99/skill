"""Compare CPU and cuRobo arm-only transit with a fixed offline query set."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from dexdemo.planning.curobo_arm import (
    CuRoboTransit, ExportedArm, checked_path, collision_check, cpu_transit, export_arm,
)
from dexdemo.simulation.scene import Box

IK_BUDGET = 12
SEED = 0


def model(obstacles=()):
    from dexdemo.simulation.arm_grasp import ArmGraspScene
    from dexdemo.simulation.o6_grasp import O6Grasp
    from scripts.v04_grasp_benchmark import fixture

    return ArmGraspScene(replace(fixture("box"), obstacles=tuple(obstacles)), O6Grasp())


def cpu(output):
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from dexdemo.simulation.arm_o6 import URDF
    from scripts.v04_b1_benchmark import STARTS

    rig = model()
    export_arm(rig, URDF, output)
    exported = ExportedArm.load(output)
    generator = np.random.default_rng(SEED)
    arm_start = P4_IK_SEED + STARTS["start_1"]
    hand = np.clip([.11, 1.19, .38, .40, .32, .28], *rig.hand.bounds.T)
    query_count = 8
    states = np.clip(arm_start+generator.uniform(-.08, .08, (query_count-1, 7)),
                     *exported.limits.T)
    scratch = mj.MjData(rig.model)
    poses = []
    for q in states:
        scratch.qpos[:7] = q
        mj.mj_kinematics(rig.model, scratch)
        pose = np.eye(4)
        pose[:3, :3] = scratch.xmat[rig.flange].reshape(3, 3)
        pose[:3, 3] = scratch.xpos[rig.flange]
        poses.append(pose)
    unreachable = poses[-1].copy()
    unreachable[:3, 3] += [3., 0., 0.]
    targets = np.array([*poses, unreachable])
    starts = np.tile(arm_start, (len(targets), 1))
    scratch.qpos[:7] = arm_start
    mj.mj_kinematics(rig.model, scratch)
    blocker = Box("start_blocker", tuple(scratch.xpos[rig.flange]), (.085, .085, .085))
    clear = collision_check(rig, hand)
    if not clear(arm_start) or collision_check(model([blocker]), hand)(arm_start):
        raise RuntimeError("CPU collision controls disagree with the frozen benchmark")
    cases = [dict(name="free", obstacles=[]), dict(name="blocked", obstacles=[asdict(blocker)])]
    manifest = dict(seed=SEED, ik_seed_budget=IK_BUDGET, cpu_ik_iterations=200,
                    queries_per_world=len(targets), worlds=cases, fixture="nominal box, arm-only transit",
                    model_sha256=sha256((output/"arm.json").read_bytes()).hexdigest())
    np.savez_compressed(output/"queries.npz", starts=starts, targets=targets, fk_q=states, fk_poses=poses)
    manifest["queries_sha256"] = sha256((output/"queries.npz").read_bytes()).hexdigest()
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    results = {}
    for case in cases:
        rig = model([Box(**item) for item in case["obstacles"]])
        began = perf_counter()
        rows = []
        for start, goal in zip(starts, targets):
            seeds = [start, *generator.uniform(*exported.limits.T, (IK_BUDGET-1, 7))]
            path, calls = cpu_transit(rig, start, goal, hand, seeds, seed=SEED)
            rows.append(dict(ik_seed_queries=calls,
                             accepted=bool(path is not None and checked_path(
                                 rig, path, hand, flange_target=goal, start=start))))
        results[case["name"]] = dict(seconds=perf_counter()-began, rows=rows)
    (output/"cpu.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results))


def read_cases(bundle):
    manifest = json.loads((bundle/"manifest.json").read_text())
    for file, key in (("arm.json", "model_sha256"), ("queries.npz", "queries_sha256")):
        if sha256((bundle/file).read_bytes()).hexdigest() != manifest[key]:
            raise ValueError(f"changed benchmark input: {file}")
    return manifest, np.load(bundle/"queries.npz", allow_pickle=False)


def gpu(bundle, output, memory_mib):
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
        raise ValueError("set CUDA_VISIBLE_DEVICES to the single coordinated device")
    import torch

    if torch.cuda.device_count() != 1:
        raise ValueError("exactly one visible CUDA device required")
    memory_bytes = memory_mib * (1 << 20)
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory_bytes <= total_bytes:
        raise ValueError("invalid coordinated CUDA allocator budget")
    torch.cuda.set_per_process_memory_fraction(memory_bytes/total_bytes, 0)

    manifest, data = read_cases(bundle)
    arm = ExportedArm.load(bundle)
    torch.manual_seed(SEED)
    results = {}
    for case in manifest["worlds"]:
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        planner = CuRoboTransit(arm, [Box(**item) for item in case["obstacles"]], ik_seeds=IK_BUDGET)
        cold_init = perf_counter()-started
        position, quat = planner.fk(data["fk_q"])
        rot = np.empty((len(quat), 9))
        for i, q in enumerate(quat):
            mj.mju_quat2Mat(rot[i], q.astype(float))
        rot = rot.reshape(-1, 3, 3)
        expected = data["fk_poses"]
        position_error = float(np.max(np.linalg.norm(position-expected[:, :3, 3], axis=1)))
        rotation_error = float(np.max(np.arccos(np.clip(
            (np.einsum("nij,nij->n", rot, expected[:, :3, :3])-1)/2, -1., 1.))))
        mount = arm.mount[:3, 3]
        palm_error = float(np.max(np.linalg.norm(position + rot@mount - (expected@arm.mount)[:, :3, 3], axis=1)))
        row = dict(cold_init_seconds=cold_init, fk_position_error_m=position_error,
                   fk_rotation_error_rad=rotation_error, palm_position_error_m=palm_error)
        if position_error > 1e-4 or rotation_error > .002 or palm_error > 1e-4:
            row["error"] = "FK frame mismatch"
        else:
            _, row["cold_plan"] = planner.plan(data["starts"], data["targets"])
            paths, row["warm_plan"] = planner.plan(data["starts"], data["targets"])
            row["ik_seed_budget_per_target"] = IK_BUDGET
            path_file = output/(case["name"]+".npz")
            np.savez_compressed(path_file, **{str(i): path for i, path in enumerate(paths) if path is not None})
            row["paths_sha256"] = sha256(path_file.read_bytes()).hexdigest()
        results[case["name"]] = row
        del planner
        (output/"gpu.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results))


def compare(bundle, output, gpu_results):
    manifest, data = read_cases(bundle)
    gpu_rows = json.loads((gpu_results/"gpu.json").read_text())
    cpu_rows = json.loads((bundle/"cpu.json").read_text())
    summary = {}
    for case in manifest["worlds"]:
        name = case["name"]
        gpu_row = gpu_rows[name]
        if "error" in gpu_row:
            summary[name] = gpu_row
            continue
        path_file = gpu_results/(name+".npz")
        if sha256(path_file.read_bytes()).hexdigest() != gpu_row["paths_sha256"]:
            raise ValueError("GPU path evidence hash mismatch")
        rig = model([Box(**item) for item in case["obstacles"]])
        hand = np.clip([.11, 1.19, .38, .40, .32, .28], *rig.hand.bounds.T)
        checked_started = perf_counter()
        with np.load(path_file, allow_pickle=False) as paths:
            passed = [str(i) in paths and checked_path(rig, paths[str(i)], hand,
                                                       flange_target=goal, start=start)
                      for i, (start, goal) in enumerate(zip(data["starts"], data["targets"]))]
        cpu = [row["accepted"] for row in cpu_rows[name]["rows"]]
        proposed = gpu_row["warm_plan"]["successes"]
        summary[name] = dict(gpu=gpu_row, gpu_cpu_checked=passed, cpu=cpu_rows[name],
                             gpu_check_seconds=perf_counter()-checked_started,
                             misses=sum(a and not b for a, b in zip(cpu, passed)),
                             rejected_proposals=sum(a and not b for a, b in zip(proposed, passed)),
                             cpu_fallbacks=0)
    (output/"comparison.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cpu", "gpu", "compare"))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--gpu-results", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--memory-mib", type=int)
    args = parser.parse_args()
    if args.mode == "gpu" and (args.memory_mib is None or args.memory_mib <= 0):
        parser.error("the coordinated GPU memory budget is required with --memory-mib")
    directory = args.output if args.output is not None else args.bundle
    directory.mkdir(parents=True, exist_ok=True)
    if args.mode == "cpu":
        cpu(directory)
    elif args.mode == "gpu":
        gpu(args.bundle, directory, args.memory_mib)
    else:
        if args.gpu_results is None:
            parser.error("compare requires --gpu-results")
        compare(args.bundle, directory, args.gpu_results)


if __name__ == "__main__":
    main()
