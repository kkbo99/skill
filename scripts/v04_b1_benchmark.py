"""Offline seven-drive grasp benchmark, seeded only by accepted A geometry candidates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from dexdemo.planning.dexterous_grasp import Contact, GraspCandidate
from dexdemo.simulation.arm_grasp import ARM_LIMITS, BASE_M, P4_IK_SEED, ArmGraspScene
from dexdemo.simulation.arm_o6 import ARM
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp
from dexdemo.simulation.scene import Box
from scripts.v04_grasp_benchmark import fixture

ARCHIVE = Path("docs/evidence/v04_a/report.json")
STARTS = {
    "start_1": [.18, .09, -.18, .20, -.15, .12, .14],
    "start_2": [.27, .06, -.11, .13, -.09, .16, .20],
}
CASES = (("box_1", "box", "start_1", False), ("box_2", "box", "start_2", False),
         ("box_blocked", "box", "start_1", True), ("tweezers", "tweezers", "start_1", False),
         ("box_swept_guard", "box", "start_1", "swept"))
PRELOADS = (.004, .012, .025)
CANDIDATE_BUDGET = 9
SETTLE = .22


def load_candidates(name, archive=ARCHIVE):
    rows = json.loads(archive.read_text())["cases"]
    case = next(c for c in rows if c["name"] == name)
    return [GraspCandidate(**{**c, "contacts": tuple(Contact(**item) for item in c["contacts"])})
            for c in case["candidates"] if not c["failures"]]


def serialize_plan(plan):
    return {key: (dict(positions=value.positions.tolist(), times=value.times.tolist())
                  if key in ("transit", "approach", "lift") else np.asarray(value).tolist())
            for key, value in plan.items()}


def run(case, output, archive=ARCHIVE):
    from dataclasses import replace

    name, object_name, start_name, blocked = case
    hand = O6Grasp()
    scene = fixture(object_name)
    if blocked == "swept":
        scene = replace(scene, obstacles=(Box("swept_guard", (0., -.08, .181), (.019, .015, .014)),))
    elif blocked:
        scene = replace(scene, obstacles=(Box("approach_guard", (0., 0., .245), (.17, .17, .025)),))
    rig = ArmGraspScene(scene, hand)
    start = P4_IK_SEED + STARTS[start_name]
    hand_start = np.clip([.11, 1.19, .38, .40, .32, .28], *hand.bounds.T)
    directory = output/name
    directory.mkdir()
    candidates = load_candidates(object_name, archive)[:CANDIDATE_BUDGET]
    attempts = []

    def simulate(plan, row, close):
        result, arrays = rig.run(plan, close=close, grasp_settle_s=SETTLE)
        path = directory / f"{row['candidate']:02}_{row['preload_rad']:.3f}_{'close' if close else 'open'}.npz"
        np.savez_compressed(path, **arrays)
        return dict(**asdict(result), closing=close, trace=str(path.relative_to(output)),
                    sha256=sha256(path.read_bytes()).hexdigest(),
                    peak_arm_speed_rad_s=np.max(abs(arrays["qvel"][:, :7]), axis=0).tolist(),
                    peak_arm_command_speed_rad_s=(np.max(abs(np.diff(arrays["ctrl"][:, :7], axis=0)), axis=0)
                                                  / .001).tolist())

    for candidate in candidates:
        for preload in PRELOADS:
            row = dict(candidate=candidate.index, preload_rad=preload)
            start_time = perf_counter()
            try:
                plan = rig.plan(candidate, start, current_hand=hand_start, preload=preload)
            except ValueError as error:
                row.update(planning_failure=str(error), plan_seconds=perf_counter()-start_time)
                attempts.append(row)
                # An unreachable or initially blocked geometry is preload-independent.
                if str(error) in ("InitialCollision", "NoJointPlan:KinematicUnreachable"):
                    break
                continue
            row["plan_seconds"] = perf_counter()-start_time
            row["plan"] = serialize_plan(plan)
            row["physical"] = simulate(plan, row, True)
            attempts.append(row)
            if row["physical"]["success"]:
                row["open_control"] = simulate(plan, row, False)
                if row["open_control"]["success"]:
                    raise RuntimeError("open-hand control passed")
                break
        if "open_control" in attempts[-1]:
            break
    return dict(name=name, object=object_name, start_rad=start.tolist(),
                initial_hand_rad=hand_start.tolist(), obstacles=[asdict(box) for box in scene.obstacles],
                candidates=[c.index for c in candidates], attempts=attempts,
                success=any(r.get("physical", {}).get("success") for r in attempts),
                mount_flange_palm=rig.mount.tolist(), limits_rad=ARM_LIMITS.tolist(),
                phase_grasp_settle_s=SETTLE, scene_xml=scene.fixture_xml,
                command_velocity_rad_s=rig.velocity.tolist(), urdf_velocity_rad_s=rig.hardware_velocity.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--phase-a-report", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    if not args.phase_a_report.is_file():
        parser.error("generate the phase A report first or pass --phase-a-report")
    args.output.mkdir(parents=True)
    with ProcessPoolExecutor(args.workers) as workers:
        results = list(workers.map(run, CASES, [args.output]*len(CASES),
                                   [args.phase_a_report]*len(CASES)))
    assets = {str(path.relative_to(Path.cwd())): sha256(path.read_bytes()).hexdigest()
              for base in (ARM, ROOT) for path in sorted(base.rglob("*")) if path.is_file()}
    report = dict(backend="mujoco_cpu_damped_flange_ik_rrt", mujoco=mj.__version__,
                  numpy=np.__version__, asset_sha256=assets, base_m=BASE_M,
                  candidate_archive_sha256=sha256(args.phase_a_report.read_bytes()).hexdigest(), cases=results)
    (args.output/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    for row in results:
        print(row["name"], row["success"], f"{len(row['attempts'])} attempts",
              [(a["candidate"], a["preload_rad"]) for a in row["attempts"] if a.get("physical", {}).get("success")])


if __name__ == "__main__":
    main()
