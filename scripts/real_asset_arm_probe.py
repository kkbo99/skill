"""Exercise seven-axis IK, planning and physical gates with real scan geometry."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.simulation.arm_grasp import ArmGraspScene, P4_IK_SEED
from dexdemo.simulation.asset_registry import AssetRegistry
from scripts.real_asset_benchmark import save_trace, scene_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    registry = AssetRegistry(args.cache)
    planner = DexterousGraspPlanner()
    scene, _ = scene_for(registry, args.prepared, "ycb_bottle", "laid")
    arm = ArmGraspScene(scene, planner.hand)
    start = P4_IK_SEED + [.18, .09, -.18, .20, -.15, .12, .14]
    candidates = [c for c in planner.plan(scene, 24, seed=20261209) if not c.failures]
    attempts = []
    for c in candidates[:4]:
        t = perf_counter()
        try:
            plan = arm.plan(c, start, preload=.025)
        except ValueError as cause:
            attempts.append(dict(candidate=c.index, planning_failure=str(cause),
                                 elapsed_s=perf_counter()-t))
            continue
        from dataclasses import asdict
        verdict, trace = arm.run(plan, grasp_settle_s=.22)
        attempts.append(dict(candidate=c.index, elapsed_s=perf_counter()-t, **asdict(verdict),
                             **save_trace(args.output, f"arm_{c.index:02}", trace)))
        if verdict.success:
            break
    report = dict(backend="mujoco_cpu_damped_flange_ik_rrt", source=scene.source, asset="ycb_bottle",
                  pose="laid", start_rad=start.tolist(), candidates=len(candidates), attempts=attempts,
                  actuator_count=arm.model.nu)
    (args.output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
