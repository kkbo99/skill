"""Reproduce the Phase A nominal wrist-rig matrix and negative controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
from dexdemo.simulation.grasp_scene import GraspScene
from dexdemo.simulation.grasp_validation import validate_grasp
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.scene import Box


SIZES = {"box": (.021, .021, .018), "cylinder": (.018, .055),
         "capsule": (.017, .060), "bottle": (.018, .051)}
CASES = (*SIZES, "tweezers", "capsule_obstacle")
PRELOADS = (.004, .012, .025, 0.)


def fixture(name):
    if name == "tweezers":
        return GraspScene.tweezers()
    obstacles = ()
    if name == "capsule_obstacle":
        obstacles = (Box("blocked", (0., 0., .215), (.24, .24, .030)),)
        name = "capsule"
    return GraspScene.primitive(name, SIZES[name], mass=.05, friction=.8,
                                obstacles=obstacles, support_height=.06)


def run_case(name, destination, budget, max_rollouts, seed):
    scene = fixture(name)
    planner = DexterousGraspPlanner()
    started = perf_counter()
    candidates = planner.plan(scene, budget=budget, seed=seed)
    planning_seconds = perf_counter() - started
    directory = destination / name
    directory.mkdir()

    def trial(candidate, preload, close):
        result, trace = validate_grasp(scene, planner.hand, candidate, close=close, preload=preload)
        filename = f"{candidate.index:03d}_{preload:.3f}_{'close' if close else 'open'}.npz"
        path = directory / filename
        np.savez_compressed(path, **trace)
        return dict(candidate=candidate.index, preload_rad=preload, closing=close,
                    trace=f"{name}/{filename}", sha256=sha256(path.read_bytes()).hexdigest(),
                    **asdict(result))

    attempts = []
    chosen = None
    feasible = [candidate for candidate in candidates if not candidate.failures]
    limit_per_preload = max(1, max_rollouts//len(PRELOADS))
    for preload in PRELOADS:
        for candidate in feasible[:limit_per_preload]:
            if len(attempts) >= max_rollouts:
                break
            row = trial(candidate, preload, close=True)
            attempts.append(row)
            if row["success"]:
                chosen = candidate, preload
                break
        if chosen or len(attempts) >= max_rollouts:
            break
    if chosen:
        attempts.append(trial(*chosen, close=False))
    return dict(name=name, source=scene.source, assumption="simulation", allowed=scene.allowed_regions,
                fixture_xml=scene.fixture_xml, obstacles=[asdict(b) for b in scene.obstacles],
                force_screen_friction=scene.friction, planning_seconds=planning_seconds,
                candidates=[asdict(c) for c in candidates], attempts=attempts,
                outcome="physics_validated" if chosen else "NoFeasibleGrasp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--budget", type=int, default=72)
    parser.add_argument("--max-rollouts", type=int, default=36)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if min(args.budget, args.max_rollouts, args.workers) < 1:
        parser.error("budget, max-rollouts and workers must be positive")
    args.destination.mkdir(parents=True)
    if args.workers == 1:
        rows = [run_case(name, args.destination, args.budget, args.max_rollouts, args.seed) for name in CASES]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(run_case, name, args.destination, args.budget, args.max_rollouts, args.seed)
                    for name in CASES]
            rows = [job.result() for job in jobs]
    hashes = {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
              for path in sorted(ROOT.rglob("*")) if path.is_file()}
    report = dict(mujoco=mujoco.__version__, numpy=np.__version__, seed=args.seed,
                  budget=args.budget, max_rollouts=args.max_rollouts, rig="vertical_wrist_only",
                  model_sha256=hashes, cases=rows)
    (args.destination/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for row in rows:
        print(row["name"], row["outcome"], sum(not c["failures"] for c in row["candidates"]),
              f"static passes / {len(row['candidates'])}, {len(row['attempts'])} dynamic trials")


if __name__ == "__main__":
    main()
