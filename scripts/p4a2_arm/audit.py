"""Deterministic collision comparisons, using the same joint angles for both models."""
import json
from collections import Counter

import mujoco as mj
import numpy as np

from dexdemo.simulation.arm_o6 import validate
from .geometry import build, inspect_contacts, PAIRS


def scan(model, poses):
    data = mj.MjData(model)
    counts = Counter()
    worst = {}
    for q in poses:
        contacts = inspect_contacts(model, q, data)
        counts.update(set(f"{a}/{b}" for a, b, _ in contacts))
        for a, b, depth in contacts:
            key = f"{a}/{b}"
            if key not in worst or worst[key]["dist_m"] > depth:
                worst[key] = dict(q_rad=list(q), dist_m=depth)
    return dict(poses=len(poses), poses_with_pair=counts, deepest=worst)


def audit():
    candidate = build()
    grid = np.linspace(-1, 1, 41)
    ranges = candidate.jnt_range[:7]
    tests = dict(zero=[np.zeros(7)],
                 single=[np.eye(7)[i]*q for i in (0, 5, 6) for q in np.linspace(*ranges[i], 101)],
                 wrist=[[0.]*5+[x, y] for x in grid*1.047 for y in grid*1.57],
                 random=np.random.default_rng(42).uniform(*ranges.T, size=(1000, 7)))
    result = {"mujoco": mj.__version__, "validation": validate(candidate)}
    for name, model in [("unfiltered_original", build(False)), ("candidate", candidate)]:
        result[name] = {k: scan(model, v) for k, v in tests.items()}
        result[name]["nexclude"] = model.nexclude
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
