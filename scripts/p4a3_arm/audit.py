"""Offline deterministic audit. Run as a module from the repository root."""
import json

import mujoco as mj
import numpy as np

from dexdemo.simulation.arm_o6 import validate
from scripts.p4a2_arm.geometry import build as previous
from scripts.p4a2_arm.audit import scan
from scripts.p4a2_arm.witness import crossing
from .adapter import compare, candidate_rad
from .collision import build


def audit():
    coverage = {}
    m = build(coverage)
    grid = np.linspace(-1, 1, 41)
    tests = {
        "urdf_wrist": [[0.]*5+[x, y] for x in grid*1.047 for y in grid*1.57],
        "sdk_wrist": [candidate_rad([0.]*5+[x, y]) for x in grid*47 for y in grid*47],
        "random_urdf": np.random.default_rng(42).uniform(*m.jnt_range[:7].T, size=(1000, 7)),
    }
    result = dict(coverage=coverage, mujoco=mj.__version__, kinematics=compare(m), smoke=validate(m))
    for version, model in (("a2", previous()), ("a3", m)):
        result[version] = {key: scan(model, qs) for key, qs in tests.items()}
        result[version]["nexclude"] = model.nexclude
    return result


def witnesses():
    for x, y in [(.8, .8), (.82, .82), (1.047, -1.256), (.7, .6)]:
        q = [0.]*5+[x, y]
        yield dict(q=q, j5_edge_witness=crossing(q))


if __name__ == "__main__":
    import sys
    print(json.dumps(list(witnesses()) if "--witness" in sys.argv else audit(), indent=2))
