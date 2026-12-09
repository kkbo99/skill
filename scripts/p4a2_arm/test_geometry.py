import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from dexdemo.simulation.arm_o6 import ROOT, URDF, validate

pytestmark = pytest.mark.skipif(
    not (URDF.is_file() and (ROOT / "o6_right.xml").is_file()),
    reason="O6 or authorized seven-axis assets missing",
)
from .geometry import build, inspect_contacts


def test_new_geometry():
    model = build()
    assert validate(model)["max_tracking_rad"] < .001
    assert inspect_contacts(model, np.zeros(7)) == []
    assert model.body("joint5_Link").geomnum[0] >= 4


def test_pair_detection():
    from .geometry import PAIRS
    from .witness import crossing

    baseline = build(False)
    assert PAIRS <= {(a, b) for a, b, _ in inspect_contacts(baseline, np.zeros(7))}
    model = build()
    assert model.nexclude == baseline.nexclude
    data = mj.MjData(model)
    for i in (0, 5, 6):
        for q in np.linspace(*model.jnt_range[i], 101):
            hits = inspect_contacts(model, np.eye(7)[i]*q, data)
            assert not PAIRS.intersection((a, b) for a, b, _ in hits)
    q = [0.]*5 + [1.047, -1.256]
    assert ("joint5_Link", "joint7_Link") in {(a, b) for a, b, _ in inspect_contacts(model, q)}
    assert crossing(q)["residual_m"] < 1e-10
