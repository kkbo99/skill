import numpy as np
import pytest

pytest.importorskip("mujoco")
from dexdemo.simulation.arm_o6 import ROOT, SDK_ARCHIVE, URDF

if not (URDF.is_file() and SDK_ARCHIVE.is_file() and (ROOT / "o6_right.xml").is_file()):
    pytest.skip("O6 or authorized seven-axis assets missing", allow_module_level=True)

from .adapter import candidate_rad
from .collision import check, build


def test_domain():
    assert np.allclose(candidate_rad([0, 0, 0, 30, 0, 0, 0])[3], -np.pi/6)
    for bad in ([0]*6, [np.nan]*7, [0]*6+[48], [180]+[0]*6, [0]*3+[-1]+[0]*3):
        with pytest.raises(ValueError):
            candidate_rad(bad)


def test_wrist():
    m = build()
    assert check(m, np.zeros(7))["status"] == "sample_clear"
    assert check(m, [0.]*5+[1.047, -1.256])["status"] == "blocked"


def test_wrist_grid_and_source_vertices():
    from scripts.p4a2_arm.audit import scan
    coverage = {}
    model = build(coverage)
    assert all(info["missing"] == 0 for info in coverage.values())
    grid = np.linspace(-47, 47, 41)
    qs = [candidate_rad([0.]*5+[x, y]) for x in grid for y in grid]
    pairs = scan(model, qs)["poses_with_pair"]
    assert "joint5_Link/joint7_Link" not in pairs
    assert pairs["joint4_Link/rh_thumb_distal"] > 0
