from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
from dexdemo.simulation.arm_o6 import ROOT, SDK_ARCHIVE, URDF

if not (URDF.is_file() and SDK_ARCHIVE.is_file() and (ROOT / "o6_right.xml").is_file()):
    pytest.skip("O6 or authorized seven-axis assets missing", allow_module_level=True)

if not Path("docs/evidence/p4a3_tool/search.json").is_file():
    pytest.skip("P4-A3 archived tool search missing", allow_module_level=True)

from .plan import build, solve, target


def test_pose():
    m = build()
    result = solve(m)
    assert result["max_translation_m"] < 1e-5
    assert result["max_rotation_rad"] < 1e-4
    assert m.nu == 13 and m.nq == 27 and m.neq == 5


def test_reject_bad_backend():
    class Static:
        def solve(self, pose, seed):
            return np.zeros(7)
    with pytest.raises(ValueError, match="inaccurate"):
        solve(build(), Static())
