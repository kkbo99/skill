"""CPU checks for the optional offline seven-axis GPU backend."""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from dexdemo.planning.curobo_arm import ExportedArm, checked_path, export_arm
from dexdemo.simulation.arm_grasp import ARM_LIMITS, P4_IK_SEED, ArmGraspScene
from dexdemo.simulation.arm_o6 import URDF
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.v04_grasp_benchmark import fixture

pytestmark = pytest.mark.skipif(not URDF.is_file() or not (ROOT/"o6_right.xml").is_file(),
                                reason="authorized local arm and O6 assets required")


def test_actual_arm_export_preserves_order_limits_and_frames(tmp_path):
    rig = ArmGraspScene(fixture("box"), O6Grasp())
    export_arm(rig, URDF, tmp_path)
    export = ExportedArm.load(tmp_path)
    np.testing.assert_allclose(export.limits, ARM_LIMITS)
    np.testing.assert_allclose(export.mount, rig.mount)
    assert export.names == tuple(rig.model.joint(i).name for i in range(7))
    assert len(export.config["kinematics"]["collision_spheres"]) == 8
    assert Path(export.config["kinematics"]["urdf_path"]).is_file()


def test_rejects_gpu_paths_that_fail_independent_cpu_checks():
    rig = ArmGraspScene(fixture("box"), O6Grasp())
    assert not checked_path(rig, [P4_IK_SEED], rig.hand.bounds[:, 0])
    assert not checked_path(rig, [P4_IK_SEED, np.full(7, 100.)], rig.hand.bounds[:, 0])


def test_fallback_consumes_only_reserved_cpu_budget(monkeypatch):
    from dexdemo.planning import curobo_arm

    class RejectedGPU:
        ik_seeds = 11

        def plan(self, starts, goals):
            return [None], {}

    def cpu_probe(rig, start, goal, hand, guesses, **kwargs):
        assert len(guesses) == 1
        return None, 1

    monkeypatch.setattr(curobo_arm, "cpu_transit", cpu_probe)
    args = None, np.zeros(7), np.eye(4), np.zeros(6), [np.zeros(7)]*12
    _, usage = curobo_arm.transit_with_fallback(*args, gpu=RejectedGPU())
    assert usage == {"backend": "cpu_fallback", "gpu_seeds": 11, "cpu_seeds": 1}
    with pytest.raises(ValueError, match="exceed"):
        curobo_arm.transit_with_fallback(*args[:-1], args[-1][:-1], gpu=RejectedGPU())
