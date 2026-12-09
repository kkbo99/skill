import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from dexdemo.simulation.o6 import ROOT

pytestmark = pytest.mark.skipif(not (ROOT/"o6_right.xml").exists(), reason="O6 assets missing")


def test_multi_direction_uses_tilted_slide_and_preserves_default():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_scene import GraspScene, GraspModel

    planner = DexterousGraspPlanner()
    scene = GraspScene.primitive("capsule", (.017, .06), mass=.05, friction=.8)
    baseline = planner.plan(scene, 2)
    varied = planner.plan(scene, 2, orientation_search="multi_direction")
    assert all(c.approach_axis is None for c in baseline)
    candidate = next(c for c in varied if c.approach_axis is not None)
    rig = GraspModel(scene, planner.hand, candidate.position, candidate.xyzw,
                     approach_axis=candidate.approach_axis)
    rig.initialize_hand(candidate.opening, .1)
    np.testing.assert_allclose(rig.data.xpos[rig.palm] - candidate.position,
                               .1*np.array(candidate.approach_axis), atol=1e-10)


def test_b0_uses_extrinsic_roll_pitch_yaw():
    from scripts.v04_b0_benchmark import fixture

    scene = fixture({"id": "yaw", "shape": "capsule", "size": [.017, .060], "rpy_deg": [90, 0, 38]})
    model = scene.build((0, 0, .4), (0, 0, 0, 1))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    angle = np.deg2rad(38)
    np.testing.assert_allclose(data.body("tool").xmat.reshape(3, 3)[:, 2],
                               [np.sin(angle), -np.cos(angle), 0.], atol=1e-9)
