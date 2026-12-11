import os

import numpy as np
import pytest

from dexdemo.planning.arm_grasp import time_path
from dexdemo.simulation.d1_dual import dual_model, home, mirrored, turned

needs_assets = pytest.mark.skipif(
    not all(os.environ.get(k) for k in ("DEXDEMO_D1_ROOT", "DEXDEMO_WORKER_C_ROOT")),
    reason="D1 or C1 assets are not on this machine",
)


def entry():
    pose = np.eye(4)
    pose[:3, :3] = [[.308, 0, -.951], [0, -1, 0], [-.951, 0, -.308]]
    pose[:3, 3] = .088, -.003, .118
    return dict(T_object_palm=pose.tolist(), retreat_object=[.3, 0., .95])


def test_mirroring_twice_is_the_same_grasp_and_stays_a_rotation():
    once = mirrored(entry())
    assert np.linalg.det(np.array(once["T_object_palm"])[:3, :3]) > 0
    assert np.allclose(mirrored(once)["T_object_palm"], entry()["T_object_palm"])


def test_turning_keeps_the_distance_to_the_turning_axis():
    axis = np.array([-.0024, 0.])
    before = np.array(entry()["T_object_palm"])[:2, 3] - axis
    half = turned(entry(), axis, 180, .01)
    assert np.allclose(np.array(half["T_object_palm"])[:2, 3] - axis, -before)
    assert np.isclose(np.array(half["T_object_palm"])[2, 3], .128)
    assert np.allclose(turned(turned(entry(), axis, 180), axis, 180)["T_object_palm"], entry()["T_object_palm"])


def test_settled_path_holds_the_last_command():
    from scripts.d1.carton_handoff import settled
    path = time_path([np.zeros(6), np.ones(6)], np.ones(6))
    held = settled(path, .5)
    assert np.isclose(held.duration, path.duration + .5)
    assert np.allclose(held.at(path.duration), 1) and np.allclose(held.at(held.duration), 1)
    assert np.allclose(held.at(path.duration / 2), path.at(path.duration / 2))


@needs_assets
def test_two_six_joint_arms_replace_the_seven_joint_ones():
    m = dual_model((.04, .28), (1.15, .42))
    names = {m.joint(i).name for i in range(m.njnt)}
    for side in ("left", "right"):
        assert {f"{side}_j{i}" for i in range(1, 7)} <= names and f"{side}_j7" not in names
        base = m.body(f"{side}_d1_base")
        assert m.body_weldid[base.id] == 0


@needs_assets
def test_scene_settles_with_still_arms():
    import mujoco as mj
    m = dual_model((.04, .28), (1.15, .42))
    d = home(m)
    for _ in range(300):
        mj.mj_step(m, d)
    assert not d.warning.number.any()
    for side in ("left", "right"):
        for i in range(1, 7):
            joint = m.joint(f"{side}_j{i}")
            actuator = m.actuator(joint.name).id
            assert abs(d.qpos[joint.qposadr[0]] - d.ctrl[actuator]) < .005
