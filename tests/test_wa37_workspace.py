import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from dexdemo.planning.wa37_c1_tasks import competition_tasks
from scripts.wa37_workspace import Arm, arm_indices, cases, frame, object_scene_contacts
from scripts.wa37_workspace_left import mirrored_pose


def test_reflection_changes_handedness_twice():
    obj = np.eye(4)
    obj[:3, :3] = Rotation.from_euler("xyz", [0.1, 0.2, -0.4]).as_matrix()
    obj[:3, 3] = [0.1, -0.2, 0.3]
    left = mirrored_pose(obj)
    np.testing.assert_allclose(left[:3, 3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(np.linalg.det(left[:3, :3]), 1)
    np.testing.assert_allclose(mirrored_pose(left), obj)


def test_native_targets_and_link_bounds():
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("requires the local C1 model")
    root = Path(os.environ["DEXDEMO_WORKER_C_ROOT"])
    m = mj.MjModel.from_xml_path(str(root / "generated/scene.xml"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    initial = d.qpos.copy()
    tasks = competition_tasks(root)
    rows = cases(m, d, tasks)
    assert len(rows) == len({(r["case"], r["stage"]) for r in rows}) == 35
    np.testing.assert_array_equal(d.qpos, initial)
    for obj, dest in tasks["receiver_by_instance"].items():
        approach, touch, held = [r for r in rows if r["case"] == obj]
        assert held["receiver"] == dest
        assert np.isclose(
            np.linalg.norm(
                np.subtract(approach["target_world_m"], touch["target_world_m"])
            ),
            0.045,
        )
        np.testing.assert_allclose(
            np.subtract(held["target_world_m"], touch["target_world_m"]),
            held["object_translation_m"],
        )
    plate = next(
        r
        for r in rows
        if r["case"] == "plate_1" and r["stage"] == "held_above_receiver"
    )
    assert not object_scene_contacts(m, d, plate)
    embedded = dict(plate, object_translation_m=[0.0, 0.0, -0.006])
    assert object_scene_contacts(m, d, embedded)
    rng = np.random.default_rng(13)
    for side in ("left", "right"):
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        mj.mj_forward(m, d)
        arm = Arm(m, d, side, 1)
        qa, _, bounds = arm_indices(m, side)
        for q in rng.uniform(*bounds, (20, 7)):
            d.qpos[qa] = q
            mj.mj_kinematics(m, d)
            p, R = frame(d, side + "_tcp")
            tip = p + R @ arm.tip
            j7 = d.joint(side + "_j7").xanchor
            np.testing.assert_allclose(tip + R @ (arm.j7 - arm.tip), j7, atol=1e-7)
            assert np.linalg.norm(j7 - arm.base) <= arm.bound + 1e-8
        assert (
            arm.solve(arm.base + [10, 0, 0], False)["status"] == "link_length_exclusion"
        )
