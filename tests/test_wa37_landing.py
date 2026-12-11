import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")
from dexdemo.planning.wa37_assets import dish_asset
from dexdemo.planning.wa37_landing import allowed_angles
from dexdemo.planning.wa37_pickplace import pick_place


def test_angle_list_is_finite_and_bounded():
    for value in ([], [[0, float("nan")]], [[190, 0]], [[0, 100]], [[0, 0]] * 13):
        with pytest.raises(ValueError):
            allowed_angles(value)
    np.testing.assert_equal(allowed_angles([[90, 30]]), [[90, 30]])


def test_no_whole_robot_execution_from_unverified_prior(tmp_path, monkeypatch):
    asset = {"version": "test", "instance": "cup_1"}
    entry = {"grasp_id": "prior", "asset_ref": asset, "geometric_failures": []}
    (tmp_path / "index.json").write_text(
        json.dumps({"schema_version": 2, "entries": {"prior": {"record": entry}}})
    )
    monkeypatch.setenv("WA37_GRASP_RUNS", str(tmp_path))
    result = pick_place(
        asset_ref=asset,
        grasp_id="prior",
        receiver="storage_box_green",
        scene_version="test",
    )
    assert result["reason_code"] == "WristValidationRequired"
    assert "run" not in result["diagnostics"]


def test_milk_carton_contact_region():
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("requires versioned C1 assets")
    assert dish_asset("milk_carton_1", "body")["contact_geoms"] == [
        "milk_carton_1_col_0"
    ]
    with pytest.raises(ValueError):
        dish_asset("milk_carton_1", "milk_carton_1_visual_0")


def test_c1_reach_bound_in_fixed_layout():
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("requires versioned C1 assets")
    import mujoco as mj
    from dexdemo.planning.arm_grasp import ArmIK
    from dexdemo.planning.wa37_pickplace import CompetitionRig
    from dexdemo.simulation.o6_grasp import O6Grasp

    rig = CompetitionRig(dish_asset("cup_1", "wall"), "storage_box_green", O6Grasp())
    data = mj.MjData(rig.model)
    data.qpos[:] = rig.data.qpos
    ik = ArmIK(rig.model, rig.limits, rig.palm, qpos=rig.arm_q, dofs=rig.arm_dofs)
    lengths = []
    for q in np.random.default_rng(17).uniform(*rig.limits.T, (8, 7)):
        data.qpos[rig.arm_q] = q
        mj.mj_kinematics(rig.model, data)
        anchors = np.array([data.joint(f"right_j{i}").xanchor for i in range(1, 8)])
        lengths.append(np.linalg.norm(np.diff(anchors, axis=0), axis=1).sum())
        assert np.linalg.norm(anchors[0] - anchors[-1]) <= lengths[-1]
        palm = np.eye(4)
        palm[:3, :3] = data.xmat[rig.palm].reshape(3, 3)
        palm[:3, 3] = data.xpos[rig.palm]
        # Perturb the initial joint values so this tests an actual IK iteration.
        solved = ik.solve(palm, np.clip(q + 0.001, *rig.limits.T))
        data.qpos[rig.arm_q] = solved
        mj.mj_kinematics(rig.model, data)
        np.testing.assert_allclose(data.xpos[rig.palm], palm[:3, 3], atol=4e-6)
    assert np.ptp(lengths) < 1e-12


def test_user_confirmed_task_sequence_and_bindings():
    if not os.environ.get("DEXDEMO_WORKER_C_ROOT"):
        pytest.skip("requires versioned C1 assets")
    from dexdemo.planning.wa37_c1_tasks import competition_tasks

    r = competition_tasks()
    assert r["rule_status"] == "user_confirmed"
    b = r["receiver_by_instance"]
    assert {b["milk_carton_1"], b["banana_peel_1"]} == set(r["bin_lid_joints"])
    assert b["cup_1"] == b["spoon_1"]
    assert len({b["cup_1"], b["bowl_1"], b["plate_1"]}) == 3
    assert [s["action"] for s in r["cleaning_sequence"]] == [
        "take",
        "wipe_into",
        "hang",
    ]
