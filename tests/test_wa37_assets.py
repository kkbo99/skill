"""Private C1 package integration. No assets are redistributed."""
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def asset_root(monkeypatch):
    root = Path(os.getenv("DEXDEMO_WORKER_C_ROOT", Path.home() / "Downloads/worker_c_c1"))
    if not (root / "generated/scene.xml").is_file():
        pytest.skip("Worker C C1 generated scene unavailable")
    monkeypatch.setenv("DEXDEMO_WORKER_C_ROOT", str(root))
    return root


@pytest.mark.parametrize(("instance", "region", "count"), [
    ("plate_1", "wall", 20), ("bowl_1", "wall", 16), ("cup_1", "wall", 16),
    ("spoon_1", "handle", 1)])
def test_named_dish_geometry(asset_root, instance, region, count):
    from dexdemo.planning.wa37_assets import dish_asset, dish_fixture

    asset = dish_asset(instance, region)
    assert len(asset["contact_geoms"]) == count
    fixture = dish_fixture(asset, asset["source_world_pose"])
    assert list(fixture.allowed_regions) == asset["contact_geoms"]
    with pytest.raises(ValueError, match="asset_version_mismatch"):
        dish_fixture(asset | {"version": "stale"}, asset["source_world_pose"])
    with pytest.raises(ValueError):
        dish_asset(instance, "unregistered")


def test_dish_motion_and_payload(asset_root):
    import mujoco as mj
    from dexdemo.planning.wa37_assets import dish_asset
    from dexdemo.planning.wa37_motion import TOOLS, rig_for, names
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from dexdemo.simulation.arm_o6 import URDF, SDK_ARCHIVE
    from dexdemo.simulation.o6 import ROOT
    from scripts.v04_b1_benchmark import STARTS

    if not (URDF.is_file() and SDK_ARCHIVE.is_file() and (ROOT / "o6_right.xml").is_file()):
        pytest.skip("private robot geometry required")
    asset = dish_asset("plate_1", "plate_1_wall_00")
    scene = dict(fixture="worker_c_dish", asset_ref=asset, object_pose=asset["source_world_pose"],
                 scene_revision=12, obstacles=[])
    rig = rig_for(scene)
    assert len(rig.object_geoms) == 21 and len(rig.allowed) == 1
    q = P4_IK_SEED + STARTS["start_1"]
    data = mj.MjData(rig.model)
    data.qpos[:7] = q + [.025, 0, 0, 0, 0, 0, 0]
    mj.mj_forward(rig.model, data)
    target = dict(frame="world", position=data.xpos[rig.palm].tolist(),
                  xyzw=np.roll(data.xquat[rig.palm], -1).tolist())
    state = dict(joint_names=names(rig), positions=q.tolist())
    hand = dict(joint_names=list(rig.hand.names), positions=[.11, 1.19, .38, .40, .32, .28])
    goal = dict(candidate_id="dish-transit", palm_pose_ref=target, hand_shape_ref=hand)
    assert TOOLS["solve_ik"](collision_scene_ref=scene, start_state=state, palm_pose_ref=target,
                             hand_shape_ref=hand)["ok"]
    request = dict(start_state=state, goalset_ref=[goal], phase="transit")
    plan = TOOLS["plan_motion"](**request, collision_scene_ref=scene, budget=1)
    assert plan["ok"], plan
    traj = plan["trajectory_ref"]
    assert TOOLS["validate_motion"](trajectory_ref=traj, trajectory_id=plan["trajectory_id"],
        robot_version=traj["robot_version"], payload_version=None, current_scene_ref=scene,
        expected_request=request, scene_revision=12)["ok"]
    check = TOOLS["check_collision"]
    def check_payload(payload, **overrides):
        return check(trajectory_ref=traj | dict(phase="transport", payload_ref=payload) | overrides,
                     scene_revision=12)

    payload = dict(version=asset["version"], fixture_object=asset["instance"],
                   pose_in_palm=dict(frame="palm", position=[0, 0, .4], xyzw=[0,0,0,1]))
    assert check_payload(payload)["ok"]
    assert check_payload(payload | {"version": "wrong"})["reason_code"] == "asset_version_mismatch"
    data.qpos[:7] = q
    mj.mj_forward(rig.model, data)
    center = data.xpos[rig.palm] + data.xmat[rig.palm].reshape(3,3) @ [0,0,.4]
    block = dict(name="plate_block", center=center.tolist(), half_size=[.02]*3)
    result = check_payload(payload, collision_scene_ref=scene | {"obstacles": [block]})
    assert result["reason_code"] == "payload_collision", result
    assert any(n.startswith("plate_1_") for n in result["collision_pair"])
