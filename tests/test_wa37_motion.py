"""Offline Worker A motion and geometry contract regressions."""
from copy import deepcopy
from importlib.util import find_spec

import numpy as np
import pytest


@pytest.fixture
def tools():
    assert find_spec("dexdemo.planning.wa37_motion"), "missing Worker A motion tools"
    from dexdemo.planning.wa37_motion import TOOLS
    return TOOLS


def test_hinge_slide_and_limit(tools):
    part = dict(joint_type="hinge", axis=[0, 0, 1], anchor=[1, 0, 0],
                limits=[0, 2], current=.3, target=.3 + np.pi/2, frame="world",
                palm_pose=dict(position=[2, 0, .2], xyzw=[0, 0, 0, 1]))
    run = tools["plan_articulation"]
    path = run(part_ref=part, grasp_id="handle", steps=3)
    assert path["ok"]
    np.testing.assert_allclose(path["palm_targets"][-1]["position"], [1, 1, .2], atol=1e-8)
    np.testing.assert_allclose(path["palm_targets"][-1]["xyzw"], [0, 0, 2**-.5, 2**-.5])
    slide = run(part_ref={**part, "joint_type": "slide", "target": .35}, grasp_id="handle")
    np.testing.assert_allclose(slide["palm_targets"][-1]["position"], [2, 0, .25])
    assert not run(part_ref={**part, "axis": [0, 0, 0]}, grasp_id="handle")["ok"]
    assert run(part_ref={**part, "target": 3}, grasp_id="handle")["reason_code"] == "joint_limit"


def test_wipe_geometry_and_collection(tools):
    surface = dict(bounds_xy=[0, 0, 1, .5], z_m=.12, obstacles_xy=[[.4, 0, .6, .5]])
    args = dict(surface_ref=surface, contamination_ref=dict(bounds_xy=[0, 0, 1, .5]),
                contact_width=.1, budget=20)
    wipe = tools["plan_coverage"](**args)
    assert wipe["ok"]
    for segment in wipe["segments"]:
        x = sorted(point[0] for point in (segment["start"], segment["end"]))
        assert x[1] <= .35 + 1e-9 or x[0] >= .65 - 1e-9
    assert not tools["plan_coverage"](**{**args, "contact_width": 2})["ok"]
    assert not tools["plan_coverage"](**{**args, "budget": 1})["ok"]
    collect = tools["plan_coverage"](**{**args, "surface_ref": {**surface, "obstacles_xy": []}},
                                     collection_ref=dict(opening_xy=[.85, 0, 1, .5]))
    assert collect["ok"]
    assert all(s["end"][0] >= .85 for s in collect["segments"])


@pytest.fixture(scope="module")
def rig():
    pytest.importorskip("mujoco")
    from dexdemo.simulation.arm_o6 import SDK_ARCHIVE, URDF
    from dexdemo.simulation.o6 import ROOT
    if not (SDK_ARCHIVE.is_file() and URDF.is_file() and (ROOT / "o6_right.xml").is_file()):
        pytest.skip("private seven-axis and O6 models required")
    from scripts.v04_arm_gpu_benchmark import model
    return model()


def test_motion_checks_real_model(tools, rig):
    import mujoco as mj
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from scripts.v04_b1_benchmark import STARTS
    q = P4_IK_SEED + STARTS["start_1"]
    data = mj.MjData(rig.model)
    data.qpos[:7] = q + [.025, 0, 0, 0, 0, 0, 0]
    mj.mj_forward(rig.model, data)
    pose = dict(position=data.xpos[rig.palm].tolist(), xyzw=np.roll(data.xquat[rig.palm], -1).tolist(),
                frame="world")
    state = dict(joint_names=[rig.model.joint(i).name for i in range(7)], positions=q.tolist())
    hand = dict(joint_names=list(rig.hand.names), positions=[.11, 1.19, .38, .40, .32, .28])
    goal = dict(candidate_id="candidate-a", palm_pose_ref=pose, hand_shape_ref=hand)
    scene = dict(scene_revision=12, fixture="nominal_box", obstacles=[])
    ik = tools["solve_ik"](start_state=state, palm_pose_ref=pose, hand_shape_ref=hand)
    assert ik["ok"] and ik["position_error_m"] < .001
    assert not tools["solve_ik"](start_state=state, hand_shape_ref=hand,
                                palm_pose_ref={**pose, "position": [5, 5, 5]})["ok"]
    plan = tools["plan_motion"](start_state=state, goalset_ref=[goal], phase="transit",
                                collision_scene_ref=scene, budget=1)
    assert plan["ok"], plan
    traj = plan["trajectory_ref"]
    assert traj["collision_scene_ref"] is not scene
    args = dict(trajectory_ref=traj, trajectory_id=plan["trajectory_id"], scene_revision=12,
                robot_version=traj["robot_version"], payload_version=traj["payload_version"],
                current_scene_ref=scene, expected_request=dict(start_state=state, goalset_ref=[goal], phase="transit"))
    assert tools["validate_motion"](**args)["ok"]
    stale = tools["validate_motion"](**{**args, "scene_revision": 13})
    assert stale["reason_code"] == "stale_snapshot"
    corrupt = deepcopy(traj)
    corrupt["positions"][-1][0] += .1
    assert not tools["validate_motion"](**{**args, "trajectory_ref": corrupt})["ok"]
    from dexdemo.planning.wa37_motion import digest
    changed = deepcopy(traj)
    changed["collision_scene_ref"]["obstacles"].append(dict(name="far", center=[5,5,5], half_size=[.1]*3))
    assert tools["validate_motion"](**{**args, "trajectory_ref": changed,
                                      "trajectory_id": digest(changed)})["reason_code"] == "stale_snapshot"
    for field in ("candidate_id", "hand_sequence_ref"):
        changed = deepcopy(traj)
        if field == "candidate_id":
            changed[field] = "another-candidate"
        else:
            changed[field][0]["positions"][0] += .01
        assert tools["validate_motion"](**{**args, "trajectory_ref": changed,
                                          "trajectory_id": digest(changed)})["reason_code"] == "trajectory_mismatch"
    block = dict(name="block", center=data.xpos[rig.palm].tolist(), half_size=[.05]*3)
    rejected = tools["plan_motion"](start_state=state, goalset_ref=[goal], phase="transit",
                                    collision_scene_ref={**scene, "obstacles": [block]}, budget=1)
    assert not rejected["ok"]
    assert rejected["reason_code"] == "support_collision"


def test_payload_midpath_collision_and_joint_order(tools, rig):
    import mujoco as mj
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from scripts.v04_b1_benchmark import STARTS
    q = P4_IK_SEED + STARTS["start_1"]
    qs = [q + np.array([a, 0, 0, 0, 0, 0, 0]) for a in (-.15, 0., .15)]
    data = mj.MjData(rig.model)
    data.qpos[:7] = q
    mj.mj_forward(rig.model, data)
    center = np.array([.45, .2, .85])
    offset = data.xmat[rig.palm].reshape(3,3).T @ (center-data.xpos[rig.palm])
    payload = dict(version="box-v1", fixture_object="nominal_box",
                   pose_in_palm=dict(frame="palm", position=offset.tolist(), xyzw=[0,0,0,1]))
    hand = dict(joint_names=list(rig.hand.names), positions=[.11, 1.19, .38, .40, .32, .28])
    scene = dict(scene_revision=1, fixture="nominal_box",
                 obstacles=[dict(name="mid", center=center.tolist(), half_size=[.008]*3)])
    traj = dict(joint_names=[rig.model.joint(i).name for i in range(7)], phase="transport",
                times_s=[0, 2], positions=[qs[0].tolist(), qs[2].tolist()],
                collision_scene_ref=scene, allowed_contact_pairs=[], hand_sequence_ref=[hand,hand],
                payload_ref=payload)
    check = tools["check_collision"]
    for endpoint in traj["positions"]:
        assert check(trajectory_ref={**traj, "positions": [endpoint,endpoint]}, scene_revision=1)["ok"]
    blocked = check(trajectory_ref=traj, scene_revision=1)
    assert blocked["reason_code"] == "payload_collision", blocked
    assert 0 < blocked["edge_fraction"] < 1
    assert "obstacle_mid" in blocked["collision_pair"]
    assert check(trajectory_ref={**traj, "payload_ref": None}, scene_revision=1)["ok"]
    invalid = {**traj, "joint_names": list(reversed(traj["joint_names"]))}
    assert check(trajectory_ref=invalid, scene_revision=1)["reason_code"] == "trajectory_mismatch"


def test_coverage_requires_requested_reachable_area(tools):
    surface = dict(bounds_xy=[0, 0, 1, 1], z_m=0, obstacles_xy=[[.2, 0, .8, 1]])
    args = dict(surface_ref=surface, contamination_ref=dict(bounds_xy=[0, 0, 1, 1]),
                contact_width=.1, budget=100)
    possible = tools["plan_coverage"](**args)
    assert possible["ok"]
    assert possible["covered_fraction"] == pytest.approx(.4)
    assert not tools["plan_coverage"](**args, min_coverage_fraction=.7)["ok"]


def test_explicit_curobo_requires_deployment_budget(tools, monkeypatch):
    monkeypatch.delenv("DEXDEMO_CUROBO_MEMORY_MIB", raising=False)
    result = tools["plan_motion"](start_state={}, goalset_ref=[], collision_scene_ref={},
                                  phase="transit", budget=1, backend="curobo")
    assert result["reason_code"] == "gpu_budget_unavailable"


def test_collision_policy_rejects_transit_exemptions(tools, rig):
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from scripts.v04_b1_benchmark import STARTS
    q = (P4_IK_SEED + STARTS["start_1"]).tolist()
    hand = dict(joint_names=list(rig.hand.names), positions=[.11, 1.19, .38, .40, .32, .28])
    traj = dict(joint_names=[rig.model.joint(i).name for i in range(7)], phase="transit",
                times_s=[0, 1], positions=[q, q], hand_sequence_ref=[hand, hand],
                collision_scene_ref=dict(scene_revision=1, fixture="nominal_box", obstacles=[]),
                allowed_contact_pairs=[["rh_thumb_distal", "surface"]], payload_ref=None)
    check = tools["check_collision"]
    assert check(trajectory_ref=traj, scene_revision=1)["reason_code"] == "unauthorized"
    traj["phase"] = "closure"
    assert check(trajectory_ref=traj, scene_revision=1)["ok"]
    traj["allowed_contact_pairs"] = [["rh_hand_base_link", "surface"]]
    assert check(trajectory_ref=traj, scene_revision=1)["reason_code"] == "unauthorized"


def test_unknown_hand_phase_is_rejected(tools, rig):
    from dexdemo.simulation.arm_grasp import P4_IK_SEED
    from scripts.v04_b1_benchmark import STARTS
    q = (P4_IK_SEED + STARTS["start_1"]).tolist()
    hand = dict(joint_names=list(rig.hand.names), positions=[.11, 1.19, .38, .40, .32, .28])
    tr = dict(joint_names=[rig.model.joint(i).name for i in range(7)], phase="unknown",
              times_s=[0, 1], positions=[q, q], hand_sequence_ref=[hand, hand],
              collision_scene_ref=dict(scene_revision=1, fixture="nominal_box", obstacles=[]),
              allowed_contact_pairs=[], payload_ref=None)
    assert not tools["check_collision"](trajectory_ref=tr, scene_revision=1)["ok"]


@pytest.mark.parametrize("delta", [-np.pi/2, np.pi/2])
def test_upstream_hinge_signed_nonorigin_path(tools, delta):
    pytest.importorskip("scipy")
    anchor = np.array([1., -1., .25])
    part = dict(frame="world", joint_type="hinge", axis=[1,0,0], anchor=anchor.tolist(),
                limits=[-2, 2], current=.2, target=.2+delta,
                palm_pose=dict(position=[1.25, 0, .25], xyzw=[0, 0, 2**-.5, 2**-.5]))
    row = tools["plan_articulation"](part_ref=part, grasp_id="handle", steps=4)
    assert row["ok"] and row["geometry_backend"] == "molmospaces_step_circular_path"
    for i, waypoint in enumerate(row["palm_targets"]):
        angle = delta*i/4
        expected = anchor + [.25, np.cos(angle), np.sin(angle)]
        np.testing.assert_allclose(waypoint["position"], expected, atol=1e-12)
        s, c = np.sin(angle/2), np.cos(angle/2)
        expected_q = np.array([s, -s, c, c])/np.sqrt(2)
        assert abs(np.dot(waypoint["xyzw"], expected_q)) == pytest.approx(1.)


@pytest.mark.parametrize("axis,delta", [([0, 0, 1], -.03), ([.28, 0, .96], -.5)])
def test_signed_fallback_for_upstream_heuristics(tools, axis, delta):
    anchor = np.array([1., 2., 3.])
    part = dict(frame="world", joint_type="hinge", axis=axis, anchor=anchor.tolist(),
                limits=[-2, 2], current=.8, target=.8+delta,
                palm_pose=dict(position=[1, 3, 3], xyzw=[0, 0, 0, 1]))
    row = tools["plan_articulation"](part_ref=part, grasp_id="handle", steps=1)
    assert row["geometry_backend"] == "numpy_signed_hinge"
    np.testing.assert_allclose(row["palm_targets"][-1]["position"],
                               anchor+[-axis[2]*np.sin(delta), np.cos(delta), axis[0]*np.sin(delta)])
