from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from dexdemo.simulation.o6 import ROOT

pytestmark = pytest.mark.skipif(not (Path(ROOT) / "o6_right.xml").exists(), reason="O6 assets missing")


def test_geometry_candidates_expand_o6_and_report_contacts():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_scene import GraspScene

    planner = DexterousGraspPlanner()
    scene = GraspScene.primitive("capsule", (.017, .060), mass=.06, friction=.8)
    candidates = planner.plan(scene, budget=3)
    assert len(candidates) == 3
    assert any(len(candidate.contacts) >= 2 for candidate in candidates)
    for candidate in candidates:
        assert len(candidate.position) == 3
        assert np.linalg.norm(candidate.xyzw) == pytest.approx(1)
        assert len(candidate.joints) == 11
        assert len(candidate.controls) == 6
        np.testing.assert_allclose(planner.hand.expand(candidate.controls), candidate.joints)
    assert candidates == planner.plan(scene, budget=3)


def test_forbidden_obstacle_filters_candidate_batch():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_scene import GraspScene
    from dexdemo.simulation.scene import Box

    scene = GraspScene.primitive("cylinder", (.02, .042), mass=.04, friction=.75,
                                 obstacles=(Box("intrusion", (0, 0, .15), (.25, .25, .10)),))
    planner = DexterousGraspPlanner()
    candidates = planner.plan(scene, budget=2)
    assert all("CollisionDetected" in candidate.failures for candidate in candidates)


def test_open_hand_dynamics_cannot_pass_as_grasp():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_scene import GraspScene
    from dexdemo.simulation.grasp_validation import validate_grasp

    planner = DexterousGraspPlanner()
    scene = GraspScene.primitive("capsule", (.017, .060), mass=.06, friction=.8)
    candidate = planner.plan(scene, budget=4)[0]
    result, trace = validate_grasp(scene, planner.hand, candidate, close=False)
    assert not result.success
    assert "InsufficientContactForce" in result.failures
    assert np.isfinite(trace["qpos"]).all()
    assert trace["qpos"].shape == (5201, 19)
    assert np.max(trace["support_N"]) > 0


def test_contact_wrench_requires_friction_to_support_side_contacts():
    from dexdemo.planning.dexterous_grasp import Contact, contact_balance

    contacts = (Contact("left", "body", (-.02, 0., 0.), (1., 0., 0.)),
                Contact("right", "body", (.02, 0., 0.), (-1., 0., 0.)))
    assert contact_balance(contacts, np.zeros(3), .5, .8) < .001
    assert contact_balance(contacts, np.zeros(3), .5, 0.) == pytest.approx(1.)


def test_capsule_lifts_from_support_and_retains_contact():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_scene import GraspScene
    from dexdemo.simulation.grasp_validation import evaluate_trace, validate_grasp

    planner = DexterousGraspPlanner()
    scene = GraspScene.primitive("capsule", (.017, .060), mass=.05, friction=.8, support_height=.06)
    candidates = planner.plan(scene, budget=24)
    for candidate in candidates[:6]:
        assert not candidate.failures
        result, trace = validate_grasp(scene, planner.hand, candidate, preload=.004)
        if result.success:
            assert result.min_hold_digits >= 2
            assert result.hold_height_m >= .02
            assert result == evaluate_trace(trace, trace["initial_gap_m"])
            break
    else:
        pytest.fail("no physics-validated capsule grasp among the six highest-ranked candidates")


@pytest.mark.parametrize("xyzw, height", [((0., 0., 0., 1.), .0513), ((1., 0., 0., 0.), .07272)])
def test_bottle_pose_respects_signed_neck_offset(xyzw, height):
    from xml.etree import ElementTree as ET
    from dexdemo.simulation.grasp_scene import GraspScene

    scene = GraspScene.primitive("bottle", (.018, .051), mass=.05, friction=.8, xyzw=xyzw)
    position = ET.fromstring(scene.fixture_xml).find("worldbody/body").get("pos")
    assert float(position.split()[2]) == pytest.approx(height)


def test_dynamics_reports_obstacle_contact_on_a_candidate_from_a_clear_scene():
    from dataclasses import replace
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_scene import GraspScene
    from dexdemo.simulation.grasp_validation import validate_grasp
    from dexdemo.simulation.scene import Box

    planner = DexterousGraspPlanner()
    scene = GraspScene.primitive("capsule", (.017, .060), mass=.05, friction=.8, support_height=.06)
    candidate = planner.plan(scene, budget=8)[0]
    assert not candidate.failures
    blocked = replace(scene, obstacles=(Box("intrusion", (0, 0, .20), (.24, .24, .025)),))
    result, trace = validate_grasp(blocked, planner.hand, candidate, preload=.004)
    assert "CollisionDetected" in result.failures
    obstacle, = np.flatnonzero(trace["geom_names"] == "obstacle_intrusion")
    contacts = trace["contacts"]
    obstacle_contact = (contacts[:, 1] == obstacle) | (contacts[:, 2] == obstacle)
    assert np.any(obstacle_contact & (contacts[:, 9] > 1e-4))


def test_free_joint_must_belong_to_grasp_object():
    from dataclasses import replace
    from dexdemo.simulation.grasp_scene import GraspScene

    scene = GraspScene.primitive("box", (.015, .015, .015), mass=.05, friction=.8)
    fixture = scene.fixture_xml.replace('<freejoint name="tool_free" />',
                                        '<joint name="wrong_axis" type="hinge" />')
    fixture = fixture.replace('</worldbody>', '<body name="dummy" pos="0 1 0"><freejoint name="tool_free"/>'
                               '<geom type="sphere" size=".01" mass=".01"/></body></worldbody>')
    with pytest.raises(ValueError, match="object must remain a free body"):
        replace(scene, fixture_xml=fixture).build((0., 0., .35), (0., 0., 0., 1.))


def test_phy_contact_policy_and_drive_trace():
    from dataclasses import replace
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.grasp_validation import WristDrive, validate_grasp
    from scripts.v04_grasp_benchmark import fixture

    scene = replace(fixture("box"), support_friction=1.)
    planner = DexterousGraspPlanner()
    candidate = next(c for c in planner.plan(scene, budget=24, seed=0) if not c.failures)
    _, trace = validate_grasp(scene, planner.hand, candidate,
                             drive=WristDrive(gain_scale=.5, torque_cap_nm=2., closing_steps=550))
    assert trace["drive_force"].shape[1] == 6
    assert np.max(abs(trace["drive_force"])) <= 2. + 1e-10
    assert trace["coupling_load"].shape[1] == 11
    assert trace["drive_accel"].shape == trace["drive_force"].shape
    np.testing.assert_allclose(trace["measured_support_mu"], [1.])
    np.testing.assert_allclose(trace["measured_hand_mu"], [.8])
