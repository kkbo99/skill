import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from dexdemo.simulation.arm_o6 import ROOT, SDK_ARCHIVE, URDF


def test_fixed_joint_speed_timing_and_obstacle_search():
    from dexdemo.planning.arm_grasp import find_path, time_path

    def free(q):
        return abs(q[0]) > .25 or abs(q[1]) > .25

    start, end = np.array([-1., 0.]), np.array([1., 0.])
    path = find_path(start, end, np.array([[-1.1, 1.1], [-1.1, 1.1]]), free, seed=10)
    assert len(path) > 2
    for a, b in zip(path, path[1:]):
        assert all(free(q) for q in np.linspace(a, b, 100))
    curve = time_path(path, np.array([.35, .45]))
    times = np.arange(0, curve.duration, .001)
    samples = np.array([curve.at(t) for t in times])
    assert np.all(np.max(abs(np.diff(samples, axis=0)), axis=0)/.001 <= [.35, .45])


@pytest.mark.skipif(
    not (URDF.is_file() and SDK_ARCHIVE.is_file() and (ROOT / "o6_right.xml").is_file()),
    reason="O6 or authorized seven-axis assets missing",
)
def test_joint_execution_rejects_unreached_palm_target():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from dexdemo.simulation.arm_grasp import P4_IK_SEED, ArmGraspScene
    from dexdemo.simulation.o6_grasp import O6Grasp
    from scripts.v04_b1_benchmark import STARTS, grasp_request, solve_grasp, validate_grasp
    from scripts.v04_grasp_benchmark import fixture

    hand = O6Grasp()
    scene = fixture("box")
    rig = ArmGraspScene(scene, hand)
    assert rig.model.nu == 13
    candidates = DexterousGraspPlanner().plan(scene, budget=72, seed=0)
    candidate = next(c for c in candidates if c.index == 2 and not c.failures)
    initial = P4_IK_SEED + STARTS["start_1"]
    controls = (.11, 1.19, .38, .40, .32, .28)
    request = grasp_request(rig, "box", initial, controls)
    plan, outcome = solve_grasp(rig, candidate, request, preload=.025)
    validate_grasp(rig, request, outcome, plan)
    with pytest.raises(ValueError, match="snapshot changed"):
        validate_grasp(rig, request.model_copy(update={"arm_rad": (initial + .01).tolist()}), outcome, plan)
    result, trace = rig.run(plan, grasp_settle_s=.22)
    assert result.success
    np.testing.assert_array_equal(trace["qpos"][0, :7], initial)
    assert len(trace["ctrl"][0]) == 13
    wrong_pose = plan["palm_target"].copy()
    wrong_pose[0, 3] += .025
    wrong, same_motion = rig.run({**plan, "palm_target": wrong_pose}, grasp_settle_s=.22)
    assert "ArmPalmTracking" in wrong.failures
    np.testing.assert_array_equal(same_motion["ctrl"], trace["ctrl"])


def test_multidirectional_pose_targets_keep_lift_vertical():
    from dexdemo.simulation.arm_grasp import phase_palm_target

    pose = np.eye(4)
    pose[:3, 3] = [.2, .1, .15]
    axis = np.array([.6, 0., .8])
    np.testing.assert_allclose(phase_palm_target(pose, .1, axis)[:3, 3], [.26, .1, .23])
    np.testing.assert_allclose(phase_palm_target(pose, .1)[:3, 3], [.2, .1, .25])
    with pytest.raises(ValueError, match="approach axis"):
        phase_palm_target(pose, .1, [1., 0., 1.])


def test_closure_sweep_finds_interior_and_rejects_uncertain():
    from dexdemo.simulation.arm_grasp import certify_sweep

    # Lipschitz distance with a small interior collision away from the endpoints.
    assert not certify_sweep(lambda t: np.array([abs(t - .273) - .004]), np.array([1.]))
    assert certify_sweep(lambda t: np.array([abs(t - .273) + .004]), np.array([1.]))
    assert not certify_sweep(lambda t: np.array([0.]), np.array([1.]), max_depth=2)


def test_staged_closure_has_independent_channels_and_exact_endpoints():
    from dexdemo.planning.arm_grasp import FingerClosure

    opening = [.1] * 6
    grip = [.5] * 6
    key = [.1, .1, .4, .4, .4, .4]
    closure = FingerClosure([0., .5, 1.], [opening, key, grip])
    np.testing.assert_allclose(closure.at(-1.), opening)
    np.testing.assert_allclose(closure.at(.5), key)
    np.testing.assert_allclose(closure.at(2.), grip)
    np.testing.assert_allclose(closure.at(.25), [.1, .1, .25, .25, .25, .25])
    with pytest.raises(ValueError, match="fixed palm and arm"):
        FingerClosure([0., 1.], [opening, grip], arm_positions=[[0.] * 7] * 2)
    with pytest.raises(ValueError, match="closure times"):
        FingerClosure([0., 0., 1.], [opening, key, grip])


def test_guided_proposal_responds_to_continuous_ik_residual():
    from dexdemo.planning.dexterous_grasp import DexterousGraspPlanner
    from scripts.v04_grasp_benchmark import fixture

    scene = fixture("box")
    planner = DexterousGraspPlanner()
    prior = planner.plan(scene, budget=1)
    results = []
    for residual in ([.008, 0., 0., 0., 0., 0.], [-.008, 0., 0., 0., 0., 0.]):
        sequence = planner.proposals(scene, budget=2, seed=0, strategy="guided", priors=prior)
        parent, _, _ = next(sequence)
        _, _, metadata = sequence.send({"stage": "ik", "ik_residual_m_rad": residual})
        assert metadata["parent"] == parent.index
        results.append(metadata["delta_position_m"])
        with pytest.raises(StopIteration):
            next(sequence)
    np.testing.assert_allclose(np.subtract(*results), [-.016, 0., 0.])
