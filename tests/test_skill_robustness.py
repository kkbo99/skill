import numpy as np

from scripts.skill_robustness import draw, summary, wrong


def test_error_has_the_stated_size_and_is_paired_across_levels():
    starts, error = draw(3)
    again = draw(3)
    np.testing.assert_array_equal(error, again[1])
    np.testing.assert_array_equal(starts[0][0], again[0][0][0])
    pose = np.eye(4)
    np.testing.assert_allclose(wrong(pose, error, 0), pose)
    off = wrong(pose, error, 5)
    assert np.isclose(np.linalg.norm(off[:3, 3]), .005)
    assert np.isclose(np.degrees(np.arccos((np.trace(off[:3, :3]) - 1) / 2)), 5)


def test_summary_counts_failures_too():
    good = dict(instance="cup_1", level=0, stored=True, failed=None, steps=[dict(skill="PickObject", ok=True)])
    bad = dict(good, stored=False, steps=[], failed=dict(skill="CheckReach", reason="Unreachable"))
    assert summary([good, bad])["cup_1 0"] == dict(
        trials=2, picked=1, stored=1, failures={"CheckReach: Unreachable": 1})
