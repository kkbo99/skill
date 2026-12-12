"""Gesture search: fingertip placement, digit count, and the negative control of the lid push."""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("DEXDEMO_WORKER_C_ROOT"), reason="needs the C1 scene")


def test_solved_fingertips_lie_on_their_surface_points():
    from scripts import hand_grasp_gestures as g

    g.setup("bowl_1")
    rng = np.random.default_rng(0)
    for _ in range(200):
        target = g.contacts(rng)
        found = g.reach(target, rng) if target else None
        if found:
            break
    g.place(found[0])
    for f, (point, normal) in target.items():
        assert np.linalg.norm(g.touch(f, normal) - point) < 0.0055


def test_gesture_names_the_digits_that_carry_the_bowl():
    from scripts import hand_grasp_gestures as g
    from scripts import hand_grasp_search as hs

    g.setup("bowl_1")
    rng = np.random.default_rng(0)
    for _ in range(600):
        options = g.proposal(rng)
        good = [c for c in options if g.clear_depth(c) == 0][:1]
        if good and hs.rollout(good[0]) >= 6:
            break
    else:
        pytest.fail("no held bowl grasp")
    digits, _, _ = g.W["key"]
    assert 0 in digits and len(digits) >= 2
    assert hs.rollout(dict(good[0], goal=good[0]["opening"])) < 1
    assert g.W["key"] is None or len(g.W["key"][0]) < 2


def test_lid_opens_only_when_pressed_and_replays():
    from scripts import hand_lid_search as lid

    rig = lid.Rig("dry_waste_bin")
    assert np.all(rig.m.actuator_forcerange[rig.drives] == [-4.0, 4.0])
    pairs = {frozenset(map(int, p)): f for p, f in
             zip(np.c_[rig.m.pair_geom1, rig.m.pair_geom2], rig.m.pair_friction[:, 0])}
    assert {pairs[frozenset((g, rig.panel))] for g in rig.hand_geoms} == {0.8}
    rng = np.random.default_rng(0)
    for _ in range(400):
        c = lid.sample(rng, rig)
        if c is not None and (r := lid.simulate(rig, c, record=True))["success"]:
            break
    else:
        pytest.fail("no lid gesture")
    again = lid.simulate(lid.Rig("dry_waste_bin"), c, record=True, controls=r["way"])
    assert np.array_equal(again["states"], r["states"])
    apart = lid.simulate(rig, c, away=0.03)
    assert apart["opened"] < 0.01 and not apart["success"]


def test_soft_objects_keep_the_frozen_friction():
    from scripts import hand_soft_search as soft

    rig = soft.Rig("banana_peel_1")
    m = rig.m
    assert {round(float(m.geom_friction[g, 0]), 6) for g in rig.hand_geoms | set(rig.item)} == {0.8}
    assert m.geom_friction[rig.table, 0] == 1.0
    assert rig.low > 0
