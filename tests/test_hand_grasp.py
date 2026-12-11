"""Frozen friction and physical negative control behind the hand-only grasp search."""
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("DEXDEMO_WORKER_C_ROOT"), reason="needs the C1 scene")


def test_frozen_friction_is_realized():
    from scripts.hand_grasp_search import W, setup

    setup("cup_1")
    rig = W["rig"]
    m = rig.model
    hand, obj = set(rig.hand_geoms), set(rig.object_geoms)
    seen = {"hand": set(), "table": set()}
    for i in range(m.npair):
        pair = {int(m.pair_geom1[i]), int(m.pair_geom2[i])}
        if pair & obj:
            seen["hand" if pair & hand else "table"].add(float(m.pair_friction[i, 0]))
    assert seen == {"hand": {0.8}, "table": {1.0}}
    assert np.all(m.actuator_forcerange[rig.drives] == [-4.0, 4.0])


def test_closed_grasp_holds_and_open_hand_does_not():
    from scripts.hand_grasp_search import rollout, sample, setup

    setup("cup_1")
    rng = np.random.default_rng(0)
    best = None
    for _ in range(400):
        c = sample(rng)
        if c is not None and rollout(c) >= 6:
            best = c
            break
    assert best is not None
    assert rollout(dict(best, goal=best["opening"])) < 1
