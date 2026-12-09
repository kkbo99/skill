from dataclasses import replace

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")

from dexdemo.simulation.grasp_scene import GraspModel
from dexdemo.simulation.o6_grasp import O6Grasp
from scripts.v04_grasp_benchmark import fixture


@pytest.mark.parametrize(("hand_mu", "table_mu"), [(1.6, .3), (.4, 1.), (1.6, 1.)])
def test_independent_pair_friction(hand_mu, table_mu):
    scene = replace(fixture("box"), friction=hand_mu, support_friction=table_mu,
                    independent_friction=True)
    rig = GraspModel(scene, O6Grasp(), (0., 0., .3), (0., 0., 0., 1.))
    model, data = rig.model, rig.data
    realized = {}
    for a, b, mu, dim in zip(model.pair_geom1, model.pair_geom2, model.pair_friction, model.pair_dim):
        if a in rig.object_geoms:
            a, b = b, a
        assert b in rig.object_geoms
        if a in rig.hand_geoms:
            expected, expected_dim = hand_mu, 4
            realized["hand"] = True
        else:
            assert a in rig.support_geoms
            expected, expected_dim = table_mu, 3
            realized["table"] = True
        np.testing.assert_allclose(mu, [expected, expected, .005, .0001, .0001])
        assert dim == expected_dim
    assert set(realized) == {"hand", "table"}
    for _ in range(10):
        mj.mj_step(model, data)
    support = [c for c in data.contact if any(g in rig.object_geoms for g in c.geom)
               and any(g in rig.support_geoms for g in c.geom)]
    assert support
    assert all(c.dim == 3 and np.allclose(c.friction[:2], table_mu) for c in support)
