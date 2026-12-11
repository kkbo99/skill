import hashlib
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from dexdemo.simulation.wa37_c1_scene import competition_model
from dexdemo.simulation.wa37_cleaning import CleaningScene, wipe


@pytest.fixture
def world():
    root = os.environ.get("DEXDEMO_WORKER_C_ROOT")
    if not root:
        pytest.skip("requires controlled Worker C scene")
    source = Path(root) / "generated/scene.xml"
    m = competition_model(source, hashlib.sha256(source.read_bytes()).hexdigest())
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    mj.mj_forward(m, d)
    return m, d, CleaningScene(m)


def test_empty_hand_rejection_preserves_every_coordinate(world, tmp_path):
    m, d, rig = world
    state = d.qpos.copy()
    result = wipe(m, d, tmp_path)
    assert result["reason_code"] == "NoVerifiedClothGrasp"
    assert len(d.flexvert_xpos[rig.vertices]) == 88
    assert len(rig.debris) == 120 and not rig.collected(d).any()
    np.testing.assert_array_equal(d.qpos, state)
    assert d.time == 0


def test_full_particle_interior_and_rest_are_independent(world):
    m, d, rig = world
    # Synthetic oracle fixture for the containment predicate only.
    g = rig.debris[0]
    j = m.body(m.geom_bodyid[g]).jntadr[0]
    q = m.jnt_qposadr[j]
    v = m.jnt_dofadr[j]
    offset = d.site_xpos[rig.mouth] - d.geom_xpos[g]
    d.qpos[q:q+3] += offset
    d.qvel[v] = 0.1
    mj.mj_forward(m, d)
    assert sum(rig.collected(d)) == 1 and not rig.debris_at_rest(d)
    d.qvel[v] = 0
    d.qpos[q] += m.site_size[rig.mouth, 0]
    mj.mj_forward(m, d)
    assert not rig.collected(d)[0] and rig.debris_at_rest(d)
