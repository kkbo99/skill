import os
from pathlib import Path

import numpy as np
import pytest

mj = pytest.importorskip("mujoco")


@pytest.fixture(scope="module")
def rig():
    if not (Path(os.environ.get("DEXDEMO_WORKER_C_ROOT", "")) / "generated/scene.xml").exists():
        pytest.skip("original C1 scene required")
    from dexdemo.planning.wa37_pickplace import CompetitionRig, dish_asset
    from dexdemo.simulation.o6_grasp import O6Grasp

    return CompetitionRig(dish_asset("cup_1", "wall"), "storage_box_blue", O6Grasp())


def test_scoped_pair_masks(rig):
    m = rig.model
    palm = m.geom("self_right_hand_base_link_9_0").id
    thumb = m.geom("self_right_thumb_metacarpals_5_0").id
    patches = np.flatnonzero(m.geom_contype == 256)
    assert len(patches) > 1

    def active(a, b):
        return bool((m.geom_contype[a] & m.geom_conaffinity[b]) |
                    (m.geom_contype[b] & m.geom_conaffinity[a]))

    for g in range(m.ngeom):
        if g in patches or g in (palm, thumb):
            continue
        expected = bool((m.geom_contype[g] | m.geom_conaffinity[g]) & 32)
        assert active(palm, g) == active(thumb, g) == expected
        assert all(not active(p, g) for p in patches)
    for attr in ("geom_condim", "geom_friction", "geom_solref", "geom_solimp"):
        values = getattr(m, attr)
        assert np.all(values[patches] == values[palm])
    assert not active(palm, thumb)
    assert all(active(p, thumb) for p in patches)


def test_original_finger_collision_still_rejects_and_safe_sweep_recovers(rig):
    d = mj.MjData(rig.model)
    home = rig.data.ctrl[rig.drives]
    for opening, expected in [
        ([.4764584, 1.3551038, .9258859, .807055, .410405, .325121], True),
        ([.4633086, 1.302121, 1.541722, 1.567879, 1.558784, .920614], False),
    ]:
        mj.mj_resetDataKeyframe(rig.model, d, rig.home)
        diag = {}
        assert rig.closure_clear(d, home, np.array(opening), query_budget=[1024],
                                 diagnostics=diag) == expected
        if not expected:
            assert all("distal" in name for name in diag["closure_nearest_pair"])
            assert diag["closure_distance_m"] < -.001
