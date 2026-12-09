import pytest
import numpy as np

pytest.importorskip("mujoco")
from dexdemo.simulation.o6 import ROOT
from dexdemo.simulation.o6_grasp import O6Grasp

@pytest.fixture
def hand():
    if not (ROOT / "o6_right.xml").exists():
        pytest.skip("fetch O6 assets")
    return O6Grasp()

def test_reduction(hand):
    q = hand.expand(hand.bounds[:,1])
    assert q.shape == (11,)
    assert np.allclose(q[hand.drivers], hand.bounds[:,1])
    assert np.allclose(q[hand.passive], q[hand.parents]*hand.ratios)
    assert np.all(q <= hand.m.jnt_range[:11,1])
    for bad in ([np.nan]*6, [1]*11, [-1]*6):
        with pytest.raises(ValueError):
            hand.expand(bad)

def test_free_object(hand):
    assert hand.m.neq == 5 and hand.m.nq == 18
    assert not hand.m.body_gravcomp[hand.m.body("sample").id]
    assert hand.m.nu == 6
    assert hand.d.qpos[-5] > 0


def test_contact_search_and_negative_control(hand):
    import mujoco as mj
    x = hand.optimize([.04,1.26,1.,1.,1.,1.,.04,0,.082])
    assert hand.distances(x).min() > 0 and hand.d.ncon == 0
    frames = list(hand.rollout(x,.006,480))
    assert len({c["link"] for c in frames[-1]["contacts"]}) >= 2
    assert max(f["coupling"] for f in frames) < .02
    assert all(c["normal_N"] > 0 for f in frames for c in f["contacts"])
    assert np.linalg.norm(frames[-1]["qpos"][11:14] - x[6:]) < .01
    # Identical free body well outside hand reach drops under gravity.
    mj.mj_resetData(hand.m,hand.d)
    hand.d.qpos[11] = .4
    z = hand.d.qpos[13]
    mj.mj_step(hand.m,hand.d,nstep=96)
    assert z-hand.d.qpos[13] > .18 and not hand.contacts()
    x[6:] = [0,0,.07]
    with pytest.raises(ValueError,match="initial collision"):
        next(hand.rollout(x,.006))


def test_gate_rejects_drift_and_nonfinite():
    from scripts.p4a.search import held
    m = dict(max_shift_m=.005,last_drift_m=.0001,min_links=3,max_rotation_rad=.12,
             peak_coupling_rad=.006,self_contact=False,max_depth_m=.0005)
    assert held(m)
    for k,v in (("max_shift_m",np.nan),("last_drift_m",.002),("min_links",1),
                ("self_contact",True),("max_depth_m",.005)):
        assert not held({**m,k:v})
