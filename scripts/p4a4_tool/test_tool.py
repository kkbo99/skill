"""Offline regressions for feedback gates and saved positive/negative controls."""
from pathlib import Path

import numpy as np
import pytest

mj=pytest.importorskip('mujoco')
from dexdemo.simulation.o6 import ROOT

if not (ROOT / "o6_right.xml").is_file():
    pytest.skip("O6 assets missing", allow_module_level=True)

if not Path("docs/evidence/p4a3_tool/results.json").is_file():
    pytest.skip("P4-A3 archived tool results missing", allow_module_level=True)

from .controller import Controller, candidate, model, init
from .record import setup, CASES, OUT
from .check import evaluate


def test_no_hidden_attachment_or_unloaded_gravity():
    m,_=setup(CASES['tip_only'])
    assert m.neq==5 and all(m.eq_type==mj.mjtEq.mjEQ_JOINT)
    assert m.nu==7 and m.nq==28
    for joint in ('tool_free','cell_free'):
        assert m.joint(joint).type[0]==mj.mjtJoint.mjJNT_FREE
    assert not np.any(m.body_gravcomp[14:])
    np.testing.assert_allclose(m.opt.gravity,[0,0,-9.81])


def test_no_pinch_no_carry():
    if not (OUT / "search.json").is_file():
        pytest.skip("P4-A4 archived tool search missing")
    m=model()
    x=candidate()
    d=init(m,x)
    c=Controller(m,x,'cell')
    c.go('loaded',0)
    obs=dict(links=3,thumb=True,grip=1.,tips=[.2,0])
    for i in range(1,351):
        c.step(i,obs,d)
    assert c.reason=='no_bilateral_pinch' and c.state=='abort'


def test_missing_grip_blocks_lift_in_dynamics():
    if not (OUT / "search.json").is_file():
        pytest.skip("P4-A4 archived tool search missing")
    _,seq=setup(CASES['open'])
    for _,_,ctrl,obs in seq:
        assert ctrl.state!='lift'
    assert ctrl.reason=='no_grip'


def test_five_actual_cycles():
    if not all((OUT / f"{name}.npz").is_file() for name in ("cycles", "original")):
        pytest.skip("P4-A4 archived cycle traces missing")
    r=evaluate('cycles')
    assert len(r['cycles'])==5 and r['loaded_range_mm']<.1
    assert r['max_slip_mm']<evaluate('original')['max_slip_mm']


def test_contact_controls():
    controls = ("tip_only", "tip_open_loop", "cell", "drop")
    if not all((OUT / f"{name}.npz").is_file() for name in controls):
        pytest.skip("P4-A4 archived contact controls missing")
    assert evaluate('tip_only')['bilateral_last_second']
    assert not evaluate('tip_open_loop')['bilateral_last_second']
    assert evaluate('cell')['off_tip']==['right_pad']
    assert evaluate('drop')['end_rise_mm']<0


@pytest.mark.parametrize('name',['cycles','tip_only'])
def test_reintegrate_full_episode(name):
    if not (OUT / "search.json").is_file():
        pytest.skip("P4-A4 archived tool search missing")
    if not (OUT / f"{name}.npz").is_file():
        pytest.skip("P4-A4 archived dynamics trace missing")
    _,seq=setup(CASES[name])
    with np.load(OUT/f'{name}.npz') as data:
        ref=data['qpos']
    for i,d,ctrl,obs in seq:
        np.testing.assert_allclose(d.qpos,ref[i],rtol=0,atol=1e-10)
    assert i==len(ref)-1 and not ctrl.reason
