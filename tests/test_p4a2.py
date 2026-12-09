"""The gate must fail even for a stationary object held close to the hand."""
from pathlib import Path
import numpy as np
import pytest

pytest.importorskip('mujoco')
from scripts.p4a2.evaluate import evaluate, HOLD, END, LIFT
from scripts.p4a2.experiment import OUT


@pytest.fixture
def trace():
    path = OUT / 'normal.npz'
    if not path.is_file():
        pytest.skip("P4-A2 archived trace missing")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def test_continuous_gates(trace):
    assert evaluate(trace)['success']
    trace['height'][END] = .019999
    assert 'clearance' in evaluate(trace)['failed']
    trace['height'][END] = .020
    trace['relative'][HOLD] = trace['relative'][LIFT]+[.005001,0,0]
    assert 'slip' in evaluate(trace)['failed']
    trace['time'][HOLD] += .0002
    with pytest.raises(ValueError):
        evaluate(trace)


def test_static_hold_cannot_pass(trace):
    trace['palm'][:] = trace['palm'][0]
    trace['initial_gap'] = np.array(0.)
    trace['hand_force'][:] = 1.
    r = evaluate(trace)
    assert {'approach','separated','lift','release'} <= set(r['failed'])


@pytest.mark.parametrize('mode',['open','early'])
def test_negative_control(mode):
    path = OUT / f'{mode}.npz'
    if not path.is_file():
        pytest.skip("P4-A2 archived control trace missing")
    with np.load(path, allow_pickle=False) as data:
        assert 'load' in evaluate(data)['failed']
        assert data['palm'][HOLD,2]-data['palm'][LIFT,2] > .06
        if mode=='open':
            assert data['hand_force'].max()==0
        else:
            assert data['height'][HOLD] > .02 and data['height'][END] < .005
