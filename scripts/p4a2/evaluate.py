"""Recompute all gates from recorded, full-rate MuJoCo arrays."""
import argparse
import json
import numpy as np

HZ = 480
LIFT = 720
HOLD = 1056
END = 2496
OPEN = 2520


def evaluate(a):
    t = a['time']
    if t.shape != (2881,) or not np.allclose(t,np.arange(2881)/HZ,rtol=0,atol=1e-9):
        raise ValueError('missing or misaligned integration steps')
    for key in a:
        if a[key].dtype.kind == 'f' and not np.isfinite(a[key]).all():
            raise ValueError(f'nonfinite {key}')
    hold = slice(HOLD,END+1)
    carry = slice(LIFT,OPEN+1)
    height = a['height']
    slip = np.linalg.norm(a['relative']-a['relative'][LIFT],axis=1)
    hand = a['hand_force'] > 1e-5
    support = a['support_force'] > 1e-5
    last = slice(-48,None)
    gates = dict(
        separated=bool(a['initial_gap'] > .02 and not hand[:49].any()),
        supported=bool(support[48:240].all()),
        approach=bool(a['palm'][0,2]-a['palm'][408,2] > .08 and not hand[:408].any()),
        closed=bool(hand[LIFT] and a['links'][LIFT]>=2 and support[408]),
        lift=bool(a['palm'][HOLD,2]-a['palm'][LIFT,2] >= .02),
        clearance=bool(height[hold].min() >= .02),
        duration=bool(t[END]-t[HOLD] >= 3.-1e-9),
        load=bool(hand[hold].all() and not support[hold].any()),
        slip=bool(slip[carry].max() <= .005),
        release=bool(not hand[last].any() and height[last].max() < .005 and support[last].any()
                     and height[OPEN]-height[-1] >= .02),
        contact_quality=bool(a['depth'][:OPEN+1].max() <= .002 and not a['forbidden'].any()),
        coupling=bool(a["coupling"][:OPEN+1].max() <= .020),
        stable=bool(not a['warnings'].any()))
    return dict(success=all(gates.values()),failed=[k for k,v in gates.items() if not v],
                gap_mm=float(a['initial_gap']*1000), min_height_mm=float(height[hold].min()*1000),
                peak_slip_mm=float(slip[carry].max()*1000),
                hold_slip_mm=float(np.linalg.norm(a['relative'][hold]-a['relative'][HOLD],axis=1).max()*1000),
                min_hold_force_N=float(a['hand_force'][hold].min()),
                max_depth_mm=float(a['depth'][:OPEN+1].max()*1000),
                max_coupling_rad=float(a['coupling'][:OPEN+1].max()),
                release_height_mm=float(height[-1]*1000))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('trace')
    with np.load(p.parse_args().trace,allow_pickle=False) as data:
        print(json.dumps(evaluate(data),indent=2))
