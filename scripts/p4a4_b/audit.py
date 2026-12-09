"""Recompute all gate decisions, matching original poses and archived 3 s traces."""
import json
import sys
from pathlib import Path
import numpy as np
from refine import bounded_poses

root = Path(sys.argv[1])
report = json.loads((root / 'results.json').read_text())
assert len(report['batches']) == 4
for b in report['batches']:
    raw = np.load(root / (b['scale'] + '.npz'), allow_pickle=False)['poses']
    assert len(b['rows']) == 20 and not b['rejected']
    short, long = [], []
    for r in b['rows']:
        assert not r['baseline']['passed']
        assert len(r['trials']) == 16
        for n, t in enumerate(r['trials']):
            assert t['alpha'] == n*.02
            p = t['poses']
            ok = all(s['self_m'] <= .001 and s['object_m'] <= .002 and s['limit_rad'] <= 1e-5 for s in p)
            assert t['passed'] == (ok and t['gravity_hold'])
            if not t['passed']:
                continue
            short.append(r['index'])
            with np.load(root / (t['trajectory']+'.npz'), allow_pickle=False) as f:
                np.testing.assert_allclose(f['poses'], bounded_poses(raw[r['index']], t['alpha']), rtol=0, atol=0)
                a = f['trajectory']
            assert a.shape == (3001,10) and np.isfinite(a).all()
            np.testing.assert_allclose(a[:,0], np.arange(3001)*.001, atol=1e-10)
            drift = np.linalg.norm(a[:,1:4], axis=1)
            assert abs(t['peak_translation_m'] - max(drift[:501])) < 1e-10
            assert a[500,9] > 0 and len(p[1]['links']) >= 2 and max(drift[:501]) <= .01
            accept = max(drift) <= .005 and max(a[:,8]) <= .002 and min(a[:,9]) > 0
            assert t['extended'] == bool(accept)
            if accept:
                long.append(r['index'])
    print(b['scale'], 'short', len(short), sorted(set(short)), 'extended', len(long), sorted(set(long)))
