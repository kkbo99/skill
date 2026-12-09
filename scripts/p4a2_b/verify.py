"""Offline integrity and outcome checks for the archived experiment."""
from pathlib import Path
import hashlib
import json
import numpy as np

root = Path(__file__).resolve().parents[2] / 'docs/evidence/p4a2_b'
for name in ('paired', 'controlled'):
    data = json.loads((root / f'{name}.json').read_text())
    assert len(data['inputs']) == 4
    for i, record in enumerate(data['inputs'], 1):
        path = root / f'qp{i}.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
        with np.load(path, allow_pickle=False) as d:
            assert np.isfinite(d['H']).all() and np.isfinite(d['A']).all()
            assert np.array_equal(np.argwhere(d['l'] > d['u']), np.c_[np.arange(120), np.full(120, 45)])
            assert np.allclose(d['l'][:, 45], -.19) and np.allclose(d['u'][:, 45], -.21)
    for key in ('trials', 'swapped'):
        for i, flags in enumerate(((True, True), (True, False), (False, True), (False, False))):
            rows = [r[key][i] for r in data['inputs']]
            assert all((r['tf32'], r['alias']) == flags for r in rows)
            assert all((r['first_nonfinite'] is not None) == flags[1] for r in rows)
            if not flags[1]:
                assert all(r['finite'] == r['residual_pass'] == 120 for r in rows)
            print(name, key, flags, sum(r['finite'] for r in rows), sum(r['residual_pass'] for r in rows))
