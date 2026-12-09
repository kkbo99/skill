"""Independent CPU FP64 constraint audit and constrained QP re-solve."""
from pathlib import Path
import json
import hashlib
import numpy as np
import scipy
from scipy.optimize import minimize, LinearConstraint
from fix import feasible

root = Path(__file__).resolve().parents[2] / 'docs/evidence'
out = root / 'p4a3_b'


def audit(A, l, u, x):
    valid = np.array([feasible(*row) for row in zip(A, l, u, x)])
    finite = np.isfinite(x).all(1)
    ax = np.einsum('bij,bj->bi', A[finite], x[finite])
    v = np.maximum(l[finite]-ax, ax-u[finite]).max(1).clip(min=0)
    return dict(finite=int(finite.sum()), feasible=int(valid.sum()),
                worst=float(v.max()), median=float(np.median(v)),
                rejected=np.flatnonzero(~valid).tolist())


def solve(H, A, l, u):
    # Deliberately independent of GPU output. No bound clipping or replacement.
    start = np.zeros(16)
    start[:15:3] = .6
    start[-1] = .3
    assert feasible(A, l, u, start)
    H = (H + H.T) * .5
    res = minimize(lambda x: .5 * x @ H @ x, start, jac=lambda x: H @ x,
                   constraints=LinearConstraint(A, l, u), method='SLSQP',
                   options={'ftol': 1e-10, 'maxiter': 500})
    return res.x, res.status


def main():
    report = dict(tolerance=1e-6, scipy=scipy.__version__, batches=[])
    for i in range(1, 5):
        path = root / 'p4a2_b' / f'qp{i}.npz'
        with np.load(path, allow_pickle=False) as d:
            H, A, l, u = (d[k].astype(float) for k in ('H','A','l','u'))
        rec = dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for mode in ('original', 'fixed'):
            if mode == 'fixed':
                l[:, 45], u[:, 45] = -np.inf, np.float32(-.2)
            with np.load(out / f'{mode}{i}.npz', allow_pickle=False) as g:
                np.testing.assert_array_equal(g['l'], l)
                np.testing.assert_array_equal(g['u'], u)
                rec[mode] = audit(A, l, u, g['x'].astype(float))
        with np.load(out / f'tight{i}.npz', allow_pickle=False) as g:
            rec['tight'] = audit(A, l, u, g['x'].astype(float))
            print('tight', rec['tight']['feasible'], rec['tight']['worst'])
        xs, status = zip(*(solve(*row) for row in zip(H, A, l, u)))
        xs = np.array(xs)
        rec['independent'] = audit(A, l, u, xs)
        rec['solver_failures'] = np.flatnonzero(status).tolist()
        np.savez_compressed(out / f'cpu{i}.npz', x=xs, status=status)
        print(i, rec['fixed']['feasible'], rec['independent']['feasible'],
              rec['independent']['worst'], rec['solver_failures'], flush=True)
        report['batches'].append(rec)
    (out / 'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
