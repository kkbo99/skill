"""2x2x2 paired experiment on frozen inputs. No changes to installed modules on disk."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import torch
import warp
from curobo.wrap.reacher.grasp_solver import GraspSolver  # initialize upstream imports
import curobo.opt.qp.reluqp as qp

original = qp._RELU


@torch.jit.script
def separate(input, W, l, u, rho_ind, help_ind, nx: int, nc: int):
    y = torch.empty_like(input)
    torch.bmm(W[rho_ind, help_ind], input.unsqueeze(-1), out=y.unsqueeze(-1))
    y[:, nx:nx+nc].clamp_(l, u)
    return y


@torch.no_grad()
def trial(tensors, tf32, alias):
    H, A, l, u = tensors
    torch.backends.cuda.matmul.allow_tf32 = tf32
    solver = qp._RELUQP(H.shape[0], H.shape[1], A.shape[1])
    errors = []
    peaks = []
    first_overflow = None
    step = 0

    def observe(**kw):
        nonlocal first_overflow, step
        step += 1
        x = kw['input']
        # Compare against the identical scripted kernel writing over its input
        # vs. a bmm with disjoint storage on exactly the same state.
        reference = separate(**kw) if alias and step <= 25 else None
        y = original(**kw) if alias else separate(**kw)
        if reference is not None:
            errors.append(float((y - reference).abs().max()))
        if step in (1, 2, 5, 10, 25, 50, 100, 200):
            peak = float(y.abs().max())
            peaks.append([step, peak if np.isfinite(peak) else None])
        if first_overflow is None and not y.isfinite().all().item():
            first_overflow = step
        return y

    qp._RELU = observe
    try:
        result = solver.solve(H, A, l, u)
    finally:
        qp._RELU = original
    # Independent FP64 recomputation using the final internal z and lambda.
    x, z, lam = solver.output.double().split([solver.nx, solver.nc, solver.nc], dim=1)
    ax = (A.double() @ x.unsqueeze(-1)).squeeze(-1)
    dual = ((H.double() @ x.unsqueeze(-1)) +
            (A.double().mT @ lam.unsqueeze(-1))).squeeze(-1).abs().amax(1)
    primal = (ax - z).abs().amax(1)
    violation = torch.maximum(l.double() - ax, ax - u.double()).clamp_min(0).amax(1)
    ok = (primal < solver.eps_abs * solver.nc**.5) & (dual < solver.eps_abs * solver.nx**.5)
    finite = result.isfinite().all(1)
    def median(v):
        return float(v[finite].median()) if finite.any() and v[finite].isfinite().all() else None
    return dict(tf32=tf32, alias=alias, iterations=step, first_nonfinite=first_overflow,
                finite=int(finite.sum()), residual_pass=int((finite & ok).sum()),
                primal_median=median(primal), dual_median=median(dual), box_violation_median=median(violation),
                max_same_input_difference=max(errors, default=None), peak_by_iteration=peaks)


def main(root):
    if warp.__version__ != '1.11.0':
        raise RuntimeError(warp.__version__)
    report = dict(torch=torch.__version__, warp=warp.__version__, gpu=torch.cuda.get_device_name(),
                  source_sha256=hashlib.sha256(Path(qp.__file__).read_bytes()).hexdigest(), inputs=[])
    for i in range(1, 5):
        path = root / f'qp{i}.npz'
        with np.load(path, allow_pickle=False) as d:
            ts = [torch.from_numpy(d[k]).cuda() for k in ('H','A','l','u')]
        assert all(t.isfinite().all() for t in ts[:2])
        invalid = ts[2] > ts[3]
        assert invalid.nonzero()[:, 1].unique().tolist() == [45]
        swapped = ts[:2] + [torch.minimum(*ts[2:]), torch.maximum(*ts[2:])]
        trials = [trial(ts, tf32, alias) for tf32 in (True, False) for alias in (True, False)]
        alternative = [trial(swapped, tf32, alias) for tf32 in (True, False) for alias in (True, False)]
        report['inputs'].append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                     shapes=[list(t.shape) for t in ts], invalid_rows=int(invalid.any(1).sum()), trials=trials, swapped=alternative))
    print('REPORT', json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
