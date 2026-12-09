"""Diagnostic tighter stopping criterion on the same isolated, patched solver."""
import sys
from pathlib import Path
import numpy as np
import torch
import warp
from curobo.wrap.reacher.grasp_solver import GraspSolver
from curobo.opt.qp.reluqp import _RELUQP
from fix import overlay

out, frozen = map(Path, sys.argv[1:3])
assert warp.__version__ == '1.11.0'
torch.backends.cuda.matmul.allow_tf32 = False
(out / 'tight').mkdir()
overlay(Path('src/curobo'), out / 'tight')
for i in range(1, 5):
    with np.load(frozen / f'qp{i}.npz') as d, np.load(out / f'fixed{i}.npz') as g:
        H, A, l, u = [torch.from_numpy(v).cuda() for v in (d['H'], d['A'], g['l'], g['u'])]
    solver = _RELUQP(120, 16, 49)
    solver.eps_abs = 1e-7
    solver.max_iter = 5000
    x = solver.solve(H, A, l, u)
    np.savez_compressed(out / f'tight{i}.npz', x=x.cpu().numpy())
    print(i, int(x.isfinite().all(1).sum()), flush=True)
