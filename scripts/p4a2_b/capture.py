"""Capture unmodified inputs of the first four QP calls, then stop planning."""
import os
import runpy
from pathlib import Path
import numpy as np
import warp
from curobo.wrap.reacher.grasp_solver import GraspSolver  # initialize upstream imports
from curobo.opt.qp.reluqp import _RELUQP

if warp.__version__ != '1.11.0':
    raise RuntimeError(warp.__version__)
original = _RELUQP.solve
count = 0


def capture(self, H, A, l, u):
    global count
    count += 1
    path = Path(os.environ['OUT']) / f'qp{count}.npz'
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in
                                 zip(('H', 'A', 'l', 'u'), (H, A, l, u))})
    result = original(self, H, A, l, u)
    print(path.name, 'nonfinite rows', int((~result.isfinite().all(1)).sum()), flush=True)
    if count == 4:
        raise SystemExit(0)
    return result


_RELUQP.solve = capture
runpy.run_path('example_grasp/plan_batch_env.py', run_name='__main__')
