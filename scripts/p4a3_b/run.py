"""Fresh upstream and overlay solves. Invoke from BODex directory."""
import sys
import runpy
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import warp
from curobo.wrap.reacher.grasp_solver import GraspSolver
from curobo.rollout.cost.grasp_energy.qp import QPEnergy
from curobo.opt.qp.reluqp import _RELUQP
from curobo.types.base import TensorDeviceType
from fix import overlay

out, frozen = map(Path, sys.argv[1:3])
if warp.__version__ != '1.11.0':
    raise RuntimeError(warp.__version__)
torch.backends.cuda.matmul.allow_tf32 = True
print(warp.__version__, torch.__version__, torch.cuda.get_device_name(), flush=True)
cfg = SimpleNamespace(num_friction_approx=8, miu_coef=[.1, 0], k_lower=.2,
    pressure_constraints=[([0, 1, 2, 3, 4], 1.), ([0, 1, 2], .4), ([4], .5)],
    tensor_args=TensorDeviceType())
for mode in ('original', 'fixed'):
    if mode == 'fixed':
        overlay(Path('src/curobo'), out)
    A, l, u = QPEnergy._init_LCQP_lu(cfg, 120, 5)
    print(mode, 'inverted', int((l > u).sum()), flush=True)
    for i in range(1, 5):
        path = frozen / f'qp{i}.npz'
        with np.load(path, allow_pickle=False) as d:
            H = torch.from_numpy(d['H']).cuda()
            for k, t in zip(('A','l','u'), (A, l, u)):
                actual = t.cpu().numpy()
                expected = d[k].copy()
                if mode == 'fixed' and k in ('l', 'u'):
                    expected[:, 45] = -np.inf if k == 'l' else -.2
                np.testing.assert_array_equal(actual, expected)
        x = _RELUQP(120, 16, 49).solve(H, A, l, u)
        print(mode, i, hashlib.sha256(path.read_bytes()).hexdigest(),
              'finite', int(x.isfinite().all(1).sum()), flush=True)
        np.savez_compressed(out / f'{mode}{i}.npz', x=x.cpu().numpy(), l=l.cpu().numpy(), u=u.cpu().numpy())
sys.argv = ['plan_batch_env.py', '-c', 'sim_shadow/fc.yml', '-w', '1', '-f', str(out)]
runpy.run_path('example_grasp/plan_batch_env.py', run_name='__main__')
