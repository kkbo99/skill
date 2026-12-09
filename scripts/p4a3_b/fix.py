"""Isolated source overlay for the two diagnosed issues. Never overwrite upstream."""
from pathlib import Path
import importlib.util
import numpy as np

ENERGY = 'rollout/cost/grasp_energy/qp.py'
SOLVER = 'opt/qp/reluqp.py'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('source mismatch: ' + old)
    return source.replace(old, new)


def repair(base):
    energy = replace_once((base / ENERGY).read_text(),
        'h_matrix[:, A_end2] = -self.k_lower - 0.01\n        l_matrix[:, A_end2] = -self.k_lower + 0.01',
        'h_matrix[:, A_end2] = -self.k_lower  # lower side remains -inf')
    solver = replace_once((base / SOLVER).read_text(),
        '''    torch.bmm(W[rho_ind, help_ind], input.unsqueeze(-1), out=input.unsqueeze(-1))
    input[:, nx:nx+nc].clamp_(l, u)
    return input''',
        '''    y = torch.empty_like(input)
    torch.bmm(W[rho_ind, help_ind], input.unsqueeze(-1), out=y.unsqueeze(-1))
    y[:, nx:nx+nc].clamp_(l, u)
    return y''')
    return energy, solver


def overlay(base, out):
    import curobo.opt.qp.reluqp as solver
    import curobo.rollout.cost.grasp_energy.qp as energy
    modules = []
    for src, original in zip(repair(base), (energy, solver)):
        path = out / Path(original.__file__).name
        with path.open('x') as f:
            f.write(src)
        spec = importlib.util.spec_from_file_location(original.__name__ + '_p4a3', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    energy.QPEnergy._init_LCQP_lu = modules[0].QPEnergy._init_LCQP_lu
    solver._RELU = modules[1]._RELU


def feasible(a, low, high, x, tol=1e-6):
    ax = a.astype(np.float64) @ x.astype(np.float64)
    return bool(np.isfinite(x).all() and np.isfinite(ax).all() and (low <= high).all()
                and (ax >= low - tol).all() and (ax <= high + tol).all())
