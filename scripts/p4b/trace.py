"""Run upstream in process with tensor boundary probes. No tensor mutation."""
import json
import runpy
from collections import Counter
from functools import wraps
import torch
import warp
from curobo.wrap.reacher.grasp_solver import GraspSolver
from curobo.opt.newton.lbfgs import LBFGSOpt
from curobo.rollout.cost.grasp_cost import GraspCost
from curobo.opt.qp.reluqp import BATCHED_RELUQP
from curobo.rollout.cost.grasp_energy.qp import QPEnergy

if warp.__version__ != '1.11.0':
    raise RuntimeError(warp.__version__)
print('WARP', warp.__version__, warp.__file__)
counts = Counter()
seen = set()


def probe(label, value):
    if isinstance(value, (tuple, list)):
        for i, item in enumerate(value):
            probe(f'{label}.{i}', item)
    elif torch.is_tensor(value) and value.is_floating_point() and label not in seen:
        counts[label] += 1
        bad = ~torch.isfinite(value.detach())
        if bad.any().item():
            seen.add(label)
            print('TRACE', json.dumps(dict(stage=label, call=counts[label],
                  shape=list(value.shape), first=bad.nonzero()[0].tolist(),
                  nan=int(value.isnan().sum()), inf=int(value.isinf().sum()))), flush=True)


def monitor(cls, name):
    original = getattr(cls, name)
    label = cls.__name__ + '.' + name

    @wraps(original)
    def traced(self, *args, **kwargs):
        if name == 'solve_batch_env':
            counts.clear()
            seen.clear()
            print('WORLD', flush=True)
        probe(label + '.in', args)
        for k, v in kwargs.items():
            probe(label + '.in.' + k, v)
        result = original(self, *args, **kwargs)
        probe(label + '.out', result)
        if name == 'solve_batch_env':
            probe('solution', result.solution)
            print('COUNTS', json.dumps(counts), flush=True)
        return result
    setattr(cls, name, traced)


for cls, names in [
    (GraspSolver, ['solve_batch_env']),
    (LBFGSOpt, ['_optimize', '_opt_step', '_compute_cost_gradient',
                '_get_step_direction', '_wolfe_line_search', '_greedy_line_search']),
    (GraspCost, ['forward', 'loss_w_ge', 'loss_wo_ge']),
    (QPEnergy, ['forward', 'construct_Q_matrix']),
    (BATCHED_RELUQP, ['solve']),
]:
    for name in names:
        monitor(cls, name)
# Probe until the first failing iterate in each world to limit device synchronizations.
import curobo.opt.qp.reluqp as qp
original_relu = qp._RELU


def relu(**kw):
    if 'iterate' in seen:
        return original_relu(**kw)
    counts['inner'] += 1
    x = kw['input']
    if counts['inner'] == 1:
        probe('weights', kw['W'])
    peak = x.abs().amax().item()
    y = original_relu(**kw)
    if not y.isfinite().all().item():
        seen.add('iterate')
        print('INNER', json.dumps(dict(solve=counts['BATCHED_RELUQP.solve.out']+1, cumulative_iteration=counts['inner'], previous_abs_max=peak,
              nan=int(y.isnan().sum()), inf=int(y.isinf().sum()))), flush=True)
    return y


qp._RELU = relu
runpy.run_path('example_grasp/plan_batch_env.py', run_name='__main__')
