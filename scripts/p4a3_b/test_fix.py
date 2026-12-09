import unittest
from pathlib import Path
import numpy as np
from fix import repair, feasible

ROOT = Path(__file__).resolve().parents[2]


class TestRepair(unittest.TestCase):
    def test_source(self):
        base = ROOT / 'third_party/BODex/src/curobo'
        if not base.is_dir():
            self.skipTest("pinned BODex checkout missing")
        energy, solver = repair(base)
        self.assertNotIn('h_matrix[:, A_end2] = -self.k_lower - 0.01', energy)
        self.assertIn('out=y.unsqueeze(-1)', solver)
        self.assertNotIn('out=input.unsqueeze(-1)', solver)

    def test_infeasible_and_nonfinite(self):
        fixture = ROOT / 'docs/evidence/p4a2_b/qp1.npz'
        if not fixture.is_file():
            self.skipTest("P4-A2 archived QP trace missing")
        with np.load(fixture) as d:
            a, low, high = (d[key][0].astype(float) for key in ('A', 'l', 'u'))
        x = np.zeros(16)
        x[:15:3] = .6
        x[-1] = .3
        self.assertFalse(feasible(a, low, high, x))
        low[45], high[45] = -np.inf, -.2
        self.assertTrue(feasible(a, low, high, x))
        x[-1] = .199
        self.assertFalse(feasible(a, low, high, x))
        x[-1] = np.nan
        self.assertFalse(feasible(a, low, high, x))

    def test_archived_solutions(self):
        import json
        root = ROOT / 'docs/evidence'
        audit = root / 'p4a3_b/audit.json'
        if not audit.is_file():
            self.skipTest("P4-A3 archived QP audit missing")
        report = json.loads(audit.read_text())
        for i, batch in enumerate(report['batches'], 1):
            with np.load(root / f'p4a2_b/qp{i}.npz') as d:
                a, low, high = (d[k].astype(float) for k in ('A', 'l', 'u'))
            for name in ('original', 'fixed', 'tight', 'cpu'):
                if name == 'fixed':
                    low[:, 45], high[:, 45] = -np.inf, np.float32(-.2)
                with np.load(root / f'p4a3_b/{name}{i}.npz') as r:
                    self.assertEqual(r['x'].shape, (120, 16))
                    rejected = [j for j, row in enumerate(zip(a, low, high, r['x']))
                                if not feasible(*row)]
                    key = 'independent' if name == 'cpu' else name
                    self.assertEqual(rejected, batch[key]['rejected'])
                    if name == 'cpu':
                        self.assertFalse(rejected)
                        self.assertTrue((r['status'] == 0).all())
