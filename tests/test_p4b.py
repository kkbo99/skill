import unittest
import numpy as np
from scripts.p4b.validate import finite_mask, SHAPES


class TestP4B(unittest.TestCase):
    def test_all_fields(self):
        data = {k: np.zeros((1, 20, *shape)) for k, shape in SHAPES.items()}
        for i, key in enumerate(data):
            data[key][0, i].flat[-1] = [np.nan, np.inf, -np.inf][i % 3]
        self.assertEqual(np.flatnonzero(~finite_mask(data)).tolist(), list(range(6)))
        data['robot_pose'] = data['robot_pose'][:, :19]
        with self.assertRaises(ValueError):
            finite_mask(data)

    def test_evidence_partition_and_gates(self):
        from pathlib import Path
        import json
        root = Path(__file__).resolve().parents[1] / 'docs/evidence/p4r/b'
        reports = sorted(root.glob('*.json'))
        if not reports:
            self.skipTest("P4-B archived reports missing")
        for path in reports:
            report = json.loads(path.read_text())
            self.assertEqual(len(report['results']), 4)
            for scale in report['results'].values():
                rejected = set(scale['rejected'])
                checked = set(map(int, scale['checks']))
                self.assertEqual(checked, set(range(20)) - rejected)
                self.assertEqual(len(checked), scale['finite'])
                for row in scale['checks'].values():
                    self.assertEqual(row['passed'], all(row.get(k, False)
                        for k in ('collision_ok', 'limits_ok', 'gravity_hold')))
                self.assertEqual(scale['passed'], sum(r['passed'] for r in scale['checks'].values()))
