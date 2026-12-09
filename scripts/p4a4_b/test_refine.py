import unittest
import numpy as np
from scripts.p4a4_b.refine import bounded_poses


class TestRefine(unittest.TestCase):
    def test_retain_three_distinct_phases(self):
        q = np.zeros((3, 29))
        q[1:, :7] = 1
        q[1, 7:] = 1
        q[2, 7:] = 2
        r = bounded_poses(q, .12)
        np.testing.assert_array_equal(r[0], q[0])
        np.testing.assert_array_equal(r[1:, :7], q[1:, :7])
        np.testing.assert_allclose(r[1:, 7:], np.repeat([[1.12], [1.14]], 22, axis=1))
        self.assertEqual(q[2, 7], 2)
        for bad in (-.1, 1, np.nan):
            with self.assertRaises(ValueError):
                bounded_poses(q, bad)
