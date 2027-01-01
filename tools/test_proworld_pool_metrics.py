"""CPU checks for P17 accounting and candidate alignment."""
import unittest

import numpy as np

from tools import proworld_pool_metrics as report
from tools.proworld_axes import variants


class TestPool(unittest.TestCase):
    def test_bidirectional_action_swap(self):
        a = np.arange(1250, dtype=float).reshape(50, 5, 5)
        b = a + .1
        result = dict(variants(a, b))
        self.assertEqual(len(result), 14)
        for key, base, other in (("C", b, a), ("E", a, b)):
            np.testing.assert_array_equal(result[key], base)
            joint = result[key + "24"]
            np.testing.assert_array_equal(joint[:, :, [2, 4]], other[:, :, [2, 4]])
            np.testing.assert_array_equal(joint[:, :, [0, 1, 3]], base[:, :, [0, 1, 3]])
            for j in range(5):
                case = result[key + str(j)]
                np.testing.assert_array_equal(case[:, :, j], other[:, :, j])
                np.testing.assert_array_equal((case != base).sum(2), np.ones((50, 5)))
        with self.assertRaises(ValueError):
            dict(variants(a[:, 1:], b))

    def test_distinguish_physical_success_and_angle(self):
        t = np.zeros((32, 5, 192))
        t[:, :, 0] = 1.
        y = t.copy()
        y[:, :, 0] = np.cos(.04)
        y[:, :, 1] = np.sin(.04)
        dist = np.full((32, 25), .06)
        dist[31, 24] = .04
        data = dict(j=2, stage=1, T=t, Y=y, G=t[0, 0], dist=dist, score=-np.arange(32), k=1.)
        result = report.pool(data)
        self.assertEqual([result[k] for k in ("solvable", "first", "truth_first", "common")],
                         [1, 1, 0, 0])
        self.assertAlmostEqual(result["angle"], .04)
        self.assertAlmostEqual(result["top1_angle"], .04)
        self.assertAlmostEqual(result["first_block_angle"], .04)
        self.assertAlmostEqual(result["centered_fraction"], 0.)
        data["dist"][31, 24] = .041
        self.assertEqual(report.pool(data)["solvable"], 0)
        data["score"] = np.zeros(31)
        with self.assertRaises(ValueError):
            report.pool(data)

    def test_same_starts_all_stages(self):
        rows = [dict(j=j, stage=s, solvable=1, first=0, truth_first=1, hit_count=5,
                     common=1, angle=.1, centered_fraction=.4, score_drift=.001,
                     top1_angle=.2, first_block_angle=.3)
                for j in range(16) for s in (1, 15, 30)]
        summary = report.aggregate(rows)
        self.assertEqual(summary[30]["solvable"], 16)
        self.assertEqual(summary[15]["hit_count"], 80)
        rows[-1]["j"] = 0
        with self.assertRaises(ValueError):
            report.aggregate(rows)


if __name__ == "__main__":
    unittest.main()
