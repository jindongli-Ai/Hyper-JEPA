"""Brute-force checks of the conditional elite-mean certificate."""
from itertools import combinations
import unittest

import numpy as np

from tools.elite_motion import certified_update, minimum_projection


def exhaustive(lo, hi, a, center, v, k):
    values = {}
    for ids in combinations(range(len(a)), k):
        # Independently enumerate S, allowing every tie at the boundary.
        if all(lo[i] <= hi[j] for i in ids for j in range(len(a)) if j not in ids):
            values[ids] = v @ (a[list(ids)].mean(0) - center)
    return values


class TestEliteMotion(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(42)
        for n in range(1, 9):
            for _ in range(8):
                lo = rng.integers(-3, 3, n)
                hi = lo + rng.integers(0, 4, n)
                c = (lo + hi) / 2
                a = rng.normal(size=(n, 4))
                center, v = rng.normal(size=(2, 4))
                for k in range(1, n + 1):
                    best = minimum_projection(lo, hi, a, center, v, k)
                    values = exhaustive(lo, hi, a, center, v, k)
                    self.assertAlmostEqual(best.value, min(values.values()))
                    self.assertAlmostEqual(values[tuple(best.witness)], best.value)
                    selected = np.zeros(n, dtype=bool)
                    selected[best.witness] = True
                    self.assertTrue(np.all(lo[selected] <= best.threshold))
                    self.assertTrue(np.all(hi[~selected] >= best.threshold))
                    update = certified_update(lo, hi, c, a, center, k)
                    d = update.direction
                    scores = exhaustive(lo, hi, a, center, d, k)
                    self.assertAlmostEqual(min(scores.values()), update.margin)
                    self.assertAlmostEqual(scores[tuple(update.witness)], update.margin)
                    self.assertAlmostEqual(update.alpha, np.clip(update.margin / (d @ d), 0, 1))
                    np.testing.assert_allclose(update.mean, center + update.alpha * d)

    def test_endpoint_tie_and_reversal(self):
        # The second candidate can tie the first at 1. It can therefore win.
        u = certified_update([0, 1], [1, 2], [.5, 1.5], [[2], [-1]], [0], 1)
        np.testing.assert_equal(u.nominal, [0])
        np.testing.assert_equal(u.witness, [1])
        self.assertEqual((u.threshold, u.margin, u.alpha), (1., -2., 0.))
        np.testing.assert_equal(u.mean, [0.])

    def test_shrinkage_full_step_and_zero_direction(self):
        u = certified_update([0, 1, 1], [0, 1, 2], [0, 1, 2], [[3], [3], [1]], [1], 2)
        self.assertEqual((u.margin, u.alpha), (2., .5))
        np.testing.assert_equal(u.mean, [2.])
        np.testing.assert_equal(u.witness, [0, 2])
        c = np.arange(300)
        a = np.column_stack((c, c + 1))
        full = certified_update(c, c, c, a, [1, 1])
        self.assertEqual(full.alpha, 1.)
        np.testing.assert_equal(full.mean, a[:30].mean(0))
        zero = certified_update([1, 1], [1, 1], [1, 1], [[3], [7]], [3], 1)
        self.assertEqual((zero.margin, zero.alpha), (0., 0.))
        np.testing.assert_equal(zero.mean, [3.])

    def test_invalid_inputs(self):
        for lo, hi, c, k in [(2, 1, 1, 1), (0, 1, 2, 1), (0, 1, np.nan, 1),
                             (0, 1, 1, 0), (0, 1, 1, 2), (0, 1, 1, 1.5)]:
            with self.assertRaises(ValueError):
                certified_update([lo], [hi], [c], [[4]], [1], k)
        with self.assertRaises(ValueError):
            minimum_projection([0], [1], [[1]], [0], [0, 1], 1)


if __name__ == "__main__":
    unittest.main()
