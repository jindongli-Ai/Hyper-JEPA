"""CPU checks for P21 selection, directions and paired hit counting."""
import unittest

import numpy as np

from tools.proworld_means import plans, summarize


class TestMeans(unittest.TestCase):
    def test_stable_selection_and_alignment(self):
        pool = np.zeros((300, 5, 25))
        pool[1:4, 0, 0] = 2
        pool[4:7, 0, 0] = -2
        pool[4:7, 4, 24] = 2
        score = np.zeros(300)
        y = np.zeros((32, 5, 192))
        y[:, :, 1] = 1.
        y[3:6] = 0.
        y[3:6, :, 0] = 1.
        saved = dict(j=4, stage=15, a=pool[1:33].copy(), score=score[1:33],
                     Y=y, G=y[3, 0], k=1.)
        (u, p, t), cosine = plans(pool, score, saved, 4, 15)
        np.testing.assert_array_equal(u, pool[0])
        np.testing.assert_array_equal(p, pool[1])
        np.testing.assert_array_equal(t, pool[4])
        self.assertAlmostEqual(cosine, -1 / np.sqrt(2))
        with self.assertRaises(ValueError):
            plans(pool, score, saved, 4, 30)
        saved["a"][0] = 0.
        with self.assertRaises(AssertionError):
            plans(pool, score, saved, 4, 15)

    def test_paired_hits(self):
        d = np.full((16, 3, 3, 25), .06)
        d[0, 0, 2, 0] = d[1, 0, 1, -1] = .04
        d[2, 2] = .03
        cos = np.ones((16, 3))
        cos[0, 1] = -.5
        result = summarize(d, cos)
        self.assertEqual(result["hits"], [[0, 1, 1], [0, 0, 0], [1, 1, 1]])
        self.assertEqual(result["gain"], [1, 0, 0])
        self.assertEqual(result["loss"], [1, 0, 0])
        self.assertEqual(result["negative"], [0, 1, 0])
        self.assertEqual(result["median"], [1., 1., 1.])


if __name__ == "__main__":
    unittest.main()
