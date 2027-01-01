"""P22. Check marginal variances, the ablation and strict intervention scope."""
import unittest
import numpy as np

from tools.proworld_proposal import factor, transform


class TestProposal(unittest.TestCase):
    def test_correlation_and_ablation(self):
        x = np.random.default_rng(42).normal(size=(100, 5, 5))
        x[:, :, 4] = x[:, :, 2]
        l = factor(x)
        t = factor(x, "separate")
        joint, separate = l @ l.T, t @ t.T
        np.testing.assert_allclose(np.diag(joint), 1)
        np.testing.assert_allclose(np.diag(joint[::2, 1::2]), .5)
        np.testing.assert_allclose(separate[::2, 1::2], 0., atol=1e-12)
        for axis in (0, 1):
            np.testing.assert_allclose(joint[axis::2, axis::2], separate[axis::2, axis::2])
        with self.assertRaises(ValueError):
            factor(np.ones_like(x))

    def test_scope(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 5, 5))
        eps = rng.normal(size=(2, 300, 5, 25)).astype("float32")
        original = eps.copy()
        np.testing.assert_array_equal(transform(eps, factor(x, "identity")), eps)
        l = factor(x)
        out = transform(eps, l)
        np.testing.assert_array_equal(eps, original)
        np.testing.assert_array_equal(out[:, :, 1:], eps[:, :, 1:])
        indices = [2, 4, 7, 9, 12, 14, 17, 19, 22, 24]
        others = np.setdiff1d(np.arange(25), indices)
        np.testing.assert_array_equal(out[:, :, 0, others], eps[:, :, 0, others])
        np.testing.assert_allclose(out[1, 9, 0, indices], l @ eps[1, 9, 0, indices], atol=1e-6)
        with self.assertRaises(ValueError):
            transform(eps, l * 2.)
