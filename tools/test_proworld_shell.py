"""CPU-only geometry, ordering and hook checks for the P10 observer."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from tools import proworld_shell as shell


def cartesian_cost(x, y, k):
    """Independent reference from the Lorentz dot product and ball projection."""
    tx = np.sqrt(k ** -2 + (x * x).sum(-1))
    ty = np.sqrt(k ** -2 + y @ y)
    h = k ** 2 * (tx * ty - (x * y).sum(-1))
    d = (np.arccosh(np.maximum(1 + 1e-5, h)) / k) ** 2
    u, v = x / (tx + 1 / k)[..., None], y / (ty + 1 / k)
    a, b = np.linalg.norm(u, axis=-1), np.linalg.norm(v)
    angle = np.arccos(np.clip((u * v).sum(-1) / (a * b), -.9995, .9995))
    cone = np.maximum(0, angle - (.1 + .85 * (1 - a))) + np.maximum(0, a + .03 - b)
    return (d[:, -1] + .35 * d.min(1) + .15 * d.mean(1)
            + .1 * np.maximum(0, np.diff(d, axis=1)).mean(1) + .08 * cone.mean(1))


class TestShell(unittest.TestCase):
    def test_lorentz_and_locked_shell(self):
        rng = np.random.default_rng(42)
        k = np.sqrt(1.00001)
        u, v = rng.normal(size=(300, 5, 192)), rng.normal(size=192)
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        v /= np.linalg.norm(v)
        chord = .5 * ((u - v) ** 2).sum(-1)
        for a, b in [(np.full((300, 5), 4.), 4.), (rng.uniform(.1, 4., (300, 5)), 2.)]:
            x, y = u * (np.sinh(k * a) / k)[..., None], v * np.sinh(k * b) / k
            original = cartesian_cost(x, y, k)
            np.testing.assert_allclose(shell.cost(a, b, chord, k), original, atol=1e-10, rtol=0)
            row = shell.audit_row(x, y, k, original)
            self.assertEqual(row.shape, (len(shell.COLUMNS),))
            np.testing.assert_allclose(row[2:5], [a.min(), a.max(), b])
            np.testing.assert_equal(row[10:14], np.ones(4))
            self.assertLess(row[14], 1e-10)
            if b == 4.:
                np.testing.assert_equal(row[:2], [1., 1.])
                np.testing.assert_equal(row[5:9], np.ones(4))
                self.assertLess(row[9], 1e-10)
            else:
                self.assertEqual(row[1], 0.)
                self.assertLess(row[5], 1.)
                self.assertGreater(row[9], 1.)
                np.testing.assert_allclose(row[15:], row[5:10], atol=1e-10)

    def test_stable_ties_and_certificate(self):
        x = np.arange(300, dtype=np.float64)
        np.testing.assert_equal(shell.compare(x, x + .25), [1, 1, 1, 1, .25])
        np.testing.assert_equal(shell.compare(x, x + .5), [1, 1, 1, 0, .5])
        y = x.copy()
        y[30] = y[29]
        np.testing.assert_equal(shell.compare(y, x), [1, 1, 1, 0, 1])
        y[30] = -1
        np.testing.assert_allclose(shell.compare(x, y), [29 / 30, 0, 0, 0, 31])
        with self.assertRaises(ValueError):
            shell.compare(x[:-1], x)

    def test_budget_finiteness_and_no_overwrite(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            a = np.ones((120, 20))
            for bad in [a[:-1], a[:, :19], a * np.nan]:
                with self.assertRaises(ValueError):
                    shell.save_audit(path, 2, bad)
            shell.save_audit(path, 2, a)
            np.testing.assert_equal(np.load(path / "audit_shell.npy", allow_pickle=False), a)
            with self.assertRaises(FileExistsError):
                shell.save_audit(path, 2, a)

    def test_hook_preserves_scores_and_restores_on_exception(self):
        class Tensor(np.ndarray):
            def double(self):
                return self.astype(np.float64)

        scores = np.zeros((1, 300)).view(Tensor)

        class Model:
            manifold = NS(curvature=np.array(1.).view(Tensor))

            def criterion(self, info_dict):
                return scores

        goal = np.ones((1, 1, 193)).view(Tensor)
        pred = np.ones((1, 300, 6, 193)).view(Tensor)
        pred[:, :, 0] = np.nan  # The initial history element must be dropped.
        info = dict(goal_hyp_emb=goal, predicted_hyp_emb=pred)
        original = Model.criterion
        rows = []
        with patch.object(shell, "check_config"), patch.object(np, "no_grad", nullcontext, create=True):
            with self.assertRaisesRegex(ValueError, "initial frame"):
                with shell.observe(Model, rows, np):
                    self.assertIs(Model().criterion(info), scores)
                    Model().criterion(dict(info, predicted_hyp_emb=pred[:, :, 1:]))
        self.assertIs(Model.criterion, original)
        self.assertEqual(len(rows), 1)
        self.assertTrue(np.isfinite(rows).all())


if __name__ == "__main__":
    unittest.main()
