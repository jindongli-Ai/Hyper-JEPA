"""Numerical checks for shell envelopes, head isolation and joint calibration."""
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import hyper_caps as h
from tools import proworld_shift as shift
from tools import proworld_shell as shell


class TestCaps(unittest.TestCase):
    def test_direction_breakpoint(self):
        # Two plans point in opposite directions. Their five identical
        # angles can tie precisely once 2 * fraction * .2 >= .2.
        angles = np.repeat(np.array([[.2], [.4]]), 5, axis=1)
        a = np.array([[1.], [-1.]])
        for k in (.5, 1., 1.25):
            step, bracket = h.motion_audit(angles, angles * 0 + .2, k*k, a, [0.], topk=1)
            self.assertEqual(step.alpha, 0.)
            self.assertLessEqual(bracket[0], .5)
            self.assertGreaterEqual(bracket[1], .5)
            self.assertLessEqual(bracket[1] - bracket[0], 2**-12)
            full, bracket = h.motion_audit(angles, angles * 0 + .01, k*k, a, [0.], topk=1)
            self.assertIsNone(bracket)
            self.assertEqual(full.alpha, 1.)
        _, bracket = h.motion_audit(angles * 0, angles, 1., a, [0.], topk=1)
        self.assertEqual(bracket, (0., 0.))

    def test_replay_prefix(self):
        with TemporaryDirectory() as tmp:
            ref, out = Path(tmp) / "reference", Path(tmp) / "repeat"
            ref.mkdir()
            out.mkdir()
            data = dict(episodes=[1, 2], starts=[0, 1], goals=np.zeros((2, 3)),
                        initial=[0., 0.], terminated=np.zeros((50, 2), bool),
                        distances=np.zeros((50, 2)))
            np.savez(ref / "cases.npz", **data)
            data["distances"][25, 1] = .01
            np.savez(out / "cases.npz", **data)
            check = shift.verify(out, ref)
            self.assertEqual(check["reference_25"]["same"], 2)
            self.assertEqual(check["reference_50"]["same"], 1)
            data["terminated"][24, 1] = True
            np.savez(out / "cases.npz", **data)
            with self.assertRaises(ValueError):
                shift.verify(out, ref)

    def test_five_term_cost(self):
        theta = np.random.default_rng(5).uniform(0, np.pi, (300, 5))
        theta[0], theta[1] = 0, np.pi
        k = np.sqrt(1.00001)
        ref = shell.cost(np.full_like(theta, 4.), 4., 1 - np.cos(theta), k)
        np.testing.assert_allclose(h.energy(theta, k), ref, atol=1e-10, rtol=0)

    def test_replay_subsets(self):
        x = np.zeros((3, 5, 6))
        miss = np.full((3, 5), .01)
        head = dict(**h.fit(x, miss), scale=1.5)
        both = {name: dict(head=head) for name in ("conditional", "horizon")}
        miss[1:, 4] = .02
        r = np.full_like(miss, 4.)
        hit = np.zeros((25, 3), dtype=bool)
        hit[-1, 0] = True
        report = shift.measure(both, x, miss, hit, 0., r)
        self.assertEqual(report["nonhit"], 2)
        self.assertEqual(report["conditional"][:2], [1, 0])
        self.assertEqual(report["horizon"][-1], [3, 3, 3, 3, 1])
        with self.assertRaises(ValueError):
            shift.measure(both, x, miss, hit, .01, r)

    def test_corner_optima(self):
        rng = np.random.default_rng(62)
        theta = rng.uniform(0, np.pi, (30, 5))
        q = rng.uniform(0, 1, theta.shape)
        lo, hi = h.interval(theta, q, 1.)
        a, b = (theta - q).clip(min=0), (theta + q).clip(max=np.pi)
        # All 32 vertices plus random points inside the product of caps.
        vertices = np.asarray(list(itertools.product([0, 1], repeat=5)))[:, None]
        coefficients = np.concatenate((vertices, rng.random((300, 1, 5))))
        vals = h.energy(a + (b - a) * coefficients, 1.)
        np.testing.assert_allclose(lo, vals.min(0))
        np.testing.assert_allclose(hi, vals.max(0))
        np.testing.assert_allclose(h.interval(theta, q * 0, 1.)[1], h.energy(theta, 1.))

    def test_covering_ball_minimum(self):
        for k in (.4, 1., 1.5):
            q = np.array([0, .002, .01, .4, np.pi/2, 2., np.pi])
            r, b = h.radii(q, k)
            grid = np.linspace(0, 4, 2001)[:, None]
            worst = lambda a: (np.cosh(k * (4 - a))
                               + np.sinh(k * a) * np.sinh(4 * k) * (1 - np.cos(q)))
            np.testing.assert_allclose(worst(r), np.cosh(k * b), atol=1e-10)
            self.assertTrue((worst(r) <= worst(grid).min(0) + 1e-10).all())
            self.assertTrue((np.diff(r) <= 0).all())

    def test_causal_features_and_calibration(self):
        rng = np.random.default_rng(42)
        u, a = rng.normal(size=(2048, 6, 12)), rng.normal(size=(2048, 5, 25))
        x = h.features(u, a)
        u[:, 4:] *= -1
        a[:, 3:] *= 2
        np.testing.assert_allclose(x[:, :3], h.features(u, a)[:, :3])
        error = rng.uniform(.01, .1, (2048, 5))
        stats, head = h.summarize(x, error)
        width = h.predict(head, x[1024:1536]) * head["scale"]
        self.assertEqual((error[1024:1536] <= width + 1e-12).all(1).sum(), 462)
        error[1536:] = 0
        other, head2 = h.summarize(x, error)
        self.assertGreater(other["joint_hits"], stats["joint_hits"])
        for k in head:
            np.testing.assert_array_equal(head[k], head2[k])
        with self.assertRaises(ValueError):
            h.directions(np.zeros((1, 3)))


if __name__ == "__main__":
    unittest.main()
