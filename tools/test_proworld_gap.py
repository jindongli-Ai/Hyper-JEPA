"""CPU-only tests of P12/P14 accounting; no simulation data are required."""
from copy import deepcopy
import unittest

import numpy as np

from tools import proworld_gap as gap
from tools import hyper_caps as caps


class TestGap(unittest.TestCase):
    def test_ratio_resamples_sources_not_individual_windows(self):
        ref = np.full((3, 5), .01)
        active = np.array([[.02], [.04], [.05]]) * np.ones_like(ref)
        r = gap.paired(active, ref, [7, 7, 11])
        self.assertEqual((r["sources"], r["windows"], r["larger"]), (2, 3, 3))
        self.assertAlmostEqual(r["ratio"], 11 / 3)
        np.testing.assert_allclose(r["ratio_ci"], [3, 5])
        np.testing.assert_allclose(r["diff_ci"], [.02, .04])
        with self.assertRaises(ValueError):
            gap.paired(active, ref * 0, [7, 7, 11])

    def test_diagnostic_terms(self):
        def circle(x):
            d = np.zeros((*x.shape, 192))
            d[..., 0], d[..., 1] = np.cos(x), np.sin(x)
            return d
        l = np.zeros((50, 6))
        r = l.copy()
        r[::2] += .01
        s = r.copy()
        s[:, 1:] += .02
        p = l[:, 1:] + .001
        data = dict(L=circle(l), R=circle(r), S=circle(s), P=circle(p), Q=circle(r[:, 1:]),
                    delta=circle(r[:, 1:]) - circle(l[:, 1:]), qerr=p, berr=p, mark=l[:, 0])
        report = gap.decompose(data)
        self.assertAlmostEqual(report["LR"]["mean"], .005)
        self.assertAlmostEqual(report["PS"]["mean"], .024)
        self.assertAlmostEqual(report["QR"]["mean"], 0.)
        self.assertAlmostEqual(report["QS"]["mean"], .02)
        self.assertAlmostEqual(report["chord_matched"]["mean"], 0.)
        self.assertGreater(report["chord_rotate_one"]["mean"], .009)
        data["P"] = data["P"][:, :-1]
        with self.assertRaises(ValueError):
            gap.decompose(data)

    def test_prefix_coverage_and_late_divergence(self):
        dist = np.full((50, 50), .1)
        dist[5, :30] = .04
        c = dict(episodes=np.arange(50), starts=np.arange(50), goals=np.zeros((50, 3)),
                 distances=dist, terminated=dist <= .04, first=np.where(np.arange(50) < 30, 6, -1))
        ref = deepcopy(c)
        ref["distances"][25, 0] = .2
        x = np.zeros((50, 5, 6))
        err = np.full((50, 5), .01)
        delta = np.zeros((50, 5, 192))
        delta[:, :, 0] = 2 * np.sin(err / 2)
        private = dict(features=x, error=err, delta=delta, nonhit=c["first"] < 0)
        head = dict(**caps.fit(x, err), scale=1.2)
        heads = {k: dict(head=head) for k in ("horizon", "conditional")}
        summary = dict(mean_error=.01, reference_25=dict(same=50, flags=0, max_m=0.),
                       reference_50=dict(same=49, flags=0, max_m=.1))
        for key in heads:
            summary[key] = [50, 20, .012, [50] * 5]
        result = gap.verify_prefix(c, ref, private, summary, heads)
        self.assertEqual((result["successes"], result["prefix_misses"]), (30, 20))
        summary["conditional"][0] = 49
        with self.assertRaises(AssertionError):
            gap.verify_prefix(c, ref, private, summary, heads)
        c["terminated"][5, 0] = False
        with self.assertRaises(AssertionError):
            gap.verify_prefix(c, ref, private, summary, heads)


if __name__ == "__main__":
    unittest.main()
