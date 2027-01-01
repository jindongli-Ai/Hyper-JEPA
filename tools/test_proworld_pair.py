"""Synthetic paired audits. No dependency on a GPU, model or dataset."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import proworld_pair as pair


def fixture(root, seed, variant):
    # One new success on a far start in each of three seeds.
    total, far, rescued = pair.P01[seed]
    rows = pair.expected_rows(seed)
    out = root / f"eval{seed}"
    out.mkdir(parents=True)
    dist = np.full((50, 50), 0.10)
    dist[3, :rescued + variant] = 0.04
    dist[3, far:far + total - rescued] = 0.02
    np.savez(out / "cases.npz", episodes=rows // 201, starts=rows % 201,
             initial=np.where(np.arange(50) < far, 0.1, 0.04), goals=np.ones((50, 3)),
             distances=dist, terminated=dist <= 0.04, first=np.where(dist[3] <= 0.04, 4, -1))
    audit = dict(seed=seed, weight="public", count=50, successes=total + variant,
                 count_from_far=far, successes_from_far=rescued + variant,
                 initial_hits=50 - far, distinct_windows=50, goal_delta=24,
                 distinct_episodes=len(np.unique(rows // 201)), termination_mismatches=0)
    (out / "audit.json").write_text(json.dumps(audit))
    (out / "author.txt").write_text(f"'success_rate': {2*(total + variant)},")
    if variant:
        meta = dict(seed=seed, planner="ar1", rho=0.8, solves=2, draws=3000)
        (out / "planner.json").write_text(json.dumps(meta))
    (out / "DONE").touch()


class TestPairs(unittest.TestCase):
    def test_statistics(self):
        episodes = np.array([0, 0, 1, 1])
        base = np.array([False, True, False, True])
        variant = ~base
        result = pair.summarize(episodes, base, variant)
        # Each of the two clusters has one win and one loss.
        self.assertEqual(result["episode_bootstrap_95ci_pp"], [0, 0])
        self.assertEqual(result["mcnemar_exact_two_sided_window_p"], 1)
        ties = pair.summarize(episodes, base, base)
        self.assertEqual(ties["ties"], 4)
        self.assertEqual(ties["mcnemar_exact_two_sided_window_p"], 1)

    def test_paired_and_invalid_runs(self):
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "p01", Path(tmp) / "p05"
            for seed in pair.P01:
                fixture(a, seed, False)
                fixture(b, seed, True)
            report = pair.compare(a, b)
            json.dumps(report, allow_nan=False)
            overall = report["combined"]["all"]
            self.assertEqual(overall["count"], 150)
            self.assertEqual(overall["distinct_episodes"], 147)
            self.assertEqual(overall["wins"], 3)
            self.assertEqual(overall["losses"], 0)
            self.assertEqual(overall["delta_pp"], 2.0)
            self.assertEqual(overall["mcnemar_exact_two_sided_window_p"], 0.25)
            far = report["combined"]["initially_unsolved"]
            self.assertEqual((far["count"], far["variant_successes"]), (93, 69))
            with self.assertRaises(ValueError):
                pair.compare(a, a)
            folder = b / "eval42"
            for name, key, bad in (("planner", "rho", 0.5), ("planner", "draws", 2999),
                                   ("audit", "seed", 22), ("audit", "weight", "p04"),
                                   ("audit", "count_from_far", 50)):
                path = folder / (name + ".json")
                old = path.read_text()
                path.write_text(json.dumps({**json.loads(old), key: bad}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    pair.compare(a, b)
                path.write_text(old)
            path = folder / "cases.npz"
            with np.load(path, allow_pickle=False) as data:
                original = dict(data)
            for key in ("starts", "episodes", "goals", "initial", "first", "distances", "terminated"):
                changed = original[key].copy()
                changed.flat[0] = 0 if changed.flat[0] else 1
                np.savez(path, **{**original, key: changed})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    pair.compare(a, b)


if __name__ == "__main__":
    unittest.main()
