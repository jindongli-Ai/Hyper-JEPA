"""Synthetic private-run fixtures for the P22 development screen."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import proworld_p22_pair as p22


class TestP22Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = p22.pair.expected_rows(42)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = {k: Path(tmp.name) / k for k in ("base", "p05", "separate", "joint", "p12")}
        for folder in self.paths.values():
            folder.mkdir()
        self.write("base")
        self.write("p05", far=24, near=15)
        self.write("separate", far=26, near=15)
        self.write("joint", far=27, near=13, late=True)
        self.write("p12", far=27, late=True)

    def write(self, name, far=26, near=14, late=False):
        dist = np.full((50, 50), .1)
        dist[24, :far] = .04
        dist[24, 35:35 + near] = .01
        if late:
            dist[24, far - 1], dist[49, far - 1] = .1, .04
        hit = dist <= .04
        np.savez(self.paths[name] / "cases.npz", episodes=self.rows // 201,
                 starts=self.rows % 201, initial=np.where(np.arange(50) < 35, .1, .04),
                 goals=np.zeros((50, 3)), distances=dist, terminated=hit,
                 first=np.where(hit.any(0), hit.argmax(0) + 1, -1))

    def test_prefix_full_and_gate(self):
        result = p22.compare(**self.paths)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["stop_expansion"], dict(separate=True, joint=False))
        self.assertTrue(result["joint_beats_p05_far"])
        self.assertTrue(result["joint_beats_separate_far"])
        full = result["paired"]["joint_vs_base"]["50"]["all"]
        self.assertEqual((full["count"], full["distinct_episodes"]), (50, 49))
        self.assertEqual((full["wins"], full["losses"], full["ties"]), (1, 1, 48))
        self.assertEqual(len(full["episode_bootstrap_95ci_pp"]), 2)
        early = result["paired"]["joint_vs_base"]["25"]["initially_unsolved"]
        self.assertEqual((early["count"], early["wins"], early["losses"]), (35, 0, 0))
        self.assertEqual(result["base_vs_p12"]["25"]["same"], 50)
        self.assertEqual(result["base_vs_p12"]["50"]["same"], 49)
        self.write("joint", far=27, near=12)
        self.paths.pop("p12")
        self.assertTrue(p22.compare(**self.paths)["stop_expansion"]["joint"])

    def test_invalid_inputs(self):
        path = self.paths["joint"] / "cases.npz"
        with np.load(path) as data:
            original = dict(data)
        for key in original:
            x = original[key].copy()
            x.flat[0] = 0 if x.flat[0] else 1
            np.savez(path, **{**original, key: x})
            with self.subTest(key=key), self.assertRaises(ValueError):
                p22.read(path.parent, "joint", self.rows,
                         p22.read(self.paths["base"], "base", self.rows))
        np.savez(path, **original)
        (path.parent / "audit.json").write_text(json.dumps({"seed": 41}))
        with self.assertRaisesRegex(ValueError, "audit seed"):
            p22.compare(**self.paths)


if __name__ == "__main__":
    unittest.main()
