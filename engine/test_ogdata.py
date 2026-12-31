"""Run with python test_ogdata.py. Uses a tiny local fixture and NumPy only."""
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

import numpy as np

if __package__:
    from .ogdata import OGDataset
else:
    from ogdata import OGDataset


def example(path, lengths=(5, 20, 36, 42, 66, 40, 77, 48, 100, 256)):
    ends = np.cumsum(lengths)
    n = ends[-1]
    terminal = np.zeros(n, np.float32)
    terminal[ends-1] = 1
    obs = np.broadcast_to(np.arange(n, dtype=np.uint8)[:, None, None, None], (n, 4, 5, 3))
    action = np.arange(n*2, dtype=np.float32).reshape(-1, 2)
    action[ends-1] = np.nan  # dummy terminal-row action must never be read
    np.savez_compressed(path, observations=obs, actions=action, terminals=terminal,
                        qpos=action, qvel=action, button_states=terminal)


class DataTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)
        self.path = self.tmp / "visual-cube-single-play-v0.npz"
        example(self.path)

    def test_windows_and_actions(self):
        ds = OGDataset(self.path, split="all")
        self.assertEqual(len(ds), sum(max(0, e - s + 1 - 35) for s, e in zip(ds.begins, ds.ends)))
        self.assertEqual(ds[0]["index"], 35)
        self.assertEqual(ds[0]["step"], 10)
        self.assertEqual(ds[0]["episode"], 2)
        self.assertEqual(ds[0]["frames"].shape, (6, 4, 5, 3))
        self.assertEqual(ds[0]["actions"].shape, (3, 10))
        self.assertEqual(ds[0]["actions"].dtype, np.float32)
        np.testing.assert_array_equal(ds[0]["frames"][:, 0, 0, 0], [25, 30, 35, 40, 45, 60])
        np.testing.assert_array_equal(ds[0]["actions"].ravel(), np.arange(50, 80))
        self.assertEqual(ds[0]["triplet"].tolist(), [35, 45, 60])
        self.assertEqual(ds[-1]["triplet"][-1], len(ds.actions)-1)
        self.assertTrue(np.all(ds.episode[ds.triplets] == ds.episode[ds.starts, None]))
        for i in range(len(ds)):
            self.assertTrue(np.all(np.isfinite(ds[i]["actions"])))
            self.assertFalse({"button_states", "qpos", "qvel"} & ds[i].keys())

    def test_train_and_dev_nonoverlap(self):
        train = OGDataset(self.path, split="train", seed=42, stride=2)
        dev = OGDataset(self.path, split="dev", seed=42)
        self.assertFalse(set(train.episode_ids) & set(dev.episode_ids))
        self.assertEqual(set(train.episode_ids) | set(dev.episode_ids), set(range(10)))
        self.assertIsNone(dev._obs)
        self.assertFalse(set(train.triplets.ravel()) & set(dev.triplets.ravel()))
        self.assertEqual(train.windows(20), train.windows(20))
        self.assertIsNone(train._obs)
        all_ds = OGDataset(self.path, split="all")
        active = np.unique(all_ds.episode[all_ds.starts])
        windows = all_ds.windows(len(active))
        self.assertEqual({w["episode"] for w in windows}, set(active))
        self.assertEqual(len({v["start"] for v in all_ds.windows(len(all_ds))}), len(all_ds))
        with self.assertRaises(ValueError):
            all_ds.windows(len(all_ds)+1)

    def test_rgb_cache_and_worker_roundtrip(self):
        cached = OGDataset(self.path, split="all", cache_dir=self.tmp / "cache", goal_offset=50)
        self.assertIsInstance(cached.observations, np.memmap)
        self.assertFalse(cached.observations.flags.writeable)
        recovered = pickle.loads(pickle.dumps(cached))
        self.assertIsNone(recovered._obs)
        np.testing.assert_array_equal(recovered[-1]["frames"], cached[-1]["frames"])
        self.assertEqual(len(list((self.tmp / "cache").glob("*.npy"))), 1)
        self.assertEqual(recovered[-1]["triplet"][2] - recovered[-1]["index"], 50)
        del cached, recovered

    def test_split_and_format_guards(self):
        val = self.tmp / "visual-scene-play-v0-val.npz"
        example(val)
        self.assertEqual(len(OGDataset(val, split="test", goal_offset=50).episode_ids), 10)
        with self.assertRaises(ValueError):
            OGDataset(val, split="dev")
        with self.assertRaises(ValueError):
            OGDataset(self.path, split="test")
        with self.assertRaises(ValueError):
            OGDataset(self.path, split="all", goal_offset=10)
        with self.assertRaises(ValueError):
            OGDataset(self.path, split="all", block=0)
        malformed = self.tmp / "bad.npz"
        np.savez(malformed, terminals=np.zeros(50))
        with self.assertRaises(ValueError):
            OGDataset(malformed, split="all")

    def test_cli(self):
        manifest = self.tmp / "dev.jsonl"
        args = [sys.executable, "-B", str(Path(__file__).with_name("ogdata.py")), str(self.path),
                "--split", "all", "--check", "--manifest", str(manifest), "--count", "10"]
        report = json.loads(subprocess.check_output(args))
        self.assertEqual(report["frame_shape"], [6, 4, 5, 3])
        windows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.assertEqual(windows, OGDataset(self.path, split="all").windows(10))


if __name__ == "__main__":
    unittest.main()
