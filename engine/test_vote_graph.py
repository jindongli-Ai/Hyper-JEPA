"""Run from engine/ with python -B -m unittest -v test_vote_graph."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
if __package__:
    from . import vote_graph as vg
    from . import make_labels as ml
else:
    import vote_graph as vg
    import make_labels as ml


def trajectories(paths):
    ids = np.concatenate(paths)
    return (np.eye(max(ids)+1, dtype=np.float32)[ids],
            np.repeat(np.arange(len(paths)), list(map(len, paths))),
            np.concatenate([np.arange(len(path))*5 for path in paths]))


def run(data, triples, **kwargs):
    return vg.vote_graph(*data, triples, block_size=5, return_details=True,
                         verbose=False, **kwargs)


class TestGraph(unittest.TestCase):
    def test_time_direction_ties_and_unreachable(self):
        d = trajectories([list(range(5))]*8)
        out = run(d, [[0, 1, 4], [2, 1, 4], [1, 1, 3], [2, 4, 1]])
        np.testing.assert_array_equal(out["labels"], [1, -1, 0, 0])
        np.testing.assert_allclose(out["distances"][0], [[4., 3.]]*3)
        self.assertEqual(out["stats"]["unreachable"], 1)
        self.assertEqual(out["stats"]["uncertain"], 1)
        self.assertEqual(out["stats"]["coverage"], .5)
        self.assertTrue(np.all(out["voter_fold"] != out["fold"][0]))
        self.assertEqual(out["labels"].dtype, np.int8)

    def test_heldout_episode_never_supplies_edges(self):
        # A unique observation belonging only to the query may not be matched.
        d = trajectories([[4, 1, 2, 3]]+[[0, 1, 2, 3]]*7)
        out = run(d, [[0, 1, 3], [1, 2, 3]], max_distance=0)
        np.testing.assert_array_equal(out["labels"], [0, 1])
        self.assertTrue(np.isinf(out["distances"][0, :, 0]).all())
        self.assertFalse(np.isin(out["bridges"], [0, 1, 2, 3]).any())

    def test_disagreeing_reference_vetoes_label(self):
        d = trajectories([[0, 1, 2, 3]]*3 + [[1, 0, 2, 3]])
        out = run(d, [[0, 1, 3]], max_distance=0)
        np.testing.assert_array_equal(np.sort(out["votes"][0]), [-1, 1, 1])
        self.assertEqual(out["labels"][0], 0)
        self.assertEqual(out["stats"]["disagree"], 1)

    def test_bridge_budget_and_response_filter(self):
        # Every reference shard contains a path requiring exactly one bridge
        # to reach node 4, and two bridges to reach node 6.
        shards = np.random.default_rng(42).permutation(12) % 4
        paths = [None]*len(shards)
        for f in range(4):
            for i, p in zip(np.flatnonzero(shards == f),
                            [[0, 1, 2], [2, 3, 4], [4, 5, 6]]):
                paths[i] = p
        paths[0] = [0, 1, 4, 6]
        d = trajectories(paths)
        checks = [[0, 1, 2], [0, 1, 3]]
        out = run(d, checks, max_distance=0)
        np.testing.assert_array_equal(out["labels"], [1, 0])
        np.testing.assert_allclose(out["distances"][0], [[5., 4.]]*3)
        self.assertTrue(np.isinf(out["distances"][1]).all())
        response = np.zeros((len(d[0]), 2, 3))
        for i, path in enumerate(paths):
            if path == [2, 3, 4]:
                response[d[1] == i] = 1
        bad = run(d, checks, response=response, max_response_distance=0.,
                  max_distance=0, goal_x=d[0], max_goal_distance=0.)
        self.assertFalse(bad["labels"].any())
        self.assertEqual(bad["bridges"].size, 0)

    def test_blocking_and_permutation(self):
        d = trajectories([list(range(6))]*8)
        triples = np.array([[0, 1, 5], [8, 7, 9], [24, 26, 28], [14, 15, 17]])
        expected = run(d, triples, chunk=1, goal_batch=1)
        idx = np.random.default_rng(8).permutation(len(d[0]))
        actual = run([a[idx] for a in d], np.argsort(idx)[triples], chunk=4, goal_batch=2)
        np.testing.assert_allclose(actual["distances"], expected["distances"])
        np.testing.assert_array_equal(actual["labels"], [1, -1, 1, 1])

    def test_strict_threshold_and_empty_input(self):
        d = trajectories([list(range(5))]*4)
        self.assertEqual(run(d, [[0, 1, 4]], threshold=1.)["labels"][0], 0)
        self.assertEqual(run(d, np.empty((0, 3), dtype=int))["labels"].shape, (0,))

    def test_bad_data(self):
        d = trajectories([list(range(4))]*5)
        for tri in [[[0, 1, 4]], [[0, 1, 22]], [[-1, 0, 1]], [[0., 1., 2.]]]:
            with self.assertRaises(ValueError):
                run(d, tri)
        with self.assertRaises(ValueError):
            run(trajectories([[0, 1, 2]]*3), [[0, 1, 2]])
        with self.assertRaises(ValueError):
            run(d, [[0, 1, 2]], response=np.ones((3, 1)))
        d[0][0] = np.nan
        with self.assertRaises(ValueError):
            run(d, [[0, 1, 2]])

    def test_cli_roundtrip(self):
        x, ep, st = trajectories([list(range(6))]*8)
        with tempfile.TemporaryDirectory() as folder:
            src, dst = Path(folder)/"train.npz", Path(folder)/"votes.npz"
            np.savez(src, x=x, episode=ep, step=st, triples=[[0, 2, 5]], goal_x=x)
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr), mock.patch("sys.argv", [
                "vote_graph.py", "--input", str(src), "--output", str(dst),
                "--block-size", "5", "--chunk", "4"
            ]):
                vg.main()
            with np.load(dst, allow_pickle=False) as data:
                self.assertTrue(json.loads(str(data["stats"]))["distinct_goal_features"])
                self.assertEqual(json.loads(str(data["config"]))["block_size"], 5.)
                self.assertEqual(data["labels"][0], 1)
            self.assertEqual(json.loads(stderr.getvalue().splitlines()[-1])["coverage"], 1)

    def test_reference_cap_preserves_time_resolution(self):
        data = trajectories([list(range(20))]*40)
        triples = [[s, s+2, s+6] for s in range(0, 800, 20)]
        out = run(data, triples, max_nodes=60)
        np.testing.assert_array_equal(out["labels"], 1)
        for stats in out["stats"]["folds"]:
            self.assertEqual(stats["reference_rows"], 60)
            self.assertEqual(stats["reference_episodes"], 3)
            self.assertEqual(stats["time_edges"], 57)

    def test_ogbench_index_bridge_and_cached_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            src = folder/"toy-cube.npz"
            n = 16*100
            actions = np.arange(n*3, dtype=np.float32).reshape(n, 3)
            np.savez(src, terminals=(np.arange(n)%100 == 99), actions=actions)
            ds = ml.OGDataset(src, split="train", stride=5, seed=42)
            features = ml.select_rows(ds, 90, 42, 36)
            raw = features["raw"]
            np.testing.assert_array_equal(raw[features["triples"]],
                                          features["starts"][:, None]+[0,10,25])
            self.assertTrue(np.isin(features["starts"], ds.starts).all())
            probes = ds.starts[[0, 8]]
            acts = ml.probe_inputs(ds, raw[:3], probes).reshape(3, 2, 3, 15)
            for i, t in enumerate(raw[:3]):
                for j, p in enumerate(probes):
                    np.testing.assert_array_equal(acts[i, j, :2].ravel(), actions[t-10:t].ravel())
                    np.testing.assert_array_equal(acts[i, j, 2], actions[p:p+5].ravel())
            # A current frame representation distinct at every time step.
            onehot = np.eye(20, dtype=np.float32)[ds.step[raw]//5]
            hist = np.repeat(onehot[:, None, :], 3, axis=1)
            args = ml.argparse.Namespace(ckpt=src, data=src, count=90, stride=5, seed=42,
                                         split_seed=42, max_nodes=36, probes=0,
                                         goal_offset=None, fp32=False)
            features.update(signature=ml.signature(args), history=hist,
                            seed=1, goal_offset=25, task="cube", split_seed=42)
            cache = folder/"features.npz"
            labels = folder/"labels.npz"
            ml.save(cache, features)
            with contextlib.redirect_stderr(io.StringIO()), mock.patch("sys.argv", [
                "make_labels.py", "--ckpt",str(src), "--data",str(src),
                "--out",str(labels), "--cache-dir",str(folder), "--features",str(cache),
                "--count","90", "--max-nodes","36", "--probes","0"
            ]):
                ml.main()
            with np.load(labels, allow_pickle=False) as result:
                np.testing.assert_array_equal(result["starts"], features["starts"])
                np.testing.assert_array_equal(result["labels"], 1)
                np.testing.assert_array_equal(result["triples"], raw[features["triples"]])


if __name__ == "__main__":
    unittest.main()
