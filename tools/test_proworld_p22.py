"""CPU checks for P22 window boundaries, noise scope, and arm labels."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from tools import proworld_p22 as exp
from tools.proworld_p22_pair import metadata


class TestP22(unittest.TestCase):
    def test_indices_are_window_indices(self):
        data = np.arange(402 * 5).reshape(402, 5)
        start = np.array([0, 201])
        blocks = exp.first_blocks(data, start, np.array([172, 171, 0, 343]))
        for part, lo in zip(blocks, (201, 171, 0, 372)):
            np.testing.assert_array_equal(part, data[lo:lo + 5])
        for bad in (-1, 344):
            with self.assertRaises(ValueError):
                exp.first_blocks(data, start, np.array([bad]))

    def test_marginals_and_controls(self):
        blocks = np.random.default_rng(42).normal(size=(200, 5, 5))
        for mode in exp.MODES:
            exp.FirstBlock(exp.proposal.factor(blocks, mode), mode)
        with self.assertRaises(AssertionError):
            exp.FirstBlock(np.eye(10) * .7, "joint")
        with self.assertRaises(AssertionError):
            exp.FirstBlock(exp.proposal.factor(blocks, "joint"), "separate")
        with self.assertRaisesRegex(ValueError, "cross-axis"):
            exp.FirstBlock(np.eye(10), "joint")
        self.assertEqual(list(exp.COORDS), [5*i + j for i in range(5) for j in (2, 4)])

    def test_wrong_arm_or_unfinished(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaisesRegex(ValueError, "P22_OK"):
                metadata(folder, "joint")
            (folder / "P22_OK").touch()
            (folder / "planner.json").write_text(json.dumps(dict(
                planner="P22", mode="joint", seed=42, solves=2, draws=3000,
                training_sha=exp.TRAIN_SHA)))
            np.savez(folder / "private.npz", error=np.ones((50, 5)) * .25)
            self.assertEqual(metadata(folder, "joint")["first_block"], .25)
            with self.assertRaisesRegex(ValueError, "planner mode"):
                metadata(folder, "separate")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_torch_and_numpy(self):
        import torch
        rng = np.random.default_rng(42)
        blocks = rng.normal(size=(200, 5, 5))
        eps = rng.normal(size=(1, 300, 5, 25)).astype("float32")
        for mode in exp.MODES:
            f = exp.proposal.factor(blocks, mode)
            operator = exp.FirstBlock(f, mode)
            state = torch.get_rng_state()
            for _ in range(2):
                out = operator(torch.from_numpy(eps.copy()))
                np.testing.assert_allclose(out.numpy(), exp.proposal.transform(eps, f), atol=2e-6)
            self.assertEqual(operator.calls, 2)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
