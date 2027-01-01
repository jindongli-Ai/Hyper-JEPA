"""CPU checks for the P09 task selection and paired confirmation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools import proworld_confirm as confirm
from tools.test_proworld_pair import fixture


class TestConfirm(unittest.TestCase):
    def test_selection(self):
        groups = confirm.select_groups()
        self.assertEqual(tuple(groups), (2027, 2029, 2037))
        old = {e for seed in confirm.pair.P01 for e in confirm.pair.expected_rows(seed) // 201}
        ids = np.concatenate(list(groups.values())) // 201
        self.assertEqual(len(ids), 150)
        self.assertEqual(len(set(ids)), 150)
        self.assertTrue(old.isdisjoint(ids))

    def test_paired_confirmation(self):
        with TemporaryDirectory() as tmp:
            base, variant = Path(tmp) / "base", Path(tmp) / "variant"
            # Use the P01 fixture writer with different synthetic case counts.
            counts = {seed: (32, 31, 20) for seed in confirm.P09}
            with patch.dict(confirm.pair.P01, counts):
                for seed in confirm.P09:
                    fixture(base, seed, False)
                    fixture(variant, seed, True)
            report = confirm.compare(base, variant)
            self.assertEqual(report["combined"]["all"]["base_successes"], 96)
            self.assertEqual(report["combined"]["all"]["variant_successes"], 99)
            self.assertEqual(report["combined"]["initially_unsolved"]["wins"], 3)
            self.assertEqual(report["by_seed"]["2029"]["all"]["count"], 50)
            path = variant / "eval2027" / "cases.npz"
            with np.load(path, allow_pickle=False) as data:
                original = dict(data)
            # Corruptions are detected on the first seed. Reuse its known rows.
            rows = original["episodes"] * 201 + original["starts"]
            with patch.object(confirm, "select_groups", return_value={2027: rows}):
                for key in ("episodes", "starts", "initial", "goals"):
                    changed = original[key].copy()
                    changed.flat[0] += 1 if changed.dtype.kind == "i" else 1e-9
                    np.savez(path, **{**original, key: changed})
                    with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                        confirm.compare(base, variant)


if __name__ == "__main__":
    unittest.main()
