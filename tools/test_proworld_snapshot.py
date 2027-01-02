"""Synthetic P04 snapshots. The checkpoint reader is stubbed. No GPU required."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import proworld_snapshot as snap


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir, self.out = Path(tmp.name) / "run", Path(tmp.name) / "snapshots"
        self.run_dir.mkdir()
        self.weights = self.run_dir / snap.WEIGHTS
        self.weights.write_bytes(b"checkpoint")
        ts = time.time() - 55
        os.utime(self.weights, (ts, ts))
        (self.run_dir / "config.yaml").write_text("seed: 42")
        self.log = self.run_dir / "progress.jsonl"
        self.end = json.dumps(dict(stage="epoch_end", epoch=30, step=90690)) + "\n"
        self.log.write_bytes((self.end + '{"stage":"train"}\n{"stage":').encode())
        self.report = dict(boundary_fields_match=True, global_step=90690, issues=[],
                           size_bytes=10, sha256=hashlib.sha256(b"checkpoint").hexdigest(),
                           populated_parameters=[303], scheduler_last_epoch=[90690])
        self.read = self.enterContext(patch.object(snap.check, "inspect_file", return_value=self.report))
        self.space = self.enterContext(patch.object(snap.shutil, "disk_usage",
                                                     return_value=SimpleNamespace(free=snap.MIN_FREE)))

    def test_published_once(self):
        result = snap.snapshot(self.run_dir, self.out)
        self.assertEqual(result["status"], "saved")
        target = self.out / "e030"
        self.assertEqual((target / "progress.jsonl").read_bytes(), self.end.encode())
        for name in ("config.yaml", snap.WEIGHTS):
            self.assertEqual((target / name).read_bytes(), (self.run_dir / name).read_bytes())
        ready = json.loads((target / "ready.json").read_bytes())
        self.assertEqual(set(ready), {"epoch", "step", "sha256", "bytes", "optimizer_slots",
                                      "lr_step", "saved_at"})
        self.assertEqual((ready["optimizer_slots"], ready["lr_step"]), (303, 90690))
        self.assertEqual(snap.snapshot(self.run_dir, self.out)["status"], "already_present")
        self.read.assert_called_once_with(self.weights, 30)
        self.assertEqual(list(self.out.iterdir()), [target])
        self.log.write_bytes(self.end.strip().encode())
        self.assertEqual(snap.latest(self.run_dir)[:2], (30, 90690))

    def test_reject_partial_target(self):
        target = self.out / "e030"
        target.mkdir(parents=True)
        (target / "existing").write_bytes(b"preserve")
        with self.assertRaises(FileExistsError):
            snap.snapshot(self.run_dir, self.out)
        self.assertEqual((target / "existing").read_bytes(), b"preserve")
        self.assertFalse((target / "ready.json").exists())

    def test_space_or_recent_write(self):
        self.space.return_value.free -= 1
        with self.assertRaisesRegex(OSError, "low_space"):
            snap.snapshot(self.run_dir, self.out)
        self.weights.touch()
        self.assertEqual(snap.snapshot(self.run_dir, self.out)["status"], "waiting_for_stable_file")
        self.read.assert_not_called()

    def test_mismatches_do_not_publish(self):
        self.report["global_step"] -= 3023
        self.assertEqual(snap.snapshot(self.run_dir, self.out)["status"], "checkpoint_mismatch")
        self.report.update(global_step=90690, sha256="0"*64)
        with self.assertRaisesRegex(RuntimeError, "copy_mismatch"):
            snap.snapshot(self.run_dir, self.out)
        self.assertFalse((self.out / "e030").exists())
        self.assertFalse(list(self.out.rglob("ready.json")))

    def test_polling_stops_at_epoch_100_or_deadline(self):
        argv = ["snapshot", "--run", str(self.run_dir), "--out", str(self.out), "--hours", "1"]
        with patch("sys.argv", argv), patch.dict(os.environ), redirect_stdout(StringIO()), \
                patch.object(snap, "snapshot") as attempt, patch.object(snap.time, "sleep") as sleep:
            attempt.side_effect = [dict(status="saved", epoch=n) for n in (99, 100)]
            with patch.object(snap.time, "monotonic", return_value=0):
                self.assertEqual(snap.main(), 0)
            sleep.assert_called_once_with(60)
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            attempt.side_effect = [dict(status="saved", epoch=30)]
            with patch.object(snap.time, "monotonic", side_effect=[0, 3599, 3599, 3600]):
                self.assertEqual(snap.main(), 0)
            sleep.assert_called_with(1)
