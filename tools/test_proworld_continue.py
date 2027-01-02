"""Synthetic tests for the one-worker command and the post-training handoff."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import proworld_continue as job


class ContinueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "new"
        self.data = self.root / "cube_single_expert.h5"
        self.data.touch()
        self.args = self.root, self.data, self.root, self.out
        self.source = self.root / job.train.WEIGHTS
        self.sha = "a" * 64

    def test_snapshot_consistency(self):
        meta = dict(epoch=30, step=90690, lr_step=90690, sha256=self.sha, bytes=100,
                    optimizer_slots=303)
        plan = self.root / "ready.json"
        report = dict(boundary_fields_match=True, sha256=self.sha, global_step=90690,
                      size_bytes=100, populated_parameters=[303])
        data = Mock()
        data.name = self.data.name
        data.stat.return_value.st_size = 101942558720
        with patch.object(Path, "is_file", return_value=True), patch.object(
                job.train.resume_check, "inspect_file", return_value=report):
            plan.write_text(json.dumps(meta))
            self.assertEqual(job.inputs(self.root, data, self.root), (self.source, self.sha, 30))
            for key, value in (("epoch", 100), ("step", 90689), ("sha256", "other"),
                               ("bytes", 1), ("optimizer_slots", 0), ("lr_step", 2)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    plan.write_text(json.dumps({**meta, key: value}))
                    job.inputs(self.root, data, self.root)

    def test_not_inside_torchrun(self):
        with patch.dict("os.environ", WORLD_SIZE="4"), self.assertRaises(ValueError):
            job.launch(*self.args)
        self.assertFalse(self.out.exists())

    def run_mocked(self, runner):
        torch = Mock()
        torch.cuda.device_count.return_value = 4
        with (patch.dict("os.environ", dict(RANK="0", WORLD_SIZE="1", NPROC_PER_NODE="4")),
              patch.dict("sys.modules", torch=torch),
              patch.object(job, "inputs", return_value=(self.source, self.sha, 30)),
              patch.object(Path, "symlink_to"),
              patch.object(subprocess, "run", runner), redirect_stdout(io.StringIO())):
            job.launch(*self.args)

    def test_prevent_evaluation_on_failure_and_refuse_reuse(self):
        runner = Mock(side_effect=subprocess.CalledProcessError(1, "train"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_mocked(runner)
        runner.assert_called_once()
        with self.assertRaises(FileExistsError):
            self.run_mocked(runner)
        runner.assert_called_once()

    def test_one_launch_then_evaluation(self):
        commands = []

        def run(cmd, **kwargs):
            self.assertTrue(kwargs["check"])
            self.assertNotIn("WORLD_SIZE", kwargs["env"])
            self.assertEqual(kwargs["env"]["STABLEWM_HOME"], str(self.out / "cache"))
            commands.append(cmd)
            if "--trained42" in cmd:
                (self.out / "eval42").mkdir()
                (self.out / "eval42/DONE").touch()

        self.run_mocked(run)
        first, second = commands
        self.assertIn("--nproc_per_node=4", first)
        self.assertIn("--full", first)
        self.assertEqual(first[-2:], ["--expected-epoch", "30"])
        self.assertIn("--trained42", second)
        self.assertEqual(second[second.index("--count") + 1], "50")
