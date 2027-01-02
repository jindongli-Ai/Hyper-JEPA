"""P04 launcher tests with synthetic checkpoint data, no accelerator or torch."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from tools import proworld_train as train
from tools.test_proworld_resume_check import fixture


class LauncherResume(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "snapshot.ckpt"
        self.src.write_bytes(b"synthetic checkpoint")
        self.output = self.root / "new_run"
        self.env = dict(TORCHELASTIC_RUN_ID="fresh", MASTER_PORT="12345")
        self.args = dict(full=True, resume_from=self.src, expected_epoch=30,
                         resume_sha256=hashlib.sha256(self.src.read_bytes()).hexdigest())
        self.spec = train.resume_options(NS(**self.args), self.env)
        self.state = fixture()
        self.opt = self.state["optimizer_states"][0]
        self.opt["param_groups"][0]["lr"] = 2.7e-5
        for slot in self.opt["state"].values():
            slot.update(exp_avg=1, exp_avg_sq=2)
        self.scheduler = self.state["lr_schedulers"][0]
        self.trainer = NS(world_size=4, global_step=90690, num_training_batches=3023,
                          max_epochs=100, current_epoch=30, is_global_zero=True,
                          strategy=Mock(), callback_metrics={},
                          optimizers=[NS(state_dict=lambda: self.opt)],
                          lr_scheduler_configs=[NS(scheduler=NS(state_dict=lambda: self.scheduler))])
        self.torch = Mock(load=Mock(return_value=self.state))
        self.torch.cuda.max_memory_allocated.return_value = 0
        modules = patch.dict("sys.modules", {"torch": self.torch})
        modules.start()
        self.addCleanup(modules.stop)

    def test_explicit_resume_only(self):
        self.assertIsNone(train.resume_options(
            NS(full=True, resume_from=None, resume_sha256=None, expected_epoch=None), {}))
        self.assertEqual(self.spec["step"], 90690)
        for key, value in (("full", False), ("resume_from", None), ("resume_sha256", "x" * 64),
                           ("expected_epoch", None), ("expected_epoch", 0), ("expected_epoch", 100)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                train.resume_options(NS(**{**self.args, key: value}), self.env)
        with self.assertRaises(ValueError):
            train.resume_options(NS(**self.args), {})

    def test_rank_zero_publishes_once(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(train.stage_resume, self.output, self.src, self.spec, rank, 5)
                       for rank in (3, 2, 1, 0)]
            for job in futures:
                job.result()
        self.torch.load.assert_called_once()
        self.assertTrue(self.torch.load.call_args.kwargs["weights_only"])
        target = self.output / train.WEIGHTS
        self.assertEqual(target.read_bytes(), self.src.read_bytes())
        with self.assertRaises(FileExistsError):
            train.stage_resume(self.output, self.src, self.spec, 0)
        stale = train.resume_options(NS(**self.args), dict(self.env, TORCHELASTIC_RUN_ID="other"))
        with self.assertRaises(TimeoutError):
            train.stage_resume(self.output, self.src, stale, 1, 0)
        with self.assertRaisesRegex(ValueError, "disagree"):
            train.stage_resume(self.output, self.src, dict(self.spec, epoch=31), 2, 0)
        target.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Invalid staged"):
            train.stage_resume(self.output, self.src, self.spec, 3, 0)
        self.assertEqual(self.src.read_bytes(), b"synthetic checkpoint")

    def test_reject_digest_before_deserializing(self):
        self.src.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            train.stage_resume(self.output, self.src, self.spec, 0)
        self.torch.load.assert_not_called()
        self.assertFalse((self.output / train.WEIGHTS).exists())
        self.assertFalse(list(self.output.glob("resume-*.json")))

    def test_reject_mismatched_file_before_publication(self):
        self.state["epoch"] = 28
        with self.assertRaisesRegex(ValueError, "failed audit"):
            train.stage_resume(self.output, self.src, self.spec, 0)
        self.assertFalse((self.output / train.WEIGHTS).exists())
        self.assertFalse(list(self.output.glob("resume-*.json")))

    def test_reject_silent_reset_and_wrong_batch(self):
        verify = train.verify_restored
        verify(self.trainer, self.spec, (2.7e-5,), first_batch=0)
        with self.assertRaises(RuntimeError):
            verify(self.trainer, self.spec, None)
        with self.assertRaises(RuntimeError):
            verify(self.trainer, self.spec, (2.7e-5,), first_batch=1)
        for key, value in (("global_step", 0), ("world_size", 1), ("current_epoch", 29),
                           ("num_training_batches", 5), ("max_epochs", 130)):
            with self.subTest(key=key), patch.object(self.trainer, key, value):
                with self.assertRaises(RuntimeError):
                    verify(self.trainer, self.spec, (2.7e-5,), first_batch=0)

    def test_reject_missing_or_reset_optimizer_and_schedule(self):
        for obj, changes in ((self.opt, dict(state={})), (self.scheduler, dict(last_epoch=0)),
                             (self.opt["state"][81], dict(step=90689)),
                             (self.opt["state"][80], dict(exp_avg_sq=None)),
                             (self.opt["param_groups"][0], dict(lr=3e-5))):
            with self.subTest(change=changes), patch.dict(obj, changes), self.assertRaises(RuntimeError):
                train.verify_restored(self.trainer, self.spec, (2.7e-5,))

    def test_callbacks_check_before_first_update(self):
        class Trainer:
            def __init__(self, callbacks):
                self.callback = callbacks[-1]

        def run():
            cb = author.pl.Trainer().callback
            cb.on_load_checkpoint(self.trainer, None, self.state)
            cb.on_train_start(self.trainer, None)
            cb.on_train_batch_start(self.trainer, None, None, 0)
            self.trainer.strategy.barrier.assert_called_once()
            self.trainer.global_step += 1
            cb.on_train_batch_end(self.trainer, None, None, None, 0)
            cb.on_train_batch_start(self.trainer, None, None, 1)

        author = NS(run=run)
        env = dict(self.env, STABLEWM_HOME=str(self.root), LOCAL_RANK="0",
                   WORLD_SIZE="4", LOCAL_WORLD_SIZE="4")
        argv = ["train", "--src", str(self.root), "--name", self.output.name, "--full",
                "--resume-from", str(self.src), "--resume-sha256", self.spec["sha256"],
                "--expected-epoch", "30"]
        modules = dict(train_hyperbolic=author, lightning=NS(Trainer=Trainer, Callback=object,
                                                           seed_everything=Mock()))
        with (patch.dict("sys.modules", modules), patch.dict("os.environ", env),
              patch("sys.argv", argv), patch("sys.path", []),
              patch.object(train, "version", side_effect=["4.57.6", "0.0.6", "0.1.6"]),
              patch("shutil.disk_usage", return_value=NS(free=100 * 2**30)),
              redirect_stdout(StringIO()) as out):
            train.main()
        self.assertIn("RESUME_VERIFIED 0 31 90690", out.getvalue())
        rows = [json.loads(s) for s in (self.output / "progress.jsonl").read_text().splitlines()]
        self.assertEqual([(r["stage"], r["epoch"], r["step"]) for r in rows],
                         [("resume", 31, 90690), ("train", 31, 90691)])


if __name__ == "__main__":
    unittest.main()
