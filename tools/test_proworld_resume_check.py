"""P04 synthetic structural checks. No real model, PyTorch or GPU required."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from tools import proworld_resume_check as check


def fixture():
    def counts(n):
        return dict(ready=n, started=n, processed=n, completed=n)

    # Match the observed P04 epoch 30 Lightning structure, without model tensors.
    epoch = dict(counts(30), completed=29)
    progress = {"epoch_progress": {"current": epoch.copy(), "total": epoch.copy()},
                "epoch_loop.batch_progress": {"current": counts(3023), "total": counts(90690),
                                              "is_last_batch": True}}
    return dict(epoch=29, global_step=90690, state_dict={str(i): 0 for i in range(313)},
                optimizer_states=[dict(state={i: {"step": 90690} for i in range(303)},
                                       param_groups=[dict(params=list(range(303)))])],
                lr_schedulers=[{"last_epoch": 90690}], loops={"fit_loop": progress},
                callbacks={"CPUOffloadCallback": {}, "ModelCheckpoint{'monitor': None}": {}})


class ResumeCheck(unittest.TestCase):
    def test_boundary_and_conventions(self):
        x = fixture()
        for done in (29, 30):
            for value in x["loops"]["fit_loop"]["epoch_progress"].values():
                value["completed"] = done
            result = check.audit(x, 30)
            self.assertTrue(result["boundary_fields_match"])
            self.assertFalse(result["resume_tested"])
            self.assertFalse(result["rng_field_present"])
            self.assertEqual(result["optimizer_count"], 1)
            self.assertEqual(result["populated_parameters"], [303])
            self.assertEqual(result["scheduler_last_epoch"], [90690])
        self.assertFalse(check.audit(x, 29)["boundary_fields_match"])
        for key, value in (("global_step", 90689), ("global_step", 0), ("epoch", 30),
                           ("global_step", 305323), ("epoch", True)):
            with self.subTest(key=key, value=value):
                self.assertFalse(check.audit({**x, key: value})["boundary_fields_match"])

    def test_missing_or_partial_fields(self):
        x = fixture()
        issues = check.audit({"state_dict": x["state_dict"]})["issues"]
        self.assertIn("missing_or_empty_optimizer_state", issues)
        self.assertIn("missing_or_empty_scheduler_state", issues)
        self.assertIn("missing_fit_progress", issues)
        for key, value in (("optimizer_states", [{}]), ("lr_schedulers", []),
                           ("lr_schedulers", [{}]), ("state_dict", {}), ("loops", None),
                           ("lr_schedulers", [{"last_epoch": 30}]), ("callbacks", {})):
            with self.subTest(key=key):
                self.assertFalse(check.audit({**x, key: value})["boundary_fields_match"])
        x["optimizer_states"][0]["state"][0] = {}
        self.assertIn("missing_or_empty_optimizer_state", check.audit(x)["issues"])
        x["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"]["completed"] = 11
        self.assertIn("fit_progress_mismatch", check.audit(x)["issues"])

    def test_inconsistent_fit_and_optimizer(self):
        for key in ("total", "current"):
            x = fixture()
            x["loops"]["fit_loop"]["epoch_loop.batch_progress"][key]["started"] -= 1
            self.assertIn("fit_progress_mismatch", check.audit(x)["issues"])
        x = fixture()
        x["loops"]["fit_loop"]["epoch_loop.batch_progress"]["is_last_batch"] = False
        self.assertIn("fit_progress_mismatch", check.audit(x)["issues"])
        x = fixture()
        x["state_dict"].pop("0")
        self.assertIn("unexpected_model_entries", check.audit(x)["issues"])
        x = fixture()
        x["optimizer_states"][0]["param_groups"][0]["params"][1] = 0
        self.assertIn("optimizer_parameter_mismatch", check.audit(x)["issues"])

    def test_read_only_load_and_changed_file(self):
        loader = Mock(return_value=fixture())
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"torch": Mock(load=loader)}):
            path = Path(tmp) / "test.ckpt"
            path.write_bytes(b"fixture")
            result = check.inspect_file(path, 30)
            self.assertTrue(result["boundary_fields_match"])
            self.assertEqual(result["sha256"], hashlib.sha256(b"fixture").hexdigest())
            self.assertEqual(loader.call_args.kwargs, dict(map_location="cpu", weights_only=True))
            self.assertEqual(loader.call_args.args[0].mode, "rb")
            loader.side_effect = lambda *a, **kw: path.write_bytes(b"updated fixture")
            with self.assertRaises(RuntimeError):
                check.inspect_file(path)

    def test_failed_read_does_not_print_paths(self):
        out = StringIO()
        with TemporaryDirectory() as tmp, patch("sys.argv", ["check", tmp]), redirect_stdout(out):
            self.assertEqual(check.main(), 2)
            self.assertNotIn(tmp, out.getvalue())
            self.assertFalse(json.loads(out.getvalue())["inspected"])
