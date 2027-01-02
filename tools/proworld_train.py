"""Run the original ProWorld Cube training entry point in an isolated directory.

Keep the authors' model, losses, optimizer, split and per-device batch size.
For multiple GPUs use torchrun with one worker per GPU. The resulting short
checkpoints must never be used as a 100-epoch model. Explicit --full uses
the unshortened training schedule. To continue a verified full P04 run, use
torchrun --standalone with --resume-from FILE --resume-sha256 HEX
--expected-epoch N. N is the number of completed epochs, starting at 1.
Use a fresh cache run directory and keep the source snapshot immutable.
"""
import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from types import SimpleNamespace

if __package__:
    from . import proworld_resume_check as resume_check
else:
    import proworld_resume_check as resume_check


WEIGHTS = "lewm_hyperbolic_weights.ckpt"


def resume_options(args, env):
    """An explicit, complete set of resume arguments is mandatory for a restart."""
    values = args.resume_from, args.resume_sha256, args.expected_epoch
    if all(v is None for v in values):
        return None
    if not args.full or any(v is None for v in values):
        raise ValueError("Use --full, --resume-from, --resume-sha256 and --expected-epoch together")
    if (not 1 <= args.expected_epoch < resume_check.EPOCHS or
            not re.fullmatch(r"[0-9a-fA-F]{64}", args.resume_sha256)):
        raise ValueError("Expected 1-99 completed epochs and a SHA256 digest")
    run_id = env.get("TORCHELASTIC_RUN_ID", "")
    if run_id.lower() in ("", "none") or not env.get("MASTER_PORT"):
        raise ValueError("Resume with torchrun --standalone so workers share a fresh run ID")
    group = (run_id, env.get("TORCHELASTIC_RESTART_COUNT", "0"), env["MASTER_PORT"])
    token = hashlib.sha256(json.dumps(group).encode()).hexdigest()[:24]
    return dict(sha256=args.resume_sha256.lower(), epoch=args.expected_epoch,
                step=args.expected_epoch * resume_check.BATCHES, group=token)


def stage_resume(output, source, spec, rank, timeout=300):
    """Publish only a complete copy. No Hydra worker may create the directory early."""
    target = output / WEIGHTS
    marker = output / f"resume-{spec['group']}.json"
    if rank == 0:
        if not source.is_file():
            raise ValueError("Missing P04 snapshot")
        output.mkdir(exist_ok=False)
        pending = output / (WEIGHTS + ".partial")
        digest = hashlib.sha256()
        with source.open("rb") as src, pending.open("xb") as dst:
            for chunk in iter(lambda: src.read(2**20), b""):
                digest.update(chunk)
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
        if digest.hexdigest() != spec["sha256"]:
            raise ValueError("P04 snapshot digest mismatch")
        report = resume_check.inspect_file(pending, spec["epoch"])
        if not report["boundary_fields_match"] or report["sha256"] != spec["sha256"]:
            raise ValueError(f"P04 snapshot failed audit: {report['issues']}")
        pending.rename(target)
        tmp = marker.with_suffix(".partial")
        with tmp.open("x") as stream:
            json.dump(spec, stream)
        tmp.rename(marker)
    else:
        deadline = time.monotonic() + timeout
        while not marker.is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("No verified P04 snapshot from rank zero")
            time.sleep(.2)
    if json.loads(marker.read_text()) != spec:
        raise ValueError("Workers disagree about the P04 snapshot")
    with target.open("rb") as staged:
        if hashlib.file_digest(staged, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Invalid staged P04 checkpoint")


def optimizer_signature(optimizers, schedulers, step):
    """Compare the saved and restored AdamW groups and per-update schedule."""
    if (len(optimizers) != 1 or len(schedulers) != 1
            or schedulers[0].get("last_epoch") != step):
        raise RuntimeError("Unexpected P04 optimizer or scheduler step")
    opt = optimizers[0]
    groups = opt["param_groups"]
    slots = opt["state"]
    lrs = tuple(float(g["lr"]) for g in groups)
    if (len(slots) != resume_check.OPTIMIZER_ENTRIES or not lrs
            or not all(math.isfinite(v) and v >= 0 for v in lrs)):
        raise RuntimeError("Invalid P04 AdamW slots or learning rates")
    for state in slots.values():
        if (float(state["step"]) != step or state.get("exp_avg") is None
                or state.get("exp_avg_sq") is None):
            raise RuntimeError("Missing AdamW moments or wrong parameter step")
    return lrs


def verify_restored(trainer, spec, expected_lrs, *, first_batch=None):
    """Run on every rank. Reject a silent restart before the first optimizer update."""
    if (expected_lrs is None or trainer.world_size != 4 or trainer.global_step != spec["step"]
            or trainer.num_training_batches != resume_check.BATCHES
            or trainer.max_epochs != resume_check.EPOCHS):
        raise RuntimeError("P04 checkpoint was not restored at the expected step")
    if first_batch is not None and (first_batch != 0 or trainer.current_epoch != spec["epoch"]):
        raise RuntimeError("Unexpected first P04 batch or epoch after resume")
    lrs = optimizer_signature([o.state_dict() for o in trainer.optimizers],
                              [c.scheduler.state_dict() for c in trainer.lr_scheduler_configs],
                              spec["step"])
    if lrs != expected_lrs:
        raise RuntimeError("P04 learning rates changed during restore")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--name", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int)
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.29)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--expected-epoch", type=int)
    args = parser.parse_args()
    if args.steps is None:
        args.steps = 3
    for name, expected in (("transformers", "4.57.6"), ("stable-worldmodel", "0.0.6"),
                           ("stable-pretraining", "0.1.6")):
        if version(name) != expected:
            parser.error(f"Expected {name}=={expected}, got {version(name)}")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        parser.error("Use a new run name without path separators")
    if not (1 <= args.steps <= 128 and args.workers >= 0 and 0 < args.memory_fraction <= 1):
        parser.error("Invalid probe budget")
    src = args.src.resolve()
    cache = Path(os.environ["STABLEWM_HOME"]).resolve()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    size = int(os.environ.get("WORLD_SIZE", 1))
    if size != int(os.environ.get("LOCAL_WORLD_SIZE", 1)):
        parser.error("Use a single node")
    if args.full and size != 4:
        parser.error("This 100-epoch replication uses four workers")
    try:
        resume = resume_options(args, os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    output = cache / args.name
    if resume:
        stage_resume(output, args.resume_from.resolve(), resume, rank)
    elif rank == 0:
        output.mkdir(exist_ok=False)
    sys.path.insert(0, str(src))
    import torch
    import lightning as pl
    import train_hyperbolic as author

    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, rank)
    pl.seed_everything(42, workers=True)
    resume_verified = False

    class Progress(pl.Callback):
        saved_lrs = None

        def on_load_checkpoint(self, trainer, pl_module, checkpoint):
            if resume:
                report = resume_check.audit(checkpoint, resume["epoch"])
                if not report["boundary_fields_match"]:
                    raise RuntimeError(f"P04 load audit failed: {report['issues']}")
                self.saved_lrs = optimizer_signature(
                    checkpoint["optimizer_states"], checkpoint["lr_schedulers"], resume["step"])

        def on_train_start(self, trainer, pl_module):
            self.t0 = time.monotonic()
            if args.full and (trainer.num_training_batches != resume_check.BATCHES
                              or trainer.max_epochs != resume_check.EPOCHS):
                raise RuntimeError("Unexpected full schedule")
            if resume:
                verify_restored(trainer, resume, self.saved_lrs)
            else:
                self.record(trainer, "start")

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            nonlocal resume_verified
            if resume and not resume_verified:
                verify_restored(trainer, resume, self.saved_lrs, first_batch=batch_idx)
                trainer.strategy.barrier()
                print("RESUME_VERIFIED", rank, trainer.current_epoch + 1, trainer.global_step,
                      self.saved_lrs, flush=True)
                resume_verified = True
                self.record(trainer, "resume")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if (trainer.global_step in (1, 5, 10, 25) or trainer.global_step % 100 == 0
                    or (resume and trainer.global_step == resume["step"] + 1)):
                self.record(trainer, "train")

        def on_train_epoch_end(self, trainer, pl_module):
            self.record(trainer, "epoch_end")

        def record(self, trainer, stage):
            if not trainer.is_global_zero:
                return
            free = shutil.disk_usage(output).free / 2**30
            row = dict(stage=stage, epoch=trainer.current_epoch + 1, step=trainer.global_step,
                       batches=trainer.num_training_batches, elapsed=round(time.monotonic() - self.t0, 2),
                       free_gib=round(free, 2), workers=trainer.world_size)
            for key in ("fit/loss_step", "fit/loss_epoch", "validate/loss_epoch"):
                value = trainer.callback_metrics.get(key)
                if value is not None:
                    row[key] = float(value)
            print("TRAIN_PROGRESS", json.dumps(row), flush=True)
            with (output / "progress.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            if free < 40:
                raise OSError("Less than 40 GiB free in the checkpoint directory")

    # Instrument only the launcher. No replacement of model or training steps.
    class LoggedTrainer(pl.Trainer):
        def __init__(self, *a, **kw):
            kw["callbacks"] = [*(kw.get("callbacks") or []), Progress()]
            super().__init__(*a, **kw)

    author.pl = SimpleNamespace(Trainer=LoggedTrainer)
    sys.argv = [
        str(src / "train_hyperbolic.py"), "--config-path", str(src / "config/train"),
        f"subdir={args.name}", f"hydra.run.dir={output}/hydra{rank}", "seed=42",
        "data.dataset.num_steps=6", "+data_loading.use_sharded_dataset=false",
        "wandb.enabled=false", "trainer.accelerator=gpu", f"trainer.devices={size}",
        "trainer.precision=bf16-mixed", f"num_workers={args.workers}",
        "loader.prefetch_factor=1", "+trainer.enable_progress_bar=false",
    ]
    if not args.full:
        sys.argv.extend([f"+trainer.limit_train_batches={args.steps}",
                         "+trainer.limit_val_batches=1", f"+trainer.max_steps={args.steps}"])
    if size > 1:
        sys.argv.append("+trainer.strategy=ddp")
    start = time.monotonic()
    author.run()
    if resume and not resume_verified:
        raise RuntimeError("P04 returned without starting the expected batch")
    print("Training returned", rank, "seconds", time.monotonic() - start,
          "peak GiB", torch.cuda.max_memory_allocated(rank) / 2**30, flush=True)


if __name__ == "__main__":
    main()
