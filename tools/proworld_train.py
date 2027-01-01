"""Run the original ProWorld Cube training entry point in an isolated directory.

Keep the authors' model, losses, optimizer, split and per-device batch size.
For multiple GPUs use torchrun with one worker per GPU. The resulting short
checkpoints must never be used as a 100-epoch model. Explicit --full uses
the unshortened training schedule. It does not resume a probe.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--name", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int)
    mode.add_argument("--full", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.29)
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
    output = cache / args.name
    if rank == 0:
        output.mkdir(exist_ok=False)
    sys.path.insert(0, str(src))
    import torch
    import lightning as pl
    import train_hyperbolic as author

    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, rank)
    pl.seed_everything(42, workers=True)

    class Progress(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            self.t0 = time.monotonic()
            self.record(trainer, "start")
            if args.full and (trainer.num_training_batches != 3023 or trainer.max_epochs != 100):
                raise RuntimeError("Unexpected full schedule")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.global_step in (1, 5, 10, 25) or trainer.global_step % 100 == 0:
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
    print("Training returned", rank, "seconds", time.monotonic() - start,
          "peak GiB", torch.cuda.max_memory_allocated(rank) / 2**30, flush=True)


if __name__ == "__main__":
    main()
