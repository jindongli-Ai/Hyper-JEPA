"""Run short, isolated checks of the original ProWorld Cube training entry point.

Keep the authors' model, losses, optimizer, split and per-device batch size.
For multiple GPUs use torchrun with one worker per GPU. The resulting short
checkpoints must never be used as a 100-epoch model.
"""
import argparse
import os
from pathlib import Path
import re
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.29)
    args = parser.parse_args()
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
    sys.argv = [
        str(src / "train_hyperbolic.py"), "--config-path", str(src / "config/train"),
        f"subdir={args.name}", f"hydra.run.dir={output}/hydra{rank}", "seed=42",
        "data.dataset.num_steps=6", "+data_loading.use_sharded_dataset=false",
        "wandb.enabled=false", "trainer.accelerator=gpu", f"trainer.devices={size}",
        "trainer.precision=bf16-mixed", f"num_workers={args.workers}",
        "loader.prefetch_factor=1", f"+trainer.limit_train_batches={args.steps}",
        "+trainer.limit_val_batches=1", f"+trainer.max_steps={args.steps}",
        "+trainer.enable_progress_bar=false",
    ]
    if size > 1:
        sys.argv.append("+trainer.strategy=ddp")
    start = time.monotonic()
    author.run()
    print("Probe returned", rank, "seconds", time.monotonic() - start,
          "peak GiB", torch.cuda.max_memory_allocated(rank) / 2**30, flush=True)


if __name__ == "__main__":
    main()
