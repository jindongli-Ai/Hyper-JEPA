"""Publish P04 epoch snapshots without modifying the running trainer.

Use --run CACHE/p04_seed42 --out PERSISTENT/snapshots for one attempt.
Add --hours 24 to poll every minute. Use a trusted, local training run
and a persistent filesystem that supports atomic directory renames.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time

if __package__:
    from . import proworld_resume_check as check
else:
    import proworld_resume_check as check


WEIGHTS = "lewm_hyperbolic_weights.ckpt"
MIN_FREE = 12 * 2**30
STABLE_SECONDS = 35


def latest(run):
    """Keep the log through the last complete epoch, excluding later partial work."""
    raw = (run / "progress.jsonl").read_bytes()
    end = 0
    last = None
    for line in raw.splitlines(keepends=True):
        end += len(line)
        try:
            row = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not line.endswith(b"\n"):
                break  # Writer is still appending the last record.
            raise
        if row.get("stage") == "epoch_end":
            last = row, end
    if last is None:
        raise ValueError("no_complete_epoch")
    row, end = last
    epoch, step = check.number(row.get("epoch")), check.number(row.get("step"))
    if (epoch is None or not 1 <= epoch <= check.EPOCHS or step != epoch * check.BATCHES
            or row.get("workers", 4) != 4 or row.get("batches", check.BATCHES) != check.BATCHES):
        raise ValueError("invalid_epoch_end")
    return epoch, step, raw[:end]


def snapshot(run, out, *, wait=False):
    epoch, step, log = latest(run)
    target = out / f"e{epoch:03d}"
    if os.path.lexists(target):
        # Never repair, replace or remove a pre-existing snapshot.
        if not (target / "ready.json").is_file():
            raise FileExistsError("incomplete_destination")
        ready = json.loads((target / "ready.json").read_bytes())
        if ready["epoch"] != epoch or ready["step"] != step:
            raise ValueError("destination_mismatch")
        return dict(status="already_present", epoch=epoch, step=step)

    src = run / WEIGHTS
    age = time.time() - src.stat().st_mtime
    if wait and 0 <= age < STABLE_SECONDS:
        time.sleep(STABLE_SECONDS - age)
    if time.time() - src.stat().st_mtime < STABLE_SECONDS:
        return dict(status="waiting_for_stable_file", epoch=epoch)
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < MIN_FREE:
        raise OSError("low_space")
    report = check.inspect_file(src, epoch)
    if not report["boundary_fields_match"] or report["global_step"] != step:
        return dict(status="checkpoint_mismatch", epoch=epoch, issues=report["issues"])

    config = (run / "config.yaml").read_bytes()
    if not config.strip():
        raise ValueError("empty_config")
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=out))
    copy = staging / WEIGHTS
    with src.open("rb") as source, copy.open("xb") as dest:
        shutil.copyfileobj(source, dest, length=2**20)
    with copy.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != report["sha256"] or copy.stat().st_size != report["size_bytes"]:
        raise RuntimeError("copy_mismatch")
    (staging / "config.yaml").write_bytes(config)
    (staging / "progress.jsonl").write_bytes(log)
    ready = dict(epoch=epoch, step=step, sha256=digest, bytes=report["size_bytes"],
                 optimizer_slots=report["populated_parameters"][0],
                 lr_step=report["scheduler_last_epoch"][0],
                 saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    with (staging / "ready.json").open("x", encoding="utf-8") as f:
        json.dump(ready, f)
    if os.path.lexists(target):
        raise FileExistsError("destination_appeared")
    staging.rename(target)
    return dict(status="saved", **ready)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hours", type=float)
    args = parser.parse_args()
    if args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0):
        parser.error("--hours must be positive")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    deadline = time.monotonic() + (args.hours or 0) * 3600
    while True:
        start = time.monotonic()
        try:
            result = snapshot(args.run, args.out, wait=args.hours is None)
        except Exception as exc:
            detail = str(exc) if str(exc) in {
                "no_complete_epoch", "invalid_epoch_end", "empty_config", "incomplete_destination",
                "destination_mismatch", "low_space", "copy_mismatch", "destination_appeared"
            } else type(exc).__name__
            result = dict(status="error", detail=detail)
        print(json.dumps(result), flush=True)
        ok = result["status"] in ("saved", "already_present")
        if args.hours is None or (ok and result["epoch"] == check.EPOCHS):
            return 0 if ok else 1
        wait = min(start + 60, deadline) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        if time.monotonic() >= deadline:
            return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
