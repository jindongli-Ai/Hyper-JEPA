"""Read one trusted, closed P04 Lightning checkpoint on CPU and print JSON.

--expected-epoch uses the one-based completed epoch in progress.jsonl.
Exit 0 means the inspected fields match an epoch boundary. Exit 1 means
review the fields. Exit 2 means the file could not be inspected safely.
This does not restore a trainer or prove that a restart is equivalent.
"""
import argparse
from collections.abc import Mapping
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import warnings


BATCHES = 3023
EPOCHS = 100
# The full Lightning checkpoint includes additional training buffers.
MODEL_ENTRIES = 313
OPTIMIZER_ENTRIES = 303


def number(x):
    return int(x) if isinstance(x, Integral) and not isinstance(x, bool) else None


def mapping(x):
    return x if isinstance(x, Mapping) else {}


def sequence(x):
    return x if isinstance(x, (list, tuple)) else ()


def counters(progress):
    return tuple(number(mapping(progress).get(k))
                 for k in ("ready", "started", "processed", "completed"))


def audit(checkpoint, expected_epoch=None):
    """Check a Lightning mapping. Do not emit arbitrary checkpoint contents."""
    ck = mapping(checkpoint)
    problems = []
    step = number(ck.get("global_step"))
    epoch = number(ck.get("epoch"))
    completed = None
    if step is not None and 0 < step <= EPOCHS * BATCHES and step % BATCHES == 0:
        completed = step // BATCHES
    else:
        problems.append("missing_or_nonboundary_global_step")
    if epoch is None or not 0 <= epoch < EPOCHS or epoch + 1 != completed:
        problems.append("epoch_step_mismatch")
    if expected_epoch is not None and (number(expected_epoch) is None or completed != expected_epoch):
        problems.append("unexpected_completed_epoch")

    model = mapping(ck.get("state_dict"))
    if not model:
        problems.append("missing_model_state")
    elif len(model) != MODEL_ENTRIES:
        problems.append("unexpected_model_entries")
    optimizers = sequence(ck.get("optimizer_states"))
    populated = []
    for raw in optimizers:
        opt = mapping(raw)
        state = mapping(opt.get("state"))
        groups = sequence(opt.get("param_groups"))
        # P04 uses a stateful optimizer. A list containing an empty state is insufficient.
        params = [number(p) for g in groups for p in sequence(mapping(g).get("params"))]
        used = {p for p in params if p is not None and mapping(state.get(p))}
        populated.append(len(used))
        if None in params or len(set(params)) != len(params) or used != set(state):
            problems.append("optimizer_parameter_mismatch")
    if not populated or any(n < OPTIMIZER_ENTRIES for n in populated):
        problems.append("missing_or_empty_optimizer_state")
    elif populated != [OPTIMIZER_ENTRIES]:
        problems.append("unexpected_optimizer_layout")
    schedulers = sequence(ck.get("lr_schedulers"))
    last_epochs = [number(mapping(s).get("last_epoch")) for s in schedulers]
    if not schedulers or not all(mapping(s) for s in schedulers):
        problems.append("missing_or_empty_scheduler_state")
    elif last_epochs != [step]:
        # The scheduler advances once per optimizer step in P04.
        problems.append("scheduler_step_mismatch")

    fit = mapping(mapping(ck.get("loops")).get("fit_loop"))
    epochs = mapping(fit.get("epoch_progress"))
    batches = mapping(fit.get("epoch_loop.batch_progress"))
    current_epoch, total_epoch = (counters(epochs.get(k)) for k in ("current", "total"))
    current_batch, total_batch = (counters(batches.get(k)) for k in ("current", "total"))
    is_last = batches.get("is_last_batch") is True
    if not epochs or not batches:
        problems.append("missing_fit_progress")
    elif (completed is None or total_epoch != current_epoch
          or current_epoch[:3] != (completed,) * 3
          or current_epoch[3] not in (completed - 1, completed)
          or total_batch != (step,) * 4 or current_batch != (BATCHES,) * 4 or not is_last):
        # P04 saves inside the epoch-end hook before incrementing completed.
        problems.append("fit_progress_mismatch")
    callbacks = mapping(ck.get("callbacks"))
    if not any("ModelCheckpoint" in str(k) for k in callbacks):
        problems.append("missing_checkpoint_callback")

    return dict(lightning_epoch_zero_based=epoch, global_step=step,
                completed_epoch_from_step=completed, expected_epoch=expected_epoch,
                model_entries=len(model), optimizer_count=len(optimizers),
                populated_parameters=populated, scheduler_count=len(schedulers),
                scheduler_last_epoch=last_epochs,
                fit_epochs_processed=current_epoch[2], fit_epochs_completed=current_epoch[3],
                fit_batches_completed=current_batch[3], fit_batches_total=total_batch[3],
                is_last_batch=is_last, callbacks_present=bool(callbacks),
                cpu_offload_callback=any("CPUOffloadCallback" in str(k) for k in callbacks),
                rng_field_present=any(k in ck for k in ("rng_state", "rng_states", "rng_state_dict")),
                issues=problems, boundary_fields_match=not problems,
                resume_tested=False)


def inspect_file(path, expected_epoch=None):
    """Hash and load the same file descriptor. Reject concurrent changes or replacement."""
    def signature(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns

    if not path.is_file():
        raise ValueError("Expected one regular file")
    import torch
    with path.open("rb") as f:
        before = os.fstat(f.fileno())
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
        if (signature(before) != signature(os.fstat(f.fileno()))
                or signature(before) != signature(path.stat())):
            raise RuntimeError("Checkpoint changed during inspection")
    return dict(audit(state, expected_epoch), sha256=digest, size_bytes=before.st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="One trusted local checkpoint")
    parser.add_argument("--expected-epoch", type=int)
    args = parser.parse_args()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = inspect_file(args.checkpoint, args.expected_epoch)
    except Exception as err:
        # File names, paths and deserializer diagnostics belong in the private environment.
        print(json.dumps(dict(error=type(err).__name__, inspected=False, resume_tested=False)))
        return 2
    print(json.dumps(result, allow_nan=False))
    return 0 if result["boundary_fields_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
