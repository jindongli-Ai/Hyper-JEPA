"""Fit P22 on Protocol A training windows, then evaluate one arm per process.

Use fit --src SRC --root NEW_DIR, then run --src SRC --root DIR
--reference P10_DIR --heads P11_JSON --mode MODE --count N.
The reference directory contains eval2 and eval50. See docs/PROWORLD.md.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import proworld_proposal as proposal
    from . import proworld_shift as shift
else:
    import proworld_proposal as proposal
    import proworld_shift as shift


TRAIN_SHA = "1ce3db8fde5b72dbcc3008d09db6e5cb4a93847da25ba152dbb9d0b98f57106c"
MODES = ("identity", "separate", "joint")
COORDS = (2, 4, 7, 9, 12, 14, 17, 19, 22, 24)


def first_blocks(actions, offsets, indices):
    """Use the first five original commands, not five frames spaced by five steps."""
    if (actions.shape != (201 * len(offsets), 5) or indices.ndim != 1
            or indices.dtype.kind not in "iu" or not len(indices)
            or indices.min() < 0 or indices.max() >= 172 * len(offsets)):
        raise ValueError("Unexpected Cube training window layout")
    np.testing.assert_array_equal(offsets, 201 * np.arange(len(offsets)))
    episodes, starts = np.divmod(indices, 172)
    rows = offsets[episodes] + starts
    return actions[rows[:, None] + np.arange(5)]


def fit(args):
    import h5py
    import hdf5plugin  # noqa: F401
    from omegaconf import OmegaConf
    import torch
    import train_hyperbolic as author

    root = Path(os.environ["STABLEWM_HOME"])
    cfg = OmegaConf.load(root / "p04_seed42/config.yaml")
    data = cfg.data.dataset
    if (cfg.train_split, cfg.seed, data.frameskip, data.num_steps, data.name) != (
            .9, 42, 5, 6, "ogbench/cube_single_expert"):
        raise ValueError("P04 configuration does not match")
    # Keep the original floating point subtraction. 0.1 changes the split size.
    train, val = author.spt.data.random_split(
        range(1720000), lengths=[cfg.train_split, 1 - cfg.train_split],
        generator=torch.Generator().manual_seed(cfg.seed))
    ix = np.asarray(train.indices, dtype="<i8")
    if ((len(train), len(val)) != (1548001, 171999)
            or not np.all(np.bincount(np.r_[ix, val.indices], minlength=1720000) == 1)
            or hashlib.sha256(ix.tobytes()).hexdigest() != TRAIN_SHA):
        raise ValueError("Unexpected P04 training window indices")
    with h5py.File(root / "ogbench/cube_single_expert.h5", "r") as h:
        np.testing.assert_array_equal(h["ep_len"][:], np.full(10000, 201))
        blocks = first_blocks(h["action"][:], h["ep_offset"][:], ix)
    factors = {mode: proposal.factor(blocks, mode) for mode in MODES}
    args.root.mkdir(parents=True, exist_ok=False)
    with (args.root / "factors.npz").open("xb") as f:
        np.savez(f, training_sha=TRAIN_SHA, **factors)
    corr = 2 * factors["joint"] @ factors["joint"].T - np.eye(10)
    print("P22_FIT", len(ix), len(val), TRAIN_SHA, "max abs cross", abs(corr[::2, 1::2]).max())


class FirstBlock:
    def __init__(self, factor, mode):
        if mode not in MODES or factor.shape != (10, 10) or not np.isfinite(factor).all():
            raise ValueError("P22 factor")
        np.testing.assert_allclose(factor, np.tril(factor), atol=1e-10)
        cov = factor @ factor.T
        np.testing.assert_allclose(np.diag(cov), 1., atol=1e-8)
        if mode == "identity":
            np.testing.assert_array_equal(factor, np.eye(10))
        elif mode == "separate":
            np.testing.assert_allclose(cov[::2, 1::2], 0., atol=1e-10)
        elif np.max(abs(cov[::2, 1::2])) <= 1e-10:
            raise ValueError("Joint factor has no cross-axis covariance")
        self.mode, self.factor, self.calls = mode, factor, 0

    def __call__(self, eps):
        import torch
        if eps.shape != (1, 300, 5, 25):
            raise ValueError("P22 requires the audited 300-candidate solver")
        if self.calls == 0:
            self.index = torch.tensor(COORDS, device=eps.device)
            self.mapping = torch.as_tensor(self.factor, device=eps.device, dtype=eps.dtype).T.contiguous()
        block = eps[:, :, 0]
        raw = block.index_select(-1, self.index)
        value = raw @ self.mapping
        if self.calls == 0:
            np.testing.assert_allclose(value.cpu().numpy(), raw.cpu().numpy() @ self.factor.T,
                                       atol=2e-6, rtol=1e-5)
            if self.mode == "identity" and not torch.equal(value, raw):
                raise ValueError("Identity transform changed proposal noise")
        block.index_copy_(-1, self.index, value)
        self.calls += 1
        return eps


def run(args):
    import torch
    if __package__:
        from .proworld_ar1 import correlated_sampling
    else:
        from proworld_ar1 import correlated_sampling

    if args.mode != "identity" and args.count != 50:
        raise ValueError("Only the identity arm uses a smoke test")
    for n in (2, 50):
        if n < args.count or args.mode != "identity":
            gate = args.root / "identity" / f"eval{n}"
            if not (gate / "P22_OK").is_file():
                raise ValueError(f"Complete identity eval{n} first")
            info = json.loads((gate / "shift.json").read_text())
            if info["reference_25"]["same"] != n:
                raise ValueError("Unmatched identity prefix")
    args.out = args.root / args.mode / f"eval{args.count}"
    args.reference = args.reference / f"eval{args.count}"
    file = args.root / "factors.npz"
    with np.load(file, allow_pickle=False) as data:
        if str(data["training_sha"]) != TRAIN_SHA:
            raise ValueError("Training split mismatch")
        transforms = {m: FirstBlock(data[m], m) for m in MODES}
        separate, joint = (data[m] @ data[m].T for m in ("separate", "joint"))
        for i in (0, 1):
            np.testing.assert_allclose(separate[i::2, i::2], joint[i::2, i::2], atol=1e-10)
        transform = transforms[args.mode]

    @contextmanager
    def sampling(solver):
        with correlated_sampling(solver, 0, transform=transform) as counter:
            yield
        if (counter.solves, counter.draws, transform.calls) != (2, 60*args.count, 60*args.count):
            raise ValueError("P22 search budget")
        log = dict(planner="P22", mode=args.mode, seed=42, solves=counter.solves,
                   draws=counter.draws, solver_sha=counter.source_sha, training_sha=TRAIN_SHA,
                   factors_sha=hashlib.sha256(file.read_bytes()).hexdigest())
        with (args.out / "planner.json").open("x") as f:
            json.dump(log, f, indent=2)

    torch.cuda.set_per_process_memory_fraction(.29)
    result = shift.evaluate(args, sampling=sampling)
    if args.mode == "identity" and result["reference_25"]["same"] != args.count:
        raise ValueError("Identity prefix mismatch")
    with np.load(args.out / "private.npz") as data:
        print("P22_RESULT", args.mode, args.count, data["error"][:, 0].mean(), result)
    (args.out / "P22_OK").touch(exist_ok=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("stage", choices=("fit", "run"))
    for key in ("src", "root", "reference", "heads"):
        parser.add_argument("--" + key, type=Path, required=key in ("src", "root"))
    parser.add_argument("--count", type=int, choices=(2, 50))
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.stage == "run" and None in (args.count, args.mode, args.heads, args.reference):
        parser.error("run requires --count --mode --heads --reference")
    sys.path.insert(0, str(args.src.resolve()))
    (fit if args.stage == "fit" else run)(args)
