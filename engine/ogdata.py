"""Windowed RGB OGBench data, without a torch or simulator dependency.

Use the raw NPZ, not ogbench.load_dataset()'s shifted terminal array.
Source https://github.com/seohongpark/ogbench/blob/master/ogbench/utils.py
Files at https://rail.eecs.berkeley.edu/datasets/ogbench/:
    visual-cube-single-play-v0.npz     visual-scene-play-v0.npz
    visual-cube-single-play-v0-val.npz visual-scene-play-v0-val.npz

    python ogdata.py data/visual-cube-single-play-v0.npz --split dev --count 50
    python ogdata.py data/visual-scene-play-v0.npz --goal-offset 50 --cache-dir cache --check

With --manifest windows.jsonl the CLI writes deterministic environment reset
rows. The classifier input only contains pixels and actions. qpos, qvel and
button_states must be restored separately by the evaluator.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np


@contextlib.contextmanager
def _writer_lock(path):
    """Serialize extraction in Linux GPU workers. Replacements are atomic."""
    with path.open("a+b") as f:
        if os.name == "posix":
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _unpack(path, cache_dir, name):
    """Stream a fixed member out of NPZ. No full RGB array in Python RAM."""
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        member = z.getinfo(name + ".npy")
        # Different OGBench releases can have the same filename.
        ident = (str(path.resolve()), path.stat().st_mtime_ns, member.file_size, member.CRC)
        key = hashlib.sha256(repr(ident).encode()).hexdigest()[:16]
        out = cache_dir / f"{path.stem}.{name}.{key}.npy"
        with _writer_lock(out.with_suffix(".lock")):
            if out.exists() and out.stat().st_size == member.file_size:
                return out
            tmp = tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".partial", delete=False)
            try:
                with tmp, z.open(member) as src:
                    shutil.copyfileobj(src, tmp, length=8 * 1024 * 1024)
                if Path(tmp.name).stat().st_size != member.file_size:
                    raise IOError("Short read extracting " + name)
                os.replace(tmp.name, out)
            finally:
                if os.path.exists(tmp.name):
                    os.unlink(tmp.name)
        return out


def _episodes(terminals):
    terminal = np.asarray(terminals)
    if terminal.ndim == 2 and terminal.shape[1] == 1:
        terminal = terminal[:, 0]
    if terminal.ndim != 1 or not len(terminal) or terminal[-1] != 1:
        raise ValueError("Expected terminal flags with final state marked")
    if not np.all((terminal == 0) | (terminal == 1)):
        raise ValueError("Terminal flags must be binary")
    ends = np.flatnonzero(terminal).astype(np.int64)
    return np.r_[np.int64(0), ends[:-1] + 1], ends


def _select(path, split, size, seed, dev_fraction):
    if split not in {"all", "train", "dev", "test"}:
        raise ValueError(f"Invalid split {split!r}")
    if split == "test" and not path.stem.endswith("-val"):
        raise ValueError("test uses the separate official *-val.npz")
    if split in ("train", "dev") and path.stem.endswith("-val"):
        raise ValueError("Keep the official *-val.npz sealed for testing")
    if split in ("test", "all"):
        return np.arange(size)
    if not 0 < dev_fraction < 1 or size < 2:
        raise ValueError("Train/dev requires >=2 episodes and 0<dev_fraction<1")
    order = np.random.default_rng(seed).permutation(size)
    cut = min(size - 1, max(1, round(size * dev_fraction)))
    return np.sort(order[:cut] if split == "dev" else order[cut:])


class OGDataset:
    """Map-style dataset for torch DataLoader. All row indices are NPZ row IDs.

    For history=3, block=5, delta=2 and goal_offset=25, frames are indexed
    [t-10,t-5,t,t+5,t+10,t+25] and the first 15 actions start at t-10.
    'actions' has shape (3,5*action_dim) and leads up to the next frame t+5.
    Only the first three frames and action blocks are predictor inputs.
    'frames' remain uint8 HWC. Actions are raw float32, unnormalized.
    Keep split seed fixed across model runs, never use the training RNG for it.
    """
    def __init__(self, path, split="train", goal_offset=25, block=5, history=3,
                 seed=42, cache_dir=None, delta=2, stride=1, dev_fraction=0.1):
        self.path = Path(path).expanduser()
        self.seed, self.split = int(seed), split
        self.block = int(block)
        self.history = int(history)
        self.goal_offset = int(goal_offset)
        self.delta = int(delta)
        self.cache_dir = cache_dir
        if min(self.block, self.history, self.delta, int(stride)) < 1:
            raise ValueError("block, history, delta and stride must be positive")
        if self.goal_offset <= self.delta * self.block:
            raise ValueError("Goal must follow the child in environment steps")
        with np.load(self.path, allow_pickle=False) as data:
            begins, ends = _episodes(data["terminals"])
            self.fields = tuple(data.files)
            self.actions = data["actions"].astype(np.float32, copy=False)
        self.begins, self.ends = begins, ends
        self.episode_ids = _select(self.path, split, len(begins), self.seed, dev_fraction)
        self.episode = np.repeat(np.arange(len(begins), dtype=np.int32), ends - begins + 1)
        self.step = (np.arange(len(self.episode)) - begins[self.episode]).astype(np.int32)
        if self.actions.ndim != 2 or len(self.actions) != len(self.episode):
            raise ValueError("Expected actions[raw_rows, action_dim]")
        if not np.isfinite(self.actions[self.step != (ends-begins)[self.episode]]).all():
            raise ValueError("Nonfinite values in nonterminal actions")
        self.action_dim = self.actions.shape[-1]
        self._past = (self.history - 1) * self.block
        self._frame_offsets = np.array(
            list(range(-self._past, 1, self.block)) +
            [self.block, self.delta * self.block, self.goal_offset], np.int64)
        self._triplet_offsets = np.array([0, self.delta * self.block, self.goal_offset], np.int64)
        self.starts = np.concatenate([
            np.arange(begins[e] + self._past, ends[e] - self.goal_offset + 1, int(stride),
                      dtype=np.int64) for e in self.episode_ids])
        if not len(self.starts):
            raise ValueError("No valid windows in this split")
        self._obs = None

    @property
    def observations(self):
        """Access lazily, so manifest creation never decompresses the RGB array."""
        if self._obs is None:
            if self.cache_dir is None:
                with np.load(self.path, allow_pickle=False) as data:
                    x = data["observations"]
            else:
                p = _unpack(self.path, self.cache_dir, "observations")
                x = np.load(p, mmap_mode="r", allow_pickle=False)
            if x.ndim != 4 or x.shape[-1] != 3 or x.dtype != np.uint8:
                raise ValueError(f"Expected visual-* uint8 [N,H,W,3], got {x.dtype} {x.shape}")
            if len(x) != len(self.episode):
                raise ValueError("Malformed OGBench RGB row count")
            self._obs = x
        return self._obs

    def __getstate__(self):
        state = vars(self).copy()
        state["_obs"] = None  # reopen on spawn instead of pickling the entire dataset
        return state

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        t = int(self.starts[i])
        return {
            "frames": self.observations[t + self._frame_offsets],
            "actions": self.actions[t - self._past:t + self.block].reshape(self.history, -1),
            "episode": int(self.episode[t]),
            "step": int(self.step[t]),
            "index": t,
            "triplet": t + self._triplet_offsets,
        }

    @property
    def triplets(self):
        return self.starts[:, None] + self._triplet_offsets

    def windows(self, count, seed=20261230):
        """Unique evaluation starts, balanced across episodes, independent of training seed."""
        if not 1 <= count <= len(self):
            raise ValueError(f"count should be 1..{len(self)}")
        rng = np.random.default_rng(seed)
        boundaries = np.flatnonzero(np.diff(self.episode[self.starts])) + 1
        groups = [rng.permutation(v) for v in np.split(self.starts, boundaries)]
        result = []
        depth = 0
        while len(result) < count:
            for j in rng.permutation(len(groups)):
                if depth >= len(groups[j]):
                    continue
                t = int(groups[j][depth])
                result.append(dict(dataset=self.path.name, split=self.split,
                                   split_seed=self.seed, window_seed=int(seed),
                                   episode=int(self.episode[t]), step=int(self.step[t]),
                                   start=t, goal=t+self.goal_offset, goal_offset=self.goal_offset,
                                   env_seed=int(rng.integers(2**31)),
                                   planner_seed=int(rng.integers(2**31))))
                if len(result) == count:
                    return result
            depth += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test", "all"])
    parser.add_argument("--goal-offset", type=int)
    parser.add_argument("--block", type=int, default=5)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--window-seed", type=int, default=20261230)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--check", action="store_true", help="Also load the RGB array")
    args = parser.parse_args()
    offset = args.goal_offset
    if offset is None:
        offset = 50 if "scene" in args.path.name else 25
    ds = OGDataset(args.path, split=args.split, goal_offset=offset, block=args.block,
                   history=args.history, seed=args.split_seed, cache_dir=args.cache_dir,
                   stride=args.stride)
    stats = dict(file=args.path.name, split=ds.split, fields=ds.fields, total_rows=len(ds.actions),
                 selected_episodes=len(ds.episode_ids), n_windows=len(ds), action_dim=ds.action_dim,
                 goal_offset=ds.goal_offset)
    if args.check:
        stats.update(frame_shape=ds[0]["frames"].shape, action_shape=ds[0]["actions"].shape)
    if args.manifest:
        rows = ds.windows(args.count, args.window_seed)
        with args.manifest.open("x", encoding="utf8") as out:
            for row in rows:
                out.write(json.dumps(row) + "\n")
        stats["manifest_count"] = len(rows)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
