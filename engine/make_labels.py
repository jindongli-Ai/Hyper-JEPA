"""Build graph supervision from a frozen JEPA checkpoint and raw OGBench NPZ.

python make_labels.py --ckpt warm.pt --data visual-cube-single-play-v0.npz \
    --cache-dir cache --out cube_labels.npz --device cuda:0 --count 10000

To free the GPU immediately after feature extraction, first add
--features cube_features.npz --extract-only, then rerun without --extract-only.
If feature cache exists the second process needs only NumPy and SciPy.
The output starts are absolute NPZ indices, in exactly the same order as labels.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

if __package__:
    from .ogdata import OGDataset, _writer_lock
    from .vote_graph import vote_graph, reference_rows
else:
    from ogdata import OGDataset, _writer_lock
    from vote_graph import vote_graph, reference_rows


T0 = time.monotonic()


def log(stage, **data):
    print(json.dumps(dict(stage=stage, seconds=round(time.monotonic()-T0, 2),
                          **data), sort_keys=True), file=sys.stderr, flush=True)


def save(path, values, compressed=False):
    """Publish only complete archives, never replace an existing result."""
    path.parent.mkdir(exist_ok=True, parents=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False)
    try:
        with f:
            (np.savez_compressed if compressed else np.savez)(f, **values)
        with _writer_lock(path.with_name(path.name + ".lock")):
            if path.exists():
                raise FileExistsError(path)
            os.rename(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def select_rows(ds, count, seed, max_nodes):
    """Select and remap query/graph nodes, preserving raw NPZ IDs separately."""
    if len(ds.episode_ids) < 4:
        raise ValueError("need at least four training episodes")
    rng = np.random.default_rng(seed)
    starts = ds.starts
    if count and count < len(starts):
        starts = np.sort(rng.choice(starts, size=count, replace=False))
    tri = starts[:, None] + np.array([0, 10, ds.goal_offset])
    eligible = np.concatenate([np.arange(ds.begins[e]+10, ds.ends[e]+1, 5)
                               for e in ds.episode_ids])
    episode = ds.episode[eligible]
    refs = eligible[reference_rows(episode, ds.step[eligible], seed=seed,
                                   max_nodes=max_nodes)]
    raw = np.union1d(tri.ravel(), refs)
    mask = np.zeros(len(raw), dtype=bool)
    mask[np.searchsorted(raw, refs)] = True
    unique = np.unique(episode)
    folds = np.random.default_rng(seed).permutation(len(unique)) % 4
    fold_ids = folds[np.searchsorted(unique, ds.episode[raw])].astype(np.int8)
    if (not np.all(np.isin(ds.episode[raw], ds.episode_ids))
            or np.any(ds.step[raw] < 10)
            or np.any(ds.episode[tri] != ds.episode[starts, None])):
        raise ValueError("window outside of training episode")
    return dict(raw=raw, starts=starts, episode=ds.episode[raw], step=ds.step[raw],
                triples=np.searchsorted(raw, tri), reference_mask=mask,
                fold_ids=fold_ids)


def batches(size, batch, stage, interval):
    start = last = time.monotonic()
    for i in range(0, size, batch):
        stop = min(i+batch, size)
        yield slice(i, stop)
        now = time.monotonic()
        if not i or stop == size or now - last >= interval:
            log(stage, done=stop, total=size, eta_s=round((now-start)*(size-stop)/stop, 1))
            last = now


def probe_inputs(ds, rows, probe_ids):
    """Observed actions cover [t-10,t). Last block is a common action probe."""
    prior = ds.actions[rows[:, None]+np.arange(-10, 0)].reshape(len(rows), 2, -1)
    probes = ds.actions[probe_ids[:, None]+np.arange(5)].reshape(len(probe_ids), -1)
    a = np.empty((len(rows), len(probes), 3, probes.shape[-1]), np.float32)
    a[:, :, :2] = prior[:, None]
    a[:, :, 2] = probes[None, :]
    return a.reshape(-1, 3, probes.shape[-1])


def extract(args):
    import torch
    if __package__:
        from .train import load_model
    else:
        from train import load_model
    log("load_model", device=args.device, path=str(args.ckpt))
    model, meta = load_model(args.ckpt, args.device)
    model.eval()
    task = str(meta["task"]).lower()
    if task not in ("cube", "scene", "clean", "noisy"):
        raise ValueError(f"unknown task {task}")
    if any(t != task and t in args.data.name.lower() for t in ("cube", "scene")):
        raise ValueError("checkpoint and dataset task differ")
    offset = args.goal_offset or (50 if task == "scene" else 25)
    ds = OGDataset(args.data, split="train", goal_offset=offset, block=5, history=3,
                   seed=args.split_seed, cache_dir=args.cache_dir, stride=args.stride)
    feed = select_rows(ds, args.count, args.seed, args.max_nodes)
    raw = feed["raw"]
    frames, inverse = np.unique((raw[:, None]+np.array([-10, -5, 0])).ravel(),
                                return_inverse=True)
    inverse = inverse.reshape(-1, 3)
    feed.update(goal_offset=offset, seed=int(meta["seed"]), task=task,
                arm=str(meta.get("arm", "unknown")), split_seed=args.split_seed)
    log("extract", task=task, windows=len(feed["starts"]), rows=len(raw),
        distinct_frames=len(frames), reference_rows=int(feed["reference_mask"].sum()))
    pixels = ds.observations
    dev = torch.device(args.device)
    use_amp = dev.type == "cuda" and torch.cuda.is_bf16_supported() and not args.fp32
    with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16,
                                               enabled=use_amp):
        for sl in batches(len(frames), args.batch_size, "encode", args.progress_seconds):
            rgb = torch.from_numpy(pixels[frames[sl]]).to(dev)
            z = model.encode(rgb).float().cpu().numpy()
            if z.ndim != 2 or len(z) != len(frames[sl]) or not np.isfinite(z).all():
                raise ValueError("encoder must return finite [N,D]")
            if sl.start == 0:
                bank = np.empty((len(frames), z.shape[1]), np.float32)
            bank[sl] = z
        feed["history"] = bank[inverse]
        del bank
        if args.probes:
            if args.probes > len(ds.starts):
                raise ValueError("probe count exceeds training windows")
            rng = np.random.default_rng([args.seed, 481])
            probes = rng.choice(ds.starts, size=args.probes, replace=False)
            feed["probe_starts"] = probes
            batch = max(1, args.response_batch // args.probes)
            for sl in batches(len(raw), batch, "predict", args.progress_seconds):
                ha = torch.from_numpy(probe_inputs(ds, raw[sl], probes)).to(dev)
                hz = torch.from_numpy(feed["history"][sl]).to(dev)
                pred = model.predict(hz.repeat_interleave(args.probes, dim=0), ha)
                pred = pred.reshape(len(hz), args.probes, hz.shape[-1]).float()
                response = (pred - hz[:, -1:, :]).cpu().numpy()
                if sl.start == 0:
                    feed["response"] = np.empty((len(raw), *response.shape[1:]), np.float32)
                if not np.isfinite(response).all():
                    raise ValueError("nonfinite probe response")
                feed["response"][sl] = response
    log("feature_ready", response_filter=bool(args.probes), amp=use_amp,
        shape=list(feed["history"].shape))
    return feed


def score(feed, args):
    hist = feed["history"]
    result = vote_graph(hist.reshape(len(hist), -1), feed["episode"], feed["step"],
                        feed["triples"], block_size=5, seed=args.seed, k=args.k,
                        max_nodes=args.max_nodes, chunk=args.chunk, match_k=args.match_k,
                        threshold=args.threshold, quantile=args.quantile,
                        response=feed.get("response"), goal_x=hist[:, -1],
                        fold_ids=feed["fold_ids"], reference_mask=feed["reference_mask"],
                        return_details=True, progress_seconds=args.progress_seconds)
    stats = result.pop("stats")
    result["bridges"] = feed["raw"][result["bridges"]]
    result["triples"] = feed["raw"][result["triples"]]
    for key in ("starts", "seed", "arm", "task", "goal_offset", "split_seed",
                "raw", "probe_starts", "reference_mask"):
        if key in feed:
            result[key] = feed[key]
    result["stats"] = json.dumps(stats, sort_keys=True)
    result["args"] = json.dumps(vars(args), default=str, sort_keys=True)
    save(args.out, result, compressed=True)
    log("labels_written", output=str(args.out), starts=len(feed["starts"]),
        forward=stats["forward"], reversed=stats["reversed"], coverage=stats["coverage"])


def signature(args):
    def file_info(p):
        stat = p.stat()
        return str(p.resolve()), stat.st_size, stat.st_mtime_ns
    keys = ("count", "stride", "seed", "split_seed", "max_nodes", "probes",
            "goal_offset", "fp32")
    return json.dumps(dict(version=1, ckpt=file_info(args.ckpt), data=file_info(args.data),
                           **{k: getattr(args, k) for k in keys}), sort_keys=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("ckpt", "data", "cache-dir", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--features", type=Path, help="Optional cache reused across CPU runs")
    p.add_argument("--extract-only", action="store_true")
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--goal-offset", type=int)
    for flag, default in dict(count=50000, seed=42, split_seed=42, batch_size=256,
                              response_batch=512, stride=5, probes=8, k=10, match_k=8,
                              max_nodes=5000, chunk=256).items():
        p.add_argument("--"+flag.replace("_", "-"), type=int, default=default)
    p.add_argument("--quantile", type=float, default=.90)
    p.add_argument("--threshold", type=float, default=.5)
    p.add_argument("--progress-seconds", type=float, default=15.)
    args = p.parse_args()
    if args.extract_only and not args.features:
        p.error("--extract-only requires --features")
    if args.features is not None and args.features.resolve() == args.out.resolve():
        p.error("--out and --features paths must differ")
    if args.out.exists() and not args.extract_only:
        p.error("output already exists, specify a distinct path")
    if (min(args.count, args.probes) < 0 or min(args.max_nodes, args.stride,
            args.batch_size, args.response_batch, args.match_k, args.k, args.chunk) < 1):
        p.error("invalid counts or batch sizes")
    stamp = signature(args)
    if args.features and args.features.is_file():
        log("feature_cache", source=str(args.features))
        with np.load(args.features, allow_pickle=False) as saved:
            if str(saved["signature"]) != stamp:
                p.error("feature cache arguments or inputs changed, use a new feature path")
            feed = {k: saved[k] for k in saved.files if k != "signature"}
    else:
        feed = extract(args)
        if args.features:
            if signature(args) != stamp:
                p.error("checkpoint or dataset changed during extraction")
            feed["signature"] = stamp
            save(args.features, feed)
            log("feature_saved", path=str(args.features))
        if args.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
    if not args.extract_only:
        score(feed, args)


if __name__ == "__main__":
    main()
