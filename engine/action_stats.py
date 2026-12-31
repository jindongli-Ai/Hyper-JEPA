"""Post-hoc check of action continuity. Train split only, no images or simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from ogdata import OGDataset


def summarize(x, y):
    assert x.shape == y.shape and x.ndim == 2
    x, y = x.astype(np.float64), y.astype(np.float64)
    delta = np.sqrt(np.mean((x-y)**2, axis=0))
    a, b = x-x.mean(axis=0), y-y.mean(axis=0)
    denom = np.sqrt((a*a).sum(axis=0)*(b*b).sum(axis=0))
    if (denom == 0).any():
        raise ValueError("constant action coordinate")
    corr = (a*b).sum(axis=0)/denom
    return dict(pairs=len(x), mean_corr=float(corr.mean()), lag1=corr.tolist(),
                rms_delta=float(np.sqrt(np.mean(delta**2))), rms_by_dim=delta.tolist())


def training(ds):
    # Last state is terminal and its action is not used. Both members must
    # represent actions from the same complete training episode.
    indices = np.concatenate([np.arange(ds.begins[e], ds.ends[e]-1) for e in ds.episode_ids])
    assert (ds.episode[indices] == ds.episode[indices+1]).all()
    assert (indices+1 < ds.ends[ds.episode[indices]]).all()
    return summarize(ds.actions[indices], ds.actions[indices+1])


def sampled(noise, rho):
    x = noise.copy()
    for t in range(1, x.shape[1]):
        x[:, t] = rho*x[:, t-1] + (1-rho**2)**0.5*x[:, t]
    x = np.clip(x, -1., 1.)
    return summarize(x[:, :-1].reshape(-1, x.shape[2]), x[:, 1:].reshape(-1, x.shape[2]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    result = {}
    for task, name, offset in (("cube", "cube-single", 25), ("scene", "scene", 50)):
        ds = OGDataset(Path("data", f"visual-{name}-play-v0.npz"), split="train", seed=42,
                       goal_offset=offset)
        if ds.action_dim != 5:
            raise ValueError("unexpected action dimension")
        result[task] = training(ds)
    # Only stochastic proposals before CEM updates, excluding the zero-mean candidate.
    noise = np.random.default_rng(42).normal(size=(20000,25,5))
    result["independent"] = sampled(noise, 0.)
    result["smooth"] = sampled(noise, .8)
    text = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf8") as f:
            f.write(text + "\n")
    for name, r in result.items():
        print(name, r["pairs"], "mean correlation", round(r["mean_corr"], 4),
              "per coordinate", np.round(r["lag1"], 4), "RMS change", round(r["rms_delta"], 4))


if __name__ == "__main__":
    main()
