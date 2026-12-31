"""Open-loop JEPA prediction on logged dev actions, without simulator state.

python engine/rollout_check.py --ckpt run/clean_{w42,euc_graph,hyp_time}/last.pt \
    --out run/rollout.json

Only frames at t-10,t-5,t enter the predictor. Scene's 50-step goal offset
constrains dev window selection, but all tasks are scored at t+5 through t+25.
Warm has no trained projection. Its projected metrics are diagnostic only.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ogdata import OGDataset
from train import World, restore


HISTORY, BLOCK, HORIZONS = 3, 5, 5
PAST = (HISTORY - 1) * BLOCK
FUTURE = HORIZONS * BLOCK
SPLIT_SEED = 42


def windows(ds, rows):
    frames = ds.observations[rows[:, None] + np.arange(-PAST, FUTURE + 1, BLOCK)]
    actions = ds.actions[rows[:, None] + np.arange(-PAST, FUTURE)]
    return frames, actions.reshape(len(rows), HISTORY + HORIZONS - 1, -1)


def rollout(model, rgb, actions, batch, amp):
    """Return [horizon, sample, feature] tensors for prediction, copy and target."""
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=amp):
        features = torch.cat([model.encode(x) for x in rgb.flatten(0, 1).split(batch)])
        features = features.reshape(len(rgb), HISTORY + HORIZONS, -1)
        history = features[:, :HISTORY]
        predictions = []
        for h in range(HORIZONS):
            a = actions[:, h:h + HISTORY]
            pred = torch.cat([model.predict(z, u)
                              for z, u in zip(history.split(batch), a.split(batch))])
            predictions.append(pred)
            history = torch.cat((history[:, 1:], pred[:, None]), dim=1)
    targets = features[:, HISTORY:].transpose(0, 1)
    copy = features[:, HISTORY - 1].expand_as(targets)
    return torch.stack(predictions).float(), copy.float(), targets.float()


def scores(model, rgb, pred, copy, target):
    # Each query competes only against targets at the same horizon and in
    # the same gallery. Duplicate target images count as equally correct.
    pixels = rgb[:, HISTORY:].transpose(0, 1)
    h = torch.arange(HORIZONS, device=rgb.device)[:, None]

    def hit(distances):
        nearest = pixels[h, distances.argmin(-1)]
        return nearest.eq(pixels).flatten(2).all(2).float()

    crit = model.crit
    projected = crit.project(target)
    result = {"same_rgb_as_start": pixels.eq(rgb[None, :, HISTORY - 1])
              .flatten(2).all(2).float()}
    for prefix, x in (("", pred), ("copy_", copy)):
        raw = torch.cdist(x, target, compute_mode="donot_use_mm_for_euclid_dist")
        dist = crit._distance(crit.project(x), projected, pairwise=True)
        result[prefix + "mse"] = (x - target).square().mean(-1)
        result[prefix + "projected_d2"] = dist.diagonal(dim1=-2, dim2=-1).square()
        result[prefix + "raw_rgb_retrieval"] = hit(raw)
        result[prefix + "projected_rgb_retrieval"] = hit(dist)
    return result


@torch.inference_mode()
def evaluate(path, args, device, amp):
    # Load weights and step from the same file snapshot, even for a live last.pt.
    ckpt = restore(path)
    meta, step = ckpt["meta"], ckpt["step"]
    model = World(**{k: meta[k] for k in ("adim", "arm", "size", "depth", "pdepth")})
    model.load_state_dict(ckpt["state"])
    del ckpt
    model.to(device).eval()
    data = Path(meta["data"]).expanduser()
    if not data.is_absolute() and not data.exists():
        data = Path(__file__).resolve().parents[1] / data
    goal = 50 if meta["task"] == "scene" else 25
    stride = meta.get("stride", 5)
    ds = OGDataset(data, split="dev", seed=SPLIT_SEED, goal_offset=goal, stride=stride,
                   cache_dir=args.cache_dir or meta.get("cache_dir") or "/dev/shm/hj27")
    if ds.action_dim != meta["adim"]:
        raise ValueError(f"{path}: action dimension mismatch for {data}")
    rows = np.random.default_rng(args.seed).choice(ds.starts, size=min(args.count, len(ds)),
                                                   replace=False)
    totals = {}
    for start in range(0, len(rows), args.gallery_size):
        frames, actions = windows(ds, rows[start:start + args.gallery_size])
        rgb = torch.from_numpy(frames).to(device)
        act = torch.from_numpy(actions).to(device)
        metrics = scores(model, rgb, *rollout(model, rgb, act, args.batch, amp))
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0) + value.double().sum(1)
    means = (torch.stack(list(totals.values())) / len(rows)).cpu().tolist()
    trained = meta["arm"] != "warm"
    primary = "projected" if trained else "raw"
    details = []
    for h in range(1, HORIZONS + 1):
        rec = dict(block=h, offset=h * BLOCK)
        rec.update({key: values[h - 1] for key, values in zip(totals, means)})
        for prefix in ("", "copy_"):
            rec[prefix + "metric_rgb_retrieval"] = rec[prefix + primary + "_rgb_retrieval"]
        for key in ("mse", "projected_d2"):
            baseline = rec["copy_" + key]
            rec[key + "_over_copy"] = rec[key] / baseline if baseline > 0 else None
        details.append(rec)
    return dict(ckpt=str(path), step=step, task=meta["task"], arm=meta["arm"],
                train_seed=meta["seed"], geometry=model.crit.geometry,
                projection_trained=trained, primary_metric_space=primary,
                data=str(data), goal_offset=goal, stride=stride, count=len(rows),
                rows_sha256=hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest(),
                horizons=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, help="Also save JSON after each checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp32", action="store_true", help="Disable CUDA bf16 autocast")
    parser.add_argument("--cache-dir", type=Path, help="Override the checkpoint's RGB cache")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--seed", type=int, default=617, help="Match train.py dev sampling")
    parser.add_argument("--batch", type=int, default=128, help="Max frames per encoder call")
    parser.add_argument("--gallery-size", type=int, default=128, help="Dev retrieval group size")
    args = parser.parse_args()
    if min(args.count, args.batch, args.gallery_size) <= 0:
        parser.error("count, batch and gallery-size must be positive")
    if args.out and args.out.resolve() in {p.resolve() for p in args.ckpt}:
        parser.error("output must differ from the checkpoints")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.fp32
    report = dict(split="dev", split_seed=SPLIT_SEED, window_seed=args.seed,
                  gallery_size=args.gallery_size, batch=args.batch, device=str(device),
                  precision="bf16" if amp else "fp32", block_size=BLOCK, results=[])
    for path in args.ckpt:
        report["results"].append(evaluate(path, args, device, amp))
        output = json.dumps(report, indent=2, allow_nan=False)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            temp = args.out.with_suffix(args.out.suffix + ".tmp")
            temp.write_text(output + "\n", encoding="utf-8")
            temp.replace(args.out)
    print(output)


if __name__ == "__main__":
    main()
