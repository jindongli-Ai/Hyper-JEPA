"""Audit grid labels and score only completed models on the dev episodes.

python -Bu engine/grid_score.py --device cuda:0 --out run/grid_scores.json
python -Bu engine/grid_score.py --labels-only --out run/grid_labels.json

Distances use the graph stored by grid_data.py for diagnostics only. Legal
first moves are given to every model, each with 5 equal-speed actions. This
measures one-step ranking, not autonomous rollout success. Scores are fractions.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

if __package__:
    from .ogdata import OGDataset
else:
    from ogdata import OGDataset


ARMS = ("w42", "hyp_time", "euc_time", "hyp_graph", "euc_graph", "hyp_drop", "hyp_filter",
        "hyp_none", "hyp_time_local", "hyp_graph_local", "euc_time_local", "euc_graph_local")


def mean(values):
    return float(np.mean(values)) if len(values) else None


def states(xy, idx):
    pos = xy[idx]
    if not np.allclose(pos, np.rint(pos), atol=1e-5, rtol=0):
        raise ValueError("unaligned grid rows: use stride=5, offset=25")
    x, y = np.rint(pos).astype(np.int64).T
    if np.any((x < 0) | (x >= 12) | (y < 0) | (y >= 12)):
        raise ValueError("invalid map coordinates")
    return y*12+x


def truth(table, xy, starts):
    a = states(xy, starts)
    b = states(xy, starts+10)
    g = states(xy, starts+25)
    delta = table[a, g]-table[b, g]
    return a, b, g, np.sign(delta)


def label_scores(ds, xy, table, path):
    with np.load(path, allow_pickle=False) as f:
        starts = f["starts"]
        labels = f["labels"]
        if "goal_offset" in f and int(f["goal_offset"]) != 25:
            raise ValueError("wrong offset")
        if "triples" in f and not np.array_equal(f["triples"], starts[:, None]+[0, 10, 25]):
            raise ValueError("labeled triple and raw start indices do not agree")
    if (starts.ndim != 1 or labels.shape != starts.shape or not len(starts)
            or len(np.unique(starts)) != len(starts) or not np.isin(labels, [-1, 0, 1]).all()
            or not np.isin(starts, ds.starts).all()):
        raise ValueError("unexpected, duplicate, or non-training label rows")
    a, b, g, y = truth(table, xy, starts)
    kept = labels != 0
    defined = kept & (y != 0)
    return dict(split="train", n=len(y), train_windows=len(ds.starts),
                episodes=len(np.unique(ds.episode[starts])),
                true_forward=int((y > 0).sum()), true_reverse=int((y < 0).sum()),
                true_tie=int((y == 0).sum()), repeated_cell=int((a == b).sum()),
                time_accuracy_all=mean(y == 1),
                kept=int(kept.sum()), coverage=mean(kept),
                predicted_reverse=int((labels < 0).sum()),
                reverse_precision=mean(y[labels < 0] < 0),
                reverse_recall=mean(labels[y < 0] < 0),
                kept_ties=int((kept & (y == 0)).sum()),
                graph_accuracy_on_kept=mean(labels[kept] == y[kept]),
                time_accuracy_on_kept=mean(y[kept] == 1),
                definite_kept=int(defined.sum()),
                graph_accuracy_on_definite_kept=mean(labels[defined] == y[defined]),
                time_accuracy_on_definite_kept=mean(y[defined] == 1),
                confusion_true_by_vote_order_neg_zero_pos=[
                    [int(((y == i) & (labels == j)).sum()) for j in (-1, 0, 1)]
                    for i in (-1, 0, 1)])


def dev_cases(ds, xy, table):
    a, b, g, y = truth(table, xy, ds.starts)
    # Build legal candidates from adjacency alone, never from goal direction.
    legal = table[a] == 1
    source, destination = np.nonzero(legal)
    delta = xy[ds.starts[source]]
    destination_xy = np.column_stack((destination % 12, destination // 12))
    action = np.tile((destination_xy - delta)/5., (1, 5)).astype(np.float32)
    degree = legal.sum(axis=1)
    if not np.all((1 <= degree) & (degree <= 4)):
        raise ValueError("bad maze adjacency")
    good = table[destination, g[source]] < table[a[source], g[source]]
    slot = np.arange(len(source)) - np.repeat(degree.cumsum() - degree, degree)
    optimal = np.zeros((len(a), 4), dtype=bool)
    optimal[source, slot] = good
    if not np.all(optimal.any(1) == (a != g)):
        raise ValueError("inconsistent shortest paths")
    return dict(starts=ds.starts, episode=ds.episode[ds.starts], y=y,
                repeated=a == b, source=source, slot=slot, action=action,
                degree=degree, optimal=optimal)


def summarize(cases, da, db, costs):
    y = cases["y"]
    if not all(np.isfinite(v).all() for v in (da, db, costs)):
        raise FloatingPointError("non-finite ranking scores")
    def tie(a, b):
        return np.abs(a-b) <= 1e-7 + 1e-6*np.maximum(np.abs(a), np.abs(b))
    diff = da - db
    direction = np.where(tie(da, db), 0, np.sign(diff))
    correct = direction == y
    strict, ties = y != 0, y == 0
    rank = dict(non_ties=int(strict.sum()), accuracy=mean(correct[strict]),
                time_baseline=mean(y[strict] == 1),
                forward=int((y > 0).sum()), forward_accuracy=mean(correct[y > 0]),
                reverse=int((y < 0).sum()), reverse_accuracy=mean(correct[y < 0]),
                model_ties_on_non_ties=int(((direction == 0) & strict).sum()),
                true_ties=int(ties.sum()), repeated_state=int(cases["repeated"].sum()),
                model_tie_rate_on_ties=mean(direction[ties] == 0),
                mean_abs_gap_on_ties=mean(np.abs(diff[ties])),
                mean_abs_gap_on_distinct_ties=mean(np.abs(diff[ties & ~cases["repeated"]])))
    if rank["forward"] and rank["reverse"]:
        rank["balanced_accuracy"] = .5*(rank["forward_accuracy"] + rank["reverse_accuracy"])
    else:
        rank["balanced_accuracy"] = None
    s, j = cases["source"], cases["slot"]
    good, degree = cases["optimal"], cases["degree"]
    scores = np.full(good.shape, np.inf)
    scores[s, j] = costs
    best = np.zeros_like(good)
    best[s, j] = tie(costs, scores.min(axis=1)[s])
    hit = (best & good).sum(1) / best.sum(1)
    argmin = good[np.arange(len(y)), scores.argmin(1)]
    chance = good.sum(1) / degree
    active = good.any(1)
    choice = active & (chance < 1)
    def group(mask):
        return dict(n=int(mask.sum()), accuracy=mean(hit[mask]),
                    argmin_accuracy=mean(argmin[mask]), uniform=mean(chance[mask]),
                    gain_vs_uniform=mean((hit-chance)[mask]),
                    tied_best=int((best.sum(1)[mask] > 1).sum()))
    action = dict(all=group(active), choice=group(choice),
                  junction=group(choice & (degree >= 3)),
                  already_at_goal=int((~active).sum()))
    metrics = dict(windows=len(y), episodes=len(np.unique(cases["episode"])),
                   rank=rank, first_step=action)
    arrays = dict(rank=np.where(strict, correct.astype(float), np.nan),
                  first_step=np.where(active, hit, np.nan),
                  choice=np.where(choice, hit, np.nan))
    return metrics, arrays


def score_model(torch, model, ds, cases, arm, device, batch):
    warm = arm == "warm"
    def distance(x, g):
        if warm:
            return (x-g).norm(dim=-1)
        return model.crit.distance(x, g)
    def tensor(x):
        return torch.from_numpy(x).to(device)
    starts = cases["starts"]
    rows, inverse = np.unique((starts[:, None]+[-10, -5, 0, 10, 25]).ravel(),
                              return_inverse=True)
    with torch.inference_mode():
        rgb = ds.observations
        h = torch.cat([model.encode(tensor(rgb[rows[i:i+batch]])).float()
                       for i in range(0, len(rows), batch)])
        z = h[tensor(inverse.reshape(-1, 5))]
        da = distance(z[:, 2], z[:, 4]).cpu().numpy()
        db = distance(z[:, 3], z[:, 4]).cpu().numpy()
        prefix = tensor(ds.actions[starts[:, None]+np.arange(-10, 0)].reshape(len(z), 2, 10))
        costs = []
        for i in range(0, len(cases["source"]), batch):
            sl = slice(i, i+batch)
            ids = tensor(cases["source"][sl])
            action = torch.cat((prefix[ids], tensor(cases["action"][sl])[:, None]), dim=1)
            pred = model.predict(z[ids, :3], action).float()
            costs.append(distance(pred, z[ids, 4]).cpu().numpy())
    return summarize(cases, da, db, np.concatenate(costs))


def paired(scores, episodes):
    """Paired window differences resampled over shared source episodes."""
    comparisons = {}
    for arm, ref in (("hyp_graph", "hyp_time"), ("hyp_graph", "hyp_drop"),
                     ("euc_graph", "euc_time"), ("hyp_graph", "euc_graph"),
                     ("hyp_time", "euc_time"), ("hyp_filter", "hyp_time"),
                     ("hyp_graph", "hyp_filter"), ("hyp_graph", "hyp_none"),
                     ("hyp_time", "hyp_none"), ("hyp_graph_local", "hyp_time_local"),
                     ("hyp_graph_local", "hyp_graph"), ("hyp_time_local", "hyp_time"),
                     ("euc_graph_local", "euc_time_local"), ("hyp_graph_local", "euc_graph_local")):
        if arm not in scores or ref not in scores:
            continue
        comparison = {}
        for name, values in scores[arm].items():
            delta = values - scores[ref][name]
            valid = np.isfinite(delta)
            if not valid.any():
                continue
            group, idx = np.unique(episodes[valid], return_inverse=True)
            counts = np.bincount(idx)
            sums = np.bincount(idx, weights=delta[valid])
            # Use the same bootstrap for a given comparison even as new arms finish.
            rng = np.random.default_rng(4201)
            picks = rng.integers(0, len(group), size=(2000, len(group)))
            replicates = sums[picks].sum(1)/counts[picks].sum(1)
            comparison[name] = dict(n=int(valid.sum()), episodes=len(group),
                                    delta=mean(delta[valid]),
                                    episode_ci95=np.quantile(replicates, [.025, .975]).tolist())
        comparisons[arm+" minus "+ref] = comparison
    return comparisons


def evaluate(args):
    if not args.labels_only:
        import torch
        if __package__:
            from .train import load_model
        else:
            from train import load_model
        torch.set_num_threads(args.threads)
    result = dict(split_seed=42, goal_offset=25, block=5, tie_rule="uniform among tied minima",
                  predicted_rank_ties="counted incorrect for a strict ground-truth pair",
                  units="fraction", conditions={})
    for cond in args.conditions:
        path = args.data_dir/(cond+".npz")
        with np.load(path, allow_pickle=False) as f:
            xy, table = f["grid_xy"], f["grid_distances"]
        row = dict(models={}, pending=[])
        result["conditions"][cond] = row
        labels = args.run_dir/(cond+".npz")
        if labels.is_file():
            train = OGDataset(path, split="train", goal_offset=25, stride=5)
            row["labels"] = label_scores(train, xy, table, labels)
        else:
            row["labels"] = None
        if args.labels_only:
            continue
        dev = OGDataset(path, split="dev", goal_offset=25, stride=5, cache_dir=args.cache_dir)
        cases = dev_cases(dev, xy, table)
        scores = {}
        for arm in args.arms:
            if cond=="clean" and arm=="hyp_filter":
                continue  # No reverse labels. This arm is identical to hyp_graph.
            folder = args.run_dir/(cond+"_"+arm)
            done = folder/"DONE"
            if not done.is_file() or not done.read_text().strip():
                row["pending"].append(arm)
                continue
            ckpt = folder/"last.pt"
            model, meta = load_model(ckpt, args.device)
            expected = "warm" if arm == "w42" else arm
            if (meta["arm"] != expected or meta["adim"] != 2 or meta["task"] != cond):
                raise ValueError(f"incompatible checkpoint {ckpt}")
            metrics, scores[arm] = score_model(torch, model, dev, cases, expected,
                                               args.device, args.batch_size)
            metrics.update(steps=int(done.read_text()), seed=meta["seed"], arm=expected,
                           geometry="raw_l2" if expected=="warm" else model.crit.geometry)
            row["models"][arm] = metrics
            print(json.dumps(dict(condition=cond, model=arm, **metrics)),
                  file=sys.stderr, flush=True)
            del model
        row["paired"] = paired(scores, cases["episode"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=Path("run"))
    p.add_argument("--data-dir", type=Path, default=Path("data/grid"))
    p.add_argument("--cache-dir", type=Path, default=Path("/dev/shm/hj27"))
    p.add_argument("--out", type=Path, default=Path("run/grid_scores.json"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--conditions", nargs="+", default=["noisy", "clean"], choices=["noisy", "clean"])
    p.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    p.add_argument("--labels-only", action="store_true")
    args = p.parse_args()
    if args.out.suffix.lower() != ".json" or args.batch_size < 1:
        p.error("pass a JSON output and a positive batch size")
    report = evaluate(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=args.out.parent,
                                    delete=False, suffix=".partial")
    try:
        with f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(f.name, args.out)
    finally:
        Path(f.name).unlink(missing_ok=True)
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
