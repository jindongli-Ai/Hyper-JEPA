"""Counterfactual diagnostics on the fixed-grid dev set. Only DONE runs are read.

python -Bu engine/grid_diagnose.py --device cuda:0 --out run/grid_diagnose.json

The oracle encodes the true rendered successor of each legal action. It is a
readout diagnostic, never a policy result. The shuffle exchanges only the last
five actions among legal alternatives at the same state, preserving history.
We integrate over all permutations exactly (including fixed points).
"""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import grid_data as gd
import grid_score as gs


def prepare(train, dev, xy, table):
    cases = gs.dev_cases(dev, xy, table)
    src, slot, deg = cases["source"], cases["slot"], cases["degree"]
    n = len(dev)
    def ids(starts):
        return np.stack([gs.states(xy, starts+i) for i in [-10, -5, 0, 5, 25]], axis=1)
    tr, states = ids(train.starts), ids(dev.starts)
    a = states[:, 2]
    dst = np.nonzero(table[a] == 1)[1]
    action = cases["action"].reshape(-1, 5, 2)
    expected = np.column_stack((dst % 12, dst // 12))
    np.testing.assert_allclose(xy[dev.starts[src]]+action.sum(1), expected, atol=1e-6)
    actions = dev.actions[dev.starts[:, None]+np.arange(-10, 5)].reshape(n, 3, 10)
    observed = xy[dev.starts[:, None]+[-10, -5, 0, 5]]
    np.testing.assert_allclose(actions.reshape(n, 3, 5, 2).sum(2),
                               np.diff(observed, axis=1), atol=1e-6)
    # Every possible successor has a deterministic image, even off the logged path.
    graph = [tuple(np.flatnonzero(row == 1)) for row in table]
    xy_all = np.column_stack((np.arange(144) % 12, np.arange(144) // 12))
    rgb = gd.render(gd.background(graph), xy_all.astype(np.float32))
    rows = np.unique((dev.starts[:, None]+[-10, -5, 0, 5, 25]).ravel())
    for chunk in np.array_split(rows, 10):
        if not np.array_equal(dev.observations[chunk], rgb[gs.states(xy, chunk)]):
            raise ValueError("rendered and logged dev images differ")
    def history(s):
        return (s[:, 0]*144+s[:, 1])*144+s[:, 2]
    seen = np.isin(history(states)[src]*144+dst, history(tr)*144+tr[:, 3])
    edge = np.isin(a[src]*144+dst, tr[:, 2]*144+tr[:, 3])
    logged = dst == states[src, 3]
    back = dst == states[src, 1]
    good = cases["optimal"][src, slot]
    assert np.array_equal(src[logged], np.arange(n)) and np.array_equal(src[back], np.arange(n))
    choice = cases["optimal"].any(1) & (cases["optimal"].sum(1) < deg)
    # All ordered candidate pairs sharing one history (self pairs included).
    base = deg.cumsum()-deg
    i = np.repeat(np.arange(len(src)), deg[src])
    j = base[src[i]] + np.arange(len(i)) - np.repeat(deg[src].cumsum()-deg[src], deg[src])
    masks = dict(optimal=good, other=~good, logged=logged, back=back, seen=seen, unseen=~seen)
    summary = dict(dev_windows=n, choice=int(choice.sum()), train_cells=len(np.unique(tr[:, 2])),
                   train_edges=len(np.unique(tr[:, 2]*144+tr[:, 3])),
                   legal_edges=int((table == 1).sum()), candidates=len(src),
                   logged_hit=gs.mean(good[logged][choice]), back_hit=gs.mean(good[back][choice]),
                   groups={k: dict(n=int(m.sum()), seen_edge=gs.mean(edge[m]),
                                   seen_history_action=gs.mean(seen[m])) for k, m in masks.items()})
    return dict(rgb=rgb, states=states, actions=actions, cases=cases, i=i, j=j,
                choice=choice, masks=masks, dst=dst), summary


def diagnose(torch, model, arm, data, device, batch):
    q, s = data["cases"], data["states"]
    src, deg = q["source"], q["degree"]
    dst, i, j = data["dst"], data["i"], data["j"]
    choice, masks = data["choice"], data["masks"]
    def tensor(x):
        return torch.from_numpy(x).to(device)
    def distance(a, b):
        d = (a-b).norm(dim=-1) if arm == "warm" else model.crit.distance(a, b)
        d = d.cpu().numpy().astype(np.float64)
        if not np.isfinite(d).all():
            raise FloatingPointError("nonfinite distance")
        return d
    def predict(ids, actions):
        return torch.cat([model.predict(z[tensor(ids[k:k+batch])], tensor(actions[k:k+batch]))
                          for k in range(0, len(ids), batch)])
    # Each candidate is evaluated with the same two observed history blocks.
    with torch.inference_mode():
        h = torch.cat([model.encode(tensor(data["rgb"][k:k+batch]))
                       for k in range(0, len(data["rgb"]), batch)])
        z = h[tensor(s[:, :3])]
        actions = data["actions"][src].copy()
        actions[:, 2] = q["action"]
        pred = predict(src, actions)
        logged_pred = predict(np.arange(len(s)), data["actions"])
        true = h[tensor(dst)]
        goal = h[tensor(s[src, 4])]
        direct, costs = distance(true, goal), distance(pred, goal)
        on_policy = distance(logged_pred, h[tensor(s[:, 3])])
        # e_ij compares the target for action i with prediction for action j.
        error = distance(true[tensor(i)], pred[tensor(j)])
        off = i != j
        u, v = tensor(i[off]), tensor(j[off])
        predicted_span = distance(pred[u], pred[v])
        actual_span = distance(true[u], true[v])

    def minimum(ids, x, size):
        low = np.full(size, np.inf)
        np.minimum.at(low, ids, x)
        best = np.isclose(x, low[ids], atol=1e-7, rtol=1e-6)
        return best / np.bincount(ids, weights=best, minlength=size)[ids]
    def values(p, event):
        return np.bincount(src, weights=p*event, minlength=len(s))
    def rank(p):
        def hit(event):
            return gs.mean(values(p, event)[choice])
        return dict(hit=hit(masks["optimal"]), logged=hit(masks["logged"]),
                    back=hit(masks["back"]), unseen=hit(masks["unseen"]))
    p, oracle = minimum(src, costs, len(s)), minimum(src, direct, len(s))
    shuffled = 1./deg[src]  # Expected selection under within-state permutation.
    correct = error[i == j]
    permuted = np.bincount(i, weights=error)/deg[src]
    # How often does a prediction retrieve its own successor among legal images?
    retrieval = minimum(j, error, len(src))[i == j]
    def errors(mask):
        return dict(n=int(mask.sum()), matched=gs.mean(correct[mask]),
                    shuffled=gs.mean(permuted[mask]), shuffle_minus_matched=gs.mean((permuted-correct)[mask]),
                    successor_retrieval=gs.mean(retrieval[mask]), uniform_retrieval=gs.mean(shuffled[mask]))
    span_mask = choice[src[i[off]]]
    observed = gs.mean(actual_span[span_mask])
    predicted = gs.mean(predicted_span[span_mask])
    return dict(oracle=rank(oracle), predicted=rank(p), shuffled=rank(shuffled),
                hit_drop_on_shuffle=gs.mean(values(p-shuffled, masks["optimal"])[choice]),
                logged_raw_error=gs.mean(on_policy[choice]),
                candidate_errors={k: errors(m & choice[src]) for k, m in
                                  dict(all=np.ones(len(src), bool), **masks).items()},
                action_sensitivity=dict(predicted_span=predicted, true_span=observed,
                                        ratio=predicted/observed if observed else None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/grid"))
    p.add_argument("--run-dir", type=Path, default=Path("run"))
    p.add_argument("--cache-dir", type=Path, default=Path("/dev/shm/hj27"))
    p.add_argument("--out", type=Path, default=Path("run/grid_diagnose.json"))
    p.add_argument("--conditions", nargs="+", default=["noisy", "clean"], choices=["clean", "noisy"])
    p.add_argument("--arms", nargs="+", default=gs.ARMS)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()
    if args.out.suffix != ".json" or args.batch_size < 1:
        p.error("expected a JSON output path and positive batch size")
    import torch
    from train import load_model
    torch.set_num_threads(args.threads)
    report = dict(split="dev", split_seed=42, goal_offset=25, units="fractions and latent distances",
                  ranking="choice windows, ties uniform", error="mean distance over candidates on choice windows",
                  span="mean distance over ordered distinct legal action pairs on choice windows",
                  shuffle="exact expectation over within-window candidate permutations", conditions={})
    for cond in args.conditions:
        path = args.data_dir/(cond+".npz")
        with np.load(path, allow_pickle=False) as f:
            xy, table = f["grid_xy"], f["grid_distances"]
        tr, dev = [gs.OGDataset(path, split=k, stride=5, cache_dir=args.cache_dir) for k in ("train", "dev")]
        data, stats = prepare(tr, dev, xy, table)
        row = dict(support=stats, models={}, pending=[])
        report["conditions"][cond] = row
        print(cond, json.dumps(stats), flush=True)
        for arm in args.arms:
            folder = args.run_dir/(cond+"_"+arm)
            done = folder/"DONE"
            if not done.is_file() or not done.read_text().strip():
                row["pending"].append(arm)
                continue
            model, meta = load_model(folder/"last.pt", args.device)
            if (meta["task"] != cond or meta["adim"] != 2
                    or meta["arm"] != ("warm" if arm == "w42" else arm)):
                raise ValueError(f"wrong checkpoint in {folder}")
            result = diagnose(torch, model, meta["arm"], data, args.device, args.batch_size)
            result.update(seed=meta["seed"], steps=int(done.read_text()))
            row["models"][arm] = result
            print(cond, arm, json.dumps(result), flush=True)
            del model
    args.out.parent.mkdir(exist_ok=True, parents=True)
    f = tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=args.out.parent, delete=False)
    try:
        with f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(f.name, args.out)
    finally:
        Path(f.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
