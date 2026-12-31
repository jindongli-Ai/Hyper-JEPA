"""Temporary open-loop diagnostic on dev, distinct from closed-loop CEM.

python engine/action_probe.py --data train.npz --task cube --cache-dir cache \
    --out eval/probe [--ckpt warm.pt euclid.pt hyp.pt]

Omit --ckpt to cache simulator outcomes only. The recorded action sequence
is privileged and is included solely to probe the ranking ceiling.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np

from env_eval import ReplayEnv
from ogdata import OGDataset


N, K = 20, 16


def candidates(train, rows, seed):
    """Slot 0 is recorded. Each other slot has a different training episode."""
    rng = np.random.default_rng(seed)
    ids, first, counts = np.unique(train.episode[train.starts], return_index=True,
                                   return_counts=True)
    if len(ids) < K-1 or np.isin([r["episode"] for r in rows], ids).any():
        raise ValueError("Need at least 15 disjoint training episodes")
    starts = np.empty((len(rows), K), np.int64)
    for i, row in enumerate(rows):
        ep = rng.choice(len(ids), K-1, replace=False)
        starts[i, 0] = row["start"]
        starts[i, 1:] = train.starts[first[ep] + rng.integers(counts[ep])]
    actions = train.actions[starts[..., None] + np.arange(train.goal_offset)]
    return starts, np.clip(actions, -1., 1.)


def replay(sim, row, sequences):
    wins = np.zeros(K, bool)
    if np.any(sequences < sim.action_low) or np.any(sequences > sim.action_high):
        raise ValueError("Action bounds mismatch")
    for j, seq in enumerate(sequences):
        obs, goal = sim.reset(row)
        d=sim._base._data
        state=np.concatenate([d.qpos,d.qvel,d.act,d.ctrl,d.qacc_warmstart,
                              d.mocap_pos.ravel(),d.mocap_quat.ravel()])
        if j == 0:
            frame, target, initial = obs.copy(), goal.copy(), sim.initial_success
            reference=state
        else:
            # EGL can round a few intensities differently at identical state.
            # Compare physics exactly and use one fixed frame for all candidates.
            drift=np.abs(frame.astype(np.int16)-obs)
            if (initial != sim.initial_success or not np.array_equal(reference,state)
                    or not np.array_equal(goal,target) or drift.mean()>.05 or drift.max()>3):
                raise RuntimeError(f"Inconsistent reset MAE={drift.mean()} max={drift.max()} "
                                   f"state={np.max(np.abs(reference-state))}")
        for action in seq:
            _, win, timeout, _ = sim.step(action)
            if timeout:
                raise RuntimeError("Unexpected early timeout")
            if win:
                wins[j] = True
                break
    return frame, target, initial, wins


def prepare(a):
    opts = dict(cache_dir=a.cache_dir, seed=a.split_seed, goal_offset=a.goal_offset)
    dev = OGDataset(a.data, split="dev", **opts)
    rows = dev.windows(N, a.window_seed)
    starts, actions = candidates(OGDataset(a.data, split="train", **opts), rows, a.donor_seed)
    with zipfile.ZipFile(a.data) as z:
        files = {m.filename: [m.file_size, m.CRC] for m in z.infolist()}
    config = dict(version=2, task=a.task, donor_seed=a.donor_seed, windows=rows,
                  candidate_starts=starts.tolist(), files=files)
    signature = json.dumps(config, sort_keys=True)
    cache = a.out / "physics.npz"
    records = []
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if f["signature"].item() != signature:
                raise ValueError("Probe parameters or data changed. Use a fresh --out")
            frames, goals, initial, wins = [f[key] for key in ("frames", "goals", "initial", "wins")]
            n = len(frames)
            if not (1 <= n <= N and frames.shape == goals.shape and initial.shape == (n,)
                    and wins.shape == (n, K) and wins.dtype == initial.dtype == bool):
                raise ValueError("Malformed physics cache")
            records = list(zip(frames, goals, initial, wins))
    if len(records) < N:
        sim = ReplayEnv(a.data, task=a.task, cache_dir=a.cache_dir, dataset=dev)
        try:
            for i in range(len(records), N):
                records.append(replay(sim, rows[i], actions[i]))
                frames, goals, initial, wins = map(np.stack, zip(*records))
                tmp = cache.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez(f, signature=signature, frames=frames, goals=goals,
                             initial=initial, wins=wins)
                tmp.replace(cache)
                print(f"Physics {i+1}/{N} successes {wins[-1].sum()}/{K}", flush=True)
        finally:
            sim.close()
    return frames, goals, actions, initial, wins, hashlib.sha256(signature.encode()).hexdigest()


def predict(a, path, frames, goals, actions):
    """No simulator labels, state or donor identities are passed to the model."""
    import torch
    from plan_eval import BLOCK, HISTORY, _encode, _scores, _checkpoint_id
    from train import load_model
    digest = _checkpoint_id(path)
    model, meta = load_model(path, a.device)
    if digest != _checkpoint_id(path) or meta["task"] != a.task or meta["adim"] != actions.shape[-1]:
        raise ValueError(f"Changed or incompatible checkpoint {path}")
    cfg = SimpleNamespace(chunk=128, cost="l2" if meta["arm"] == "warm" else "trajectory")
    with torch.inference_mode():
        z, g = _encode(model, np.concatenate([frames, goals]), a.device).chunk(2)
        zh = z[:, None].repeat(1, HISTORY, 1)
        ah = z.new_zeros(N, HISTORY-1, BLOCK*meta["adim"])
        u = torch.as_tensor(actions, device=a.device).reshape(N, K, a.goal_offset//BLOCK, -1)
        costs = _scores(model, zh, ah, g, u, cfg).cpu().numpy()
    if not np.isfinite(costs).all():
        raise FloatingPointError("Non-finite scores")
    return costs, dict(checkpoint=str(path), sha256=digest, arm=meta["arm"],
                       seed=meta["seed"], cost=cfg.cost)


def summarize(initial, wins, costs=None):
    result = {}
    if costs is not None:
        # Reproducible random tie breaking avoids favoring the recorded slot.
        tie = np.random.default_rng(137).random(costs.shape)
        order = np.lexsort((tie, costs), axis=1)
        ranks = (order == 0).argmax(1) + 1
        selected = np.column_stack((order[:, 0], order[order != 0].reshape(len(wins), -1)[:, 0]))
        result.update(selected=selected.tolist(), recorded_rank=ranks.tolist())
    for label, mask in [("all", np.ones_like(initial)), ("initially_unsolved", ~initial)]:
        n = int(mask.sum())
        sub = result[label] = dict(n=n)
        if not n:
            continue
        sub["recorded_success"] = float(wins[mask, 0].mean())
        if costs is not None:
            sub["mean_recorded_rank"] = float(ranks[mask].mean())
        for j, name in enumerate(("with_recorded", "without_recorded")):
            valid = wins[mask, j:]
            group = sub[name] = dict(coverage=float(valid.any(axis=1).mean()),
                                     uniform_success=float(valid.mean()))
            if costs is not None:
                group["selected_success"] = float(wins[np.where(mask)[0], selected[mask, j]].mean())
    return result


def self_test():
    ds = SimpleNamespace(episode=np.repeat(np.arange(17), 30), goal_offset=25,
                         starts=np.flatnonzero(np.arange(16*30) % 30 < 5),
                         actions=np.zeros((17*30, 5), np.float32))
    starts, u = candidates(ds, [dict(start=480, episode=16)], 51)
    assert len(np.unique(ds.episode[starts])) == K and u.shape == (1, K, 25, 5)
    wins = np.zeros((2, K), bool)
    wins[0, 0] = wins[1, 1] = True
    costs = np.tile(np.arange(K), (2, 1))
    r = summarize(np.array([False, True]), wins, costs)
    hard = r["initially_unsolved"]
    assert hard["with_recorded"]["selected_success"] == 1 and hard["mean_recorded_rank"] == 1
    assert hard["without_recorded"]["coverage"] == 0 and r["all"]["without_recorded"]["selected_success"] == .5
    assert r["all"]["with_recorded"]["uniform_success"] == 1/K
    assert summarize(np.ones(2, bool), wins)["initially_unsolved"] == {"n": 0}
    print("action_probe self-test passed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cache-dir", "out"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--task", choices=("cube", "scene"))
    p.add_argument("--goal-offset", type=int, choices=(25, 50))
    p.add_argument("--split-seed", type=int, default=42)
    p.add_argument("--window-seed", type=int, default=20261230)
    p.add_argument("--donor-seed", type=int, default=17)
    p.add_argument("--ckpt", nargs="+", type=Path, default=[])
    p.add_argument("--device", default="cuda")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not (a.data and a.out and a.task):
        p.error("need --data --out --task")
    a.goal_offset = a.goal_offset or (25 if a.task == "cube" else 50)
    a.out.mkdir(parents=True, exist_ok=True)
    frames, goals, actions, initial, wins, signature = prepare(a)
    note = "Temporary open-loop dev probe. Recorded actions are privileged. Not closed-loop CEM."
    print(note, flush=True)
    print(json.dumps(summarize(initial, wins)), flush=True)
    for path in a.ckpt:
        costs, meta = predict(a, path, frames, goals, actions)
        report = dict(note=note, task=a.task, goal_offset=a.goal_offset, protocol_sha256=signature,
                      **meta, **summarize(initial, wins, costs))
        print(json.dumps(report), flush=True)
        dest = a.out / (meta["arm"]+"-"+meta["sha256"][:12]+".json")
        dest.write_text(json.dumps(dict(report, costs=costs.tolist(), wins=wins.tolist(),
                                        initial_success=initial.tolist()), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
