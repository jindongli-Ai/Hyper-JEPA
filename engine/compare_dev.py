"""Strict paired comparison on OGBench evaluation windows. No torch required.

python compare_dev.py DIR_A DIR_B --audit controls.jsonl --output paired.json
python compare_dev.py --audit controls.jsonl
python compare_dev.py --self-test

Each plan directory must be complete. Differences are second minus first in
percentage points. Bootstrap resamples entire source trajectories jointly,
conditional on the fitted models and fixed planner seeds.
"""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import tempfile
import numpy as np


WINDOW = "dataset split split_seed window_seed episode step start goal goal_offset env_seed planner_seed".split()
CEM = "task split split_seed window_seed goal_offset budget horizon replan population iterations elite cost bf16".split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]


def keyed(rows, budget):
    out = {}
    for r in rows:
        t = r["start"]
        check(all(type(r[k]) is int and r[k] >= 0 for k in WINDOW[2:]), "invalid window numbers")
        check(r["goal"]-t == r["goal_offset"] > 0 and t not in out, f"bad or duplicate window {t}")
        check(all(type(r[k]) is bool for k in ("initial_success", "success", "truncated")),
              f"invalid result flags at {t}")
        check(type(r["steps"]) is int and 0 < r["steps"] <= budget and
              (r["success"] or r["truncated"] or r["steps"] == budget), f"incomplete result at {t}")
        check(0 <= r["reset_mae"] <= 255 and r.get("budget", budget) == budget, f"invalid reset or budget at {t}")
        out[t] = r
    check(out and len({tuple(r[k] for k in WINDOW[:4]+["goal_offset"]) for r in rows}) == 1,
          "empty or mixed dataset, split, seed or offset")
    return out


def plan(folder):
    cfg = json.loads((folder/"config.json").read_text())
    opts = cfg["options"]
    manifest = folder/"windows.jsonl"
    check(hashlib.sha256(manifest.read_bytes()).hexdigest() == cfg["manifest_sha256"],
          f"{folder}: manifest digest mismatch")
    rows = read(folder/"results.jsonl")
    windows = read(manifest)
    check(len(rows) == len(windows) == opts["count"], f"{folder}: incomplete plan")
    d = keyed(rows, opts["budget"])
    for w, r in zip(windows, rows):
        check(all(r[k] == w[k] for k in WINDOW), f"{folder}: window/result mismatch")
        check(all(w[k] == opts[k] for k in ("split", "split_seed", "goal_offset", "window_seed")),
              f"{folder}: configuration/manifest mismatch")
        n = (r["steps"]-1)//(cfg["block"]*opts["replan"])+1
        check(n == r["replans"] and n*opts["horizon"]*opts["population"]*opts["iterations"]
              == r["candidate_block_predictions"], f"{folder}: invalid CEM accounting")
    signature = {k: opts[k] for k in CEM}
    signature.update({k:cfg[k] for k in ("training_seed", "block", "history", "script_sha256", "files")})
    return signature, dict(arm=cfg["arm"], checkpoint=cfg["checkpoint_sha256"]), d


def match(left, right, subset=False):
    check(right.keys() <= left.keys() if subset else right.keys() == left.keys(),
          "window sets differ (missing/extra IDs)")
    for t, r in right.items():
        for k in WINDOW + ["initial_success"]:
            check(left[t][k] == r[k], f"start={t}: {k} differs")


def paired(groups, budget, reps, seed):
    """Bootstrap a window-weighted difference, preserving cluster sizes."""
    first = next(iter(groups.values()))
    report = {"budget":budget}
    for name, hard in [("all", False), ("initially_unsolved", True)]:
        ids = sorted(t for t,r in first.items() if not (hard and r["initial_success"]))
        if not ids:
            report[name] = {"n":0}
            continue
        eps, idx = np.unique([first[t]["episode"] for t in ids], return_inverse=True)
        counts = np.bincount(idx)
        table, success, diffs = {}, {}, []
        for label, group in groups.items():
            rows = [group[t] for t in ids]
            x = success[label] = np.array([int(r["success"] and r["steps"] <= budget) for r in rows])
            table[label] = dict(wins=int(x.sum()), sr_pct=round(100*x.mean(), 4),
                                mean_steps=round(np.mean([min(r["steps"], budget) for r in rows]), 3),
                                max_reset_mae=max(r["reset_mae"] for r in rows),
                                truncated=sum(r["truncated"] and r["steps"] <= budget for r in rows))
        for a,b in combinations(groups, 2):
            delta = success[b]-success[a]
            ci = None
            if len(eps) > 1:
                sums = np.bincount(idx, weights=delta)
                rng = np.random.default_rng(seed)
                draws = []
                for i in range(0, reps, 512):
                    j = rng.integers(len(eps), size=(min(512,reps-i),len(eps)))
                    draws.append(100*sums[j].sum(1)/counts[j].sum(1))
                ci = np.percentile(np.concatenate(draws), [2.5,97.5]).round(4).tolist()
            diffs.append(dict(reference=a, candidate=b, gain_pp=round(100*delta.mean(), 4),
                              ci95_pp=ci, candidate_only=int((delta>0).sum()),
                              reference_only=int((delta<0).sum())))
        report[name] = dict(n=len(ids), source_episodes=len(eps), arms=table, paired=diffs)
    return report


def compare(dirs, audit=None, subset=False, reps=10000, seed=42):
    check((dirs or audit) and reps > 0, "provide plan directories or --audit and positive --reps")
    groups, models, protocol = {}, {}, None
    result = dict(bootstrap=dict(unit="source_episode", reps=reps, seed=seed))
    for n, folder in enumerate(dirs):
        sig, meta, d = plan(folder)
        if protocol is None:
            protocol, reference = sig, d
        match(reference, d)
        check(sig == protocol, f"{folder}: different " + ", ".join(k for k in sig if sig[k]!=protocol[k]))
        label = f"{n+1}:{meta['arm']}"
        groups[label], models[label] = d, dict(path=str(folder), **meta)
    if groups:
        result.update(protocol=protocol, models=models, planner=paired(groups, protocol["budget"], reps, seed))
    if audit:
        rows = read(audit)
        check({r["policy"] for r in rows} == {"random","replay"}, "need random and replay rows")
        ran, rep = [[r for r in rows if r["policy"] == k] for k in ("random","replay")]
        budget, offset = ran[0]["budget"], rep[0]["goal_offset"]
        random, replay = keyed(ran, budget), keyed(rep, offset)
        match(random, replay)
        check(budget >= offset, "random budget shorter than replay")
        if groups:
            match(reference, random, subset)
            check(budget == protocol["budget"], "audit/plan budgets differ")
        # Replay is a diagnostic with privileged actions, never an equal-budget
        # planner. Its default horizon is the offset. Censor random at the same step.
        result["audit_control"] = paired({"random":random, "replay":replay}, offset, reps, seed)
        result["audit_windows"] = paired({"random":random, **{
            k:{t:d[t] for t in random} for k,d in groups.items()}}, budget, reps, seed)
        reference = random
    result["window_spec"] = {k:next(iter(reference.values()))[k] for k in WINDOW[:4]+["goal_offset"]}
    return result


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        windows = [dict(dataset="visual-cube-single-play-v0.npz", split="dev", split_seed=42,
                        window_seed=4, episode=i//2, step=i%2, start=i, goal=i+25,
                        goal_offset=25, env_seed=i+10, planner_seed=i+20) for i in range(4)]
        def write(path, rows):
            path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
        opts = dict(count=4, task="cube", split="dev", split_seed=42, window_seed=4, goal_offset=25,
                    budget=50, replan=5, population=10, elite=2, iterations=3, horizon=5,
                    cost="trajectory", bf16=False)
        audit, dirs = root/"audit.jsonl", [root/"A", root/"B"]
        for folder in dirs:
            folder.mkdir()
            write(folder/"windows.jsonl",windows)
            digest = hashlib.sha256((folder/"windows.jsonl").read_bytes()).hexdigest()
            cfg = dict(arm=folder.name, checkpoint_sha256="fake", script_sha256="plan", files={},
                       options=opts, block=5, history=3, training_seed=42, manifest_sha256=digest)
            (folder/"config.json").write_text(json.dumps(cfg))
            rows = [dict(w, initial_success=i==0, success=folder==dirs[1] and i<2,
                         truncated=False, steps=50, replans=2, candidate_block_predictions=300,
                         reset_mae=0.) for i,w in enumerate(windows)]
            write(folder/"results.jsonl", rows)
        controls = [dict(r,policy=k,budget=b,steps=b,success=True) for r in rows
                    for k,b in [("random",50),("replay",25)]]
        write(audit, controls)
        out = compare(dirs, audit, reps=500)
        assert out["planner"]["all"]["paired"][0]["ci95_pp"] == [0.,100.]
        assert out["planner"]["initially_unsolved"]["paired"][0]["gain_pp"] == 33.3333
        assert out["audit_control"]["all"]["paired"][0]["gain_pp"] == 100.
        write(audit, controls[:4])
        assert compare(dirs, audit, True, 50)["audit_windows"]["all"]["n"] == 2
        for bad in [controls[:4], controls+[controls[0]], [dict(controls[0],planner_seed=77)]+controls[1:],
                    [dict(r, budget=60) if r["policy"]=="random" else r for r in controls]]:
            write(audit,bad)
            try:
                compare(dirs,audit,reps=20)
            except ValueError:
                continue
            raise AssertionError("invalid input accepted")
    print("paired bootstrap, subgroup, replay horizon and mismatch checks passed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dirs", nargs="*", type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--audit-subset", action="store_true", help="allow audit windows to be a strict subset")
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        try:
            report = compare(args.dirs, args.audit, args.audit_subset, args.reps, args.seed)
            text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            if args.output:
                with args.output.open("x", encoding="utf8") as f:
                    f.write(text+"\n")
            else:
                print(text)
        except (ValueError, KeyError, OSError) as e:
            p.error(str(e))
