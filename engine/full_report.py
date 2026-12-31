"""Snapshot the full training queue's 50-window development evaluations.

Run from the experiment root, even during training:
    python engine/full_report.py --out run/full_report.json [--verify-checkpoints]

Only matched seeds enter each contrast. The trajectory bootstrap conditions
on these fitted models and the shared planner seeds. Seed variability is
reported separately. Replay uses privileged actions at the shorter horizon.
"""
import argparse
import datetime
import hashlib
import json
import os
from itertools import combinations
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from . import compare_dev as cd
else:
    import compare_dev as cd


SEEDS = (42, 1337, 3407)
CORE = ("warm", "euc_time", "euc_graph", "hyp_time", "hyp_graph")
EXTRA = ("hyp_drop", "hyp_filter")
SUBSETS = ("all", "initially_unsolved")
PRIMARY = ("hyp_graph_minus_hyp_time", "euc_graph_minus_euc_time",
           "hyp_graph_minus_euc_graph", "hyp_time_minus_euc_time", "graph_interaction")
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, result):
    path.parent.mkdir(exist_ok=True, parents=True)
    text = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    f = tempfile.NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def checked_plan(folder, task, seed, arm, summary, verify):
    sig, info, rows = cd.plan(folder)
    offset = 25 if task == "cube" else 50
    expected = dict(task=task, training_seed=seed, split="dev", split_seed=42,
                    window_seed=20261230, goal_offset=offset, budget=2*offset,
                    block=5, history=3, cost="l2" if arm == "warm" else "trajectory")
    cd.check(info["arm"] == arm, "wrong arm")
    for k, v in expected.items():
        cd.check(sig[k] == v, f"unexpected {k}={sig[k]!r}, expected {v!r}")
    cd.check(len(rows) == 50 and summary["evaluated"] == summary["planned"] == 50,
             "expected 50 completed dev windows")
    cd.check(sum(r["success"] for r in rows.values()) == summary["successes"] and
             sum(r["initial_success"] for r in rows.values()) == summary["initial_successes"],
             "summary disagrees with raw results")
    if verify:
        cd.check(digest(Path("run", folder.name, "last.pt")) == info["checkpoint"],
                 "checkpoint SHA-256 mismatch")
    # Training seed and warm's different cost were verified above. No other
    # compare_dev signature field may differ across arms or training seeds.
    return {k: v for k, v in sig.items() if k not in ("training_seed", "cost")}, info, rows


def stat(x):
    return round(float(x), 4)


def aggregate(groups, reference, reps, rng_seed):
    """Average matched seed contrasts per window before drawing source clusters."""
    models, pairs = {}, {}
    arms = [a for a in ("random", *CORE, *EXTRA) if a in groups]
    for subset in SUBSETS:
        ids = sorted(i for i, r in reference.items()
                     if subset == "all" or not r["initial_success"])
        episodes, idx = np.unique([reference[i]["episode"] for i in ids], return_inverse=True)
        if len(episodes) > 1:
            rng = np.random.default_rng(rng_seed)
            n = len(episodes)
            # Mirror compare_dev.paired's draw sequence across all seeds.
            draws = np.concatenate([rng.integers(n, size=(min(512, reps-i), n))
                                    for i in range(0, reps, 512)])
            denom = np.bincount(idx)[draws].sum(1)

        def summarize(values, mean_key):
            seeds = [s for s in SEEDS if s in values]
            out = dict(n=len(ids), source_episodes=len(episodes), by_seed={},
                       sd_pp=None, ci95_pp=None, **{mean_key: None})
            if not ids or not values:
                return out
            x = np.stack(list(values.values()))
            by_seed = x.mean(axis=1)
            out[mean_key] = stat(by_seed.mean())
            if seeds:
                out["by_seed"] = {str(s): stat(values[s].mean()) for s in seeds}
            if len(seeds) > 1:
                out["sd_pp"] = stat(by_seed.std(ddof=1))
            if len(episodes) > 1:
                sums = np.bincount(idx, weights=x.mean(axis=0))
                boot = sums[draws].sum(1) / denom
                out["ci95_pp"] = np.percentile(boot, [2.5, 97.5]).round(4).tolist()
            return out

        def seed_info(seeds):
            return dict(seeds=seeds, n_seeds=len(seeds), complete=tuple(seeds) == SEEDS)

        data = {}
        for arm in arms:
            data[arm] = {s: np.array([100.*rows[i]["success"] for i in ids])
                         for s, rows in groups[arm].items()}
            seeds = [s for s in SEEDS if s in data[arm]]
            meta = seed_info(seeds) if arm != "random" else dict(fixed_control=True)
            models.setdefault(arm, meta)[subset] = summarize(data[arm], "mean_sr_pct")

        def contrast(name, weights):
            seeds = [s for s in SEEDS if all(s in data[a] for a in weights if a != "random")]
            deltas = {s: sum(w*data[a][None if a == "random" else s]
                             for a, w in weights.items()) for s in seeds}
            detail = pairs.setdefault(name, dict(weights=weights, **seed_info(seeds),
                                                  cross_cost="warm" in weights and "random" not in weights))
            detail[subset] = summarize(deltas, "gain_pp")

        for a, b in combinations(arms, 2):
            contrast(f"{b}_minus_{a}", {b: 1, a: -1})
        if all(a in data for a in CORE[1:]):
            contrast("graph_interaction", dict(hyp_graph=1, hyp_time=-1, euc_graph=-1, euc_time=1))
    return models, pairs


def task_report(task, args):
    status, groups, errors, per_seed = {}, {}, {}, {}
    report = dict(status=status, errors=errors, per_seed=per_seed, models={}, pairwise={})
    reference = protocol = None
    dataset = "visual-" + ("cube-single" if task == "cube" else "scene") + "-play-v0.npz"
    offset = 25 if task == "cube" else 50
    audit = Path("eval", task+"_audit.jsonl")
    audit_key = task+"_audit"
    status[audit_key] = dict(state="missing")
    if audit.is_file():
        try:
            lines = [s for s in audit.read_text(encoding="utf8").splitlines() if s.strip()]
            if len(lines) < 100:
                status[audit_key] = dict(state="in_progress", records=len(lines))
            else:
                cd.check(len(lines) == 100, "expected exactly 50 replay and random windows")
                control = cd.compare([], audit=audit, reps=args.reps, seed=args.seed)
                cd.check(control["window_spec"] == dict(dataset=dataset, split="dev", split_seed=42,
                         window_seed=20261230, goal_offset=offset), "wrong audit split, seed or offset")
                random = cd.keyed([r for r in cd.read(audit) if r["policy"] == "random"], 2*offset)
                cd.check(len(random) == 50, "expected 50 random windows")
                reference = random
                groups["random"] = {None: random}
                report["audit_control"] = control["audit_control"]
                status[audit_key] = dict(state="verified")
        except ERRORS as exc:
            errors[audit_key] = str(exc)
            status[audit_key] = dict(state="invalid")

    for seed in SEEDS:
        for arm in CORE + (EXTRA if seed == SEEDS[0] else ()):
            name = f"{task}_w{seed}" if arm == "warm" else f"{task}{seed}_{arm}"
            folder = Path("eval", name)
            done = Path("run", name, "DONE")
            summary = folder/"summary.json"
            state = status[name] = dict(state="missing")
            try:
                if done.is_file():
                    steps = int(done.read_text().strip())
                    cd.check(steps > 0, "invalid training step count")
                    state.update(state="trained", training_steps=steps)
                elif Path("logs", name+".log").exists():
                    state.update(state="training_or_interrupted")
                if not summary.exists():
                    continue
                s = read(summary)
                state.update(state="evaluating", evaluated=s["evaluated"])
                if s["complete"] is not True:
                    continue
                cd.check("training_steps" in state, "completed evaluation without training DONE")
                sig, meta, rows = checked_plan(folder, task, seed, arm, s, args.verify_checkpoints)
                cd.check(next(iter(rows.values()))["dataset"] == dataset, "wrong dataset")
                if protocol is not None:
                    cd.check(sig == protocol, "protocol mismatch: " +
                             ", ".join(k for k in sig if sig[k] != protocol[k]))
                if reference is not None:
                    cd.match(reference, rows)
                else:
                    reference = rows
                protocol = sig
                groups.setdefault(arm, {})[seed] = rows
                state.update(state="verified", checkpoint_sha256=meta["checkpoint"])
            except ERRORS as exc:
                state.update(state="invalid")
                errors[name] = str(exc)

    report["protocol"] = protocol
    report["verified"] = sum(len(r) for a, r in groups.items() if a != "random")
    report["core_complete"] = all(set(groups.get(a, {})) == set(SEEDS) for a in CORE)
    if reference is not None:
        report["models"], report["pairwise"] = aggregate(groups, reference, args.reps, args.seed)
        for s in SEEDS:
            selected = {a: g[s] for a, g in groups.items() if s in g}
            if selected:
                if "random" in groups:
                    selected = {"random": groups["random"][None], **selected}
                per_seed[str(s)] = cd.paired(selected, 2*offset, args.reps, args.seed)
    return report


def overview(task, report):
    print(f"{task} verified={report['verified']} core_complete={report['core_complete']} "
          f"audit={report['status'][task+'_audit']['state']} invalid={len(report['errors'])}")
    for name, reason in report["errors"].items():
        print(f"  rejected {name}: {reason}")
    for name, row in report["models"].items():
        seeds = "fixed" if name == "random" else ",".join(map(str, row["seeds"]))
        print(f"  {name} [{seeds}] SR% all={row['all']['mean_sr_pct']} "
              f"unsolved={row['initially_unsolved']['mean_sr_pct']} n={row['initially_unsolved']['n']}")
    for name in PRIMARY:
        row = report["pairwise"].get(name)
        if row and row["n_seeds"]:
            desc = " ".join(f"{k}={row[k]['gain_pp']} {row[k]['ci95_pp']}" for k in SUBSETS)
            print(f"  {name} {row['seeds']} pp {desc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("run/full_report.json"))
    parser.add_argument("--verify-checkpoints", action="store_true")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42, help="bootstrap RNG only")
    args = parser.parse_args()
    if args.reps < 1 or args.seed < 0:
        parser.error("need positive --reps and nonnegative --seed")
    result = dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                  training_seeds=SEEDS, verify_checkpoints=args.verify_checkpoints,
                  bootstrap=dict(reps=args.reps, seed=args.seed, unit="source_episode",
                                 ci="95% percentile conditional on fitted models and planner seeds"),
                  notes=["Each contrast uses only shared training seeds. SD is the sample SD across seeds.",
                         "Random is one shared control. Replay is diagnostic only.",
                         "Warm uses terminal L2. Other learned arms use trajectory cost.",
                         "Interaction is (hyp_graph - hyp_time) - (euc_graph - euc_time)."],
                  tasks={t: task_report(t, args) for t in ("cube", "scene")})
    atomic(args.out, result)
    for task, report in result["tasks"].items():
        overview(task, report)
    if any(r["errors"] for r in result["tasks"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
