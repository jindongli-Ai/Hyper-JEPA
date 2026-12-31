"""D05/D06/D10 versus D01 and D12 versus D10 on identical dev checkpoints and windows.

python engine/compare_planners.py --out run/d05_summary.json
python engine/compare_planners.py --variants smooth --out run/d06_summary.json
python engine/compare_planners.py --variants full --verify-checkpoints --out run/d10_summary.json
python engine/compare_planners.py --variants full_smooth --verify-checkpoints --out run/d12_summary.json
python engine/compare_planners.py --self-test
"""
import argparse
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import compare_dev as cd, full_report as fr
else:
    import compare_dev as cd
    import full_report as fr

# horizon, blocks executed between replans, CEM iterations
PLANS = {"d01": (5, 5, 10), "fast": (5, 1, 2), "short": (1, 1, 10),
         "frequent": (5, 1, 10), "smooth": (5, 5, 10), "full": (5, 5, 30),
         "full_smooth": (5, 5, 30)}
ARMS = ("hyp_graph", "euc_time", "hyp_time", "euc_graph")
DATA = {"cube": "visual-cube-single-play-v0.npz", "scene": "visual-scene-play-v0.npz"}


def load(folder, task, seed, arm, mode, verify=False):
    path = folder / "summary.json"
    if not path.is_file():
        return None
    summary = fr.read(path)
    if summary["complete"] is False:
        return None
    cd.check(summary["complete"] is True, "completion flag")
    sig, info, rows = fr.checked_plan(folder, task, seed, arm, summary, verify)
    cfg = fr.read(folder / "config.json")
    opts = cfg["options"]
    cd.check(re.fullmatch(r"[0-9a-f]{64}", info["checkpoint"]), "checkpoint digest")
    cd.check(next(iter(rows.values()))["dataset"] == DATA[task], "dataset")
    cd.check((sig["horizon"], sig["replan"], sig["iterations"]) == PLANS[mode],
             "unexpected planner")
    expected = (300, 30, "full") if mode in ("full", "full_smooth") else (100, 10, "dev")
    cd.check((sig["population"], sig["elite"], opts["preset"]) == expected
             and sig["bf16"] is True and opts["env_batch"] == 4 and opts["chunk"] == 512,
             "unexpected CEM protocol")
    if mode in ("smooth", "full_smooth"):
        cd.check(opts.pop("rho") == 0.8 and opts.pop("planner") == "ar1"
                 and opts.pop("smooth_script_sha256") == fr.digest(Path(__file__).with_name("smooth_eval.py")),
                 "smooth policy")
    # D01 auto resolved to bf16. Passing --manifest omits its Path from options.
    cd.check(opts.pop("precision") in ("auto", "bf16"), "precision")
    opts.pop("manifest", None)
    for k in ("horizon", "replan", "iterations", "population", "elite", "preset"):
        opts.pop(k)
    cd.check(sum(r["candidate_block_predictions"] for r in rows.values())
             == summary["candidate_block_predictions"], "compute accounting")
    return cfg, rows


def stats(pairs, budget, reps, rng_seed):
    # Keep the original source episode IDs when pooling matched seeds. Every
    # bootstrap draw includes all seeds and all windows from the sampled episode.
    groups = {label: {(seed, i): row for seed, pair in pairs.items()
                      for i, row in pair[index].items()}
              for index, label in enumerate(("reference", "candidate"))}
    summary = cd.paired(groups, budget, reps, rng_seed)
    out = {}
    for subset in fr.SUBSETS:
        row = summary[subset]
        item = out[subset] = dict(n_windows=row["n"] // len(pairs), n_pairs=row["n"])
        if not row["n"]:
            continue
        effect = row["paired"][0]
        item.update(source_episodes=row["source_episodes"], **{
            key: effect[key] for key in ("reference_only", "candidate_only", "gain_pp", "ci95_pp")})
        for label, records in groups.items():
            rows = [r for r in records.values() if subset == "all" or not r["initial_success"]]
            item[label] = dict(row["arms"][label])
            for k in ("replans", "candidate_block_predictions"):
                item[label]["mean_"+k] = fr.stat(np.mean([r[k] for r in rows]))
    return out


def report(args, root=Path("eval")):
    result = dict(verified=0, planned=0, missing=[], invalid=[], tasks={},
                  training_seeds=args.seeds, verify_checkpoints=args.verify_checkpoints,
                  bootstrap=dict(unit="source_episode", reps=args.reps, seed=args.seed,
                                 estimand="candidate minus reference, pp; fixed common training and planner seeds"),
                  reference={m: ("D10" if m == "full_smooth" else "D01") for m in args.variants})
    for task in DATA:
        budget = 50 if task == "cube" else 100
        tables = result["tasks"][task] = {}
        controls = {}
        anchor = None
        label_arms = {}
        for mode in args.variants:
            phase = {"smooth": "d06", "full": "d10", "full_smooth": "d12"}.get(mode, "d05")
            table = tables[mode] = {}
            for arm in args.arms:
                if ((mode in ("short", "frequent") and arm != "hyp_graph")
                        or (mode in ("full", "full_smooth") and arm not in ("hyp_time", "hyp_graph"))):
                    table[arm] = dict(state="not_scheduled")
                    continue
                pairs = {}
                entry = table[arm] = dict(seeds=[], missing=[], invalid=[], per_seed={})
                for seed in args.seeds:
                    name = f"{task}{seed}_{arm}"
                    key = f"{mode}_{name}"
                    result["planned"] += 1
                    stage = "D01"
                    try:
                        if name not in controls:
                            controls[name] = load(root/name, task, seed, arm, "d01", args.verify_checkpoints)
                        base = controls[name]
                        candidate = None
                        if mode == "full_smooth" and base is not None:
                            stage = "D10"
                            full = load(root/"d10"/"full"/name, task, seed, arm, "full")
                            if full is not None:
                                cd.check(base[0] == full[0], "D10 control mismatch")
                                cd.match(base[1], full[1])
                            base = full
                        if base is not None:
                            stage = "candidate"
                            candidate = load(root/phase/mode/name, task, seed, arm, mode)
                        if candidate is None:
                            entry["missing"].append(seed)
                            result["missing"].append(dict(job=key, stage=stage))
                            continue
                        stage = "configuration"
                        cd.check(base[0] == candidate[0], "different checkpoint, manifest or protocol")
                        stage = "window alignment"
                        cd.match(base[1], candidate[1])
                        if anchor is not None:
                            cd.match(anchor, base[1])
                        else:
                            anchor = base[1]
                        pairs[seed] = (base[1], candidate[1])
                        entry["seeds"].append(seed)
                        result["verified"] += 1
                    except fr.ERRORS:
                        # Never publish paths or arbitrary data from an exception.
                        entry["invalid"].append(seed)
                        result["invalid"].append(dict(job=key, stage=stage))
                entry["state"] = ("complete" if len(pairs) == len(args.seeds) else
                                  "partial" if pairs else "invalid" if entry["invalid"] else "missing")
                if pairs:
                    if mode in ("smooth", "full", "full_smooth") and arm in ("hyp_time", "hyp_graph"):
                        ref = "full" if mode == "full_smooth" else "dev"
                        for label, index in ((ref, 0), (mode, 1)):
                            rows = label_arms.setdefault(label, {}).setdefault(arm, {})
                            rows.update({s: p[index] for s, p in pairs.items()})
                    pooled = stats(pairs, budget, args.reps, args.seed)
                    entry.update(pooled)
                    for seed, pair in pairs.items():
                        entry["per_seed"][str(seed)] = (
                            pooled if len(pairs) == 1 else stats({seed: pair}, budget, args.reps, args.seed))
        for label, arms in label_arms.items():
            if len(arms) != 2:
                continue
            time, graph = arms["hyp_time"], arms["hyp_graph"]
            common = [s for s in args.seeds if s in time and s in graph]
            if common:
                matched = {s: (time[s], graph[s]) for s in common}
                contrast = stats(matched, budget, args.reps, args.seed)
                contrast["seeds"] = common
                result.setdefault("graph_minus_time", {}).setdefault(task, {})[label] = contrast
    return result


def overview(result):
    print("paired {verified}/{planned}".format(**result), "missing", len(result["missing"]),
          "invalid", len(result["invalid"]))
    for task, tables in result["tasks"].items():
        for mode, table in tables.items():
            for arm, entry in table.items():
                if not entry.get("seeds"):
                    continue
                line = [task, mode, arm, str(entry["seeds"])]
                for subset in fr.SUBSETS:
                    x = entry[subset]
                    if x["n_pairs"]:
                        line.append(f"{subset}={x['reference']['wins']}->{x['candidate']['wins']}"
                                    f"/{x['n_pairs']} {x['gain_pp']:+.2f} pp {x['ci95_pp']}")
                print(" ".join(line))
    for item in result["invalid"]:
        print("rejected", item["job"], item["stage"])
    for task, tables in result.get("graph_minus_time", {}).items():
        for mode, contrast in tables.items():
            x = contrast["all"]
            print(task, mode, "hyp_graph minus hyp_time", contrast["seeds"],
                  f"{x['gain_pp']:+.2f} pp {x['ci95_pp']}")


def self_test():
    def group(wins):
        return {i: dict(episode=i//2, success=i in wins, steps=50, initial_success=i == 0,
                        reset_mae=0., truncated=False, replans=2, candidate_block_predictions=10000)
                for i in range(4)}

    pairs = {42: (group({2}), group({0, 1, 2})), 1337: (group({2}), group({0, 1}))}
    d = stats(pairs, 50, 500, 42)
    a = d["all"]
    assert a["n_pairs"] == 8 and a["n_windows"] == 4 and a["source_episodes"] == 2
    assert a["reference_only"] == 1 and a["candidate_only"] == 4 and a["gain_pp"] == 37.5
    assert a["ci95_pp"] == [-25., 100.] and a["reference"]["mean_replans"] == 2
    assert d["initially_unsolved"]["gain_pp"] == 16.6667
    assert d["initially_unsolved"]["candidate"]["mean_candidate_block_predictions"] == 10000
    print("Paired planner checks passed.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", choices=list(PLANS)[1:], nargs="+", default=["fast", "short", "frequent"])
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    p.add_argument("--seeds", choices=fr.SEEDS, type=int, nargs="+", default=fr.SEEDS)
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42, help="bootstrap RNG only")
    p.add_argument("--verify-checkpoints", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.reps < 1 or args.seed < 0 or any(len(set(v)) != len(v) for v in
                                            (args.seeds, args.variants, args.arms)):
        p.error("use distinct variants, seeds and arms, positive reps and nonnegative bootstrap seed")
    data = report(args)
    if args.out:
        fr.atomic(args.out, data)
    overview(data)
    if data["invalid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
