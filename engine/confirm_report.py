"""D08 paired follow-up on development episodes disjoint from D01.

python -B engine/confirm_report.py --verify-checkpoints --out run/d08_summary.json
Requires all 30 D08 evaluations, the frozen D08 inputs and the D01 controls.
The smooth hyperbolic graph model is always the candidate. The original CEM
control is evaluated on the *new* starts too. No difference spans two panels.
"""
import argparse
from pathlib import Path

if __package__:
    from . import compare_dev as cd, compare_planners as cp, full_report as fr
    from .ogdata import OGDataset
else:
    import compare_dev as cd
    import compare_planners as cp
    import full_report as fr
    from ogdata import OGDataset


WINDOW_SEED = 20261231
CONTROL = "base_hyp_graph"
CANDIDATE = "smooth_hyp_graph"
REFERENCES = {
    "smooth_minus_base": CONTROL,
    "hyp_graph_minus_hyp_time": "smooth_hyp_time",
    "hyp_graph_minus_euc_graph": "smooth_euc_graph",
    "hyp_graph_minus_euc_time": "smooth_euc_time",
}


def panel(task, inputs):
    path = Path("run/d08", task + ".jsonl")
    cd.check(fr.digest(path) == inputs["manifest_sha256"][task], f"{task}: D08 manifest changed")
    rows = cd.read(path)
    cd.check(len(rows) == len({r["episode"] for r in rows}) == 50,
             f"{task}: need exactly 50 distinct development episodes")
    cd.check(all(r["window_seed"] == WINDOW_SEED and r["split"] == "dev" and
                 r["dataset"] == cp.DATA[task] for r in rows), f"{task}: unexpected panel")
    return rows


def check_panel(task, locked, old):
    used = {r["episode"] for r in old.values()}
    cd.check(len(used) == 50 and used.isdisjoint(r["episode"] for r in locked),
             f"{task}: invalid D01 panel or D08 contains D01 episodes")
    cd.check(set(old).isdisjoint(r["start"] for r in locked), f"{task}: reused D01 starts")
    # An archive can be checked without the dataset. On the training host also
    # regenerate the frozen draw without loading RGB or any validation data.
    data = Path("data", cp.DATA[task])
    if not data.is_file():
        return False
    ds = OGDataset(data, split="dev", seed=42, goal_offset=25 if task == "cube" else 50)
    expected = [r for r in ds.windows(100, WINDOW_SEED) if r["episode"] not in used]
    cd.check(locked == expected, f"{task}: panel differs from deterministic dev draw")
    return True


def evaluation(folder, phase, control, inputs, task):
    path = folder / "summary.json"
    cd.check(path.is_file(), f"missing {phase}/{folder.name}")
    summary = fr.read(path)
    cd.check(summary["complete"] is True and summary["planned"] == summary["evaluated"] == 50,
             f"incomplete {phase}/{folder.name}")
    _, _, rows = cd.plan(folder)
    cfg = fr.read(folder / "config.json")
    opts = cfg["options"]
    cd.check(cfg["manifest_sha256"] == inputs["manifest_sha256"][task], "D08 manifest mismatch")
    cd.check(opts["window_seed"] == WINDOW_SEED and opts["bf16"] is True, "window seed or bf16")
    cd.check(opts.pop("precision") in ("bf16", "auto"), "unexpected precision")
    opts.pop("manifest", None)
    cd.check(tuple(opts.pop(k) for k in ("horizon", "replan", "iterations")) == cp.PLANS["d01"],
             "changed CEM dimensions")
    if phase == "smooth":
        cd.check(opts.pop("rho") == 0.8 and opts.pop("planner") == "ar1" and
                 opts.pop("smooth_script_sha256") == inputs["script_sha256"]["engine/smooth_eval.py"],
                 "wrong AR(1) protocol or script")
    # cp.load has already checked the D01 control and removed the dimensions
    # and precision flags above. The only remaining differences are the panel.
    cfg["manifest_sha256"] = control["manifest_sha256"]
    opts["window_seed"] = control["options"]["window_seed"]
    cd.check(cfg == control, "checkpoint, data or D01 protocol mismatch")
    cd.check(summary["source_episodes"] == len({r["episode"] for r in rows.values()}) == 50,
             "episode count mismatch")
    for stat, key in (("successes", "success"), ("initial_successes", "initial_success"),
                      ("truncations", "truncated"), ("candidate_block_predictions", "candidate_block_predictions")):
        cd.check(summary[stat] == sum(r[key] for r in rows.values()), f"incorrect {stat}")
    return rows


def summarize(pairs, budget, reps, seed):
    stats = cp.stats(pairs, budget, reps, seed)
    for subset in fr.SUBSETS:
        d = stats[subset]
        if d["n_pairs"]:
            d["net_wins"] = d["candidate_only"] - d["reference_only"]
            d["both_success"] = d["candidate"]["wins"] - d["candidate_only"]
            d["neither_success"] = d["n_pairs"] - d["both_success"] - d["reference_only"] - d["candidate_only"]
    return stats


def task_report(task, inputs, args):
    locked = panel(task, inputs)
    old = anchor = None
    plans = {}
    for seed in fr.SEEDS:
        for arm in cp.ARMS:
            name = f"{task}{seed}_{arm}"
            source = cp.load(Path("eval", name), task, seed, arm, "d01", args.verify_checkpoints)
            cd.check(source is not None, f"missing or incomplete D01 control {name}")
            control, previous = source
            cd.check(control["checkpoint_sha256"] == inputs["checkpoint_sha256"][name],
                     f"{name}: wrong D01 weights")
            cd.check(control["script_sha256"] == inputs["script_sha256"]["engine/plan_eval.py"],
                     f"{name}: different D01 planner")
            cd.check(control["manifest_sha256"] == inputs["d01_manifest_sha256"][task],
                     f"{name}: D01 panel mismatch")
            if old is None:
                old = previous
                regenerated = check_panel(task, locked, old)
            else:
                cd.match(old, previous)
            for phase in (("base", "smooth") if arm == "hyp_graph" else ("smooth",)):
                try:
                    rows = evaluation(Path("eval/d08", phase, name), phase, control, inputs, task)
                    if anchor is None:
                        anchor = rows
                    else:
                        cd.match(anchor, rows)
                except fr.ERRORS as exc:
                    raise ValueError(f"{phase}/{name}: {exc}") from exc
                plans.setdefault(f"{phase}_{arm}", {})[seed] = rows

    contrasts = {}
    budget = 50 if task == "cube" else 100
    for label, ref in REFERENCES.items():
        pairs = {s: (plans[ref][s], plans[CANDIDATE][s]) for s in fr.SEEDS}
        pooled = summarize(pairs, budget, args.reps, args.seed)
        per_seed = {str(s): summarize({s: pair}, budget, args.reps, args.seed)
                    for s, pair in pairs.items()}
        contrasts[label] = dict(reference=ref, candidate=CANDIDATE, per_seed=per_seed, **pooled)
    # The primary comparisons above always include the full panel. Only this
    # secondary check conditions on privileged replay outcomes.
    raw = cd.read(Path("eval", f"d08_{task}_audit.jsonl"))
    cd.check(len(raw) == 100, "incomplete replay/random audit")
    audit = {}
    for mode, limit in (("replay", budget//2), ("random", budget)):
        group = cd.keyed([r for r in raw if r["policy"] == mode], limit)
        cd.match(anchor, group)
        hard = [r for r in group.values() if not r["initial_success"]]
        audit[mode] = dict(wins=sum(r["success"] for r in group.values()),
                           hard_wins=sum(r["success"] for r in hard), hard_n=len(hard))
        if mode == "replay":
            cd.check(hard and audit[mode]["hard_wins"] >= len(hard)/2
                     and sum(r["reset_mae"] for r in group.values())/len(group) <= 15,
                     "check simulator restoration")
            keep = {i for i, r in group.items() if r["success"]}
    filtered = {s: tuple({i: row for i, row in plans[name][s].items() if i in keep}
                         for name in (CONTROL, CANDIDATE)) for s in fr.SEEDS}
    audit["replay_success_only"] = summarize(filtered, budget, args.reps, args.seed)
    return dict(n_windows=len(anchor), initially_unsolved=sum(not r["initial_success"] for r in anchor.values()),
                source_episodes=50, d01_overlap=0, regenerated_panel=regenerated,
                contrasts=contrasts, audit=audit)


def report(args):
    inputs = fr.read(Path("run/d08/inputs.json"))
    cd.check(inputs["window_seed"] == WINDOW_SEED, "incorrect frozen window seed")
    for script in ("engine/plan_eval.py", "engine/smooth_eval.py"):
        cd.check(fr.digest(Path(script)) == inputs["script_sha256"][script], f"{script} changed")
    tasks = {task: task_report(task, inputs, args) for task in cp.DATA}
    return dict(phase="D08", split="dev", verified=30, window_seed=WINDOW_SEED,
                training_seeds=fr.SEEDS, verify_checkpoints=args.verify_checkpoints, tasks=tasks,
                bootstrap=dict(unit="source_episode", reps=args.reps, seed=args.seed,
                               estimand="candidate minus reference, pp; fixed training and planner seeds"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-checkpoints", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("run/d08_summary.json"))
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42, help="bootstrap seed only")
    args = parser.parse_args()
    if args.reps < 1 or args.seed < 0:
        parser.error("need positive reps and a nonnegative seed")
    try:
        result = report(args)
    except fr.ERRORS as exc:
        parser.error(f"D08 report not updated. {exc}")
    fr.atomic(args.out, result)
    print("D08 dev 30/30 verified. D01 source episode overlap 0.")
    for task, data in result["tasks"].items():
        for label, detail in data["contrasts"].items():
            line = [task, label]
            for subset in fr.SUBSETS:
                x = detail[subset]
                if x["n_pairs"]:
                    net = [detail["per_seed"][str(s)][subset]["net_wins"] for s in fr.SEEDS]
                    line.append(f"{subset}={x['reference']['wins']}->{x['candidate']['wins']}/"
                                f"{x['n_pairs']} {x['gain_pp']:+.2f} pp {x['ci95_pp']} net={net}")
            print(" ".join(line))


if __name__ == "__main__":
    main()
