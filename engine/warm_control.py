"""D09. Run the D01 warm model with identical CEM budgets on both dev panels."""
import argparse
import fcntl
from pathlib import Path

import compare_dev as cd
import compare_planners as cp
import full_report as fr
import plan_queue as pq


def jobs(phase):
    for seed in fr.SEEDS:
        for variant in ("first_smooth", "second_base", "second_smooth"):
            for task in cp.DATA:
                yield variant, task, seed, "warm"


def build(phase, job):
    variant, task, seed, _ = job
    key = f"{task}_w{seed}"
    smooth = variant.endswith("smooth")
    out = Path("eval/d09", variant, key)
    ref = Path("eval", key)
    first = variant.startswith("first")
    panel = ref/"windows.jsonl" if first else Path(f"run/d08/{task}.jsonl")
    cmd = [pq.SIM, "-Bu", "engine/smooth_eval.py" if smooth else "engine/plan_eval.py",
           "--task", task, "--ckpt", f"run/{key}/last.pt", "--data", pq.DATA[task],
           "--manifest", str(panel), "--window-seed", "20261230" if first else "20261231",
           "--cache-dir", str(pq.CACHE), "--out", str(out), "--split", "dev",
           "--count", "50", "--preset", "dev", "--env-batch", "4", "--cost", "l2",
           "--precision", "bf16", "--device", "cuda"]
    if smooth:
        cmd += ["--rho", "0.8"]
    return variant+"_"+key, cmd, out, ref


def validated(folder, task, seed, warm, smooth, second):
    meta = fr.read(folder/"config.json")
    sig, info, rows = cd.plan(folder)
    summary = fr.read(folder/"summary.json")
    arm = "warm" if warm else "hyp_graph"
    ctrl = Path("eval", f"{task}_w{seed}" if warm else f"{task}{seed}_hyp_graph")
    orig = fr.read(ctrl/"config.json")
    pin = Path(f"run/d08/{task}.jsonl") if second else ctrl/"windows.jsonl"
    cd.check(len(rows) == summary["evaluated"] == 50 and summary["complete"]
             and summary["successes"] == sum(r["success"] for r in rows.values())
             and summary["initial_successes"] == sum(r["initial_success"] for r in rows.values())
             and info["arm"] == arm and sig["training_seed"] == seed, "incomplete evaluation")
    cd.check(meta["manifest_sha256"] == fr.digest(pin) and
             all(meta[k] == orig[k] for k in ("checkpoint_sha256", "files", "script_sha256",
                                              "history", "block", "training_seed", "arm")),
             "D01 checkpoint or manifest mismatch")
    want = orig["options"].copy()
    got = meta["options"].copy()
    for options in (want, got):
        options.pop("manifest", None)
        cd.check(options.pop("precision") in ("auto", "bf16") and options["bf16"], "precision")
    want["window_seed"] = 20261231 if second else 20261230
    if smooth:
        want.update(planner="ar1", rho=.8, smooth_script_sha256=fr.digest(Path("engine/smooth_eval.py")))
    cd.check(want == got and got["split"] == "dev" and got["cost"] == ("l2" if warm else "trajectory"),
             "unexpected CEM settings")
    return rows


def complete(out, ref):
    if not (out/"summary.json").exists() or not fr.read(out/"summary.json")["complete"]:
        return False
    task, seed = ref.name.split("_w")
    variant = out.parent.name
    validated(out, task, int(seed), True, variant.endswith("smooth"), variant.startswith("second"))
    return True


def report(path):
    result = {}
    for task in cp.DATA:
        result[task] = {}
        for panel in ("first", "second"):
            second = panel == "second"
            pairs = {"warm_sampling": {}, "graph_vs_warm": {}}
            for seed in fr.SEEDS:
                w, h = f"{task}_w{seed}", f"{task}{seed}_hyp_graph"
                for name in (w, h):
                    cd.check(fr.digest(Path("run", name, "last.pt")) ==
                             fr.read(Path("eval", name, "config.json"))["checkpoint_sha256"], "weight changed")
                base = Path("eval/d09/second_base", w) if second else Path("eval", w)
                orig = validated(base, task, seed, True, False, second)
                smooth = validated(Path("eval/d09", panel+"_smooth", w), task, seed, True, True, second)
                group = validated(Path("eval", "d08" if second else "d06", "smooth", h),
                                  task, seed, False, True, second)
                cd.match(orig, smooth)
                cd.match(group, smooth)
                pairs["warm_sampling"][seed] = orig, smooth
                pairs["graph_vs_warm"][seed] = smooth, group
            table = result[task][panel] = {}
            for label, group in pairs.items():
                table[label] = cp.stats(group, 50 if task == "cube" else 100, 10000, 42)
                for k, row in table[label].items():
                    print(task, panel, label, k, row["reference"]["wins"], "->",
                          row["candidate"]["wins"], "/", row["n_pairs"], row["gain_pp"], row["ci95_pp"])
    fr.atomic(path, dict(tasks=result, split="dev", verified=18, verify_checkpoints=True,
                         training_seeds=fr.SEEDS, reps=10000, seed=42))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", type=int, nargs="+")
    p.add_argument("--hours", type=float, default=2.)
    p.add_argument("--report", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.phase = "d09"
    if args.report:
        report(args.report)
        return 0
    if args.dry_run:
        print([build(args.phase, job)[0] for job in jobs(args.phase)])
        return 0
    if not args.gpus or min(args.gpus) < 0 or not 0 < args.hours <= 2:
        p.error("set --gpus and use up to two hours")
    with Path("run/planner_experiments.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cd.check(fr.read(Path("run/d08_queue.json"))["finished"], "finish D08 first")
        cd.check(not pq.held(Path("run/dispatch.lock")), "D01 still running")
        orig = pq.jobs, pq.build, pq.complete
        try:
            pq.jobs, pq.build, pq.complete = jobs, build, complete
            return pq.run(args, lock)
        finally:
            pq.jobs, pq.build, pq.complete = orig


if __name__ == "__main__":
    raise SystemExit(main())
