"""D08: confirm a frozen planner change on different development episodes.

From the Linux project root, with the same environment variables as plan_queue:
    python engine/confirm_dev.py --dry-run --gpus 0 1 2 3
    python engine/confirm_dev.py --prepare-only
    python engine/confirm_dev.py --gpus 0 1 2 3 --hours 3

The input manifests are run/d08/{cube,scene}.jsonl. They can be used for
independent replay/random controls before dispatch. These are dev windows;
the training data and checkpoint files stay fixed. No test file is opened.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import compare_dev as cd
import full_report as fr
from ogdata import OGDataset
import plan_queue as pq


ROOT = Path("run/d08")
OUT = Path("eval/d08")
WINDOW_SEED = 20261231
TASKS = ("cube", "scene")
SEEDS = (42, 1337, 3407)
ARMS = ("hyp_graph", "euc_time", "hyp_time", "euc_graph")


def jobs(phase="d08"):
    for seed in SEEDS:
        for variant in ("base", "smooth"):
            for arm in (("hyp_graph",) if variant == "base" else ARMS):
                for task in TASKS:
                    yield variant, task, seed, arm


def build(phase, job):
    variant, task, seed, arm = job
    name = f"{task}{seed}_{arm}"
    out = OUT/variant/name
    cmd = [pq.SIM, "-Bu", "engine/smooth_eval.py" if variant == "smooth" else "engine/plan_eval.py",
           "--ckpt", f"run/{name}/last.pt", "--task", task, "--data", pq.DATA[task],
           "--cache-dir", str(pq.CACHE), "--manifest", str(ROOT/f"{task}.jsonl"),
           "--window-seed", str(WINDOW_SEED), "--out", str(out), "--count", "50",
           "--cost", "trajectory", "--precision", "bf16", "--env-batch", "4",
           "--population", "100", "--elite", "10", "--iterations", "10",
           "--horizon", "5", "--replan", "5", "--device", "cuda",
           "--split", "dev", "--preset", "dev"]
    if variant == "smooth":
        cmd.extend(["--rho", "0.8"])
    return variant+"_"+name, cmd, out, Path("eval", name)


def fresh_rows(ds, used):
    episodes = set(map(int, ds.episode_ids))
    candidates = ds.windows(100, WINDOW_SEED)
    cd.check(len(candidates) == len(episodes) == 100 and
             {r["episode"] for r in candidates} == episodes, "expected one window per dev episode")
    cd.check(len(used) == 50 and used <= episodes, "expected 50 D01 source episodes")
    rows = [r for r in candidates if r["episode"] not in used]
    cd.check(len(rows) == 50 and {r["episode"] for r in rows} == episodes - used
             and len({r["start"] for r in rows}) == 50,
             "D08 must use 50 distinct non-D01 sources")
    return rows


def manifest(task, pins):
    """Exclude the union over all D01 arms and seeds, before reading any D08 result."""
    data = Path(pq.DATA[task])
    ds = OGDataset(data, split="dev", seed=42, goal_offset=25 if task == "cube" else 50)
    old = ds.windows(50, 20261230)
    with zipfile.ZipFile(data) as archive:
        files = {m.filename: [m.file_size, m.CRC] for m in archive.infolist()}
    used = set()
    for seed in SEEDS:
        for arm in ("warm", *ARMS, *(fr.EXTRA if seed == 42 else ())):
            name = f"{task}_w{seed}" if arm == "warm" else f"{task}{seed}_{arm}"
            ref = Path("eval", name)
            summary = fr.read(ref/"summary.json")
            cd.check(summary["complete"], f"Missing D01 evaluation for {name}")
            sig, info, _ = fr.checked_plan(ref, task, seed, arm, summary, arm in ARMS)
            cd.check(sig["files"] == files and
                     sig["script_sha256"] == pins["script_sha256"]["engine/plan_eval.py"],
                     f"{name}: changed D01 planner or dataset")
            rows = cd.read(ref/"windows.jsonl")
            cd.check(rows == old, f"{name}: unexpected D01 windows")
            used.update(r["episode"] for r in rows)
            digest = fr.digest(ref/"windows.jsonl")
            cd.check(digest == pins["d01_manifest_sha256"].setdefault(task, digest),
                     f"{name}: unequal D01 window digests")
            if arm in ARMS:
                pins["checkpoint_sha256"][name] = info["checkpoint"]
    rows = fresh_rows(ds, used)
    raw = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n"
                  for r in rows).encode("utf8")
    pins["manifest_sha256"][task] = hashlib.sha256(raw).hexdigest()
    return raw


def prepare():
    """Pin both manifests and all 24 D01 checkpoints, including on resume."""
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/"prepare.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pins = dict(window_seed=WINDOW_SEED, checkpoint_sha256={}, manifest_sha256={},
                    d01_manifest_sha256={}, script_sha256={s: fr.digest(Path(s))
                    for s in ("engine/plan_eval.py", "engine/smooth_eval.py")})
        manifests = {task: manifest(task, pins) for task in TASKS}
        path = ROOT/"inputs.json"
        if path.exists():
            cd.check(fr.read(path) == pins, "D08 inputs changed; cannot resume")
        else:
            cd.check(not OUT.exists() or not any(OUT.iterdir()), "D08 outputs lack input pins")
        for task, raw in manifests.items():
            target = ROOT/f"{task}.jsonl"
            if not target.exists():
                with target.open("xb") as f:
                    f.write(raw)
                    f.flush()
                    os.fsync(f.fileno())
            cd.check(target.read_bytes() == raw, f"Refusing to overwrite {target}")
            print(task, target, "50 distinct new dev episodes", pins["manifest_sha256"][task],
                  flush=True)
        if not path.exists():
            pq.put(path, pins)
        return pins


def complete(out, ref, pins):
    if not (out/"summary.json").exists():
        return False
    report = fr.read(out/"summary.json")
    if not report["complete"]:
        return False
    config, original = (fr.read(d/"config.json") for d in (out, ref))
    opts, ctrl = config["options"], original["options"]
    task, variant = ctrl["task"], out.parent.name
    expected = dict(task=task, window_seed=WINDOW_SEED, split="dev", split_seed=42, count=50,
                    cost="trajectory", precision="bf16", bf16=True, env_batch=4,
                    population=100, elite=10, iterations=10, horizon=5, replan=5, preset="dev",
                    goal_offset=ctrl["goal_offset"], budget=ctrl["budget"], chunk=512)
    if variant == "smooth":
        expected.update(planner="ar1", rho=0.8,
                        smooth_script_sha256=pins["script_sha256"]["engine/smooth_eval.py"])
    else:
        cd.check("planner" not in opts and "rho" not in opts and config["arm"] == "hyp_graph",
                 f"Unexpected D08 baseline at {out}")
    cd.check(all(opts[k] == v for k, v in expected.items())
             and all(config[k] == original[k] for k in ("arm", "training_seed", "history",
                     "block", "files", "checkpoint_sha256", "script_sha256"))
             and config["manifest_sha256"] == pins["manifest_sha256"][task]
             and config["checkpoint_sha256"] == pins["checkpoint_sha256"][ref.name],
             f"D08 protocol or checkpoint mismatch at {out}")
    _, _, rows = cd.plan(out)
    cd.check(report["planned"] == report["evaluated"] == len(rows) == 50
             and report["successes"] == sum(r["success"] for r in rows.values())
             and report["initial_successes"] == sum(r["initial_success"] for r in rows.values()),
             f"D08 summary mismatch at {out}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", nargs="+", type=int)
    p.add_argument("--hours", type=float, default=3.)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    args.phase = "d08"
    if args.dry_run:
        runs = [build(args.phase, j) for j in jobs()]
        print(len(runs), [r[0] for r in runs])
        return 0
    os.umask(0o077)
    if args.prepare_only:
        prepare()
        return 0
    if not args.gpus or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus):
        p.error("--gpus requires distinct nonnegative GPU indices")
    if not 0 < args.hours < float("inf"):
        p.error("expected a finite positive --hours")
    for folder in ("logs", "run"):
        Path(folder).mkdir(exist_ok=True)
    with Path("run/planner_experiments.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cd.check(not pq.held(Path("run/dispatch.lock")), "D01 dispatcher is active")
        pins = prepare()
        # The standalone command owns this process. Keep the D05/D06 queue's
        # device locks, disk guards, pause/stop, logs and lifecycle unchanged.
        original = pq.jobs, pq.build, pq.complete
        try:
            pq.jobs, pq.build = jobs, build
            pq.complete = lambda out, ref: complete(out, ref, pins)
            return pq.run(args, lock)
        finally:
            pq.jobs, pq.build, pq.complete = original


if __name__ == "__main__":
    sys.exit(main())
