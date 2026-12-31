"""Finite Linux queue for D05, D06, D10 and D12 dev-only planner comparisons."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from dispatch import DATA, CACHE, devices, held, put

SIM = os.environ.get("HYPER_JEPA_SIM_PYTHON", sys.executable)
LOCK_DIR = Path(os.environ["HYPER_JEPA_LOCK_DIR"]) if os.environ.get("HYPER_JEPA_LOCK_DIR") else None

ARMS = ("hyp_graph", "euc_time", "hyp_time", "euc_graph")
# horizon, replan (5-step blocks), iterations.
PLANS = {"fast": (5, 1, 2), "short": (1, 1, 10), "frequent": (5, 1, 10),
         "smooth": (5, 5, 10), "full": (5, 5, 30), "full_smooth": (5, 5, 30)}
PHASES = {"d05": ("fast", "short", "frequent"), "d06": ("smooth",),
          "d10": ("full",), "d12": ("full_smooth",)}


def jobs(phase):
    for seed in (42, 1337, 3407):
        for variant in PHASES[phase]:
            arms = ARMS if variant in ("fast", "smooth") else ("hyp_graph",)
            if phase in ("d10", "d12"):
                arms = ("hyp_time", "hyp_graph")
            for arm in arms:
                for task in ("scene", "cube"):
                    yield variant, task, seed, arm


def build(phase, job):
    variant, task, seed, arm = job
    name = f"{task}{seed}_{arm}"
    script = "smooth_eval" if phase in ("d06", "d12") else "plan_eval"
    horizon, replan, iterations = PLANS[variant]
    population, elite, preset = (300, 30, "full") if phase in ("d10", "d12") else (100, 10, "dev")
    out = Path("eval", phase, variant, name)
    ref = Path("eval", name)
    cmd = [SIM, "-Bu", f"engine/{script}.py", "--ckpt", f"run/{name}/last.pt",
           "--task", task, "--data", DATA[task], "--cache-dir", str(CACHE),
           "--manifest", str(ref/"windows.jsonl"), "--out", str(out), "--count", "50",
           "--cost", "trajectory", "--precision", "bf16", "--env-batch", "4",
           "--population", str(population), "--elite", str(elite), "--iterations", str(iterations),
           "--horizon", str(horizon), "--replan", str(replan), "--device", "cuda",
           "--split", "dev", "--preset", preset]
    if phase in ("d06", "d12"):
        cmd.extend(["--rho", "0.8"])
    return variant+"_"+name, cmd, out, ref


def complete(out, ref):
    if not (out/"summary.json").is_file():
        return False
    result = json.loads((out/"summary.json").read_text())
    if not result["complete"]:
        return False
    config, ctrl = (json.loads((d/"config.json").read_text()) for d in (out, ref))
    if (result["evaluated"] != 50 or config["options"]["split"] != "dev"
            or any(config[k] != ctrl[k] for k in ("checkpoint_sha256", "manifest_sha256",
                                                  "files", "arm", "training_seed"))):
        raise ValueError(f"Summary or control mismatch at {out}")
    return True


def stamp():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def run(args, lock):
    phase = args.phase
    status = Path("run", phase+"_queue.json")
    pending, active, done, failed = [], {}, {}, {}
    for job in jobs(phase):
        name, cmd, out, ref = build(phase, job)
        if complete(out, ref):
            done[name] = json.loads((out/"summary.json").read_text())["successes"]
        else:
            pending.append((name, cmd, out, ref))
    end = time.monotonic()+3600*args.hours
    while True:
        for card, (child, name, out, ref) in list(active.items()):
            rc = child.poll()
            if rc is None:
                continue
            del active[card]
            if rc == 0 and complete(out, ref):
                done[name] = json.loads((out/"summary.json").read_text())["successes"]
            else:
                failed[name] = rc
            print(stamp(), name, "return", rc, "wins", done.get(name), flush=True)
        stopping = (Path("STOP").exists() or time.monotonic() > end or len(failed) >= 2)
        paused = Path("PAUSE").exists() or shutil.disk_usage(".").free < 40*(1 << 30)
        if pending and not (stopping or paused):
            try:
                free = devices()
            except (OSError, subprocess.SubprocessError):
                free = {}
            for card in sorted(args.gpus, key=lambda n: -free.get(n, 0)):
                if not pending:
                    break
                if card in active or free.get(card, 0) < 24000:
                    continue
                if LOCK_DIR and held(LOCK_DIR/f"gpu{card}.lock"):
                    continue
                if card == 1 and any(held(Path("run", n+".lock")) for n in ("grid_queue", "grid_extra")):
                    continue
                name, cmd, out, ref = pending.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(card),
                           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
                with Path("logs", f"{phase}_{name}_{time.time_ns()}.log").open("x") as f:
                    child = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),))
                active[card] = child, name, out, ref
                print(stamp(), "started", card, child.pid, name, flush=True)
        snapshot = dict(phase=phase, time=stamp(), pid=os.getpid(), done=done, failed=failed,
                        active={n: dict(gpu=c, pid=p.pid) for c, (p, n, _, _) in active.items()},
                        pending=[v[0] for v in pending], paused=paused, stopping=stopping,
                        finished=not (pending or active or failed))
        put(status, snapshot)
        if not active and (stopping or not pending):
            return 0 if snapshot["finished"] else 1
        time.sleep(4)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", required=True, choices=PHASES)
    p.add_argument("--gpus", nargs="+", type=int, required=True)
    p.add_argument("--hours", type=float, default=3.)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        tasks = list(jobs(args.phase))
        print(len(tasks), [build(args.phase, j)[0] for j in tasks])
        return 0
    for folder in ("logs", "run"):
        Path(folder).mkdir(exist_ok=True)
    with Path("run", "planner_experiments.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run(args, lock)


if __name__ == "__main__":
    sys.exit(main())
