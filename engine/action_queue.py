"""D07: four seed-42 action-ranking runs and their matched D01 dev evaluations.

Linux, project root: python engine/action_queue.py --gpus 0 1 2 3 --dry-run
Use the training interpreter and set HYPER_JEPA_SIM_PYTHON for evaluation.
"""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import compare_dev as cd
import dispatch
import full_report as fr
import plan_queue as pq


ROOT = Path("run/d07")
STATUS = Path("run/d07_queue.json")
TASKS = ("cube", "scene")
ARMS = ("hyp_graph", "euc_graph")


def jobs(trainer):
    controls = {j.name: j.args for j in dispatch.schedule([42])}
    for arm in ARMS:
        for task in TASKS:
            name = f"{task}42_{arm}"
            train = list(map(str, controls[name]))
            train[0] = trainer
            train[train.index("--out")+1] = str(ROOT/name)
            train += ["--action-rank-weight", "0.03"]
            yield name, ([sys.executable, "-Bu", *train], None)
            ev = list(map(str, controls[name+"_dev"]))
            ev[ev.index("--ckpt")+1] = str(ROOT/name/"last.pt")
            ev[ev.index("--out")+1] = f"eval/d07/{name}"
            ev += ["--manifest", f"eval/{name}/windows.jsonl"]
            yield name+"_dev", ([pq.SIM, "-Bu", *ev], name)


def verify_inputs(args):
    """Cross-check D01 and pin all inputs before first launch and on resume."""
    control = fr.read(Path("run/queue_status.json"))
    pins = {name: fr.digest(Path(name)) for name in
            (args.trainer, "engine/geometry.py", "engine/plan_eval.py", "engine/ogdata.py")}
    for index, task in enumerate(TASKS):
        warm = f"{task}_w42"
        pins[warm] = fr.digest(Path("run", warm, "last.pt"))
        cd.check(pins[warm] == fr.read(Path("eval", warm, "config.json"))["checkpoint_sha256"],
                 f"{warm}: changed warm checkpoint")
        labels = Path("run", task+"42.npz")
        pins[task] = fr.digest(labels)
        if args.label_sha256:
            cd.check(pins[task] == args.label_sha256[index].lower(), f"{task}: changed labels")
        with np.load(labels, allow_pickle=False) as f:
            y = f["labels"]
            counts = [float(np.mean(y != 0)), int((y < 0).sum()), int((y > 0).sum())]
            cd.check(y.shape == (50000,) and f["task"].item() == task and f["seed"].item() == 42
                     and counts == control["coverage_reversed_forward"][task+"42_labels"],
                     f"{task}: D01 label mismatch")
        for arm in ARMS:
            name = f"{task}42_{arm}"
            ref = Path("eval", name)
            cfg = fr.read(ref/"config.json")
            pins[name] = fr.digest(ref/"windows.jsonl")
            cd.check(pins[name] == cfg["manifest_sha256"] and cfg["arm"] == arm
                     and cfg["training_seed"] == 42 and cfg["options"]["split"] == "dev"
                     and cfg["script_sha256"] == pins["engine/plan_eval.py"],
                     f"{name}: invalid D01 control")
    path = ROOT/"inputs.json"
    if path.exists():
        cd.check(fr.read(path) == pins, "D07 inputs changed; cannot resume")
    else:
        cd.check(not any(ROOT.iterdir()), "D07 outputs have no input manifest")
        pq.put(path, pins)


def complete(name, dep):
    if dep is None:
        marker = ROOT/name/"DONE"
        if not marker.exists():
            return False
        cd.check(marker.read_text().strip() == "3900" and (ROOT/name/"last.pt").is_file(),
                 f"{name}: incomplete training")
        return True
    out, ref = Path("eval/d07", dep), Path("eval", dep)
    if not (out/"summary.json").exists() or not fr.read(out/"summary.json")["complete"]:
        return False
    task, arm = dep.split("42_", 1)
    sig, info, rows = fr.checked_plan(out, task, 42, arm, fr.read(out/"summary.json"), False)
    orig, _, controls = fr.checked_plan(ref, task, 42, arm, fr.read(ref/"summary.json"), False)
    cd.check(sig == orig and info["checkpoint"] == fr.digest(ROOT/dep/"last.pt"),
             f"{name}: incompatible checkpoint or protocol")
    cd.match(controls, rows)
    return True


def run(args, lock):
    pending = dict(jobs(args.trainer))
    done, failed, active = [], {}, {}
    end = time.monotonic() + args.hours * 3600
    verify_inputs(args)
    for name, (_, dep) in list(pending.items()):
        if (not dep or dep in done) and complete(name, dep):
            done.append(name)
            del pending[name]
    while True:
        for card, (proc, name, dep) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[card]
            try:
                cd.check(rc == 0 and complete(name, dep), f"exit {rc}, check logs")
                done.append(name)
            except fr.ERRORS as exc:
                failed[name] = str(exc)
                pending.pop(name+"_dev", None)
            print(pq.stamp(), name, failed.get(name, "done"), flush=True)
        stopping = Path("STOP").exists() or time.monotonic() >= end
        disk = shutil.disk_usage(".").free >> 30
        paused = Path("PAUSE").exists() or disk < 40
        if pending and not (paused or stopping):
            try:
                free = pq.devices()
            except (OSError, subprocess.SubprocessError):
                free = {}
            for card in sorted(args.gpus, key=lambda n: -free.get(n, 0)):
                if card in active or free.get(card, 0) < 43000:
                    continue
                if pq.LOCK_DIR and pq.held(pq.LOCK_DIR/f"gpu{card}.lock"):
                    continue
                if card == 1 and any(pq.held(Path("run", s+".lock")) for s in ("grid_queue", "grid_extra")):
                    continue
                name = next((k for k, (_, dep) in pending.items() if not dep or dep in done), None)
                if not name or Path("STOP").exists() or Path("PAUSE").exists():
                    break
                cmd, dep = pending.pop(name)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", MKL_NUM_THREADS="3")
                if dep:
                    env.update(MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=str(card),
                               PYTHONPATH=str(Path("env").resolve()))
                with Path("logs", f"d07_{name}_{time.time_ns()}.log").open("x") as log:
                    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                            stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),))
                active[card] = proc, name, dep
                print(pq.stamp(), "started", card, proc.pid, name, flush=True)
        finished = len(done) == 8
        pq.put(STATUS, dict(phase="d07", pid=os.getpid(), time=pq.stamp(), total=8,
                            active={n: dict(gpu=c, pid=p.pid) for c, (p, n, _) in active.items()},
                            pending=list(pending), done=done, failed=failed, free_GiB=disk,
                            paused=paused, stopping=stopping, finished=finished))
        if not active and (stopping or not pending):
            return 0 if finished else 1
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", default="engine/train.py")
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--hours", type=float, default=2.)
    parser.add_argument("--label-sha256", nargs=2, metavar=("CUBE", "SCENE"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 < args.hours <= 2 or min(args.gpus) < 0:
        parser.error("expected nonnegative physical GPU indices and 0 < hours <= 2")
    if args.dry_run:
        for name, (cmd, _) in jobs(args.trainer):
            print(name, *cmd)
        return 0
    os.umask(0o077)
    ROOT.mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    # D05 and D06 hold this lock and pass it to every child until exit.
    with Path("run/planner_experiments.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cd.check(not pq.held(Path("run/dispatch.lock")), "D01 queue is still active")
        return run(args, lock)


if __name__ == "__main__":
    sys.exit(main())
