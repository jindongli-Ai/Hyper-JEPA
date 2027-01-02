"""Single-node P04 handoff. Keep the old run read-only, then evaluate epoch 100."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import proworld_train as train
else:
    import proworld_train as train


def inputs(snapshot, data, src):
    meta = json.loads((snapshot / "ready.json").read_text())
    epoch, sha = meta["epoch"], meta["sha256"]
    if type(epoch) is not int or not 1 <= epoch < 100:
        raise ValueError("Select one completed epoch from 1 to 99")
    if data.name != "cube_single_expert.h5" or data.stat().st_size != 101942558720:
        raise ValueError("Expected the pinned Cube Expert HDF5")
    if not all((src / name).is_file() for name in
               ("train_hyperbolic.py", "eval_hyperbolic.py", "config/train/lewm_hyperbolic.yaml")):
        raise ValueError("Provide the pinned ProWorld source directory")
    path = snapshot / train.WEIGHTS
    report = train.resume_check.inspect_file(path, epoch)
    if not (report["boundary_fields_match"] and sha == report["sha256"]
            and meta["step"] == report["global_step"] == meta["lr_step"]
            and meta["bytes"] == report["size_bytes"]
            and [meta["optimizer_slots"]] == report["populated_parameters"]):
        raise ValueError("Checkpoint or ready.json mismatch")
    return path, sha, epoch


def launch(snapshot, data, src, out):
    if int(os.environ.get("WORLD_SIZE", 1)) != 1 or int(os.environ.get("RANK", 0)) != 0:
        raise ValueError("Call once per single-node job, outside torchrun")
    if int(os.environ.get("NPROC_PER_NODE", 4)) != 4:
        raise ValueError("Expected four devices on one node")
    path, sha, epoch = inputs(snapshot, data, src)
    import torch
    if torch.cuda.device_count() != 4:
        raise ValueError("Expose exactly four training GPUs")
    out.mkdir(exist_ok=False)
    cache = out / "cache"
    (cache / "ogbench").mkdir(parents=True)
    (cache / "ogbench" / data.name).symlink_to(data.resolve())
    tools = Path(__file__).resolve().parent
    env = dict(os.environ, STABLEWM_HOME=str(cache), HF_HUB_OFFLINE="1")
    # The platform may export node-level values. torchrun owns worker ranks.
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
                "MASTER_ADDR", "MASTER_PORT", "NPROC_PER_NODE", "NNODES"):
        env.pop(key, None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc_per_node=4", str(tools / "proworld_train.py"), "--src", str(src),
           "--name", "p04_seed42", "--full", "--workers", "2",
           "--resume-from", str(path), "--resume-sha256", sha, "--expected-epoch", str(epoch)]
    print("P04_RESUME", epoch, sha, flush=True)
    with (out / "train.log").open("x") as log:
        subprocess.run(cmd, check=True, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
    # The evaluator also checks the final progress, state tensors and update counters.
    print("P04_EVALUATING", flush=True)
    env.update(MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID="0")
    with (out / "eval.log").open("x") as log:
        subprocess.run([sys.executable, "-u", str(tools / "proworld_cube.py"),
                        "--src", str(src), "--trained42", "--seed", "42", "--count", "50",
                        "--out", str(out / "eval42")], check=True, cwd=out, env=env,
                       stdout=log, stderr=subprocess.STDOUT)
    if not (out / "eval42" / "DONE").is_file():
        raise RuntimeError("Missing evaluator completion marker")
    print("P04_EVALUATED", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "data", "src", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    launch(**{k: v.absolute() for k, v in vars(args).items()})


if __name__ == "__main__":
    main()
