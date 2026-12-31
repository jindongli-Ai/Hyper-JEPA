"""D07. Recheck the four trained models and pair them with D01 on dev.

python -B engine/rank_report.py --out run/d07_summary.json
Run with the training interpreter in the original working directory.
"""
import argparse
from pathlib import Path

import torch

import compare_dev as cd
import compare_planners as cp
import full_report as fr


def check_model(name, arm, task, inputs):
    root = Path("run/d07", name)
    cd.check((root / "DONE").read_text().strip() == "3900", "training incomplete")
    path = root / "last.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    meta = state["meta"]
    expected = dict(arm=arm, task=task, seed=42, epochs=10, batch=128, size=224,
                    action_rank_weight=0.03, stride=5, lr=3e-5, steps=0)
    cd.check(state["step"] == 3900 and all(meta[k] == v for k, v in expected.items()),
             "unexpected training configuration")
    cd.check(fr.digest(Path(meta["init"])) == inputs[task + "_w42"], "warm start changed")
    cd.check(fr.digest(Path(meta["labels"])) == inputs[task], "label cache changed")
    cd.check(Path(meta["data"]).name == cp.DATA[task], "training data mismatch")
    return fr.digest(path)


def summarize():
    inputs = fr.read(Path("run/d07/inputs.json"))
    state = fr.read(Path("run/d07_queue.json"))
    cd.check(state["finished"] and not state["failed"] and len(state["done"]) == 8,
             "D07 queue incomplete")
    for name, expected in inputs.items():
        if name.endswith(".py"):
            cd.check(fr.digest(Path(name)) == expected, "training or evaluation code changed")
    tasks = {}
    for task in cp.DATA:
        group = tasks[task] = {}
        for arm in ("hyp_graph", "euc_graph"):
            name = f"{task}42_{arm}"
            sha = check_model(name, arm, task, inputs)
            ref = cp.load(Path("eval", name), task, 42, arm, "d01", verify=True)
            new = cp.load(Path("eval/d07", name), task, 42, arm, "d01")
            cd.check(ref is not None and new is not None, "missing plan")
            baseline, a = ref
            candidate, b = new
            cd.check(candidate.pop("checkpoint_sha256") == sha, "wrong trained checkpoint")
            cd.check(baseline.pop("checkpoint_sha256") != sha, "expected a retrained model")
            cd.check(baseline == candidate and candidate["manifest_sha256"] == inputs[name],
                     "different evaluation protocol")
            cd.match(a, b)
            score = cp.stats({42: (a, b)}, 50 if task == "cube" else 100, 10000, 42)
            group[arm] = score
            for subset in fr.SUBSETS:
                row = score[subset]
                print(task, arm, subset, row["reference"]["wins"], "->",
                      row["candidate"]["wins"], "/", row["n_pairs"],
                      row["gain_pp"], row["ci95_pp"])
    return dict(phase="d07", split="dev", training_seeds=[42], verified=4,
                verify_checkpoints=True, bootstrap=dict(unit="source_episode", reps=10000, seed=42),
                tasks=tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("run/d07_summary.json"))
    args = parser.parse_args()
    fr.atomic(args.out, summarize())
