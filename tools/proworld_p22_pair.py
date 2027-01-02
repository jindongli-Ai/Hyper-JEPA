"""P22. Compare private Cube Expert eval42 directories; print aggregates only.

Read cases.npz in each directory. A positive difference favors the first arm
in a name like joint_vs_base. Decisions are development screens, not test claims.
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import proworld_pair as pair
    from .proworld_p22 import TRAIN_SHA
else:
    import proworld_pair as pair
    from proworld_p22 import TRAIN_SHA


def metadata(folder, mode):
    """Require the completed arm, not just an intermediate physical trace."""
    pair.check((folder / "P22_OK").is_file(), f"{mode}: missing P22_OK")
    plan = json.loads((folder / "planner.json").read_text())
    for key, expected in dict(planner="P22", mode=mode, seed=42, solves=2, draws=3000,
                              training_sha=TRAIN_SHA).items():
        pair.check(plan.get(key) == expected, f"{mode}: planner {key}")
    with np.load(folder / "private.npz", allow_pickle=False) as f:
        e = f["error"]
        pair.check(e.shape == (50, 5) and np.isfinite(e).all() and (e >= 0).all(),
                   f"{mode}: angle errors")
        return dict(first_block=float(e[:, 0].mean()), mean=float(e.mean()))


def read(folder, name, rows, ref=None):
    with np.load(folder / "cases.npz", allow_pickle=False) as src:
        for field, wanted in (("episodes", rows // 201), ("starts", rows % 201)):
            pair.check(np.array_equal(src[field], wanted), f"{name}: seed 42 {field}")
        initial, goals, dist = src["initial"], src["goals"], src["distances"]
        for x, shape in ((initial, (50,)), (goals, (50, 3)), (dist, (50, 50))):
            pair.check(x.shape == shape and np.isfinite(x).all(), f"{name}: physical trace")
        pair.check((initial >= 0).all() and (dist >= 0).all(), f"{name}: negative distance")
        hits = dist <= .04
        first = np.where(hits.any(0), hits.argmax(0) + 1, -1)
        pair.check(np.array_equal(hits, src["terminated"]), f"{name}: termination")
        pair.check(np.array_equal(first, src["first"]), f"{name}: first success")
    far = initial > .04
    pair.check(far.sum() == 35, f"{name}: expected 35 initially unsolved")
    if ref is not None:
        for key, x in (("initial", initial), ("goals", goals)):
            pair.check(np.allclose(ref[key], x, atol=1e-10, rtol=0), f"{name}: unmatched {key}")
        pair.check(np.array_equal(far, ref["far"]), f"{name}: unmatched initial status")
    result = dict(initial=initial, goals=goals, dist=dist, far=far, hits=hits)
    audit = folder / "audit.json"
    if audit.exists():
        data = json.loads(audit.read_text())
        expected = dict(seed=42, weight="public", count=50, goal_delta=24,
                        termination_mismatches=0, successes=int(hits.any(0).sum()),
                        count_from_far=35, successes_from_far=int(hits[:, far].any(0).sum()))
        for k, v in expected.items():
            pair.check(data.get(k) == v, f"{name}: audit {k}")
        if "seconds" in data:
            result["seconds"] = float(data["seconds"])
    return result


def prefix(base, other, n):
    delta = abs(base["dist"][:n] - other["dist"][:n])
    changed = base["hits"][:n] != other["hits"][:n]
    same = ((delta <= 1e-6) & ~changed).all(0)
    return dict(same=int(same.sum()), count=len(same), pct=100 * float(same.mean()),
                max_m=float(delta.max()), flags=int(changed.sum()))


def compare(base, p05, separate, joint, p12=None):
    rows = pair.expected_rows(42)
    runs = {"base": read(base, "base", rows)}
    for name, folder in (("p05", p05), ("separate", separate), ("joint", joint)):
        runs[name] = read(folder, name, rows, runs["base"])
    far = runs["base"]["far"]
    results = {}
    for trial, control in (("p05", "base"), ("separate", "base"), ("joint", "base"),
                           ("joint", "separate"), ("joint", "p05")):
        block = {}
        for n in (25, 50):
            a, b = (runs[k]["hits"][:n].any(0) for k in (control, trial))
            group = pair.report(rows // 201, far, a, b)
            # Two windows share a source. Omit the unclustered window p-value.
            for record in group.values():
                record.pop("mcnemar_exact_two_sided_window_p")
            block[str(n)] = group
        results[trial + "_vs_" + control] = block

    def net(label, group="initially_unsolved"):
        s = results[label]["50"][group]
        return s["wins"] - s["losses"]

    # The prespecified primary endpoint is the 35 initially unsolved cases.
    screen = {arm: net(arm + "_vs_base") > 0 and net(arm + "_vs_base", "all") >= 0
              for arm in ("separate", "joint")}
    report = dict(experiment="P22", seed=42, bootstrap_seed=pair.BOOT_SEED,
                  bootstrap_replicates=pair.BOOTSTRAPS, paired=results,
                  seconds={k: v.get("seconds") for k, v in runs.items()},
                  stop_expansion={k: not v for k, v in screen.items()},
                  joint_beats_separate_far=net("joint_vs_separate") > 0,
                  joint_beats_p05_far=net("joint_vs_p05") > 0)
    if p12 is not None:
        ref = read(p12, "p12", rows, runs["base"])
        report["base_vs_p12"] = {str(n): prefix(runs["base"], ref, n) for n in (25, 50)}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "p05", "separate", "joint", "p12"):
        parser.add_argument("--" + name, type=Path, required=name != "p12")
    args = parser.parse_args()
    rows = pair.expected_rows(42)
    pair.read_run(args.base, 42, rows, variant=False)
    pair.read_run(args.p05, 42, rows, variant=True)
    errors = {arm: metadata(getattr(args, arm), arm) for arm in ("separate", "joint")}
    results = compare(**vars(args))
    results["angle_rad"] = errors
    print(json.dumps(results, indent=2, allow_nan=False))
