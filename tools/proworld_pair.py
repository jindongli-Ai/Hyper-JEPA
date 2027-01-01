"""Compare the fixed P01 and P05 Cube Expert evaluations without writing case data.

Bootstrap intervals cluster the paired differences by source episode. The exact
two-sided McNemar p-value treats windows as independent pairs, so it is only
descriptive when source episodes repeat. All runs use one public checkpoint.
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np


# Published P01 audit: successful cases, initially unsolved, successful among those.
P01 = {42: (40, 35, 26), 1337: (44, 23, 17), 3407: (38, 35, 23)}
BOOTSTRAPS = 10000
BOOT_SEED = 42


def check(condition, error):
    if not condition:
        raise ValueError(error)


def expected_rows(seed):
    """Same sampling and right-open endpoint as proworld_verify.choose."""
    candidates = (201 * np.arange(10000)[:, None] + np.arange(176)).ravel()
    return np.sort(np.random.default_rng(seed).permutation(candidates)[:50])


def read_run(folder, seed, rows, *, variant, reference=True):
    check((folder / "DONE").is_file(), f"{folder}: incomplete evaluation")
    planner = folder / "planner.json"
    if variant:
        check(planner.is_file(), f"{folder}: missing P05 planner metadata")
        meta = json.loads(planner.read_text())
        for key, value in dict(planner="ar1", rho=0.8, solves=2, draws=3000, seed=seed).items():
            check(meta[key] == value, f"{folder}: planner {key}")
    else:
        check(not planner.exists(), f"{folder}: expected unmodified P01")
    audit = json.loads((folder / "audit.json").read_text())
    with np.load(folder / "cases.npz", allow_pickle=False) as data:
        for key, expected in (("episodes", rows // 201), ("starts", rows % 201)):
            check(np.array_equal(data[key], expected), f"{folder}: {key}")
        initial, goals, dist = data["initial"], data["goals"], data["distances"]
        for arr, shape in ((initial, (50,)), (goals, (50, 3)), (dist, (50, 50))):
            check(arr.shape == shape and np.isfinite(arr).all(), f"{folder}: physical trace")
        check((initial >= 0).all() and (dist >= 0).all(), f"{folder}: negative distance")
        hits = dist <= 0.04
        success = hits.any(axis=0)
        first = np.where(success, hits.argmax(axis=0) + 1, -1)
        check(np.array_equal(data["terminated"], hits), f"{folder}: termination")
        check(np.array_equal(data["first"], first), f"{folder}: first success")
    far = initial > 0.04
    counts = (int(success.sum()), int(far.sum()), int(success[far].sum()))
    expected = dict(seed=seed, weight="public", count=50, successes=counts[0],
                    count_from_far=counts[1], successes_from_far=counts[2],
                    initial_hits=50 - counts[1], distinct_windows=50,
                    distinct_episodes=len(np.unique(rows // 201)), goal_delta=24,
                    termination_mismatches=0)
    for key, value in expected.items():
        check(audit[key] == value, f"{folder}: audit {key}")
    if not variant and reference:
        check(counts == P01[seed], f"{folder}: baseline differs from P01")
    log = (folder / "author.txt").read_text()
    check(log.count("'success_rate': ") == 1, f"{folder}: author rate record")
    rate = float(log.split("'success_rate': ")[1].split(",")[0])
    check(np.isclose(rate, 100 * success.mean()), f"{folder}: author rate")
    return initial, goals, success


def summarize(episodes, base, variant):
    # A repeated source episode must enter a resample with all its paired windows.
    _, ids, sizes = np.unique(episodes, return_inverse=True, return_counts=True)
    delta = variant.astype(int) - base.astype(int)
    sums = np.bincount(ids, weights=delta)
    rng = np.random.default_rng(BOOT_SEED)
    draw = rng.integers(len(sizes), size=(BOOTSTRAPS, len(sizes)))
    pp = 100 * sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    return dict(count=len(delta), distinct_episodes=len(sizes),
                base_successes=int(base.sum()), variant_successes=int(variant.sum()),
                base_pct=100 * base.mean(), variant_pct=100 * variant.mean(),
                wins=wins, losses=losses, ties=len(delta) - n, delta_pp=100 * delta.mean(),
                episode_bootstrap_95ci_pp=np.percentile(pp, [2.5, 97.5]).tolist(),
                mcnemar_exact_two_sided_window_p=min(1.0, 2 * tail / (2**n)))


def report(episodes, far, base, variant):
    return dict(all=summarize(episodes, base, variant),
                initially_unsolved=summarize(episodes[far], base[far], variant[far]))


def compare(base, variant):
    groups, by_seed = [], {}
    for seed in P01:
        rows = expected_rows(seed)
        initial, goals, a = read_run(base / f"eval{seed}", seed, rows, variant=False)
        other, targets, b = read_run(variant / f"eval{seed}", seed, rows, variant=True)
        for key, x, y in (("initial", initial, other), ("goals", goals, targets)):
            check(np.allclose(x, y, atol=1e-6, rtol=0), f"{seed}: unmatched {key}")
        far = initial > 0.04
        check(np.array_equal(far, other > 0.04), f"{seed}: unmatched initial status")
        groups.append((rows, far, a, b))
        by_seed[str(seed)] = report(rows // 201, far, a, b)
    rows, far, a, b = map(np.concatenate, zip(*groups))
    check(len(np.unique(rows)) == 150 and far.sum() == 93, "unexpected P01 denominators")
    return dict(weight="public", planner="ar1", rho=0.8, bootstrap_replicates=BOOTSTRAPS,
                bootstrap_seed=BOOT_SEED, by_seed=by_seed, combined=report(rows // 201, far, a, b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--variant", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.base, args.variant), indent=2, allow_nan=False))
