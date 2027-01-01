"""P09: compare original CEM and AR(1) on new Protocol A evaluation episodes.

The episodes exclude P01/P05 evaluation trajectories. Training exposure of
the public checkpoint is unknown. Never pool these scores with P01/P05.
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import proworld_pair as pair
else:
    import proworld_pair as pair


P09 = (2027, 2029, 2037)


def select_groups():
    """Select without inspecting any observations, goals or outcomes."""
    used = {ep for seed in pair.P01 for ep in pair.expected_rows(seed) // 201}
    groups = {}
    for seed in range(2027, P09[-1] + 1):
        rows = pair.expected_rows(seed)
        episodes = set(rows // 201)
        if len(episodes) == 50 and episodes.isdisjoint(used):
            groups[seed] = rows
            used.update(episodes)
            if len(groups) == len(P09):
                break
    pair.check(tuple(groups) == P09, "unexpected P09 seed selection")
    return groups


def compare(base, variant):
    groups, by_seed = [], {}
    for seed, rows in select_groups().items():
        initial, goals, a = pair.read_run(base / f"eval{seed}", seed, rows,
                                          variant=False, reference=False)
        other, targets, b = pair.read_run(variant / f"eval{seed}", seed, rows,
                                          variant=True, reference=False)
        pair.check(np.array_equal(initial, other), f"{seed}: unmatched initial distances")
        pair.check(np.array_equal(goals, targets), f"{seed}: unmatched goals")
        far = initial > 0.04
        pair.check(far.any(), f"{seed}: empty initially unsolved subset")
        group = (rows // 201, far, a, b)
        groups.append(group)
        by_seed[str(seed)] = pair.report(*group)
    combined = pair.report(*map(np.concatenate, zip(*groups)))
    pair.check(combined["all"]["distinct_episodes"] == 150, "unexpected P09 denominator")
    return dict(experiment="P09", weight="public", planner="ar1", rho=0.8,
                bootstrap_replicates=pair.BOOTSTRAPS, bootstrap_seed=pair.BOOT_SEED,
                by_seed=by_seed, combined=combined)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--variant", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.base, args.variant), indent=2, allow_nan=False))
