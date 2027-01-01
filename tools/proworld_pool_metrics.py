"""P17 aggregate diagnostics. A pool is conditional on a particular state and round."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .hyper_caps import angle, energy
else:
    from hyper_caps import angle, energy


def pool(data):
    y, t, g = data["Y"], data["T"], data["G"]
    dist, score = data["dist"], data["score"]
    k = float(data["k"])
    if (y.shape != (32, 5, 192) or t.shape != y.shape or g.shape != (192,)
            or dist.shape != (32, 25) or score.shape != (32,) or (dist < 0).any()
            or not all(np.isfinite(x).all() for x in (dist, score, k)) or k <= 0):
        raise ValueError("Expected one complete fixed P17 pool")
    for x in (y, t, g):
        np.testing.assert_allclose(np.linalg.norm(x, axis=-1), 1., atol=1e-6, rtol=0)
    success = (dist <= .04).any(1)
    realized = energy(angle(y, g), k)
    predicted = energy(angle(t, g), k)
    top = np.argsort(score, kind="stable")[:3]
    best = np.argsort(realized, kind="stable")[:3]
    delta = y - t
    denom = np.mean(delta ** 2)
    if not denom > 0:
        raise ValueError("Within-pool error fraction undefined when all residuals vanish")
    centered = np.mean((delta - delta.mean(0)) ** 2) / denom
    err = angle(y, t)
    return dict(j=int(data["j"]), stage=int(data["stage"]), angle=float(err.mean()),
                top1_angle=float(err[top[0]].mean()), first_block_angle=float(err[:, 0].mean()),
                centered_fraction=float(centered), hit_count=int(success.sum()),
                solvable=int(success.any()), first=int(success[top[0]]),
                truth_first=int(success[best[0]]),
                common=int(np.isin(top, best).sum()), score_drift=float(abs(predicted - score).max()))


def aggregate(rows):
    if len(rows) != 48 or len({r["j"] for r in rows}) != 16:
        raise ValueError("Expected 16 shared starts x 3 stages")
    summary = {}
    for stage in (1, 15, 30):
        current = [r for r in rows if r["stage"] == stage]
        if len(current) != 16 or len({r["j"] for r in current}) != 16:
            raise ValueError("Missing or repeated start within one stage")
        keys = ("solvable", "first", "truth_first", "hit_count", "common")
        rec = {k: sum(r[k] for r in current) for k in keys}
        for k in ("angle", "centered_fraction", "score_drift", "top1_angle", "first_block_angle"):
            rec[k] = float(np.mean([r[k] for r in current]))
        summary[stage] = rec
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="P12 eval50 directory")
    args = parser.parse_args()
    if not (args.root / "DONE").exists():
        raise ValueError("P17 incomplete")
    with np.load(args.reference / "cases.npz") as ref:
        initial, episodes = ref["initial"], ref["episodes"]
    seen, selected = set(), []
    for idx in np.random.default_rng(42).permutation(np.flatnonzero(initial > .04)):
        if episodes[idx] not in seen:
            seen.add(episodes[idx])
            selected.append(idx)
    rows = []
    for i in range(48):
        with np.load(args.root / f"g{i:02d}.npz") as data:
            row = pool(data)
        if (row["j"], row["stage"]) != (selected[i // 3], (1, 15, 30)[i % 3]):
            raise ValueError("Unexpected start or search round")
        rows.append(row)
    print(json.dumps(aggregate(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
