"""P12/P14. Recompute coverage, angular errors and matched replay controls."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .hyper_caps import angle, predict
else:
    from hyper_caps import angle, predict


def stats(values):
    values = np.asarray(values)
    if values.ndim != 2 or not np.isfinite(values).all() or not values.size:
        raise ValueError("Expected finite nonempty case x horizon table")
    return dict(mean=float(values.mean()), by_step=values.mean(0).tolist())


def paired(active, reference, episodes, seed=42):
    """Paired trajectory bootstrap. Keep all windows of a source together."""
    active, reference = np.asarray(active, float), np.asarray(reference, float)
    if (active.ndim != 2 or active.shape != reference.shape or not active.size
            or np.shape(episodes) != (len(active),) or not np.isfinite(active).all()
            or not np.isfinite(reference).all() or np.any(reference < 0) or np.any(active < 0)):
        raise ValueError("Expected nonnegative errors on a shared ordered case list")
    ids, inv = np.unique(episodes, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(10000, len(ids)))
    a, b = active.mean(1), reference.mean(1)
    count = np.bincount(inv)[draws].sum(1)
    x = np.bincount(inv, weights=a)[draws].sum(1)
    y = np.bincount(inv, weights=b)[draws].sum(1)
    if np.any(y <= 0):
        raise ValueError("Ratio is undefined for at least one bootstrap draw")
    return dict(sources=len(ids), windows=len(inv), larger=int((a > b).sum()),
                ratio=float(a.mean() / b.mean()), diff=float(a.mean() - b.mean()),
                ratio_ci=np.quantile(x / y, [.025, .975]).tolist(),
                diff_ci=np.quantile((x - y) / count, [.025, .975]).tolist())


def verify_prefix(cases, ref, private, summary, heads):
    """Check outcome and interval accounting independently of the evaluator."""
    np.testing.assert_array_equal(cases["episodes"], ref["episodes"])
    np.testing.assert_array_equal(cases["starts"], ref["starts"])
    np.testing.assert_allclose(cases["goals"], ref["goals"], rtol=0, atol=1e-10)
    hits = cases["distances"] <= .04
    if hits.shape != (50, 50) or not np.isfinite(cases["distances"]).all():
        raise ValueError("Physical outcomes must cover 50 steps and 50 windows")
    np.testing.assert_array_equal(hits, cases["terminated"])
    np.testing.assert_array_equal(np.where(hits.any(0), hits.argmax(0) + 1, -1), cases["first"])
    fail = ~hits[:25].any(0)
    np.testing.assert_array_equal(fail, private["nonhit"])
    err = private["error"]
    chord = np.linalg.norm(private["delta"].astype(float), axis=-1)
    np.testing.assert_allclose(2 * np.arcsin(chord / 2), err, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(summary["mean_error"], err.mean(), rtol=1e-7)
    for limit in (25, 50):
        diff = abs(cases["distances"][:limit] - ref["distances"][:limit])
        changed = hits[:limit] != ref["terminated"][:limit]
        rec = summary["reference_" + str(limit)]
        np.testing.assert_equal(((diff <= 1e-6) & ~changed).all(0).sum(), rec["same"])
        np.testing.assert_equal(changed.sum(), rec["flags"])
        np.testing.assert_allclose(diff.max(), rec["max_m"])
    for name in ("horizon", "conditional"):
        head = {key: np.array(x) for key, x in heads[name]["head"].items()}
        width = np.minimum(np.pi, head["scale"] * predict(head, private["features"]))
        good = err <= width
        rec = summary[name]
        np.testing.assert_equal(good.all(1).sum(), rec[0])
        np.testing.assert_equal(good[fail].all(1).sum(), rec[1])
        np.testing.assert_allclose(width.mean(), rec[2])
        np.testing.assert_array_equal(good.sum(0), rec[3])
    return dict(successes=int(hits.any(0).sum()), prefix_misses=int(fail.sum()),
                mean_miss=float(err[fail].mean()) if fail.any() else None)


def decompose(data):
    """L/R/S are encoded observations. P/Q are predictions from L0/R0."""
    l, r, s, p, q = (data[k] for k in ("L", "R", "S", "P", "Q"))
    for x, steps in zip((l, r, s, p, q), (6, 6, 6, 5, 5)):
        if x.shape != (50, steps, 192) or not np.isfinite(x).all():
            raise ValueError("Expected all 50 cases")
        np.testing.assert_allclose(np.linalg.norm(x, axis=2), 1., atol=1e-6, rtol=0)
    result = {}
    for key, a, b in [("LR", l, r), ("RS", r, s), ("PL", p, l[:, 1:]),
                      ("PR", p, r[:, 1:]), ("PS", p, s[:, 1:]),
                      ("QR", q, r[:, 1:]), ("QS", q, s[:, 1:])]:
        result[key] = stats(angle(a, b))
    delta = data["delta"].astype(float)
    if delta.shape != p.shape:
        raise ValueError("Invalid P12 residuals")
    offset = r[:, :1] - l[:, :1]
    for key, shift in (("raw", 0.), ("matched", offset), ("rotate_one", np.roll(offset, 1, 0))):
        result["chord_" + key] = stats(np.linalg.norm(delta - shift, axis=2))
    for key in ("qerr", "berr"):
        result[key] = stats(data[key])
    result["marker_pixels"] = float(np.mean(data["mark"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("p10", "p11", "p12", "domain"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    summary = json.loads((args.p12 / "shift.json").read_text())
    heads = json.loads(args.p11.read_text())
    with (np.load(args.p10 / "cases.npz") as ref, np.load(args.p12 / "cases.npz") as cases,
          np.load(args.p12 / "private.npz") as private, np.load(args.domain) as data):
        report = verify_prefix(cases, ref, private, summary, heads)
        np.testing.assert_array_equal(data["delta"], private["delta"])
        report["p12"] = stats(private["error"])
        report["p14"] = decompose(data)
        report["p12_over_p11"] = report["p12"]["mean"] / heads["horizon"]["metrics"]["mean_error"]
        replay = angle(data["P"], data["S"][:, 1:])
        report["p12_over_expert_replay"] = paired(private["error"], replay, cases["episodes"])
        print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
