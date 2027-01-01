"""P10. Audit the public Cube planner without changing its actions.

Run in the P01 environment, with a fresh output directory per invocation.
    python tools/proworld_shell.py --src SRC --out smoke --seed 42 --count 2
    python tools/proworld_shell.py --src SRC --out full --seed 42 --count 50

The original criterion is always returned to CEM. Each audit_shell.npy row
describes one 300-candidate iteration. See COLUMNS for the exact order.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import proworld_cube
else:
    import proworld_cube


PAIRS = ("real64_fixed64", "real64_original", "original_fixed64")
METRICS = ("overlap", "same_elites", "same_first", "certified", "max_error")
COLUMNS = ("pred_on_shell", "goal_on_shell", "pred_min", "pred_max", "goal_radius") + tuple(
    f"{pair}_{metric}" for pair in PAIRS for metric in METRICS)


def check_config(model):
    cfg = model._planning_hyperbolic_config()
    expected = dict(enabled=True, terminal_weight=1., best_weight=.35, mean_weight=.15,
                    progress_weight=.10, progress_margin=0., cone_weight=.08)
    if any(cfg[k] != v for k, v in expected.items()) or model._planning_trm_config()["enabled"]:
        raise ValueError("Expected original Cube planning weights without TRM")
    cone = model.cone_loss
    if (cone.min_aperture, cone.max_aperture, cone.radius_margin, cone.angle_weight,
            cone.radius_weight, model.manifold.max_tangent_norm, model.manifold.eps) != (
            .10, .95, .03, 1., 1., 4., 1e-5):
        raise ValueError("Unexpected P01 cone or manifold settings")


def cost(a, b, chord, k, xp=np):
    """Rebuild all five terms on predicted steps only. chord = 1 - cosine."""
    h = xp.cosh(k * (a - b)) + xp.sinh(k * a) * xp.sinh(k * b) * chord
    d2 = xp.arccosh(xp.clip(h, 1.00001, None)) ** 2 / k ** 2
    angle = xp.arccos(xp.clip(1 - chord, -.9995, .9995))
    parent, child = xp.tanh(k * a / 2), xp.tanh(k * b / 2)
    cone = (xp.clip(angle - .10 - .85 * (1 - parent), 0., None)
            + xp.clip(parent + .03 - child, 0., None))
    backward = xp.clip(d2[:, 1:] - d2[:, :-1], 0., None)
    return (d2[:, -1] + .35 * xp.amin(d2, -1) + .15 * d2.mean(-1)
            + .10 * backward.mean(-1) + .08 * cone.mean(-1))


def compare(x, y, xp=np):
    """Use stable candidate IDs for ties. The strict gap is sufficient only."""
    if x.shape != (300,) or y.shape != x.shape:
        raise ValueError("Expected two flat vectors of 300 costs")
    i, j = xp.argsort(x, stable=True), xp.argsort(y, stable=True)
    common = (i[:30, None] == j[None, :30]).sum(dtype=x.dtype)
    err = abs(x - y).max()
    return [common / 30, common == 30, i[0] == j[0], x[i[30]] - x[i[29]] > 2 * err, err]


def audit_row(x, y, k, original, xp=np):
    """FP64 spatial coordinates for one CEM batch and one shared goal."""
    if x.shape != (300, 5, 192) or y.shape != (192,) or original.shape != (300,):
        raise ValueError("Unexpected number of candidates, steps, coordinates or costs")
    nx, ny = xp.sqrt((x * x).sum(-1)), xp.sqrt((y * y).sum())
    r, s = xp.arcsinh(k * nx) / k, xp.arcsinh(k * ny) / k
    # A zero vector has no direction. Reject non-finite rows before saving.
    chord = .5 * ((x / nx[..., None] - y / ny) ** 2).sum(-1)
    real = cost(r, s, chord, k, xp)
    fixed = cost(xp.full_like(r, 4.), xp.full_like(s, 4.), chord, k, xp)
    row = [(abs(r - 4) <= .001).sum(dtype=r.dtype) / 1500, abs(s - 4) <= .001,
           r.min(), r.max(), s]
    for left, right in ((real, fixed), (real, original), (original, fixed)):
        row.extend(compare(left, right, xp))
    return xp.stack(row)


@contextmanager
def observe(cls, rows, torch):
    original = cls.criterion

    def measured(model, info_dict):
        scores = original(model, info_dict)
        with torch.no_grad():
            if not rows:
                check_config(model)
            pred, goal = info_dict["predicted_hyp_emb"], info_dict["goal_hyp_emb"]
            if (pred.shape != (1, 300, 6, 193) or goal.shape != (1, 1, 193)
                    or scores.shape != (1, 300)):
                raise ValueError("Expected one initial frame, one goal and five predictions")
            x = pred[0, :, 1:, 1:].double()
            y = goal.reshape(-1, 193)[-1, 1:].double()
            k = torch.sqrt(model.manifold.curvature.double())
            rows.append(audit_row(x, y, k, scores[0].double(), torch))
        return scores

    cls.criterion = measured
    try:
        yield
    finally:
        cls.criterion = original


def save_audit(out, count, rows):
    if (count not in (2, 50) or rows.shape != (60 * count, 20)
            or rows.dtype != np.float64 or not np.isfinite(rows).all()):
        raise ValueError("Incomplete or invalid shell audit")
    with (out / "audit_shell.npy").open("xb") as f:
        np.save(f, rows, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42,), default=42)
    parser.add_argument("--count", type=int, choices=(2, 50), default=50)
    args = parser.parse_args()
    import torch

    rows = []
    old_path = sys.path[:]
    try:
        sys.path.insert(0, str(args.src.resolve()))
        import eval_hyperbolic as ev

        with observe(ev.HyperbolicJEPA, rows, torch):
            proworld_cube.main()
    finally:
        sys.path[:] = old_path
    if len(rows) != 60 * args.count or not (args.out / "DONE").is_file():
        raise ValueError("P10 requires the complete P01 evaluation budget")
    save_audit(args.out, args.count, torch.stack(rows).cpu().numpy())


if __name__ == "__main__":
    main()
