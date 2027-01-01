"""Forecast an angular error cap at each of five horizons from offline rollouts.

The head only sees a predicted direction path and the proposed actions. A
single held-out scale is calibrated on the maximum residual across horizons.
Coverage on logged actions does not guarantee coverage on adaptive CEM queries.
"""
import math

import numpy as np


def directions(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or (norm < 1e-12).any():
        raise ValueError("Missing or degenerate direction")
    return x / norm


def angle(x, y):
    # Chord length avoids cancellation in arccos near 1.
    return 2 * np.arcsin(np.minimum(1., np.linalg.norm(x - y, axis=-1) / 2))


def features(path, actions):
    """Inputs include the initial direction, then 5 *predicted* directions."""
    u = directions(path)
    a = np.asarray(actions, dtype=np.float64)
    if u.ndim != 3 or u.shape[1] != 6 or a.shape != (len(u), 5, 25):
        raise ValueError("Expected [B,6,D] directions and [B,5,25] actions")
    if not np.isfinite(a).all():
        raise ValueError("Invalid action")
    speed = angle(u[:, 1:], u[:, :-1])
    displacement = angle(u[:, 1:], u[:, :1])
    rms = np.sqrt(np.mean(a**2, axis=-1))
    changes = np.diff(a.reshape(len(u), 5, 5, 5), axis=2)
    roughness = np.sqrt(np.mean(changes**2, axis=(-1, -2)))
    return np.stack((speed, displacement, speed.cumsum(1), rms, roughness,
                     rms.cumsum(1)), axis=-1)


def fit(x, error, *, constant=False):
    """Fixed ridge strength. One separate equation per horizon."""
    if x.shape != (len(x), 5, 6) or error.shape != x.shape[:2] or not len(x):
        raise ValueError("Expected nonempty matched training records")
    if not np.isfinite(x).all() or not np.isfinite(error).all() or np.any(error < 0):
        raise ValueError("Invalid training data")
    mean = x.mean(0)
    std = x.std(0).clip(min=1e-6)
    y = np.log(error.clip(min=1e-5))
    bias = y.mean(0)
    z = ((x - mean) / std).transpose(1, 0, 2)
    m = z.transpose(0, 2, 1)
    coef = np.linalg.solve(m @ z + 10 * np.eye(6), m @ (y - bias).T[..., None])[..., 0]
    return dict(mean=mean, std=std, bias=bias, coef=np.zeros_like(coef) if constant else coef)


def predict(head, x):
    z = (x - head["mean"]) / head["std"]
    log_width = (z * head["coef"]).sum(-1) + head["bias"]
    return np.exp(log_width.clip(-12, 2))


def calibrate(head, x, error, coverage=0.90):
    """Order statistic across trajectories, not across correlated time steps."""
    rank = math.ceil((len(x) + 1) * coverage)
    if not 1 <= rank <= len(x) or error.shape != x.shape[:2]:
        raise ValueError("Insufficient calibration samples or invalid shape")
    score = (error / predict(head, x)).max(1)
    if not np.isfinite(score).all() or (error < 0).any():
        raise ValueError("Invalid calibration data")
    return float(np.sort(score)[rank - 1])


def radii(q, k, radius=4.0):
    """Geodesic radius of the optimal center, and radius of its enclosing ball."""
    q = np.asarray(q, dtype=np.float64)
    if (not np.isfinite([k, radius]).all() or k <= 0 or radius <= 0
            or not np.isfinite(q).all() or np.any(q < 0) or np.any(q > np.pi)):
        raise ValueError("Invalid cap")
    r = np.arctanh(np.tanh(k * radius) * np.maximum(0., np.cos(q))) / k
    b = np.arccosh(np.maximum(1., np.cosh(k * radius) / np.cosh(k * r))) / k
    return r, b


def energy(theta, k, radius=4.0):
    """Exact equal-shell ProWorld cost on five angles, including the cone term."""
    theta = np.asarray(theta, dtype=np.float64)
    if (not theta.ndim or theta.shape[-1] != 5 or not np.isfinite(theta).all()
            or not np.isfinite([k, radius]).all() or radius <= 0 or k <= 0
            or np.any(theta < 0) or np.any(theta > np.pi)):
        raise ValueError("Expected five valid angles and positive curvature magnitude")
    h = 1 + 2 * np.sinh(k * radius)**2 * np.sin(theta / 2)**2
    d = (np.arccosh(np.maximum(1.00001, h)) / k)**2
    aperture = .10 + .85 * (1 - np.tanh(k * radius / 2))
    cone = np.maximum(0., np.arccos(np.cos(theta).clip(-.9995, .9995)) - aperture) + .03
    return (d[..., -1] + .35 * d.min(-1) + .15 * d.mean(-1)
            + .10 * np.maximum(0., np.diff(d, axis=-1)).mean(-1) + .08 * cone.mean(-1))


def interval(theta, q, k, radius=4.0):
    """Sharp extrema for a product of caps, not for constrained physical paths."""
    theta, q = np.asarray(theta, dtype=float), np.asarray(q, dtype=float)
    if (q.shape != theta.shape or np.any(q < 0) or not np.isfinite(q).all()
            or np.any(theta < 0) or np.any(theta > np.pi)):
        raise ValueError("Invalid angular widths")
    return (energy(np.maximum(0., theta - q), k, radius),
            energy(np.minimum(np.pi, theta + q), k, radius))


def motion_audit(theta, q, curvature, actions, center, *, topk=30, iterations=12):
    """Test a fixed candidate pool. Never modify a running solver.

    Return the robust step at the supplied widths and a bracket in [0,1]
    for the first width multiplier that permits nonpositive projection.
    None means stable at the full width. No probability guarantee is implied.
    """
    if __package__:
        from .elite_motion import certified_update
    else:
        from elite_motion import certified_update

    if not np.isfinite(curvature) or curvature <= 0 or not 1 <= iterations <= 40:
        raise ValueError("Expected positive curvature magnitude and 1-40 iterations")
    theta, q = np.asarray(theta, dtype=float), np.asarray(q, dtype=float)
    if theta.ndim != 2 or q.shape != theta.shape or np.any(q > np.pi):
        raise ValueError("Expected angles and half widths of shape [N,5]")
    k = np.sqrt(curvature)
    nominal = energy(theta, k)

    def step(factor):
        lo, hi = interval(theta, q * factor, k)
        return certified_update(lo, hi, nominal, actions, center, k=topk)

    full = step(1.)
    if full.margin > 0:
        return full, None
    if step(0.).margin <= 0:
        return full, (0., 0.)
    left, right = 0., 1.
    for _ in range(iterations):
        mid = (left + right) / 2
        if step(mid).margin > 0:
            left = mid
        else:
            right = mid
    return full, (left, right)


def summarize(x, error, *, constant=False):
    """Registered P11 split of 2,048 distinct training-side trajectories."""
    if x.shape != (2048, 5, 6) or error.shape != (2048, 5):
        raise ValueError("Expected P11 design")
    head = fit(x[:1024], error[:1024], constant=constant)
    scale = calibrate(head, x[1024:1536], error[1024:1536])
    width = np.minimum(np.pi, scale * predict(head, x[1536:]))
    miss = error[1536:]
    result = dict(joint_hits=int((miss <= width).all(1).sum()), n=512,
                  mean_width=float(width.mean()), mean_error=float(miss.mean()),
                  saturation=float((width >= np.pi / 2).mean()),
                  by_horizon=(miss <= width).mean(0).tolist())
    return result, dict(**head, scale=scale)
