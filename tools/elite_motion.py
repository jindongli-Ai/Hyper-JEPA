"""Exact CPU reference for the direction of a CEM elite-mean update.

Smaller costs are better. Each cost can vary independently in its closed
interval and any tie breaking is allowed. The bound is conditional on the
entire candidate cost vector belonging to that box. It says nothing about
physical success or simultaneous coverage by any interval estimator.
"""
from typing import NamedTuple

import numpy as np


class Minimum(NamedTuple):
    value: float
    witness: np.ndarray
    threshold: float


class Update(NamedTuple):
    mean: np.ndarray
    alpha: float
    margin: float
    direction: np.ndarray
    nominal: np.ndarray
    witness: np.ndarray
    threshold: float


def _inputs(lower, upper, actions, a0, k):
    lo, hi, a, center = (np.asarray(x, dtype=np.float64) for x in (lower, upper, actions, a0))
    if (a.ndim != 2 or not a.shape[1] or center.shape != (a.shape[1],)
            or lo.shape != (len(a),) or hi.shape != lo.shape):
        raise ValueError("Expected costs [n], actions [n,d] and center [d]")
    if (isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
            or not 1 <= k <= len(a)):
        raise ValueError("Expected 1 <= k <= n")
    if not all(np.isfinite(x).all() for x in (lo, hi, a, center)) or np.any(lo > hi):
        raise ValueError("Non-finite data or inverted interval")
    return lo, hi, a, center


def _minimum(lo, hi, a, center, v, k):
    order = np.argsort((a - center) @ v, kind="stable")
    best = None
    # Every feasible S has a threshold t = max(lo[S]). Conversely, assign
    # selected costs their lower bounds and rejected costs their upper bounds.
    # Equality at t may go either way, hence strict < for forced membership.
    for t in np.unique(lo):
        forced = hi < t
        remaining = k - int(forced.sum())
        if remaining < 0:
            break
        optional = order[((lo <= t) & ~forced)[order]]
        if len(optional) < remaining:
            continue
        ids = np.sort(np.concatenate((np.flatnonzero(forced), optional[:remaining])))
        value = float(v @ (a[ids].mean(axis=0) - center))
        if best is None or value < best.value:
            best = Minimum(value, ids, float(t))
    if best is None:
        raise ArithmeticError("No feasible elite set")
    return best


def minimum_projection(lower, upper, actions, a0, v, k=30):
    """Minimize v dot (mean(actions[S]) - a0) over all realizable top-k sets."""
    lo, hi, a, center = _inputs(lower, upper, actions, a0, k)
    v = np.asarray(v, dtype=np.float64)
    if v.shape != center.shape or not np.isfinite(v).all():
        raise ValueError("Expected a finite projection direction [d]")
    with np.errstate(over="raise", invalid="raise"):
        return _minimum(lo, hi, a, center, v, int(k))


def certified_update(lower, upper, nominal, actions, a0, k=30):
    """Shrink the nominal direction to its guaranteed projected component.

    Nominal ties use input order. For d = nominal elite mean minus a0, the
    returned margin is the worst inner product with d. The updated mean is
    a0 + alpha*d. A nonpositive margin or a zero direction leaves a0 fixed.
    """
    lo, hi, a, center = _inputs(lower, upper, actions, a0, k)
    c = np.asarray(nominal, dtype=np.float64)
    if c.shape != lo.shape or not np.isfinite(c).all() or np.any((c < lo) | (c > hi)):
        raise ValueError("Nominal costs must lie within the given intervals")
    ids = np.sort(np.argsort(c, kind="stable")[:int(k)])
    with np.errstate(over="raise", invalid="raise"):
        d = a[ids].mean(axis=0) - center
        result = _minimum(lo, hi, a, center, d, int(k))
        norm2 = float(d @ d)
        alpha = float(np.clip(result.value / norm2, 0., 1.)) if norm2 else 0.
        return Update(center + alpha * d, alpha, result.value, d, ids,
                      result.witness, result.threshold)
