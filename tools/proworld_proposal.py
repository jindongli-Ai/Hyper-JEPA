"""P22 CPU reference. Use only training blocks. No environment or solver hooks."""
import numpy as np


def factor(training_blocks, mode="joint"):
    """One row per 5-step command, in chronological order, axes [x,y,z,yaw,grip]."""
    x = np.asarray(training_blocks, dtype=np.float64)
    if (x.ndim != 3 or x.shape[1:] != (5, 5) or len(x) < 2 or not np.isfinite(x).all()
            or mode not in ("joint", "separate", "identity")):
        raise ValueError("Expected finite training blocks (N,5,5) and a known mode")
    if mode == "identity":
        return np.eye(10)
    pairs = x[:, :, [2, 4]].reshape(len(x), 10)
    if np.any(pairs.std(axis=0) == 0):
        raise ValueError("Constant training channel")
    corr = np.corrcoef(pairs, rowvar=False)
    if mode == "separate":
        corr[::2, 1::2] = corr[1::2, ::2] = 0.
    return np.linalg.cholesky(.5 * (np.eye(10) + corr))


def transform(noise, lower):
    """Map standard Gaussian noise before the solver scales it and sets candidate 0."""
    eps, lower = np.asarray(noise), np.asarray(lower)
    if (eps.ndim != 4 or eps.shape[-2:] != (5, 25) or eps.dtype.kind != "f"
            or lower.shape != (10, 10) or not np.isfinite(lower).all()
            or not np.isfinite(eps).all() or not np.allclose(np.tril(lower), lower)
            or not np.allclose(np.diag(lower @ lower.T), 1., atol=1e-6, rtol=0)):
        raise ValueError("Invalid proposal shape or marginal variance")
    out = eps.copy()
    idx = np.arange(25).reshape(5, 5)[:, [2, 4]].ravel()
    out[:, :, 0, idx] = eps[:, :, 0, idx] @ lower.T
    return out
