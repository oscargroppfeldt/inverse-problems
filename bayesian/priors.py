import numpy as np


def _positive(value, name):
    value = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(value)) or np.any(value <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return value


def _weights(weights, n):
    weights = np.ones(n) if weights is None else _positive(weights, "weights")
    return np.broadcast_to(weights, (n,)).copy()


def sample_laplace(n, gamma, size=1, rng=None, *, weights=None, nonnegative=True):
    """Draw independent weighted Laplace coefficients.

    With nonnegative=True, the prior is restricted to c >= 0, giving
    exponential marginals with scales gamma / weights. Otherwise their
    densities are weights / (2 gamma) * exp(-weights * abs(c) / gamma).
    """
    rng = np.random.default_rng() if rng is None else rng
    scale = _positive(gamma, "gamma") / _weights(weights, n)
    if nonnegative:
        return rng.exponential(scale, (size, n))
    return rng.laplace(0.0, scale, (size, n))


def sample_halfnormal(variance, size=None, rng=None):
    """Prior draws with the supplied variance of the underlying normal.

    The half-normal's own variance is variance * (1 - 2 / pi).
    Absolute values are valid here because the underlying normal is centered.
    """
    rng = np.random.default_rng() if rng is None else rng
    return np.abs(rng.normal(0.0, np.sqrt(_positive(variance, "variance")), size))


def sample_invgamma(beta, vartheta, size, rng):
    """theta ~ InvGamma(beta, vartheta): density vartheta^beta / Gamma(beta) theta^(-beta-1) exp(-vartheta / theta)."""
    return _positive(vartheta, "vartheta") / rng.gamma(_positive(beta, "beta"), 1.0, size)
