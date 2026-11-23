"""Shared weighting and coordinate conventions for MAP fits and sampling."""

import numpy as np


def formation_penalty_weights(energies, kT, max_log=50.0):
    """Inverse relative Boltzmann abundances as diagonal penalty weights.

    Higher formation energy gives stronger shrinkage. The smallest weight is
    one; max_log caps the log weight to limit the numerical dynamic range.
    This is a modelling choice, not an inferred formation-energy distribution.
    """
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 1 or energies.size == 0 or not np.all(np.isfinite(energies)):
        raise ValueError("energies must be a nonempty finite vector")
    if not np.isfinite(kT) or kT <= 0 or not np.isfinite(max_log) or max_log < 0:
        raise ValueError("kT must be positive and max_log must be nonnegative")
    return np.exp(np.minimum((energies - energies.min()) / kT, max_log))


def scale_columns(A, weights=None):
    """Return A_scaled, weights_scaled, scales, preserving the prior on c.

    x = scales * c, so A_scaled @ x = A @ c and
    weights_scaled @ x = weights @ c. Convert coefficient draws back with
    c = x / scales. For inverse-gamma variances on c, scale vartheta and theta0
    by scales**2 when sampling x instead.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or min(A.shape) == 0 or not np.all(np.isfinite(A)):
        raise ValueError("A must be a nonempty finite matrix")
    weights = np.ones(A.shape[1]) if weights is None else np.asarray(weights, dtype=float)
    weights = np.broadcast_to(weights, (A.shape[1],))
    if np.any(~np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("weights must be finite and positive")
    norms = np.linalg.norm(A, axis=0)
    scales = np.where(norms > 0, norms, 1.0)
    return A / scales, weights / scales, scales
