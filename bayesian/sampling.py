import numpy as np
from scipy.stats import truncnorm
import tqdm

from .priors import _positive, _weights


def _validate_inputs(A, y, sigma, n_iter):
    A, y = np.asarray(A, dtype=float), np.asarray(y, dtype=float).reshape(-1)
    if A.ndim != 2 or min(A.shape) == 0 or y.size != A.shape[0]:
        raise ValueError("A must be a nonempty matrix and y must match its rows")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(y)):
        raise ValueError("A and y must be finite")
    if np.ndim(sigma) != 0:
        raise ValueError("sigma must be a scalar")
    _positive(sigma, "sigma")
    if not isinstance(n_iter, (int, np.integer)) or n_iter < 0:
        raise ValueError("n_iter must be a nonnegative integer")
    return A, y

def _increment_setup(A, transform):
    """Variables w = (c, z) with x = c 1 + S z for priors on increments z = L x, or w = x for transform="identity"."""
    m, n = A.shape
    if transform == "identity":
        return A, np.ones(n, dtype=bool), (lambda w: w)
    if transform == "differences":
        S = np.tril(np.ones((n, n)), -1)[:, :-1]
        B = np.hstack([A @ np.ones((n, 1)), A @ S])        # A x = c A 1 + A S z
        pen = np.concatenate([[False], np.ones(n - 1, dtype=bool)])
        return B, pen, (lambda w: w[..., :1] + w[..., 1:] @ S.T)
    raise ValueError("transform must be 'identity' or 'differences'")



def _conditional_gaussian_draw(Bm, y, sigma, prec_diag, rng):
    """One exact draw of w ~ p(w | variances) for y = Bm w + e and independent N(0, 1/prec_diag) priors on w,
    by perturb-then-optimize (Cholesky of the n x n precision)."""
    H = Bm.T @ Bm / sigma**2 + np.diag(prec_diag)
    Lc = np.linalg.cholesky(H)
    rhs = Bm.T @ (y + sigma * rng.standard_normal(len(y))) / sigma**2 + np.sqrt(prec_diag) * rng.standard_normal(len(prec_diag))
    return np.linalg.solve(Lc.T, np.linalg.solve(Lc, rhs))


def _conditional_nonnegative_sweep(H, h, w, transform, rng):
    """One Gibbs sweep with reconstructed x >= 0, retaining the current w.

    Each scalar update is exact; a sweep is a Markov transition, not an
    independent draw of the full multivariate truncated Gaussian.
    """
    for i in range(len(w)):
        sd = 1.0 / np.sqrt(H[i, i])
        mu = (h[i] - H[i] @ w + H[i, i] * w[i]) / H[i, i]
        # In increment coordinates, w[i] shifts every x[j] with j >= i.
        lower = 0.0 if transform == "identity" else w[i] - np.min(np.cumsum(w)[i:])
        w[i] = truncnorm.rvs((lower - mu) / sd, np.inf, loc=mu, scale=sd, random_state=rng)
    return w


def _laplace_variance_draw(z, gamma, rng):
    """Draw tau | z, including its Gamma(1/2, 2 gamma^2) limit at z=0.

    This is the reciprocal inverse-Gaussian construction with its quadratic
    root rationalized, avoiding cancellation/overflow near zero coefficients.
    """
    t = gamma * np.abs(z)
    v = 0.5 * gamma**2 * rng.standard_normal(np.shape(z))**2
    large = t + v + np.sqrt(v) * np.sqrt(2.0 * t + v)
    ratio = np.divide(t, large, out=np.zeros_like(t), where=large > 0)
    return np.where(rng.random(np.shape(z)) <= 1.0 / (1.0 + ratio), large, t * ratio)


def gibbs_hierarchical(A, y, sigma, beta, vartheta, n_iter, transform="identity", gamma0=1.0, theta0=None, rng=None, *, nonnegative=True):
    """Gibbs sampler for y = A x + e, e ~ N(0, sigma^2 I), and the hierarchical prior
        z_i | theta_i ~ N(0, theta_i), theta_i ~ InvGamma(beta, vartheta),  z = x or z = L x (increments),
    (the level of x has the prior N(0, gamma0^2) for increments). Alternates
        x | theta, y   a truncated-normal coordinate sweep if nonnegative,
                       otherwise an exact Gaussian draw,
        theta_i | x    ~ InvGamma(beta + 1/2, vartheta + z_i^2 / 2).
    With the default identity transform, nonnegative=True gives independent
    half-normal conditional priors. beta and vartheta may be scalars or
    per-coefficient arrays; common values do not encode formation energies.
    For differences, positivity conditions the original joint prior on x >= 0;
    increments remain signed and the marginal hyperprior changes.
    Returns x (n_iter, n) and theta (n_iter, k). Discard burn-in and check mixing.
    theta0 defaults to the hyper-prior mode.
    """
    A, y = _validate_inputs(A, y, sigma, n_iter)
    _positive(gamma0, "gamma0")
    rng = np.random.default_rng() if rng is None else rng
    Bm, pen, to_x = _increment_setup(A, transform)
    k = int(pen.sum())
    beta = np.broadcast_to(_positive(beta, "beta"), (k,))
    vartheta = np.broadcast_to(_positive(vartheta, "vartheta"), (k,))
    theta = np.broadcast_to(vartheta / (beta + 1.0) if theta0 is None else _positive(theta0, "theta0"), (k,)).copy()
    xs, thetas = np.empty((n_iter, A.shape[1])), np.empty((n_iter, k))
    prec = np.empty(Bm.shape[1])
    H_data, h = Bm.T @ Bm / sigma**2, Bm.T @ y / sigma**2
    w = np.zeros(Bm.shape[1])
    for it in tqdm.tqdm(range(n_iter), desc="Gibbs sampling", unit="iter"):
        prec[pen] = 1.0 / theta
        prec[~pen] = 1.0 / gamma0**2
        if nonnegative:
            w = _conditional_nonnegative_sweep(H_data + np.diag(prec), h, w, transform, rng)
        else:
            w = _conditional_gaussian_draw(Bm, y, sigma, prec, rng)
        z = w[pen]
        theta = (vartheta + 0.5 * z**2) / rng.gamma(beta + 0.5, 1.0, k)      # InvGamma(a, b) = b / Gamma(a, 1)
        xs[it], thetas[it] = to_x(w), theta
    return xs, thetas



def gibbs_laplace(A, y, sigma, gamma, n_iter, transform="identity", gamma0=1.0, rng=None, *, weights=None, nonnegative=True):
    """Gibbs sampler for the weighted Laplace prior, written as the scale mixture
        z_i | tau_i ~ N(0, tau_i), tau_i ~ Exp(rate 1 / (2 gamma^2))   (Andrews & Mallows; Park & Casella).
    Here z_i = weights_i * x_i (or weighted increments for differences).
    The default identity, nonnegative=True model uses half-normal priors and
    has marginal density proportional to exp(-sum(weights * x) / gamma), x>=0.
    Alternates a truncated-normal coordinate sweep and the reciprocal
    inverse-Gaussian variance update. nonnegative=False uses Gaussian draws.
    For differences, positivity conditions the original joint prior on x>=0.
    gamma = sigma^2 / lambda for an unscaled least-squares objective with a
    factor 1/2; gamma = 1/lambda if the residual is already divided by sigma.
    Returns x (n_iter, n) and tau (n_iter, k). Discard burn-in and check mixing.
    """
    A, y = _validate_inputs(A, y, sigma, n_iter)
    if np.ndim(gamma) != 0:
        raise ValueError("gamma must be a scalar")
    _positive(gamma, "gamma")
    _positive(gamma0, "gamma0")
    rng = np.random.default_rng() if rng is None else rng
    Bm, pen, to_x = _increment_setup(A, transform)
    k = int(pen.sum())
    weights = _weights(weights, k)
    tau = np.full(k, 2.0 * gamma**2)                                      # prior mean of tau
    xs, taus = np.empty((n_iter, A.shape[1])), np.empty((n_iter, k))
    prec = np.empty(Bm.shape[1])
    H_data, h = Bm.T @ Bm / sigma**2, Bm.T @ y / sigma**2
    w = np.zeros(Bm.shape[1])
    for it in tqdm.tqdm(range(n_iter), desc="Gibbs sampling", unit="iter"):
        prec[pen] = weights**2 / tau
        prec[~pen] = 1.0 / gamma0**2
        if nonnegative:
            w = _conditional_nonnegative_sweep(H_data + np.diag(prec), h, w, transform, rng)
        else:
            w = _conditional_gaussian_draw(Bm, y, sigma, prec, rng)
        tau = _laplace_variance_draw(weights * w[pen], gamma, rng)
        xs[it], taus[it] = to_x(w), tau
    return xs, taus
