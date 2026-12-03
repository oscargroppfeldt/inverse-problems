"""Convergence diagnostics: lecture versions and Stan's versions.

All functions take draws of shape (chains, iterations, k) for k scalar
quantities and return arrays of length k.

Lecture versions (notes, Section 4.6, Definition 4.5 and (4.19)):
  * ess_lecture: autocorrelations estimated per chain with the chain's own mean
    (the estimator printed in Section 4.6), averaged over chains, summed with
    Geyer's initial positive sequence (stop at the first negative pair sum);
    tau = 1 + 2 sum_j rho(j), ESS = (chains * N) / tau.
  * rhat_lecture: the potential scale reduction factor (4.19) on the raw values.
  * rhat_rank_lecture: (4.19) on split chains and rank-normalized values
    (samplers.rank_rhat in the course code).

Stan versions (Vehtari, Gelman, Simpson, Carpenter, Buerkner 2021), the
algorithms behind CmdStan's ESS_bulk, ESS_tail and R_hat:
  * ess_bulk: rank-normalized split chains; autocorrelation combined across
    chains through the between-chain variance (var+), Geyer's initial
    positive sequence made monotone, capped at N log10(N).
  * ess_tail: min of the ESS of the indicators I(f <= q_0.05), I(f <= q_0.95).
  * rhat_stan: max(rank-normalized split R-hat, folded rank-normalized split R-hat).
CmdStan's own numbers are read from its summary in bayesian.nuts; these
re-implementations are used for derived quantities (cluster sums, the
concentrations of the non-centred model) and inside the coverage loop, and
are checked against CmdStan on the sampled parameters.
"""

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def _as3d(draws):
    d = np.asarray(draws, float)
    if d.ndim == 2:
        d = d[:, :, None]
    if d.ndim != 3:
        raise ValueError("draws must have shape (chains, iterations[, k])")
    return d


def _autocov(d):
    """Biased autocovariance per chain, lags 0..N-1: shape (chains, N, k)."""
    M, N, k = d.shape
    x = d - d.mean(axis=1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(2 * N)))
    f = np.fft.rfft(x, n=size, axis=1)
    acov = np.fft.irfft(f * np.conj(f), n=size, axis=1)[:, :N, :] / N
    return acov


def _geyer_tau(rho, monotone):
    """Integrated autocorrelation time from rho (N, k) with rho[0] = 1."""
    N, k = rho.shape
    n_pairs = N // 2
    P = rho[: 2 * n_pairs].reshape(n_pairs, 2, k).sum(axis=1)       # pair sums
    positive = np.cumprod(P > 0, axis=0).astype(bool)                # up to first non-positive pair
    if monotone:
        P = np.minimum.accumulate(np.where(positive, P, np.inf), axis=0)
    P = np.where(positive, P, 0.0)
    return -1.0 + 2.0 * P.sum(axis=0)


def _chunked(fn, d, chunk=512):
    out = [fn(d[:, :, j:j + chunk]) for j in range(0, d.shape[2], chunk)]
    return np.concatenate(out)


# ------------------------------------------------------------- lecture ----

def iat_lecture(draws):
    """Integrated autocorrelation time tau_f of Definition 4.5."""
    d = _as3d(draws)

    def fn(block):
        acov = _autocov(block)
        var0 = acov[:, :1, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = np.where(var0 > 0, acov / var0, 0.0).mean(axis=0)
        rho[0] = 1.0
        return np.maximum(_geyer_tau(rho, monotone=False), 1e-12)
    return _chunked(fn, d)


def ess_lecture(draws):
    d = _as3d(draws)
    tau = iat_lecture(d)
    return d.shape[0] * d.shape[1] / tau


def _psrf(d):
    """(4.19) for draws (chains, N, k)."""
    M, N, _ = d.shape
    means = d.mean(axis=1)
    W = d.var(axis=1, ddof=1).mean(axis=0)
    B = N * means.var(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(((N - 1) / N * W + B / N) / W)


def rhat_lecture(draws):
    return _psrf(_as3d(draws))


def _split(d):
    M, N, k = d.shape
    half = N // 2
    return np.concatenate([d[:, :half], d[:, N - half:]], axis=0)


def _rank_normalize(d):
    """Normal scores of the pooled ranks, (r - 3/8) / (S + 1/4)."""
    M, N, k = d.shape
    flat = d.reshape(M * N, k)
    r = rankdata(flat, axis=0, method="average")
    return ndtri((r - 0.375) / (M * N + 0.25)).reshape(M, N, k)


def rhat_rank_lecture(draws):
    return _psrf(_rank_normalize(_split(_as3d(draws))))


# --------------------------------------------------------------- Stan -----

def _ess_multichain(d):
    """ESS of Vehtari et al. (2021), eqs. (10)-(11), on draws (chains, N, k)."""
    M, N, k = d.shape

    def fn(block):
        acov = _autocov(block)                                        # (M, N, kb)
        chain_var = acov[:, 0, :] * N / (N - 1)
        W = chain_var.mean(axis=0)
        var_plus = W * (N - 1) / N
        if M > 1:
            var_plus = var_plus + block.mean(axis=1).var(axis=0, ddof=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = 1.0 - (W - acov.mean(axis=0)) / var_plus
        rho[0] = 1.0
        tau = _geyer_tau(np.nan_to_num(rho), monotone=True)
        tau = np.maximum(tau, 1.0 / np.log10(M * N))                  # cap ESS at MN log10(MN)
        ess = M * N / tau
        return np.where(var_plus > 0, ess, np.nan)
    return _chunked(fn, d)


def ess_bulk(draws):
    return _ess_multichain(_rank_normalize(_split(_as3d(draws))))


def ess_tail(draws):
    d = _split(_as3d(draws))
    q05, q95 = np.quantile(d.reshape(-1, d.shape[2]), [0.05, 0.95], axis=0)
    lo = _ess_multichain((d <= q05).astype(float))
    hi = _ess_multichain((d <= q95).astype(float))
    return np.fmin(lo, hi)


def rhat_stan(draws):
    d = _split(_as3d(draws))
    bulk = _psrf(_rank_normalize(d))
    med = np.median(d.reshape(-1, d.shape[2]), axis=0)
    folded = _psrf(_rank_normalize(np.abs(d - med)))
    return np.fmax(bulk, folded)


def mcse_mean(draws, ess=None):
    """Monte Carlo standard error of the mean, sd / sqrt(ESS) (Definition 4.1)."""
    d = _as3d(draws)
    sd = d.reshape(-1, d.shape[2]).std(axis=0, ddof=1)
    return sd / np.sqrt(ess_bulk(d) if ess is None else ess)


def all_diagnostics(draws):
    """Dictionary of all diagnostics for draws (chains, N, k)."""
    d = _as3d(draws)
    return {
        "ess_lecture": ess_lecture(d),
        "rhat_lecture": rhat_lecture(d),
        "rhat_rank_lecture": rhat_rank_lecture(d),
        "ess_bulk": ess_bulk(d),
        "ess_tail": ess_tail(d),
        "rhat_stan": rhat_stan(d),
    }


def autocorrelation(draws, max_lag=200):
    """Chain-averaged autocorrelation of one scalar quantity (for plots)."""
    d = _as3d(draws)
    acov = _autocov(d)[:, : max_lag + 1, 0]
    return (acov / acov[:, :1]).mean(axis=0)


def e_bfmi(energy):
    """Energy Bayesian fraction of missing information per chain (energy: chains x N)."""
    e = np.asarray(energy, float)
    return (np.diff(e, axis=1) ** 2).sum(axis=1) / ((e - e.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
