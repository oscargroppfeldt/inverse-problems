"""CmdStan NUTS through CmdStanPy: compile, sample, collect draws and sampler diagnostics."""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .diagnostics import e_bfmi
from .problem import stan_data

STAN_DIR = Path(__file__).resolve().parent / "stan"
MODELS = {"laplace": "laplace.stan", "hierarchical": "hierarchical_nc.stan",
          "hierarchical_centred": "hierarchical_c.stan"}
SAMPLER_COLUMNS = ("lp__", "accept_stat__", "stepsize__", "treedepth__",
                   "n_leapfrog__", "divergent__", "energy__")
_COMPILED = {}


@dataclass
class SamplerRun:
    model: str
    x: np.ndarray            # (chains, draws, n) scaled draws x = s * c
    theta: np.ndarray        # (chains, draws, n) scaled variances, or None (Laplace)
    sampler: dict            # sampler columns (chains, draws), sampling phase
    warmup: dict             # sampler columns (chains, iter_warmup)
    stan_summary: object     # CmdStan's summary (pandas DataFrame) or None
    wall_seconds: float
    settings: dict

    def pooled(self, a):
        return a.reshape(-1, a.shape[-1])


def initial_points(problem, model, gamma, beta, vartheta, x_map, theta_map, chains, spread, rng):
    """Chains start at the MAP (prior mean where the MAP is zero) times exp(spread * N(0,1))."""
    base = np.where(x_map > 0, x_map, problem.scales * gamma / problem.weights)
    vt = None if model == "laplace" else np.broadcast_to(vartheta, (problem.n,)) * problem.scales**2
    inits = []
    for _ in range(chains):
        x0 = base * np.exp(spread * rng.standard_normal(problem.n))
        if model == "laplace":
            inits.append({"x": x0})
            continue
        th = theta_map if theta_map is not None else (0.5 * x0**2 + vt) / (beta + 1.5)
        th = np.maximum(th, 1e-300) * np.exp(spread * rng.standard_normal(problem.n))
        inits.append({"z": np.maximum(x0 / np.sqrt(th), 1e-3), "theta": th} if model == "hierarchical"
                     else {"x": x0, "theta": th})
    return inits


def run_nuts(problem, model, S, sigma, gamma, beta=1.0, vartheta=None, x_map=None, theta_map=None,
             chains=4, iter_warmup=1000, iter_sampling=1000, adapt_delta=0.9,
             max_treedepth=12, init_spread=0.5, seed=0, output_dir=None, summary=True):
    """Sample one posterior with CmdStan and return a SamplerRun (warm-up draws kept for cost)."""
    from cmdstanpy import CmdStanModel
    if model not in _COMPILED:
        _COMPILED[model] = CmdStanModel(stan_file=str(STAN_DIR / MODELS[model]))
    rng = np.random.default_rng(seed)
    x_map = np.zeros(problem.n) if x_map is None else x_map
    settings = dict(chains=chains, iter_warmup=iter_warmup, iter_sampling=iter_sampling,
                    adapt_delta=adapt_delta, max_treedepth=max_treedepth, metric="diag_e",
                    init_spread=init_spread, seed=seed, stan_file=MODELS[model])
    t0 = time.perf_counter()
    fit = _COMPILED[model].sample(
        data=stan_data(problem, model, S, sigma, gamma, beta, vartheta),
        inits=initial_points(problem, model, gamma, beta, vartheta, x_map, theta_map, chains, init_spread, rng),
        chains=chains, parallel_chains=chains, iter_warmup=iter_warmup, iter_sampling=iter_sampling,
        adapt_delta=adapt_delta, max_treedepth=max_treedepth, metric="diag_e", seed=seed,
        sig_figs=10, save_warmup=True, output_dir=None if output_dir is None else str(output_dir),
        show_progress=False, show_console=False)
    wall = time.perf_counter() - t0

    raw = np.moveaxis(fit.draws(inc_warmup=True), 1, 0)          # (chains, iterations, columns)
    col = {c: i for i, c in enumerate(fit.column_names)}

    def vector(name):
        return raw[:, iter_warmup:, [col[f"{name}[{i + 1}]"] for i in range(problem.n)]]
    return SamplerRun(
        model, vector("x"), None if model == "laplace" else vector("theta"),
        {c: raw[:, iter_warmup:, col[c]] for c in SAMPLER_COLUMNS},
        {c: raw[:, :iter_warmup, col[c]] for c in SAMPLER_COLUMNS},
        fit.summary(percentiles=(5, 50, 95), sig_figs=6) if summary else None, wall, settings)


def stan_reported(table, name, n):
    """CmdStan's ESS_bulk, ESS_tail and R_hat of vector `name` (NaN where unavailable)."""
    if table is None:
        return {k: np.full(n, np.nan) for k in ("ess_bulk", "ess_tail", "rhat")}
    cols = {c.lower(): c for c in table.columns}
    sub = table.reindex([f"{name}[{i + 1}]" for i in range(n)])

    def pick(*names):
        for nm in names:
            if nm.lower() in cols:
                return sub[cols[nm.lower()]].to_numpy(float)
        return np.full(n, np.nan)
    return {"ess_bulk": pick("ESS_bulk", "N_Eff"), "ess_tail": pick("ESS_tail"), "rhat": pick("R_hat")}


def sampler_report(run):
    """NUTS diagnostics and cost; one gradient = one product with A_s and one with A_s^T."""
    s, w, cfg = run.sampler, run.warmup, run.settings
    return {
        "chains": cfg["chains"], "iter_warmup": cfg["iter_warmup"], "iter_sampling": cfg["iter_sampling"],
        "adapt_delta": cfg["adapt_delta"], "max_treedepth": cfg["max_treedepth"], "metric": cfg["metric"],
        "step_size": s["stepsize__"][:, 0].tolist(),
        "divergences": int(s["divergent__"].sum()),
        "treedepth_saturation": float((s["treedepth__"] >= cfg["max_treedepth"]).mean()),
        "e_bfmi": e_bfmi(s["energy__"]).tolist(),
        "gradients_warmup": float(w["n_leapfrog__"].sum()),
        "gradients_sampling": float(s["n_leapfrog__"].sum()),
        "wall_seconds": run.wall_seconds,
    }
