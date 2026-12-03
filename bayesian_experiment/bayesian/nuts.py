"""Running CmdStan's NUTS through CmdStanPy and collecting what Remark 4.21 asks for."""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STAN_DIR = Path(__file__).resolve().parent / "stan"
MODELS = {
    "laplace": "laplace.stan",
    "hierarchical": "hierarchical_nc.stan",
    "hierarchical_centred": "hierarchical_c.stan",
}
SAMPLER_COLUMNS = ("lp__", "accept_stat__", "stepsize__", "treedepth__",
                   "n_leapfrog__", "divergent__", "energy__")

_COMPILED = {}


def compile_model(prior):
    """Compile (once per process) and return the CmdStanModel for `prior`."""
    from cmdstanpy import CmdStanModel
    if prior not in _COMPILED:
        _COMPILED[prior] = CmdStanModel(stan_file=str(STAN_DIR / MODELS[prior]))
    return _COMPILED[prior]


def stan_data(problem, prior, S, prior_cfg):
    data = {"m": problem.m, "n": problem.n, "A": problem.A_s, "S": np.asarray(S, float),
            "sigma": prior_cfg.sigma}
    if prior == "laplace":
        data["rate"] = problem.w_s / prior_cfg.gamma
    else:
        data["beta"] = prior_cfg.beta
        data["vartheta"] = prior_cfg.vartheta(problem.weights) * problem.scales**2
    return data


def prior_mean_x(problem, prior_cfg):
    """Prior mean of x_i (= s_i gamma / w_i for both priors by construction)."""
    return problem.scales * prior_cfg.gamma / problem.weights


def make_inits(problem, prior, prior_cfg, nuts_cfg, x_map, theta_map=None, rng=None):
    """Dispersed starting points around the MAP estimate, one dict per chain.

    Components that are zero in the MAP start at their prior mean. Each
    component is then multiplied by exp(init_spread * N(0, 1)) independently
    per chain, so the chains start from different points (Section 4.6).
    """
    rng = np.random.default_rng(nuts_cfg.seed) if rng is None else rng
    base = np.where(x_map > 0, x_map, prior_mean_x(problem, prior_cfg))
    inits = []
    for _ in range(nuts_cfg.chains):
        jitter = np.exp(nuts_cfg.init_spread * rng.standard_normal(problem.n))
        x0 = base * jitter
        if prior == "laplace":
            inits.append({"x": x0})
            continue
        vt = prior_cfg.vartheta(problem.weights) * problem.scales**2
        th = theta_map if theta_map is not None else (0.5 * x0**2 + vt) / (prior_cfg.beta + 1.5)
        th = np.maximum(th, 1e-300) * np.exp(nuts_cfg.init_spread * rng.standard_normal(problem.n))
        if prior == "hierarchical":
            inits.append({"z": np.maximum(x0 / np.sqrt(th), 1e-3), "theta": th})
        else:
            inits.append({"x": x0, "theta": th})
    return inits


@dataclass
class SamplerRun:
    prior: str
    x: np.ndarray                    # (chains, draws, n), scaled coordinates, sampling phase
    theta: np.ndarray | None         # (chains, draws, n), scaled units, hierarchical only
    sampler: dict                    # name -> (chains, draws) for the sampling phase
    warmup: dict                     # name -> (chains, warmup) sampler columns
    stan_summary: object = None      # pandas DataFrame from CmdStan's stansummary
    wall_seconds: float = 0.0
    settings: dict = field(default_factory=dict)

    @property
    def chains(self):
        return self.x.shape[0]

    @property
    def draws(self):
        return self.x.shape[1]

    def pooled(self, a):
        """(chains, draws, k) -> (chains * draws, k)."""
        return a.reshape(-1, a.shape[-1])


def _columns(fit, name, n):
    index = {c: i for i, c in enumerate(fit.column_names)}
    return np.array([index[f"{name}[{i + 1}]"] for i in range(n)])


def run_nuts(problem, prior, S, prior_cfg, nuts_cfg, x_map, theta_map=None,
             output_dir=None, summary=True, rng=None):
    """Sample the posterior of `prior` for data S and return a SamplerRun."""
    cfg = nuts_cfg.for_prior(prior)
    model = compile_model(prior)
    data = stan_data(problem, prior, S, prior_cfg)
    inits = make_inits(problem, prior, prior_cfg, cfg, x_map, theta_map, rng)
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    fit = model.sample(
        data=data, inits=inits, chains=cfg.chains, parallel_chains=cfg.chains,
        iter_warmup=cfg.iter_warmup, iter_sampling=cfg.iter_sampling,
        adapt_delta=cfg.adapt_delta, max_treedepth=cfg.max_treedepth, metric=cfg.metric,
        seed=cfg.seed, sig_figs=cfg.sig_figs, save_warmup=cfg.save_warmup,
        output_dir=None if output_dir is None else str(output_dir),
        show_progress=cfg.show_progress, show_console=False,
    )
    wall = time.perf_counter() - t0

    raw = fit.draws(inc_warmup=cfg.save_warmup)        # (iterations, chains, columns)
    raw = np.moveaxis(raw, 1, 0)                        # (chains, iterations, columns)
    n_warm = cfg.iter_warmup if cfg.save_warmup else 0
    index = {c: i for i, c in enumerate(fit.column_names)}
    sampler = {c: raw[:, n_warm:, index[c]] for c in SAMPLER_COLUMNS if c in index}
    warmup = {c: raw[:, :n_warm, index[c]] for c in SAMPLER_COLUMNS if c in index}
    x = raw[:, n_warm:, _columns(fit, "x", problem.n)]
    theta = raw[:, n_warm:, _columns(fit, "theta", problem.n)] if prior != "laplace" else None

    table = None
    if summary:
        table = fit.summary(percentiles=(5, 50, 95), sig_figs=6)
    return SamplerRun(prior, x, theta, sampler, warmup, table, wall,
                      {**cfg.__dict__, "model": MODELS[prior], "cmdstan_seed": cfg.seed})


def stan_reported(table, name, n):
    """CmdStan's ESS_bulk, ESS_tail and R_hat for vector `name` from fit.summary().

    Column names differ between CmdStan versions (N_Eff before 2.33); missing
    columns come back as NaN.
    """
    if table is None:
        return {k: np.full(n, np.nan) for k in ("ess_bulk", "ess_tail", "rhat")}
    cols = {c.lower(): c for c in table.columns}
    rows = [f"{name}[{i + 1}]" for i in range(n)]
    sub = table.reindex(rows)

    def pick(*names):
        for nm in names:
            if nm.lower() in cols:
                return sub[cols[nm.lower()]].to_numpy(float)
        return np.full(n, np.nan)
    return {"ess_bulk": pick("ESS_bulk", "N_Eff"), "ess_tail": pick("ESS_tail"),
            "rhat": pick("R_hat")}


def sampler_report(run):
    """NUTS-specific diagnostics and cost (Remark 4.21, items 1, 2, 5)."""
    from .diagnostics import e_bfmi
    s, w = run.sampler, run.warmup
    leap_s = float(s["n_leapfrog__"].sum())
    leap_w = float(w["n_leapfrog__"].sum()) if "n_leapfrog__" in w and w["n_leapfrog__"].size else np.nan
    return {
        "chains": run.chains,
        "draws_per_chain": run.draws,
        "warmup_per_chain": run.settings.get("iter_warmup"),
        "adapt_delta": run.settings.get("adapt_delta"),
        "max_treedepth": run.settings.get("max_treedepth"),
        "metric": run.settings.get("metric"),
        "step_size": [float(v) for v in s["stepsize__"][:, 0]],
        "divergences": int(s["divergent__"].sum()),
        "treedepth_saturation": float((s["treedepth__"] >= run.settings.get("max_treedepth")).mean()),
        "mean_leapfrog_per_draw": float(s["n_leapfrog__"].mean()),
        "e_bfmi": [float(v) for v in e_bfmi(s["energy__"])],
        "gradients_sampling": leap_s,
        "gradients_warmup": leap_w,
        "wall_seconds": run.wall_seconds,
    }
