"""Coverage test / simulation-based calibration (notes, Section 4.6).

For r = 1, ..., R: draw c* from the prior of the model under test, draw
S = A c* + e, sample the posterior of that same model, and record
  * whether the central credible interval at each level contains c*, and
  * the rank of c* among L evenly thinned posterior draws.
Because (c*, S) is a draw from the joint pi(c) pi(S | c), c* is a draw from
pi(c | S) given S. With a correct prior, likelihood and sampler the coverage
equals the nominal level and the ranks are uniform on {0, ..., L}; the
evidence pi(S) is never needed.

Quantities checked per replicate: the truly present states (rule of Table 1),
the sums over their spectral clusters, and all states pooled. Inactive states
cover almost trivially, so they are reported separately and never mixed into
the headline numbers. The Monte Carlo error is computed across replicates
(mean +- sd / sqrt(R) of the per-replicate coverage), because quantities from
the same replicate are correlated.
"""

import json
from pathlib import Path

import numpy as np

from deterministic.solver import solver_FISTA_nn
from .diagnostics import ess_bulk, rhat_stan
from .ias import ias_nonnegative
from .nuts import run_nuts, sampler_report
from .priors import sample_halfnormal, sample_invgamma
from .problem import present_mask

GROUPS = ("states", "clusters", "all")


def draw_truth(problem, prior, prior_cfg, rng):
    """c* from the prior of the model under test (physical units, cm^-3)."""
    if prior == "laplace":
        return rng.exponential(prior_cfg.gamma / problem.weights)
    theta = sample_invgamma(prior_cfg.beta, prior_cfg.vartheta(problem.weights), problem.n, rng)
    return sample_halfnormal(theta, rng=rng)


def map_estimate(problem, prior, S, prior_cfg, ias_cfg):
    """Starting point for the chains: Laplace MAP (FISTA) or hierarchical MAP (IAS)."""
    if prior == "laplace":
        lam = prior_cfg.sigma**2 / prior_cfg.gamma
        return solver_FISTA_nn(problem.A_s, S, lam, problem.w_s, max_iter=20000).ravel(), None
    res = ias_nonnegative(problem.A_s, S, prior_cfg.sigma, prior_cfg.beta,
                          prior_cfg.vartheta(problem.weights) * problem.scales**2,
                          tol=ias_cfg.tol, max_iter=ias_cfg.max_iter, qp_tol=ias_cfg.qp_tol)
    return res["x"], res["theta"]


def _check(draws_pooled, truth, levels, n_ranks):
    """Hits per level (k,) and ranks of the truth among n_ranks thinned draws."""
    hits = {}
    for a in levels:
        lo, hi = np.quantile(draws_pooled, [(1 - a) / 2, (1 + a) / 2], axis=0)
        hits[a] = (lo <= truth) & (truth <= hi)
    thin = draws_pooled[np.linspace(0, len(draws_pooled) - 1, n_ranks).astype(int)]
    ranks = (thin < truth).sum(axis=0)
    return hits, ranks


def run_coverage(problem, prior, cfg, out_dir, reps=None, verbose=True):
    """Run the coverage loop for one model ("laplace", "hierarchical" or
    "hierarchical_centred"); checkpoints the records after every replicate."""
    cov, prior_cfg = cfg.coverage, cfg.prior
    reps = cov.reps if reps is None else reps
    nuts_cfg = type(cfg.nuts)(**{**cfg.nuts.__dict__, "iter_warmup": cov.iter_warmup,
                                 "iter_sampling": cov.iter_sampling, "save_warmup": False})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    M = problem.cluster_matrix()
    seeds = np.random.SeedSequence([cov.seed, 0 if prior == "laplace" else 1]).spawn(reps)
    records = []
    for r, ss in enumerate(seeds):
        rng_truth, rng_noise, rng_init = (np.random.default_rng(s) for s in ss.spawn(3))
        c_true = draw_truth(problem, prior, prior_cfg, rng_truth)
        S = problem.A @ c_true + prior_cfg.sigma * rng_noise.standard_normal(problem.m)
        x_map, theta_map = map_estimate(problem, prior, S, prior_cfg, cfg.ias)
        run_cfg = type(nuts_cfg)(**{**nuts_cfg.__dict__, "seed": int(rng_init.integers(2**31 - 1))})
        run = run_nuts(problem, prior, S, prior_cfg, run_cfg, x_map, theta_map,
                       summary=False, rng=rng_init)
        c = run.x / problem.scales                                    # (chains, draws, n)
        pooled = run.pooled(c)
        T = present_mask(problem.to_x(c_true), cfg.summary.present_share)
        groups = np.unique(problem.clusters[T])
        quantities = {
            "states": (pooled[:, T], c_true[T], c[:, :, T]),
            "clusters": (pooled @ M[:, groups], c_true @ M[:, groups],
                         np.einsum("cdn,ng->cdg", c, M[:, groups])),
            "all": (pooled, c_true, None),
        }
        rec = {"rep": r, "n_present": int(T.sum()), "wall": run.wall_seconds,
               "nuts": sampler_report(run)}
        for g, (draws, truth, chainwise) in quantities.items():
            hits, ranks = _check(draws, truth, cov.levels, cov.n_ranks)
            rec[g] = {"hits": {str(a): h.tolist() for a, h in hits.items()}, "ranks": ranks.tolist()}
            if chainwise is not None and chainwise.shape[2]:
                rec[g]["rhat_max"] = float(np.nanmax(rhat_stan(chainwise)))
                rec[g]["ess_bulk_min"] = float(np.nanmin(ess_bulk(chainwise)))
        rec["passed"] = bool(rec["nuts"]["divergences"] == 0
                             and rec["states"].get("rhat_max", 1.0) < cfg.thresholds.rhat
                             and rec["states"].get("ess_bulk_min", np.inf) > cov.n_ranks + 1)
        records.append(rec)
        (out_dir / f"coverage_{prior}.json").write_text(json.dumps(records))
        if verbose:
            h95 = np.mean(rec["states"]["hits"][str(cov.levels[-1])]) if rec["n_present"] else np.nan
            print(f"[coverage {prior}] rep {r + 1}/{reps}: {rec['n_present']} present, "
                  f"95% hits {h95:.2f}, passed={rec['passed']}, {run.wall_seconds:.0f} s", flush=True)
    return summarize_coverage(records, cov.levels, cov.n_ranks)


def summarize_coverage(records, levels, n_ranks, only_passed=False):
    """Per-level coverage (mean and MC error over replicates) and rank histograms."""
    recs = [r for r in records if r["passed"]] if only_passed else records
    out = {"reps": len(recs), "failed_diagnostics": sum(not r["passed"] for r in records),
           "levels": list(levels)}
    for g in GROUPS:
        cov_mean, cov_err, pooled = [], [], []
        for a in levels:
            per_rep = [np.mean(r[g]["hits"][str(a)]) for r in recs if len(r[g]["hits"][str(a)])]
            cov_mean.append(float(np.mean(per_rep)) if per_rep else np.nan)
            cov_err.append(float(np.std(per_rep, ddof=1) / np.sqrt(len(per_rep))) if len(per_rep) > 1 else np.nan)
            pooled.append(float(np.mean(np.concatenate([r[g]["hits"][str(a)] for r in recs]))) if recs else np.nan)
        ranks = np.concatenate([r[g]["ranks"] for r in recs]) if recs else np.array([])
        hist = np.histogram(ranks, bins=10, range=(-0.5, n_ranks + 0.5))[0]
        out[g] = {"coverage": cov_mean, "mc_error": cov_err, "pooled": pooled,
                  "rank_hist": hist.tolist(), "n_items": int(ranks.size)}
    return out


def load_records(path):
    return json.loads(Path(path).read_text())
