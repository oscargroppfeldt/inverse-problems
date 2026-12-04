"""Coverage test / simulation-based calibration (notes, Section 4.6).

Per replicate: c* ~ prior, S = A c* + e, sample the posterior of the same model,
record whether each central interval contains c* and the rank of c* among thinned
draws. (c*, S) is a draw from the joint, so c* | S is a posterior draw: coverage is
nominal and ranks are uniform for a correct sampler, without the evidence pi(S).
Checked: truly present states, their cluster sums, all states (reported separately).
The Monte Carlo error is taken across replicates, which are independent.
"""

import json
from pathlib import Path

import numpy as np

from deterministic.solver import solver_FISTA_nn
from .diagnostics import ess_bulk, rhat_stan
from .ias import ias_map
from .nuts import run_nuts, sampler_report
from .priors import sample_halfnormal, sample_invgamma
from .problem import present_mask


def draw_truth(problem, model, gamma, beta, vartheta, rng):
    if model == "laplace":
        return rng.exponential(gamma / problem.weights)
    theta = sample_invgamma(beta, np.broadcast_to(vartheta, (problem.n,)), problem.n, rng)
    return sample_halfnormal(theta, rng=rng)


def _hits_and_ranks(draws, truth, levels, n_ranks):
    hits = {}
    for a in levels:
        lo, hi = np.quantile(draws, [(1 - a) / 2, (1 + a) / 2], axis=0)
        hits[str(a)] = ((lo <= truth) & (truth <= hi)).tolist()
    thin = draws[np.linspace(0, len(draws) - 1, n_ranks).astype(int)]
    return hits, (thin < truth).sum(axis=0).tolist()


def run_coverage(problem, model, path, sigma, gamma, beta=1.0, vartheta=None, reps=100, levels=(0.5, 0.8, 0.9, 0.95),
                 n_ranks=99, share=1e-3, seed=7, rhat_max=1.01, verbose=True, **nuts_kwargs):
    """Coverage loop for one model; records saved to `path` after every replicate.
    Rerunning continues at the first missing replicate (replicate r always gets seed child r)."""
    path = Path(path)
    records = [r for r in json.loads(path.read_text()) if r["rep"] < reps] if path.exists() else []
    done = {r["rep"] for r in records}
    M = problem.cluster_matrix()
    children = np.random.SeedSequence([seed, 0 if model == "laplace" else 1]).spawn(reps)
    for r, child in enumerate(children):
        if r in done:
            continue
        rng_truth, rng_noise, rng_seed = (np.random.default_rng(s) for s in child.spawn(3))
        c_true = draw_truth(problem, model, gamma, beta, vartheta, rng_truth)
        S = problem.A @ c_true + sigma * rng_noise.standard_normal(problem.m)
        if model == "laplace":                                   # starting point: the MAP
            x_map = solver_FISTA_nn(problem.A_s, S, sigma**2 / gamma, problem.w_s, max_iter=20000).ravel()
            theta_map = None
        else:
            m = ias_map(problem, S, sigma, gamma, beta, vartheta)
            x_map, theta_map = m["x"], m["theta"]
        run = run_nuts(problem, model, S, sigma, gamma, beta, vartheta, x_map, theta_map, summary=False,
                       seed=int(rng_seed.integers(2**31 - 1)), **nuts_kwargs)
        c = run.x / problem.scales
        T = present_mask(problem.to_x(c_true), share)
        G = M[:, np.unique(problem.clusters[T])]
        rec = {"rep": r, "n_present": int(T.sum()), "nuts": sampler_report(run)}
        for name, chains, truth in (("states", c[:, :, T], c_true[T]),
                                    ("clusters", np.einsum("cdn,ng->cdg", c, G), c_true @ G),
                                    ("all", c, c_true)):
            hits, ranks = _hits_and_ranks(run.pooled(chains), truth, levels, n_ranks)
            rec[name] = {"hits": hits, "ranks": ranks}
        rhat = float(np.nanmax(rhat_stan(c[:, :, T]))) if T.any() else 1.0
        ess = float(np.nanmin(ess_bulk(c[:, :, T]))) if T.any() else np.inf
        rec["passed"] = bool(rec["nuts"]["divergences"] == 0 and rhat < rhat_max and ess > n_ranks + 1)
        records.append(rec)
        tmp = path.with_suffix(".tmp")                           # atomic checkpoint
        tmp.write_text(json.dumps(records))
        tmp.replace(path)
        if verbose:
            print(f"[{model}] replicate {r + 1}/{reps}: passed={rec['passed']}, "
                  f"{run.wall_seconds:.0f} s", flush=True)
    return summarize_coverage(sorted(records, key=lambda r: r["rep"]), levels, n_ranks)


def summarize_coverage(records, levels, n_ranks, only_passed=False):
    """Coverage per level (mean and MC error over replicates) and rank histograms (10 bins)."""
    recs = [r for r in records if r["passed"] or not only_passed]
    out = {"reps": len(recs), "failed_diagnostics": sum(not r["passed"] for r in records),
           "levels": list(levels)}
    for g in ("states", "clusters", "all"):
        per_rep = [[np.mean(r[g]["hits"][str(a)]) for r in recs if r[g]["hits"][str(a)]] for a in levels]
        ranks = np.concatenate([r[g]["ranks"] for r in recs]) if recs else np.array([])
        out[g] = {"coverage": [float(np.mean(p)) if p else np.nan for p in per_rep],
                  "mc_error": [float(np.std(p, ddof=1) / np.sqrt(len(p))) if len(p) > 1 else np.nan
                               for p in per_rep],
                  "rank_hist": np.histogram(ranks, bins=10, range=(-0.5, n_ranks + 0.5))[0].tolist(),
                  "n_items": int(ranks.size)}
    return out
