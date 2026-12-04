"""From posterior draws to reported numbers: summaries, metrics and diagnostics."""

import numpy as np

from .diagnostics import all_diagnostics, autocorrelation, mcse_mean
from .nuts import sampler_report, stan_reported
from .problem import present_mask


def _quantiles(draws, level):
    a = (1 - level) / 2
    lo, med, hi = np.quantile(draws, [a, 0.5, 1 - a], axis=0)
    return {"mean": draws.mean(axis=0), "sd": draws.std(axis=0, ddof=1),
            "median": med, "lower": lo, "upper": hi}


def summarize(run, problem, sigma, level=0.95, share=1e-3, seed=0):
    """Posterior mean, sd, median and equal-tailed intervals of c, of the cluster sums
    and of the spectrum A c (credible and predictive), plus P(state i present | S)."""
    x = run.pooled(run.x)
    c = x / problem.scales
    spec = x @ problem.A_s.T                                    # A c per draw
    noise = sigma * np.random.default_rng(seed).standard_normal(spec.shape)
    out = {"c": _quantiles(c, level),
           "cluster": _quantiles(c @ problem.cluster_matrix(), level),
           "spectrum": _quantiles(spec, level),
           "predictive": _quantiles(spec + noise, level),
           "p_present": present_mask(x, share).mean(axis=0)}   # rule of Table 1, per draw
    out["c"]["mcse_mean"] = mcse_mean(run.x / problem.scales)
    return out


def reported_states(c_true, summaries, problem, share=1e-3, prob=0.5):
    """States shown individually: truly present ones (sorted by c_true), then states
    with P(present | S) >= prob under any prior that are absent in the truth."""
    true = present_mask(problem.to_x(c_true), share)
    p_any = np.max([s["p_present"] for s in summaries.values()], axis=0)
    idx_true = np.flatnonzero(true)[np.argsort(-c_true[true])]
    false = np.flatnonzero((p_any >= prob) & ~true)
    return np.r_[idx_true, false[np.argsort(-p_any[false])]].astype(int), len(idx_true)


def point_metrics(c_hat, c_true, problem, share=1e-3, floor=1e10):
    """Metrics of Tables 1 and 2 for a point estimate."""
    est, true = present_mask(problem.to_x(c_hat), share), present_mask(problem.to_x(c_true), share)
    logerr = np.abs(np.log10(np.maximum(c_hat[true], floor) / c_true[true]))
    M = problem.cluster_matrix()
    return {"tp": int((est & true).sum()), "fp": int((est & ~true).sum()), "n_true": int(true.sum()),
            "rel_err_c": float(np.linalg.norm(c_hat - c_true) / np.linalg.norm(c_true)),
            "rel_err_cluster": float(np.linalg.norm((c_hat - c_true) @ M) / np.linalg.norm(c_true @ M)),
            "within_2": float(np.mean(logerr <= np.log10(2))),
            "median_abs_log10": float(np.median(logerr))}


def bayes_metrics(summary, c_true, problem, share=1e-3, prob=0.5, floor=1e10):
    """Detection by presence probability and whether the intervals contain the truth."""
    true = present_mask(problem.to_x(c_true), share)
    det = summary["p_present"] >= prob
    s = summary["c"]
    inside = (s["lower"] <= c_true) & (c_true <= s["upper"])
    width = np.log10(np.maximum(s["upper"], floor) / np.maximum(s["lower"], floor))
    return {"tp_prob": int((det & true).sum()), "fp_prob": int((det & ~true).sum()),
            "interval_contains_truth": float(inside[true].mean()),
            "median_log10_width": float(np.median(width[true]))}


def diagnose(run, problem, idx, rhat_max=1.01, ess_min=400):
    """Remark 4.21: diagnostics on the quantities of interest (c_i for idx, their cluster
    sums, lp__, log theta_i) and over all components; NUTS diagnostics and cost."""
    c = run.x / problem.scales
    groups = np.unique(problem.clusters[idx])
    qoi = {"c": all_diagnostics(c[:, :, idx]),
           "cluster": all_diagnostics(np.einsum("cdn,ng->cdg", c, problem.cluster_matrix()[:, groups])),
           "lp": all_diagnostics(run.sampler["lp__"][:, :, None])}
    every = {"c": all_diagnostics(c)}
    if run.theta is not None:
        qoi["log_theta"] = all_diagnostics(np.log(run.theta[:, :, idx]))
        every["log_theta"] = all_diagnostics(np.log(run.theta))

    def worst(groups_, key, fn):
        v = np.concatenate([np.ravel(g[key]) for g in groups_.values()])
        return float(fn(v[np.isfinite(v)]))
    out = {f"{k}_{where}": worst(g, k, fn)
           for where, g in (("qoi", qoi), ("all", every))
           for k, fn in (("rhat_lecture", np.max), ("rhat_rank_lecture", np.max), ("ess_lecture", np.min),
                         ("rhat_stan", np.max), ("ess_bulk", np.min), ("ess_tail", np.min))}
    # CmdStan's own numbers over every sampled component, and agreement with ours
    cmd = stan_reported(run.stan_summary, "x", problem.n)
    if np.isfinite(cmd["rhat"]).any():
        out.update(cmdstan_rhat_all=float(np.nanmax(cmd["rhat"])),
                   cmdstan_ess_bulk_all=float(np.nanmin(cmd["ess_bulk"])),
                   cmdstan_ess_tail_all=float(np.nanmin(cmd["ess_tail"])),
                   ours_vs_cmdstan_ess_bulk=float(np.nanmax(np.abs(qoi["c"]["ess_bulk"] / cmd["ess_bulk"][idx] - 1))))
    nuts = sampler_report(run)
    out["gradients_per_ess"] = nuts["gradients_sampling"] / out["ess_bulk_qoi"]
    out["passed"] = bool(out["rhat_stan_qoi"] < rhat_max and min(out["ess_bulk_qoi"], out["ess_tail_qoi"]) > ess_min
                         and nuts["divergences"] == 0)
    return {"worst": out, "nuts": nuts, "qoi": qoi, "every": every, "idx": idx}


def slowest_quantities(run, problem, diag, k=3):
    """Traces and autocorrelations of the k QoIs with the smallest bulk ESS, plus lp__."""
    c = run.x / problem.scales
    idx = diag["idx"]
    cand = [(e, f"$\\log_{{10}} c_{{{r + 1}}}$", np.log10(np.maximum(c[:, :, i], 1e-300)))
            for r, (e, i) in enumerate(zip(diag["qoi"]["c"]["ess_bulk"], idx))]
    if run.theta is not None:
        cand += [(e, f"$\\log\\theta_{{{r + 1}}}$", np.log(run.theta[:, :, i]))
                 for r, (e, i) in enumerate(zip(diag["qoi"]["log_theta"]["ess_bulk"], idx))]
    traces = [(f"{lab}\nESS {e:.0f}", tr) for e, lab, tr in sorted(cand, key=lambda t: t[0])[:k]]
    traces.append(("lp__", run.sampler["lp__"]))
    acfs = [(lab.split("\n")[0], autocorrelation(tr[:, :, None])) for lab, tr in traces]
    return traces, acfs
