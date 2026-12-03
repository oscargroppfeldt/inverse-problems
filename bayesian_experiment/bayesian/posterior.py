"""From posterior draws to reported numbers (means, bands, presence, errors).

Everything here is a Monte Carlo average or quantile over the pooled draws
(notes, Definition 4.1 and (3.4)); diagnostics decide whether to trust them.
"""

import numpy as np

from .diagnostics import all_diagnostics, mcse_mean
from .problem import present_mask


def summarize_draws(draws, level=0.95):
    """Mean, sd, median and equal-tailed interval of pooled draws (D, k)."""
    a = (1 - level) / 2
    lo, med, hi = np.quantile(draws, [a, 0.5, 1 - a], axis=0)
    return {"mean": draws.mean(axis=0), "sd": draws.std(axis=0, ddof=1),
            "median": med, "lower": lo, "upper": hi}


def posterior_summary(run, problem, cfg, sigma, seed=0):
    """Summaries of c (cm^-3), cluster sums, presence probabilities, spectrum bands.

    run.x holds scaled draws x = s * c with shape (chains, draws, n).
    """
    x = run.pooled(run.x)                                  # (D, n)
    c = x / problem.scales
    out = {"c": summarize_draws(c, cfg.level)}
    out["c"]["mcse_mean"] = mcse_mean(run.x / problem.scales)

    # P(state i present | S) with the rule of Table 1, evaluated draw by draw.
    out["p_present"] = present_mask(x, cfg.present_share).mean(axis=0)
    out["expected_n_present"] = float(out["p_present"].sum())

    # Cluster sums: identifiable even where individual near-identical states are not.
    out["cluster"] = summarize_draws(c @ problem.cluster_matrix(), cfg.level)

    # Noise-free spectrum A c (credible band) and posterior predictive S (adds noise).
    spec = x @ problem.A_s.T                               # (D, m), equals A c per draw
    out["spectrum"] = summarize_draws(spec, cfg.level)
    rng = np.random.default_rng(seed)
    out["predictive"] = summarize_draws(spec + sigma * rng.standard_normal(spec.shape), cfg.level)
    return out


def relevant_states(true_present, p_present, extra=None, prob=0.5):
    """Indices reported per state: truly present first, then false detections.

    Truly present states are sorted as in Table 5 (by true concentration,
    done by the caller); states with P(present | S) >= prob that are absent in
    the truth are appended so that false positives are visible.
    """
    idx = list(np.flatnonzero(true_present))
    fp = [i for i in np.flatnonzero(p_present >= prob) if i not in set(idx)]
    if extra is not None:
        fp += [i for i in np.flatnonzero(extra) if i not in set(idx) | set(fp)]
    return np.array(idx, int), np.array(fp, int)


def point_metrics(c_hat, c_true, problem, share=1e-3, floor=1e10):
    """The deterministic metrics of Tables 1 and 2 for a point estimate."""
    x_hat, x_true = problem.to_x(c_hat), problem.to_x(c_true)
    est, true = present_mask(x_hat, share), present_mask(x_true, share)
    T = true
    logerr = np.abs(np.log10(np.maximum(c_hat[T], floor) / c_true[T]))
    M = problem.cluster_matrix()
    return {
        "nnz_present": int(est.sum()),
        "tp": int((est & true).sum()), "fp": int((est & ~true).sum()),
        "n_true_present": int(true.sum()),
        "rel_err_c": float(np.linalg.norm(c_hat - c_true) / np.linalg.norm(c_true)),
        "rel_err_spec": float(np.linalg.norm(problem.A @ (c_hat - c_true)) / np.linalg.norm(problem.A @ c_true)),
        "rel_err_cluster": float(np.linalg.norm((c_hat - c_true) @ M) / np.linalg.norm(c_true @ M)),
        "within_2": float(np.mean(logerr <= np.log10(2))),
        "within_10": float(np.mean(logerr <= 1)),
        "median_abs_log10": float(np.median(logerr)),
        "total_ratio": float(c_hat.sum() / c_true.sum()),
    }


def bayes_metrics(summary, c_true, problem, cfg):
    """Metrics only a posterior has: detection by probability, interval coverage."""
    true = present_mask(problem.to_x(c_true), cfg.present_share)
    det = summary["p_present"] >= cfg.present_prob
    s = summary["c"]
    inside = (s["lower"] <= c_true) & (c_true <= s["upper"])
    width = np.log10(np.maximum(s["upper"], cfg.floor) / np.maximum(s["lower"], cfg.floor))
    M = problem.cluster_matrix()
    ct = c_true @ M
    cl = summary["cluster"]
    true_clusters = np.unique(problem.clusters[true])
    return {
        "detected": int(det.sum()), "tp_prob": int((det & true).sum()),
        "fp_prob": int((det & ~true).sum()),
        "expected_n_present": summary["expected_n_present"],
        "fixed_truth_coverage_states": float(inside[true].mean()),
        "fixed_truth_coverage_clusters": float(((cl["lower"] <= ct) & (ct <= cl["upper"]))[true_clusters].mean()),
        "median_log10_width_true_states": float(np.median(width[true])),
    }


def chainwise_diagnostics(run, problem, idx, include_clusters=True):
    """Lecture and Stan diagnostics for the quantities of interest.

    QoIs: c_i for the states in idx, the cluster sums of their clusters, lp__,
    and (hierarchical) log theta_i for the states in idx. Also the worst values
    over all n concentrations.
    """
    c = run.x / problem.scales                                   # (chains, draws, n)
    res = {"states": idx}
    res["state"] = all_diagnostics(c[:, :, idx])
    res["all_states"] = all_diagnostics(c)
    if include_clusters:
        groups = np.unique(problem.clusters[idx])
        M = problem.cluster_matrix()[:, groups]
        res["clusters"] = groups
        res["cluster"] = all_diagnostics(np.einsum("cdn,ng->cdg", c, M))
    res["lp"] = all_diagnostics(run.sampler["lp__"][:, :, None])
    if run.theta is not None:
        res["log_theta"] = all_diagnostics(np.log(run.theta[:, :, idx]))
    return res
