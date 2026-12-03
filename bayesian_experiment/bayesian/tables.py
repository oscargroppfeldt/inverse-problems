"""LaTeX tables of the Bayesian experiment (booktabs, same style as the deterministic ones)."""

from pathlib import Path

import numpy as np

from experiments.deterministic_results import _sci as _sci_raw, _tex_escape


def _sci(v, digits=2):
    """Scientific LaTeX number; '--' for missing or non-finite values."""
    if v is None or not np.isfinite(v):
        return "--"
    return _sci_raw(float(v), digits)

PRIOR_TEX = {"laplace": "Laplace", "hierarchical": "Hierarchical", "hierarchical_centred": "Hierarchical (centred)"}


def _f(v, fmt="{:.2f}"):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)


def _write(path, colspec, header, rows):
    body = "\n".join("  " + " & ".join(r) + r" \\" for r in rows)
    Path(path).write_text(f"\\begin{{tabular}}{{{colspec}}}\n  \\toprule\n  {header} \\\\\n"
                          f"  \\midrule\n{body}\n  \\bottomrule\n\\end{{tabular}}\n")


def table_sampler(path, reports):
    """Remark 4.21, items 1, 2, 3 and 5, one column per posterior.

    reports[prior] has keys 'nuts' (sampler_report), 'diag' (worst values) and 'cost'.
    """
    priors = list(reports)
    r = {p: reports[p] for p in priors}
    rows = [
        ("Chains / warm-up / draws per chain",
         lambda p: f"{r[p]['nuts']['chains']} / {r[p]['nuts']['warmup_per_chain']} / {r[p]['nuts']['draws_per_chain']}"),
        ("Target acceptance $\\delta$ / max.\\ tree depth",
         lambda p: f"{r[p]['nuts']['adapt_delta']:g} / {r[p]['nuts']['max_treedepth']}"),
        ("Metric / adapted step size (range)",
         lambda p: f"{r[p]['nuts']['metric']} / {_sci(min(r[p]['nuts']['step_size']))}--{_sci(max(r[p]['nuts']['step_size']))}"),
        ("Divergences / saturated trees", lambda p: f"{r[p]['nuts']['divergences']} / {100 * r[p]['nuts']['treedepth_saturation']:.1f}\\%"),
        ("Min.\\ E-BFMI", lambda p: f"{min(r[p]['nuts']['e_bfmi']):.2f}"),
        ("Max.\\ $\\hat R$ (4.19), QoI / all", lambda p: f"{r[p]['diag']['rhat_lecture_qoi']:.3f} / {r[p]['diag']['rhat_lecture_all']:.3f}"),
        ("Max.\\ rank $\\hat R$ (lecture), QoI / all", lambda p: f"{r[p]['diag']['rhat_rank_lecture_qoi']:.3f} / {r[p]['diag']['rhat_rank_lecture_all']:.3f}"),
        ("Max.\\ $\\hat R$ (Stan), QoI / all", lambda p: f"{r[p]['diag']['rhat_stan_qoi']:.3f} / {r[p]['diag']['rhat_stan_all']:.3f}"),
        ("Min.\\ $N_{\\mathrm{eff}}$ (lecture), QoI / all", lambda p: f"{r[p]['diag']['ess_lecture_qoi']:.0f} / {r[p]['diag']['ess_lecture_all']:.0f}"),
        ("Min.\\ bulk ESS (Stan), QoI / all", lambda p: f"{r[p]['diag']['ess_bulk_qoi']:.0f} / {r[p]['diag']['ess_bulk_all']:.0f}"),
        ("Min.\\ tail ESS (Stan), QoI / all", lambda p: f"{r[p]['diag']['ess_tail_qoi']:.0f} / {r[p]['diag']['ess_tail_all']:.0f}"),
        ("Wall-clock time [s]", lambda p: f"{r[p]['nuts']['wall_seconds']:.0f}"),
        ("Gradients, warm-up / sampling", lambda p: f"{_sci(r[p]['nuts']['gradients_warmup'])} / {_sci(r[p]['nuts']['gradients_sampling'])}"),
        ("Gradients per effective sample", lambda p: f"{r[p]['cost']['gradients_per_ess']:.0f}"),
    ]
    _write(path, "l" + "c" * len(priors), " & ".join(["Quantity"] + [PRIOR_TEX[p] for p in priors]),
           [[lab] + [fn(p) for p in priors] for lab, fn in rows])


def table_metrics(path, rows):
    """Point estimates (MAP, posterior mean, posterior median) on the metrics of
    Tables 1 and 2, plus detection by presence probability and fixed-truth
    interval coverage for the posteriors.

    rows: list of (label, point_metrics dict, bayes_metrics dict or None).
    """
    out = []
    for label, pm, bm in rows:
        out.append([
            label, f"{pm['tp']}/{pm['n_true_present']}", str(pm["fp"]),
            _sci(pm["rel_err_c"]), _sci(pm["rel_err_cluster"]), _f(pm["within_2"]),
            _f(pm["median_abs_log10"]),
            "--" if bm is None else f"{bm['tp_prob']} / {bm['fp_prob']}",
            "--" if bm is None else _f(bm["fixed_truth_coverage_states"]),
            "--" if bm is None else _f(bm["median_log10_width_true_states"]),
        ])
    _write(path, "lccccccccc",
           "Estimate & TP & FP & Rel.\\ error $\\vect{c}$ & Rel.\\ error, merged & Within $\\times2$ "
           "& Median $|\\log_{10}(\\hat c_i/c_i)|$ & TP / FP ($P\\geq0.5$) & 95\\% CI covers truth "
           "& Median $\\log_{10}$ CI width", out)


def table_states(path, order, n_true, problem, c_true, summary, c_map, names=None):
    """Per-state posterior summary for one prior (same row order as Fig. 3 / Table 5)."""
    sizes = np.bincount(problem.clusters)
    s = summary["c"]
    rows = []
    for rank, i in enumerate(order, 1):
        label = str(rank) if rank <= n_true else f"F{rank - n_true}"
        name = (names or {}).get(int(i), problem.states[i][0])
        rows.append([
            label, _tex_escape(name), _tex_escape(problem.states[i][1]), str(sizes[problem.clusters[i]]),
            _sci(c_true[i]), _sci(c_map[i]) if c_map[i] >= 1e10 else "$<10^{10}$",
            f"{_sci(s['mean'][i])} $\\pm$ {_sci(s['sd'][i])}", _sci(s["median"][i]),
            f"[{_sci(s['lower'][i])}, {_sci(s['upper'][i])}]", f"{summary['p_present'][i]:.2f}",
        ])
    _write(path, "rllrcccccc",
           "\\# & Defect & State & Cluster & $c_{\\mathrm{true}}$ & MAP & Mean $\\pm$ sd & Median & 95\\% CI & $P(\\text{present})$",
           rows)


def table_coverage(path, results):
    """Empirical coverage (mean $\\pm$ MC error over replicates) per nominal level."""
    rows = []
    for prior, res in results.items():
        for g, gl in (("states", "present states"), ("clusters", "cluster sums"), ("all", "all states")):
            rows.append([f"{PRIOR_TEX[prior]}, {gl}"] +
                        [f"{m:.2f} $\\pm$ {e:.2f}" if np.isfinite(e) else f"{m:.2f}"
                         for m, e in zip(res[g]["coverage"], res[g]["mc_error"])] +
                        [str(res["reps"]), str(res["failed_diagnostics"])])
    levels = next(iter(results.values()))["levels"]
    _write(path, "l" + "c" * (len(levels) + 2),
           " & ".join(["Posterior, quantity"] + [f"{int(100 * a)}\\%" for a in levels] + ["Replicates", "Failed diagn."]),
           rows)
