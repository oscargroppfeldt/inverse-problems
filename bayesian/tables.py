"""LaTeX tables (booktabs), in the style of the deterministic tables."""

from pathlib import Path

import numpy as np

from experiments.deterministic_results import _sci as _sci_raw, _tex_escape
from .plots import LABEL


def _sci(v, digits=2):
    return "--" if v is None or not np.isfinite(v) else _sci_raw(float(v), digits)


def _write(path, colspec, header, rows):
    body = "\n".join("  " + " & ".join(r) + r" \\" for r in rows)
    Path(path).write_text(f"\\begin{{tabular}}{{{colspec}}}\n  \\toprule\n  {header} \\\\\n"
                          f"  \\midrule\n{body}\n  \\bottomrule\n\\end{{tabular}}\n")


def table_sampler(path, diags):
    """Remark 4.21 for each posterior: settings, NUTS diagnostics, R-hat/ESS (lecture and
    Stan versions, worst over the quantities of interest / over all components), cost."""
    def row(label, fn):
        return [label] + [fn(d["nuts"], d["worst"]) for d in diags.values()]
    rows = [
        row("Chains / warm-up / draws per chain", lambda n, w: f"{n['chains']} / {n['iter_warmup']} / {n['iter_sampling']}"),
        row("$\\delta$ / max.\\ tree depth / metric", lambda n, w: f"{n['adapt_delta']:g} / {n['max_treedepth']} / {n['metric']}"),
        row("Step size (range over chains)", lambda n, w: f"{_sci(min(n['step_size']))}--{_sci(max(n['step_size']))}"),
        row("Divergences / saturated trees", lambda n, w: f"{n['divergences']} / {100 * n['treedepth_saturation']:.1f}\\%"),
        row("Min.\\ E-BFMI", lambda n, w: f"{min(n['e_bfmi']):.2f}"),
        row("Max.\\ $\\hat R$ (4.19)", lambda n, w: f"{w['rhat_lecture_qoi']:.3f} / {w['rhat_lecture_all']:.3f}"),
        row("Max.\\ rank $\\hat R$ (lecture)", lambda n, w: f"{w['rhat_rank_lecture_qoi']:.3f} / {w['rhat_rank_lecture_all']:.3f}"),
        row("Max.\\ $\\hat R$ (Stan)", lambda n, w: f"{w['rhat_stan_qoi']:.3f} / {w['rhat_stan_all']:.3f}"),
        row("Min.\\ $N_{\\mathrm{eff}}$ (lecture)", lambda n, w: f"{w['ess_lecture_qoi']:.0f} / {w['ess_lecture_all']:.0f}"),
        row("Min.\\ bulk ESS (Stan)", lambda n, w: f"{w['ess_bulk_qoi']:.0f} / {w['ess_bulk_all']:.0f}"),
        row("Min.\\ tail ESS (Stan)", lambda n, w: f"{w['ess_tail_qoi']:.0f} / {w['ess_tail_all']:.0f}"),
        row("Wall-clock time [s]", lambda n, w: f"{n['wall_seconds']:.0f}"),
        row("Gradients, warm-up / sampling", lambda n, w: f"{_sci(n['gradients_warmup'])} / {_sci(n['gradients_sampling'])}"),
        row("Gradients per effective sample", lambda n, w: f"{w['gradients_per_ess']:.0f}"),
    ]
    _write(path, "l" + "c" * len(diags), " & ".join(["Quantity (QoI / all)"] + [LABEL[m] for m in diags]), rows)


def table_metrics(path, rows):
    """rows: (label, point_metrics, bayes_metrics or None)."""
    out = [[label, f"{p['tp']}/{p['n_true']}", str(p["fp"]), _sci(p["rel_err_c"]), _sci(p["rel_err_cluster"]),
            f"{p['within_2']:.2f}", f"{p['median_abs_log10']:.2f}",
            "--" if b is None else f"{b['tp_prob']} / {b['fp_prob']}",
            "--" if b is None else f"{b['interval_contains_truth']:.2f}",
            "--" if b is None else f"{b['median_log10_width']:.2f}"] for label, p, b in rows]
    _write(path, "lccccccccc",
           "Estimate & TP & FP & Rel.\\ error $\\vect{c}$ & Rel.\\ error, merged & Within $\\times2$ "
           "& Median $|\\log_{10}(\\hat c_i/c_i)|$ & TP / FP ($P\\geq0.5$) & 95\\% CI contains truth "
           "& Median $\\log_{10}$ CI width", out)


def table_states(path, order, n_true, problem, c_true, summary, c_map, names=None):
    """Per state for one posterior (rows as in Fig. 3 / Table 5)."""
    sizes = np.bincount(problem.clusters)
    s, rows = summary["c"], []
    for rank, i in enumerate(order, 1):
        rows.append([
            str(rank) if rank <= n_true else f"F{rank - n_true}",
            _tex_escape((names or {}).get(int(i), problem.states[i][0])), _tex_escape(problem.states[i][1]),
            str(sizes[problem.clusters[i]]), _sci(c_true[i]),
            _sci(c_map[i]) if c_map[i] >= 1e10 else "$<10^{10}$",
            f"{_sci(s['mean'][i])} $\\pm$ {_sci(s['sd'][i])}", _sci(s["median"][i]),
            f"[{_sci(s['lower'][i])}, {_sci(s['upper'][i])}]", f"{summary['p_present'][i]:.2f}"])
    _write(path, "rllrcccccc", "\\# & Defect & State & Cluster & $c_{\\mathrm{true}}$ & MAP & Mean $\\pm$ sd "
           "& Median & 95\\% CI & $P(\\text{present})$", rows)


def table_coverage(path, results):
    rows = []
    for model, res in results.items():
        for g, gl in (("states", "present states"), ("clusters", "cluster sums"), ("all", "all states")):
            rows.append([f"{LABEL[model]}, {gl}"]
                        + [f"{m:.2f} $\\pm$ {e:.2f}" if np.isfinite(e) else f"{m:.2f}"
                           for m, e in zip(res[g]["coverage"], res[g]["mc_error"])]
                        + [str(res["reps"]), str(res["failed_diagnostics"])])
    levels = next(iter(results.values()))["levels"]
    _write(path, "l" + "c" * (len(levels) + 2), " & ".join(
        ["Posterior, quantity"] + [f"{int(100 * a)}\\%" for a in levels] + ["Replicates", "Failed diagn."]), rows)
