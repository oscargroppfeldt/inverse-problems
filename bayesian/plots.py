"""Figures. Blue = Laplace posterior, orange = hierarchical posterior, black = truth;
crosses = MAP (x: wl1*, +: IAS). Colours also differ in marker shape; every figure has a legend."""

from pathlib import Path

import numpy as np


def _style():
    """Same rcParams as the deterministic figures."""
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "mathtext.fontset": "cm",
    })
    return plt


def _panel_label(ax, s):
    ax.text(0.01, 0.98, s, transform=ax.transAxes, va="top", ha="left", fontweight="bold")


def _finish(fig, path):
    """Save as PDF (for the report) and PNG (for the notebook), then close."""
    import matplotlib.pyplot as plt
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


def show(*paths):
    """Display saved figures inline in Jupyter (PNG copies)."""
    from IPython.display import Image, display
    for p in paths:
        display(Image(filename=str(Path(p).with_suffix(".png"))))

COLOR = {"laplace": "#257de0", "hierarchical": "#f47230", "hierarchical_centred": "#f47230"}
MARK = {"laplace": "o", "hierarchical": "s", "hierarchical_centred": "s"}
LABEL = {"laplace": "Laplace", "hierarchical": "Hierarchical", "hierarchical_centred": "Hierarchical (centred)"}
MAP_LABEL = {"laplace": "MAP w$\\ell_1^\\star$", "hierarchical": "MAP IAS", "hierarchical_centred": "MAP IAS"}
MAP_MARK = {"laplace": "x", "hierarchical": "+", "hierarchical_centred": "+"}


def fig_spectrum_band(path, E, S, clean, summaries, sigma):
    """(a) data, truth and posterior mean of A c with 95 % credible bands;
    (b) the same relative to the truth in units of sigma, with the posterior
    predictive band of the data."""
    plt = _style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.4), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1.4]})
    ax1.plot(E, S, ".", color="#9c9c9c", ms=2.5, label="Noisy data $\\mathbf{S}$", zorder=1)
    ax1.plot(E, clean, color="black", lw=1.4, label="Truth $\\mathbf{A}\\mathbf{c}_{\\mathrm{true}}$", zorder=2)
    for k, (prior, s) in enumerate(summaries.items()):
        sp = s["spectrum"]
        ax1.fill_between(E, sp["lower"], sp["upper"], color=COLOR[prior], alpha=0.25, lw=0)
        ax1.plot(E, sp["mean"], color=COLOR[prior], lw=1.0, ls="-" if k == 0 else "--",
                 label=f"{LABEL[prior]}: mean, 95 % band")
        ax2.fill_between(E, (sp["lower"] - clean) / sigma, (sp["upper"] - clean) / sigma,
                         color=COLOR[prior], alpha=0.3, lw=0, label=f"{LABEL[prior]} 95 % credible band")
        ax2.plot(E, (sp["mean"] - clean) / sigma, color=COLOR[prior], lw=0.9, ls="-" if k == 0 else "--")
        pr = s["predictive"]
        ax2.plot(E, (pr["lower"] - clean) / sigma, color=COLOR[prior], lw=0.6, ls=":")
        ax2.plot(E, (pr["upper"] - clean) / sigma, color=COLOR[prior], lw=0.6, ls=":",
                 label=f"{LABEL[prior]} 95 % predictive band")
    ax2.plot(E, (S - clean) / sigma, ".", color="#9c9c9c", ms=2, zorder=0, label="$(\\mathbf{S}-\\mathbf{A}\\mathbf{c}_{\\mathrm{true}})/\\sigma$")
    ax1.set_ylabel("$\\alpha$ (cm$^{-1}$)")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax2.set_ylabel("Deviation from truth $/\\sigma$")
    ax2.set_xlabel("Photon energy (eV)")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=6)
    _panel_label(ax1, "(a)")
    _panel_label(ax2, "(b)")
    _finish(fig, path)


def _interval_panel(ax, xpos, truth, summaries, maps, key, floor, width=0.36):
    """Credible intervals (bars), medians (filled), means (open), MAP (x), truth (black dash)."""
    n_p = len(summaries)
    for j, (prior, s) in enumerate(summaries.items()):
        off = (j - (n_p - 1) / 2) * width
        q = s[key]
        lo, hi = np.maximum(q["lower"], floor), np.maximum(q["upper"], floor)
        ax.vlines(xpos + off, lo, hi, color=COLOR[prior], lw=1.6, alpha=0.8)
        ax.scatter(xpos + off, np.maximum(q["median"], floor), s=14, marker=MARK[prior],
                   color=COLOR[prior], edgecolor="white", lw=0.3, zorder=3,
                   label=f"{LABEL[prior]}: median, 95 % CI")
        ax.scatter(xpos + off, np.maximum(q["mean"], floor), s=14, marker=MARK[prior],
                   facecolor="none", edgecolor=COLOR[prior], lw=0.7, zorder=3,
                   label=f"{LABEL[prior]}: mean")
        if maps is not None and prior in maps:
            ax.scatter(xpos + off, np.maximum(maps[prior], floor), s=16, marker=MAP_MARK[prior],
                       color="black", lw=0.7, zorder=4, label=MAP_LABEL[prior])
    ax.scatter(xpos, np.maximum(truth, floor), s=60, marker="_", color="black", lw=1.4,
               zorder=5, label="Truth")
    ax.set_yscale("log")
    lows = [np.maximum(s[key]["lower"], floor).min() for s in summaries.values()]
    ax.set_ylim(bottom=max(floor, min(lows + [np.maximum(truth, floor).min()])) / 3)


def fig_state_intervals(path, order, n_true, c_true, summaries, maps, floor=1e10, prob=0.5):
    """Per state: posterior intervals with mean, median, MAP and truth (top),
    and presence probabilities (bottom). States: the truly present ones sorted
    by true concentration, then states detected (P >= prob) but absent in the
    truth, after a vertical line."""
    plt = _style()
    k = len(order)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(6.6, 0.24 * k), 4.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2.4, 1]})
    xpos = np.arange(k)
    sub = {p: {"c": {q: v[order] for q, v in s["c"].items()}} for p, s in summaries.items()}
    sub_maps = {p: m[order] for p, m in maps.items()} if maps else None
    _interval_panel(ax1, xpos, c_true[order], sub, sub_maps, "c", floor)
    ax1.set_ylabel("$c_i$ (cm$^{-3}$)")
    n_p = len(summaries)
    for j, (prior, s) in enumerate(summaries.items()):
        off = (j - (n_p - 1) / 2) * 0.36
        ax2.bar(xpos + off, s["p_present"][order], width=0.34, color=COLOR[prior],
                label=LABEL[prior], edgecolor="white", lw=0.3)
    ax2.axhline(prob, color="black", lw=0.6, ls="--")
    ax2.set_ylim(0, 1.02)
    ax2.set_ylabel("P(present $\\mid\\mathbf{S}$)")
    for ax in (ax1, ax2):
        if k > n_true:
            ax.axvline(n_true - 0.5, color="#7a7a7a", lw=0.8)
        ax.grid(axis="x", visible=False)
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([str(i + 1) if i < n_true else f"F{i - n_true + 1}" for i in range(k)], fontsize=6)
    ax2.set_xlabel("True defect state, sorted by $c_{\\mathrm{true}}$ (rank); F = detected but absent in truth")
    h, l = ax1.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax1.legend(seen.values(), seen.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.28),
               ncol=3, frameon=False, fontsize=6)
    _panel_label(ax1, "(a)")
    _panel_label(ax2, "(b)")
    _finish(fig, path)


def fig_cluster_intervals(path, problem, order, c_true, summaries, floor=1e10):
    """Posterior of the sums over clusters of near-identical spectra that contain a
    reported state, sorted by the true sum."""
    true_sums = c_true @ problem.cluster_matrix()
    groups = np.unique(problem.clusters[order])
    groups = groups[np.argsort(-true_sums[groups])]
    sizes = np.bincount(problem.clusters)
    plt = _style()
    k = len(groups)
    fig, ax = plt.subplots(figsize=(max(5.0, 0.3 * k), 2.6))
    xpos = np.arange(k)
    sub = {p: {"cluster": {q: v[groups] for q, v in s["cluster"].items()}} for p, s in summaries.items()}
    _interval_panel(ax, xpos, true_sums[groups], sub, None, "cluster", floor)
    ax.set_xticks(xpos)
    ax.set_xticklabels([f"{i + 1}\n({sizes[g]})" for i, g in enumerate(groups)], fontsize=6)
    ax.set_xlabel("Cluster, sorted by true summed concentration (number of states)")
    ax.set_ylabel("$\\sum_{i\\in g} c_i$ (cm$^{-3}$)")
    ax.grid(axis="x", visible=False)
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(seen.values(), seen.keys(), loc="lower left", ncol=2, frameon=False, fontsize=6)
    _finish(fig, path)


def fig_histograms(path, panels, pair, floor=1e10):
    """Marginal posteriors of selected quantities (log10 scale) and one pairwise scatter.

    panels: list of (title, {prior: draws}, truth, {prior: map or None});
    pair:   (title_i, title_j, {prior: (draws_i, draws_j)}, (truth_i, truth_j)).
    """
    plt = _style()
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(2.0 * (len(panels) + 1), 2.1))
    for ax, (title, draws, truth, maps) in zip(axes, panels):
        all_d = np.concatenate([np.log10(np.maximum(d, floor)) for d in draws.values()])
        bins = np.linspace(all_d.min(), all_d.max() + 1e-9, 40)
        for prior, d in draws.items():
            ax.hist(np.log10(np.maximum(d, floor)), bins=bins, density=True, histtype="stepfilled",
                    alpha=0.35, color=COLOR[prior], label=LABEL[prior])
            if maps and maps.get(prior) is not None:
                ax.axvline(np.log10(max(maps[prior], floor)), color=COLOR[prior], lw=0.9, ls="--")
        ax.axvline(np.log10(max(truth, floor)), color="black", lw=1.2, label="Truth")
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("$\\log_{10} c$ (cm$^{-3}$)")
        ax.set_yticks([])
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    ti, tj, draws, truth = pair
    ax = axes[-1]
    for prior, (di, dj) in draws.items():
        sel = np.linspace(0, len(di) - 1, min(len(di), 1500)).astype(int)
        ax.scatter(di[sel], dj[sel], s=2, alpha=0.3, color=COLOR[prior], marker=MARK[prior], lw=0)
    ax.scatter([truth[0]], [truth[1]], marker="+", s=60, color="black", zorder=5)
    ax.set_xlabel(f"{ti} (cm$^{{-3}}$)")
    ax.set_ylabel(f"{tj} (cm$^{{-3}}$)")
    ax.set_title("Joint posterior of a near-identical pair", fontsize=7)
    fig.tight_layout()
    _finish(fig, path)


def fig_diagnostics(path, traces, acfs, rhat_all, threshold=1.01):
    """Fig. 4.18-style diagnostics for one posterior.

    traces: list of (label, (chains, draws) array) for the slowest quantities;
    acfs:   list of (label, autocorrelation array);
    rhat_all: dict label -> R-hat values over all components.
    """
    plt = _style()
    fig = plt.figure(figsize=(7.0, 1.2 * max(2, len(traces))))
    gs = fig.add_gridspec(len(traces), 3, width_ratios=[2.2, 1, 1])
    for r, (label, tr) in enumerate(traces):
        ax = fig.add_subplot(gs[r, 0])
        for ch in range(tr.shape[0]):
            ax.plot(tr[ch], lw=0.4, alpha=0.8)
        ax.set_ylabel(label, fontsize=6)
        if r == len(traces) - 1:
            ax.set_xlabel("Iteration (after warm-up)")
        if r == 0:
            _panel_label(ax, "(a)")
    ax = fig.add_subplot(gs[:, 1])
    for label, rho in acfs:
        ax.plot(np.arange(rho.size), rho, lw=1.0, label=label)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Lag")
    ax.set_ylabel("Autocorrelation")
    ax.legend(frameon=False, fontsize=5)
    _panel_label(ax, "(b)")
    ax = fig.add_subplot(gs[:, 2])
    for label, v in rhat_all.items():
        v = np.asarray(v)[np.isfinite(v)]
        ax.plot(np.sort(v), np.linspace(0, 1, v.size), lw=1.0, label=label)
    ax.axvline(threshold, color="black", lw=0.6, ls="--")
    ax.set_xlabel("$\\hat R$")
    ax.set_ylabel("Fraction of components $\\leq$")
    ax.legend(frameon=False, fontsize=5)
    _panel_label(ax, "(c)")
    fig.tight_layout()
    _finish(fig, path)


def fig_diagnostics_auto(path, run, problem, diag, threshold=1.01):
    """fig_diagnostics for the slowest quantities of interest of one posterior."""
    from .posterior import slowest_quantities
    traces, acfs = slowest_quantities(run, problem, diag)
    curves = {"rank $\\hat R$ (lecture), all $c_i$": diag["every"]["c"]["rhat_rank_lecture"],
              "$\\hat R$ (Stan), all $c_i$": diag["every"]["c"]["rhat_stan"]}
    fig_diagnostics(path, traces, acfs, curves, threshold)


def fig_ias(path, J, c_ias, c_true, floor=1e10):
    """IAS convergence (a) and MAP estimate versus truth (b)."""
    plt = _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.4, 2.2))
    ax1.semilogy(np.arange(1, J.size + 1), np.maximum(J - J.min(), 1e-12) / abs(J.min()), color=COLOR["hierarchical"])
    ax1.set_xlabel("IAS iteration")
    ax1.set_ylabel("$(J_k - J_{\\min})/|J_{\\min}|$")
    _panel_label(ax1, "(a)")
    pos = c_ias > 0
    hi = 10 ** np.ceil(np.log10(max(c_true.max(), c_ias.max())) + 0.5)
    ax2.plot([floor, hi], [floor, hi], color="black", lw=0.6)
    ax2.scatter(np.maximum(c_true[pos], floor), np.maximum(c_ias[pos], floor), s=8,
                color=COLOR["hierarchical"], marker=MARK["hierarchical"], edgecolor="white", lw=0.3)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(floor / 3, hi)
    ax2.set_ylim(floor / 3, hi)
    ax2.set_xlabel("$c_{\\mathrm{true}}$ (cm$^{-3}$)")
    ax2.set_ylabel("$\\hat c_{\\mathrm{IAS}}$ (cm$^{-3}$)")
    _panel_label(ax2, "(b)")
    fig.tight_layout()
    _finish(fig, path)


GROUP_LABEL = {"states": "Present states", "clusters": "Cluster sums", "all": "All states"}


def fig_coverage(path, results, n_ranks):
    """(a) empirical versus nominal coverage (mean +- MC error over replicates);
    (b) rank histograms of the truth among posterior draws (uniform if calibrated).
    One row per posterior."""
    plt = _style()
    priors = list(results)
    fig, axes = plt.subplots(len(priors), 2, figsize=(6.0, 2.3 * len(priors)), squeeze=False)
    styles = {"states": "-", "clusters": "--", "all": ":"}
    for row, prior in enumerate(priors):
        res = results[prior]
        ax = axes[row, 0]
        lv = np.array(res["levels"])
        ax.plot([0, 1], [0, 1], color="black", lw=0.6)
        for g in ("states", "clusters", "all"):
            ax.errorbar(lv, res[g]["coverage"], yerr=res[g]["mc_error"], color=COLOR[prior],
                        ls=styles[g], marker=MARK[prior], ms=3, lw=1.0, capsize=2, label=GROUP_LABEL[g])
        ax.set_xlim(0.4, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel("Nominal level")
        ax.set_ylabel("Empirical coverage")
        ax.set_title(f"{LABEL[prior]} ({res['reps']} replicates)", fontsize=7)
        ax.legend(frameon=False, fontsize=6, loc="lower right")
        _panel_label(ax, f"(a{row + 1})")
        ax = axes[row, 1]
        for g, alpha in (("states", 0.6), ("clusters", 0.35)):
            h = np.array(res[g]["rank_hist"], float)
            if h.sum() == 0:
                continue
            frac = h / h.sum()
            ax.step(np.arange(11) / 10, np.r_[frac, frac[-1]], where="post", color=COLOR[prior],
                    ls=styles[g], lw=1.1, label=GROUP_LABEL[g], alpha=1.0 if g == "states" else 0.8)
        n = max(res["states"]["n_items"], 1)
        band = 2.58 * np.sqrt(0.1 * 0.9 / n)          # 99 % band of a uniform histogram bin
        ax.axhspan(0.1 - band, 0.1 + band, color="#9c9c9c", alpha=0.25, lw=0)
        ax.axhline(0.1, color="black", lw=0.6)
        ax.set_xlabel(f"Rank of truth / {n_ranks + 1}")
        ax.set_ylabel("Fraction")
        ax.legend(frameon=False, fontsize=6)
        _panel_label(ax, f"(b{row + 1})")
    fig.tight_layout()
    _finish(fig, path)


def fig_histograms_auto(path, runs, problem, summaries, maps, c_true, order, n_true, floor=1e10):
    """Picks the panels of fig_histograms: the best and worst determined present state
    (95 % interval width under the first prior), the worst one's cluster sum, and the
    joint posterior of the worst state and its most anti-correlated cluster partner."""
    idx_true = order[:n_true]
    first = next(iter(summaries))
    s = summaries[first]["c"]
    width = np.log10(np.maximum(s["upper"], floor) / np.maximum(s["lower"], floor))
    sizes = np.bincount(problem.clusters)
    best = idx_true[np.argmin(width[idx_true])]
    multi = [i for i in idx_true if sizes[problem.clusters[i]] > 1] or list(idx_true)
    worst = multi[int(np.argmax(width[multi]))]
    draws = {m: run.pooled(run.x) / problem.scales for m, run in runs.items()}
    d0 = draws[first]
    members = [j for j in np.flatnonzero(problem.clusters == problem.clusters[worst]) if j != worst]
    if members:
        corr = np.nan_to_num([np.corrcoef(d0[:, worst], d0[:, j])[0, 1] for j in members], nan=np.inf)
        partner = members[int(np.argmin(corr))]
    else:                                                     # no partner: most anti-correlated pair
        corr = np.nan_to_num(np.corrcoef(d0[:, idx_true].T), nan=np.inf)
        np.fill_diagonal(corr, np.inf)
        a, b = np.unravel_index(np.argmin(corr), corr.shape)
        worst, partner = idx_true[a], idx_true[b]
    rank = {int(i): r + 1 for r, i in enumerate(order)}
    M = problem.cluster_matrix()[:, problem.clusters[worst]]
    panels = [
        (f"State {rank[best]} (best determined)", {m: d[:, best] for m, d in draws.items()},
         c_true[best], {m: maps[m][best] for m in draws}),
        (f"State {rank[worst]} (worst determined)", {m: d[:, worst] for m, d in draws.items()},
         c_true[worst], {m: maps[m][worst] for m in draws}),
        (f"Cluster sum of state {rank[worst]} ({int(M.sum())} states)", {m: d @ M for m, d in draws.items()},
         c_true @ M, {m: maps[m] @ M for m in draws}),
    ]
    pair = (f"$c_{{{rank.get(int(worst), worst)}}}$", f"$c_{{{rank.get(int(partner), partner)}}}$",
            {m: (d[:, worst], d[:, partner]) for m, d in draws.items()}, (c_true[worst], c_true[partner]))
    fig_histograms(path, panels, pair, floor)
