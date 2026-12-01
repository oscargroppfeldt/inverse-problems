"""Deterministic results for the report: figures, tables and raw numbers.

Run from the project root (needs httk on PYTHONPATH, NumPy, SciPy, Matplotlib):

    PYTHONPATH=$HOME/httk/src:. python -m experiments.deterministic_results --part reference
    OMP_NUM_THREADS=1 PYTHONPATH=$HOME/httk/src:. \
        python -m experiments.deterministic_results --part sweep --workers 16

Add --replot to recompute metrics, figures and tables from the saved solutions.

Synthetic data come from experiments.create_dummy_spectra.generate_spectrum
(nonnegative weighted-Laplace prior, gamma = 1e18 cm^-3) on the energy grid of
GRID_CSV. Methods compared (all on unit-norm columns, mapped back to cm^-3):

  LS      minimum-norm unconstrained least squares (numpy lstsq)
  NNLS    nonnegative least squares, lambda = 0 (scipy nnls)
  L1      min 0.5||Ac-S||^2 + lambda * 1^T c,  c >= 0, lambda by discrepancy
  wL1     min 0.5||Ac-S||^2 + lambda * w^T c,  c >= 0, lambda by discrepancy
  wL1*    wL1 at the generating lambda = sigma^2 / gamma (oracle MAP)

L1/wL1 are solved with deterministic.solver.solver_FISTA_nn. The discrepancy
principle picks the largest lambda on a log grid (refined by bisection) with
chi^2 = ||Ac-S||^2 / sigma^2 <= TAU^2 m, using the known sigma.

Outputs go to results/deterministic/ (figures as PDF, tables as LaTeX, numbers
as JSON, fitted concentrations as NPZ). Existing files there are overwritten;
nothing else is touched.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from bayesian.models import scale_columns
from deterministic.solve import load_experiment, load_forward_model
from deterministic.solver import solver_FISTA_nn
from experiments.create_dummy_spectra import generate_spectrum, save_spectrum

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = Path(os.environ.get("DET_OUT_DIR", PROJECT_DIR / "results" / "deterministic"))
GRID_CSV = PROJECT_DIR / "results" / "dummy_spectra_truth.csv"  # only its energy grid is used

GAMMA = 1e18             # cm^-3, prior scale used to generate the truth
REF_SIGMA = 0.1          # cm^-1, reference noise level
REF_SEED = 42
SWEEP_SIGMAS = [0.01, 0.1, 0.5, 2.0, 5.0]
SWEEP_SEEDS = list(range(1, 11))
SIGNIFICANT = 1e-3       # a state is "present" if it carries >= 0.1 % of the spectrum
FLOOR = 1e10             # cm^-3; estimates below this count as "not found" in log-ratio metrics
CLUSTER_COS = 0.999      # columns with cosine similarity above this are merged into one cluster
TAU = 1.1                # discrepancy safety factor: accept ||r|| <= TAU * sqrt(m) * sigma
MAX_ITER = int(os.environ.get("DET_MAX_ITER", 20000))  # override only for smoke tests
TOL = 1e-8

METHODS = ["LS", "NNLS", "L1", "wL1", "wL1*"]
LABELS = {
    "LS": "Least squares",
    "NNLS": "NNLS ($\\lambda=0$)",
    "L1": "$\\ell_1$, DP",
    "wL1": "Weighted $\\ell_1$, DP",
    "wL1*": "Weighted $\\ell_1$, $\\lambda=\\sigma^2/\\gamma$",
}

_PROBLEM = {}


# ---------------------------------------------------------------- problem ----

def _init_problem():
    if not _PROBLEM:
        E = load_experiment(GRID_CSV)[0]
        A, constants, weights = load_forward_model(E)
        A_s, w_s, scales = scale_columns(A, weights)
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        n_clusters, clusters = connected_components(csr_matrix(A_s.T @ A_s > CLUSTER_COS), directed=False)
        _PROBLEM.update(E=E, A=A, constants=constants, weights=weights,
                        A_s=A_s, w_s=w_s, w_s_unweighted=1.0 / scales,
                        scales=scales, lipschitz=np.linalg.norm(A_s, 2) ** 2,
                        clusters=clusters, n_clusters=n_clusters)
    return _PROBLEM


def present(A, c):
    """Boolean mask of states carrying >= SIGNIFICANT of the total |contribution|."""
    contrib = np.linalg.norm(A, axis=0) * np.abs(c)
    total = contrib.sum()
    return contrib >= SIGNIFICANT * total if total > 0 else np.zeros(c.size, bool)


def metrics(c_hat, c_true, b, sigma, A, seconds, lam=None, extra=None):
    true_set = present(A, c_true)
    est_set = present(A, c_hat)
    r = A @ c_hat - b
    out = {
        "lambda": lam,
        "chi2_per_m": float(r @ r / sigma**2 / b.size),
        "nnz": int(np.count_nonzero(c_hat > 0)),
        "n_negative": int(np.count_nonzero(c_hat < 0)),
        "n_true_present": int(true_set.sum()),
        "tp": int(np.count_nonzero(est_set & true_set)),
        "fp": int(np.count_nonzero(est_set & ~true_set)),
        "rel_err_c": float(np.linalg.norm(c_hat - c_true) / np.linalg.norm(c_true)),
        "rel_err_spec": float(np.linalg.norm(A @ (c_hat - c_true)) / np.linalg.norm(A @ c_true)),
        "seconds": seconds,
    }
    out.update(closeness(c_hat, c_true, true_set))
    out.update(extra or {})
    return out


def closeness(c_hat, c_true, true_set):
    """Per-state agreement on the truly present states, plus cluster-merged error."""
    T = true_set
    logerr = np.abs(np.log10(np.maximum(c_hat[T], FLOOR) / c_true[T]))
    labels = _PROBLEM["clusters"]
    k = _PROBLEM["n_clusters"]
    sum_hat = np.bincount(labels, c_hat, minlength=k)
    sum_true = np.bincount(labels, c_true, minlength=k)
    return {
        "within_2": float(np.mean(logerr <= np.log10(2.0))),
        "within_10": float(np.mean(logerr <= 1.0)),
        "median_abs_log10": float(np.median(logerr)),
        "rel_err_c_support": float(np.linalg.norm(c_hat[T] - c_true[T]) / np.linalg.norm(c_true[T])),
        "rel_err_cluster": float(np.linalg.norm(sum_hat - sum_true) / np.linalg.norm(sum_true)),
        "total_ratio": float(c_hat.sum() / c_true.sum()),
    }


def kkt_residual(x, A_s, b, lam, w_s, lipschitz):
    grad = A_s.T @ (A_s @ x - b) + lam * w_s
    return float(np.linalg.norm(x - np.maximum(0, x - grad / lipschitz)) / max(1.0, np.linalg.norm(x)))


def solve_l1(lam, b, w_s):
    P = _PROBLEM
    t = time.perf_counter()
    x = solver_FISTA_nn(P["A_s"], b, lam, w_s, max_iter=MAX_ITER, tol=TOL).ravel()
    sec = time.perf_counter() - t
    r = P["A_s"] @ x - b
    return x, float(r @ r), sec


def lambda_max(b, w_s):
    return float(np.max(np.maximum(_PROBLEM["A_s"].T @ b, 0) / w_s))


def discrepancy(b, sigma, w_s, grid_decades=12, per_decade=2, bisect=10, path=False):
    """Largest lambda with chi^2 <= TAU^2 m (known sigma). Optionally return the grid path."""
    m = TAU**2 * b.size
    lmax = lambda_max(b, w_s)
    grid = lmax * np.logspace(0, -grid_decades, grid_decades * per_decade + 1)
    seconds, history = 0.0, []
    for lam in grid:
        x, rss, sec = solve_l1(lam, b, w_s)
        seconds += sec
        history.append((lam, x, rss))
        if rss / sigma**2 <= m and not path:
            break
    ok = [h for h in history if h[2] / sigma**2 <= m]
    reached = bool(ok)
    lo = max(ok, key=lambda h: h[0]) if reached else None
    above = [h for h in history if reached and h[0] > lo[0] and h[2] / sigma**2 > m]
    if above:
        # bisect in log(lambda) between the crossing grid points
        a, z = np.log(lo[0]), np.log(min(above, key=lambda h: h[0])[0])
        for _ in range(bisect):
            mid = np.exp(0.5 * (a + z))
            x, rss, sec = solve_l1(mid, b, w_s)
            seconds += sec
            if rss / sigma**2 <= m:
                lo, a = (mid, x, rss), np.log(mid)
            else:
                z = np.log(mid)
    if not reached:  # noise level not attainable on the grid: closest fit
        lo = min(history, key=lambda h: h[2])
    return lo[0], lo[1], seconds, reached, lmax, history


def run_methods(b, c_true, sigma, keep_path=False):
    P = _init_problem()
    A, A_s, scales = P["A"], P["A_s"], P["scales"]
    res, paths, sols = {}, {}, {}

    t = time.perf_counter()
    x = np.linalg.lstsq(A_s, b, rcond=None)[0]
    sec = time.perf_counter() - t
    sols["LS"] = x / scales
    res["LS"] = metrics(sols["LS"], c_true, b, sigma, A, sec)

    t = time.perf_counter()
    x = nnls(A_s, b, maxiter=50 * A_s.shape[1])[0]
    sec = time.perf_counter() - t
    sols["NNLS"] = x / scales
    res["NNLS"] = metrics(sols["NNLS"], c_true, b, sigma, A, sec, lam=0.0)

    for name, w_s in (("L1", P["w_s_unweighted"]), ("wL1", P["w_s"])):
        lam, x, sec, reached, lmax, hist = discrepancy(b, sigma, w_s, path=keep_path)
        sols[name] = x / scales
        res[name] = metrics(sols[name], c_true, b, sigma, A, sec, lam=lam, extra={
            "dp_reached": reached, "lambda_max": lmax,
            "kkt": kkt_residual(x, A_s, b, lam, w_s, P["lipschitz"])})
        if keep_path:
            paths[name] = [dict(metrics(h[1] / scales, c_true, b, sigma, A, None, lam=h[0]),
                                lambda_over_max=h[0] / lmax) for h in hist]

    lam = sigma**2 / GAMMA
    x, _, sec = solve_l1(lam, b, P["w_s"])
    sols["wL1*"] = x / scales
    res["wL1*"] = metrics(sols["wL1*"], c_true, b, sigma, A, sec, lam=lam, extra={
        "kkt": kkt_residual(x, A_s, b, lam, P["w_s"], P["lipschitz"])})
    return res, sols, paths


def sweep_task(args):
    sigma, seed = args
    P = _init_problem()
    _, noisy, comp = generate_spectrum(P["A"], P["constants"], P["weights"], GAMMA, sigma=sigma, seed=seed)
    c_true = np.array([c["concentration"] for c in comp])
    res, sols, _ = run_methods(noisy, c_true, sigma)
    return {"sigma": sigma, "seed": seed, "results": res}, c_true, sols


# ---------------------------------------------------------------- figures ----

COLORS = {"NNLS": "#257de0", "L1": "#f47230", "wL1": "#00b894", "wL1*": "#b07c00", "LS": "#7a7a7a"}
MARKERS = {"NNLS": "o", "L1": "s", "wL1": "D", "wL1*": "^", "LS": "x"}
STYLES = {"NNLS": "-", "L1": "--", "wL1": "-", "wL1*": ":", "LS": "-."}


def _style():
    import matplotlib
    matplotlib.use("Agg")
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


def fig_fit(path, E, clean, noisy, sigma, sols, A):
    plt = _style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.0, 4.2), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1.2]})
    ax1.plot(E, noisy, ".", color="#9c9c9c", ms=2.5, label="Noisy data $\\mathbf{S}$", zorder=1)
    ax1.plot(E, clean, color="black", lw=1.6, label="Noise-free truth $\\mathbf{A}\\mathbf{c}_{\\mathrm{true}}$", zorder=2)
    for name in ("NNLS", "L1", "wL1"):
        ax1.plot(E, A @ sols[name], STYLES[name], color=COLORS[name], lw=1.0, label=LABELS[name], zorder=3)
    ax1.set_ylabel("$\\alpha$ (cm$^{-1}$)")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.62, 0.0), frameon=False, ncol=1)
    _panel_label(ax1, "(a)")
    for name in ("NNLS", "L1", "wL1"):
        ax2.plot(E, (A @ sols[name] - clean) / sigma, STYLES[name], color=COLORS[name], lw=1.0, label=LABELS[name])
    ax2.axhspan(-1, 1, color="#9c9c9c", alpha=0.2, lw=0, label="$\\pm\\sigma$")
    ax2.set_ylabel("$(\\mathbf{A}\\hat{\\mathbf{c}}-\\mathbf{A}\\mathbf{c}_{\\mathrm{true}})/\\sigma$")
    ax2.set_xlabel("Photon energy (eV)")
    ax2.legend(loc="lower left", frameon=False, ncol=4)
    _panel_label(ax2, "(b)")
    fig.savefig(path)
    plt.close(fig)


def fig_concentrations(path, c_true, sols, res, floor=1e10):
    plt = _style()
    names = ["NNLS", "L1", "wL1", "wL1*"]  # LS spans ~1e25 cm^-3; it is reported in the table only
    fig, axes = plt.subplots(1, len(names), figsize=(6.6, 2.0), sharex=True, sharey=True)
    hi = 10 ** np.ceil(np.log10(max(c_true.max(), max(np.abs(sols[n]).max() for n in names))) + 0.5)
    xt = np.maximum(c_true, floor)
    for ax, name in zip(axes, names):
        c = sols[name]
        pos = c > 0
        ax.plot([floor, hi], [floor, hi], color="black", lw=0.6, zorder=1)
        ax.scatter(xt[pos], np.maximum(c[pos], floor), s=8, marker=MARKERS["NNLS"] if name != "LS" else "o",
                   facecolor=COLORS[name], edgecolor="white", lw=0.3, zorder=3, label="$\\hat c_i>0$")
        if name == "LS":
            neg = c < 0
            ax.scatter(xt[neg], np.maximum(-c[neg], floor), s=8, marker="x", color="#c0392b", lw=0.6,
                       zorder=2, label="$-\\hat c_i$ ($\\hat c_i<0$)")
            ax.legend(loc="upper left", frameon=False, handletextpad=0.1, borderaxespad=0.1, fontsize=6)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(floor / 3, hi)
        ax.set_ylim(floor / 3, hi)
        ax.set_title(LABELS[name], fontsize=7)
        ax.text(0.97, 0.03, f"rel. err. {res[name]['rel_err_c']:.2g}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=6)
        ax.set_xlabel("$c_{\\mathrm{true}}$ (cm$^{-3}$)")
    axes[0].set_ylabel("$\\hat c$ (cm$^{-3}$)")
    fig.savefig(path)
    plt.close(fig)


def fig_path(path, paths, res, sigma):
    plt = _style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharex=True)
    for name in ("L1", "wL1"):
        p = paths[name]
        x = np.array([q["lambda_over_max"] for q in p])
        lmax = res[name]["lambda_max"]
        series = [np.array([q["chi2_per_m"] for q in p]), np.array([q["rel_err_c"] for q in p]),
                  np.array([q["nnz"] for q in p])]
        dp = [res[name]["chi2_per_m"], res[name]["rel_err_c"], res[name]["nnz"]]
        for ax, y, d in zip(axes, series, dp):
            ax.plot(x, y, STYLES[name], color=COLORS[name], marker=MARKERS[name], ms=2.5, label=LABELS[name])
            ax.plot(res[name]["lambda"] / lmax, d, marker="*", ms=9, color=COLORS[name],
                    markeredgecolor="black", markeredgewidth=0.5, ls="none", zorder=5)
        if name == "wL1":
            for ax in axes:
                ax.axvline(sigma**2 / GAMMA / lmax, color=COLORS["wL1*"], ls=":", lw=1.0)
    axes[0].axhline(TAU**2, color="black", lw=0.6)
    axes[0].text(1.0, TAU**2 * 1.15, "$\\tau^2$", ha="right", va="bottom", fontsize=6)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("$\\chi^2/m$")
    axes[1].set_yscale("log")
    from matplotlib.ticker import LogLocator, ScalarFormatter
    axes[1].yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    axes[1].yaxis.set_minor_formatter(ScalarFormatter())
    axes[1].yaxis.set_major_formatter(ScalarFormatter())
    axes[1].set_ylabel("$\\|\\hat{\\mathbf{c}}-\\mathbf{c}_{\\mathrm{true}}\\|_2/\\|\\mathbf{c}_{\\mathrm{true}}\\|_2$")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("Nonzero concentrations")
    for ax, s in zip(axes, "abc"):
        ax.set_xscale("log")
        ax.set_xlabel("$\\lambda/\\lambda_{\\max}$")
        _panel_label(ax, f"({s})")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[n], ls=STYLES[n], marker=MARKERS[n], ms=3, label=LABELS[n]) for n in ("L1", "wL1")]
    handles += [Line2D([], [], marker="*", ms=8, color="white", markeredgecolor="black", ls="none", label="Discrepancy principle"),
                Line2D([], [], color=COLORS["wL1*"], ls=":", label="$\\lambda=\\sigma^2/\\gamma$ (weighted)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_noise(path, summary):
    plt = _style()
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4), sharex=True)
    axes = axes.ravel()
    keys = [("rel_err_c", "$\\|\\hat{\\mathbf{c}}-\\mathbf{c}_{\\mathrm{true}}\\|_2/\\|\\mathbf{c}_{\\mathrm{true}}\\|_2$"),
            ("median_abs_log10", "Median $|\\log_{10}(\\hat c_i/c_i)|$, true states"),
            ("within_2", "True states within factor 2"),
            ("recall", "Recovered significant states")]
    for name in ("NNLS", "L1", "wL1", "wL1*"):
        s = np.array(summary["sigmas"])
        for ax, (k, lab) in zip(axes, keys):
            mean = np.array(summary[name][k]["mean"])
            lo = np.array(summary[name][k]["min"])
            hi = np.array(summary[name][k]["max"])
            ax.plot(s, mean, STYLES[name], color=COLORS[name], marker=MARKERS[name], ms=3.5, label=LABELS[name])
            ax.fill_between(s, lo, hi, color=COLORS[name], alpha=0.12, lw=0)
            ax.set_ylabel(lab)
    for ax, sc in zip(axes, ("log", "linear", "linear", "linear")):
        ax.set_xscale("log")
        ax.set_yscale(sc)
    for ax in axes[2:]:
        ax.set_xlabel("Noise level $\\sigma$ (cm$^{-1}$)")
        ax.set_ylim(0, 1.05)
    axes[1].set_ylim(bottom=0)
    for ax, s in zip(axes, "abcd"):
        _panel_label(ax, f"({s})")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def fig_ratios(path, c_true, sols, A, lo=1e-3, hi=1e3):
    """hat c_i / c_i for every truly present state, sorted by true concentration."""
    plt = _style()
    T = np.where(present(A, c_true))[0]
    T = T[np.argsort(-c_true[T])]
    names = ["NNLS", "L1", "wL1", "wL1*"]
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    ax.axhspan(0.5, 2.0, color="#9c9c9c", alpha=0.2, lw=0, label="Within factor 2")
    for yv in (0.1, 10.0):
        ax.axhline(yv, color="#9c9c9c", lw=0.6, ls="--")
    ax.axhline(1.0, color="black", lw=0.6)
    x = np.arange(T.size)
    for j, name in enumerate(names):
        r = np.maximum(sols[name][T], 0) / c_true[T]
        off = (j - 1.5) * 0.18
        found = r >= lo
        ax.scatter(x[found] + off, np.minimum(r[found], hi), s=14, marker=MARKERS[name], color=COLORS[name],
                   edgecolor="white", lw=0.3, zorder=3, label=LABELS[name])
        ax.scatter(x[~found] + off, np.full((~found).sum(), lo), s=14, marker=MARKERS[name],
                   facecolor="none", edgecolor=COLORS[name], lw=0.8, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(lo / 1.6, hi)
    ax.set_xlim(-0.6, T.size - 0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([str(i + 1) for i in x], fontsize=6)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("True defect state, sorted by $c_{\\mathrm{true}}$ (rank)")
    ax.set_ylabel("$\\hat c_i / c_{\\mathrm{true},i}$")
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="o", ls="none", markerfacecolor="none", markeredgecolor="black", ms=4))
    l.append("Open: $\\hat c_i/c_i<10^{-3}$ (not found)")
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=False)
    fig.savefig(path)
    plt.close(fig)
    return T


def _tex_escape(t):
    return str(t).replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


def table_closeness(path, res):
    rows = []
    for name in METHODS:
        r = res[name]
        rows.append(" & ".join([
            LABELS[name], f"{r['within_2']:.2f}", f"{r['within_10']:.2f}", f"{r['median_abs_log10']:.2f}",
            _sci(r["rel_err_c_support"]), _sci(r["rel_err_cluster"]), _sci(r["total_ratio"]),
        ]) + r" \\")
    body = "\n".join(rows)
    Path(path).write_text(rf"""\begin{{tabular}}{{lcccccc}}
  \toprule
  Method & Within $\times2$ & Within $\times10$ & Median $|\log_{{10}}(\hat c_i/c_i)|$
  & Rel.\ error, true states & Rel.\ error, merged & $\sum_i\hat c_i/\sum_i c_i$ \\
  \midrule
{{body}}
  \bottomrule
\end{{tabular}}
""".replace("{body}", body))


def table_per_state(path, c_true, sols, order, names_by_index):
    P = _PROBLEM
    sizes = np.bincount(P["clusters"])
    keys = list(P["constants"])
    rows = []
    for rank, i in enumerate(order, 1):
        cells = [str(rank), _tex_escape(names_by_index.get(int(i), keys[i][0])), _tex_escape(keys[i][1]),
                 str(sizes[P["clusters"][i]]), _sci(c_true[i])]
        cells += [_sci(sols[n][i]) if sols[n][i] >= FLOOR else "$<10^{10}$" for n in ("NNLS", "L1", "wL1", "wL1*")]
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    Path(path).write_text(rf"""\begin{{tabular}}{{rllrccccc}}
  \toprule
  \# & Defect & State & Cluster & $c_{{\mathrm{{true}}}}$ & NNLS & $\ell_1$ & w$\ell_1$ & w$\ell_1^\star$ \\
  \midrule
{{body}}
  \bottomrule
\end{{tabular}}
""".replace("{body}", body))


def defect_names(indices):
    """Look up ADAQ defect types (read-only); fall back to the key on any failure."""
    keys = list(_PROBLEM["constants"])
    out = {}
    try:
        from deterministic.solve import name_defect
        for i in indices:
            out[int(i)] = name_defect(keys[i][0])
    except Exception as exc:  # database is optional for the figures
        print("defect-name lookup failed:", exc, flush=True)
    return out


def fig_singular_values(path, A_s):
    plt = _style()
    s = np.linalg.svd(A_s, compute_uv=False)
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.semilogy(np.arange(1, s.size + 1), s / s[0], color=COLORS["NNLS"], lw=1.2)
    ax.axhline(np.finfo(float).eps, color="black", lw=0.6, ls=":")
    ax.text(s.size, np.finfo(float).eps * 3, "machine $\\epsilon$", ha="right", va="bottom", fontsize=6)
    ax.set_xlabel("Index $k$")
    ax.set_ylabel("$s_k/s_1$ (column-normalized $\\mathbf{A}$)")
    fig.savefig(path)
    plt.close(fig)
    return s


# ----------------------------------------------------------------- tables ----

def _sci(v, digits=2):
    if v is None:
        return "--"
    if v == 0:
        return "0"
    mant_s, e_s = f"{v:.{digits - 1}e}".split("e")  # round first so 9.97e17 -> 1.0e18
    e, mant = int(e_s), float(mant_s)
    if -2 <= e <= 3:
        return f"{v:.{max(0, digits - 1 - e)}f}" if e < digits else f"{v:.0f}"
    return f"${mant:.{digits - 1}f}\\cdot10^{{{e}}}$"


def table_reference(path, res):
    rows = []
    for name in METHODS:
        r = res[name]
        nnz = f"{r['nnz']}" if name != "LS" else f"{r['nnz']} (+{r['n_negative']} $<0$)"
        rows.append(" & ".join([
            LABELS[name], _sci(r["lambda"]), f"{r['chi2_per_m']:.2f}", nnz,
            f"{r['tp']}/{r['n_true_present']}", f"{r['fp']}",
            _sci(r["rel_err_c"]), _sci(r["rel_err_spec"]), f"{r['seconds']:.1f}",
        ]) + r" \\")
    body = "\n".join(rows)
    Path(path).write_text(rf"""\begin{{tabular}}{{lcccccccc}}
  \toprule
  Method & $\lambda$ & $\chi^2/m$ & $\#\{{\hat c_i>0\}}$ & TP & FP & Rel.\ error $\vect{{c}}$ & Rel.\ error $\mat{{A}}\vect{{c}}$ & Time [s] \\
  \midrule
{body}
  \bottomrule
\end{{tabular}}
""")


def table_noise(path, summary):
    names = ["NNLS", "L1", "wL1", "wL1*"]
    rows = []
    for i, s in enumerate(summary["sigmas"]):
        cells = [f"{s:g}"]
        for n in names:
            m, sd = summary[n]["rel_err_c"]["mean"][i], summary[n]["rel_err_c"]["sd"][i]
            cells.append(f"{m:.2f} $\\pm$ {sd:.2f}")
        for n in names:
            m = summary[n]["recall"]["mean"][i]
            fp = summary[n]["fp"]["mean"][i]
            cells.append(f"{m:.2f} / {fp:.1f}")
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    short = {"NNLS": "NNLS", "L1": "$\\ell_1$", "wL1": "w$\\ell_1$", "wL1*": "w$\\ell_1^\\star$"}
    head = " & ".join(short[n] for n in names)
    Path(path).write_text(rf"""\begin{{tabular}}{{c cccc cccc}}
  \toprule
  & \multicolumn{{4}}{{c}}{{Rel.\ error $\|\hat{{\vect{{c}}}}-\vect{{c}}_{{\mathrm{{true}}}}\|_2/\|\vect{{c}}_{{\mathrm{{true}}}}\|_2$}}
  & \multicolumn{{4}}{{c}}{{Recall / false positives}} \\
  \cmidrule(lr){{2-5}} \cmidrule(lr){{6-9}}
  $\sigma$ [cm$^{{-1}}$] & {head} & {head} \\
  \midrule
{body}
  \bottomrule
\end{{tabular}}
""")


def table_noise_closeness(path, summary):
    names = ["NNLS", "L1", "wL1", "wL1*"]
    rows = []
    for i, s in enumerate(summary["sigmas"]):
        cells = [f"{s:g}"]
        for k in ("median_abs_log10", "within_2"):
            for n in names:
                m, sd = summary[n][k]["mean"][i], summary[n][k]["sd"][i]
                cells.append(f"{m:.2f} $\\pm$ {sd:.2f}")
        rows.append(" & ".join(cells) + r" \\")
    body = "\n".join(rows)
    short = {"NNLS": "NNLS", "L1": "$\\ell_1$", "wL1": "w$\\ell_1$", "wL1*": "w$\\ell_1^\\star$"}
    head = " & ".join(short[n] for n in names)
    Path(path).write_text(rf"""\begin{{tabular}}{{c cccc cccc}}
  \toprule
  & \multicolumn{{4}}{{c}}{{Median $|\log_{{10}}(\hat c_i/c_i)|$}}
  & \multicolumn{{4}}{{c}}{{Fraction within factor 2}} \\
  \cmidrule(lr){{2-5}} \cmidrule(lr){{6-9}}
  $\sigma$ [cm$^{{-1}}$] & {head} & {head} \\
  \midrule
{body}
  \bottomrule
\end{{tabular}}
""")


# ------------------------------------------------------------------- main ----

SUMMARY_KEYS = ("rel_err_c", "rel_err_spec", "recall", "fp", "tp", "chi2_per_m", "nnz", "seconds",
                "within_2", "within_10", "median_abs_log10", "rel_err_c_support", "rel_err_cluster",
                "total_ratio")


def summarize(sweep):
    sigmas = sorted({t["sigma"] for t in sweep})
    out = {"sigmas": sigmas, "seeds": sorted({t["seed"] for t in sweep})}
    for name in METHODS:
        out[name] = {}
        for k in SUMMARY_KEYS:
            stats = {"mean": [], "sd": [], "min": [], "max": []}
            for s in sigmas:
                vals = []
                for t in sweep:
                    if t["sigma"] != s:
                        continue
                    r = t["results"][name]
                    vals.append(r["tp"] / r["n_true_present"] if k == "recall" else r[k])
                vals = np.array(vals, float)
                stats["mean"].append(float(vals.mean()))
                stats["sd"].append(float(vals.std(ddof=1)) if vals.size > 1 else 0.0)
                stats["min"].append(float(vals.min()))
                stats["max"].append(float(vals.max()))
            out[name][k] = stats
        if name in ("L1", "wL1"):
            out[name]["dp_not_reached"] = [int(sum(1 for t in sweep if t["sigma"] == s
                                                   and not t["results"][name]["dp_reached"])) for s in sigmas]
    return out


def _key(name):
    return name.replace("*", "_oracle")


def _refresh(res, c_hat, c_true, b, sigma):
    """Recompute all metrics from a saved solution, keeping solver-side fields."""
    keep = {k: v for k, v in res.items() if k in ("dp_reached", "lambda_max", "kkt")}
    return metrics(c_hat, c_true, b, sigma, _PROBLEM["A"], res["seconds"], lam=res["lambda"], extra=keep)


def outputs_reference():
    P = _init_problem()
    record = json.loads((OUT_DIR / "reference.json").read_text())
    d = np.load(OUT_DIR / "reference_solutions.npz")
    sols = {k: d[_key(k)] for k in METHODS}
    c_true, noisy = d["c_true"], d["noisy"]
    res = {n: _refresh(record["reference"][n], sols[n], c_true, noisy, REF_SIGMA) for n in METHODS}
    record["reference"] = res
    (OUT_DIR / "reference.json").write_text(json.dumps(record, indent=1))
    fig_singular_values(OUT_DIR / "singular_values.pdf", P["A_s"])
    fig_fit(OUT_DIR / "fit_reference.pdf", d["energy"], d["clean"], noisy, REF_SIGMA, sols, P["A"])
    fig_concentrations(OUT_DIR / "concentrations_reference.pdf", c_true, sols, res)
    fig_path(OUT_DIR / "lambda_path.pdf", record["paths"], res, REF_SIGMA)
    order = fig_ratios(OUT_DIR / "ratios_reference.pdf", c_true, sols, P["A"])
    table_reference(OUT_DIR / "table_reference.tex", res)
    table_closeness(OUT_DIR / "table_closeness.tex", res)
    table_per_state(OUT_DIR / "table_per_state.tex", c_true, sols, order, defect_names(order))


def outputs_sweep():
    P = _init_problem()
    record = json.loads((OUT_DIR / "sweep.json").read_text())
    d = np.load(OUT_DIR / "sweep_solutions.npz")
    for t in record["sweep"]:
        clean, noisy, comp = generate_spectrum(P["A"], P["constants"], P["weights"], GAMMA,
                                               sigma=t["sigma"], seed=t["seed"])
        c_true = np.array([c["concentration"] for c in comp])
        for n in METHODS:
            c_hat = d[f"s{t['sigma']:g}_seed{t['seed']}_{_key(n)}"]
            t["results"][n] = _refresh(t["results"][n], c_hat, c_true, noisy, t["sigma"])
    record["sweep_summary"] = summarize(record["sweep"])
    (OUT_DIR / "sweep.json").write_text(json.dumps(record, indent=1))
    fig_noise(OUT_DIR / "noise_sweep.pdf", record["sweep_summary"])
    table_noise(OUT_DIR / "table_noise.tex", record["sweep_summary"])
    table_noise_closeness(OUT_DIR / "table_noise_closeness.tex", record["sweep_summary"])


def run_reference():
    P = _init_problem()
    E, A = P["E"], P["A"]
    clean, noisy, comp = generate_spectrum(A, P["constants"], P["weights"], GAMMA, sigma=REF_SIGMA, seed=REF_SEED)
    save_spectrum(OUT_DIR / "reference_spectra.csv", E, clean, noisy, comp)
    c_true = np.array([c["concentration"] for c in comp])
    res, sols, paths = run_methods(noisy, c_true, REF_SIGMA, keep_path=True)
    for n in METHODS:
        print(n, json.dumps(res[n]), flush=True)
    np.savez(OUT_DIR / "reference_solutions.npz", c_true=c_true, energy=E, clean=clean, noisy=noisy,
             **{_key(k): v for k, v in sols.items()})
    s = np.linalg.svd(P["A_s"], compute_uv=False)
    record = {"settings": {"gamma": GAMMA, "ref_sigma": REF_SIGMA, "ref_seed": REF_SEED, "grid_csv": str(GRID_CSV),
                           "n_points": int(E.size), "n_states": int(A.shape[1]), "significant_share": SIGNIFICANT,
                           "floor": FLOOR, "cluster_cos": CLUSTER_COS, "n_clusters": int(P["n_clusters"]),
                           "max_iter": MAX_ITER, "tol": TOL, "tau": TAU, "clean_max": float(clean.max()),
                           "singular_value_ratio_min": float(s[-1] / s[0]),
                           "numerical_rank_1e-8": int(np.sum(s > 1e-8 * s[0]))},
              "reference": res, "paths": paths}
    (OUT_DIR / "reference.json").write_text(json.dumps(record, indent=1))


def run_sweep(workers, quick):
    sigmas = SWEEP_SIGMAS if not quick else [0.1, 2.0, 5.0]
    seeds = SWEEP_SEEDS if not quick else SWEEP_SEEDS[:2]
    tasks = [(s, seed) for s in sigmas for seed in seeds]
    sweep, arrays = [], {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (t, c_true, sols) in enumerate(ex.map(sweep_task, tasks), 1):
            sweep.append(t)
            for n in METHODS:
                arrays[f"s{t['sigma']:g}_seed{t['seed']}_{_key(n)}"] = sols[n]
            print(f"sweep {i}/{len(tasks)} sigma={t['sigma']} seed={t['seed']} "
                  + " ".join(f"{n}={t['results'][n]['rel_err_c']:.3g}" for n in METHODS), flush=True)
            # checkpoint after every dataset so a stopped run keeps its results
            np.savez(OUT_DIR / "sweep_solutions.npz", **arrays)
            (OUT_DIR / "sweep.json").write_text(json.dumps({"sweep": sweep}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["all", "reference", "sweep"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="2 seeds, 3 noise levels (smoke test)")
    ap.add_argument("--replot", action="store_true",
                    help="Only recompute metrics, figures and tables from saved solutions")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    P = _init_problem()
    print(f"grid: {P['E'].size} points, {P['A'].shape[1]} states, {P['n_clusters']} clusters", flush=True)
    if args.part in ("all", "reference"):
        if not args.replot:
            run_reference()
        outputs_reference()
    if args.part in ("all", "sweep"):
        if not args.replot:
            run_sweep(args.workers, args.quick)
        outputs_sweep()
    print("wrote", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
