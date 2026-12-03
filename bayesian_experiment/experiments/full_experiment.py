"""Full experiment on one synthetic spectrum: deterministic, then Bayesian, then coverage.

Run from the project root (CmdStan installed, httk on PYTHONPATH as for the
deterministic script):

    PYTHONPATH=$HOME/httk/src:. python -m experiments.full_experiment --out results/full

Steps
  1. Generate one spectrum from the nonnegative weighted-Laplace prior
     (gamma, sigma, seed) on the energy grid of --grid-csv.
  2. Deterministic experiment on it (experiments.deterministic_results):
     LS, NNLS, l1 and weighted l1 with the discrepancy principle, wl1*; all
     figures and tables of Section 4.1 for this spectrum.
  3. Bayesian experiment on the same spectrum:
       a. MAP under the hierarchical prior by the IAS (bayesian.ias);
       b. NUTS (CmdStan) for the Laplace posterior (2.13) and the
          hierarchical posterior (2.19), non-centred by default;
       c. diagnostics of Remark 4.21: lecture and Stan versions of R-hat and
          ESS, divergences, tree depth, E-BFMI, trace plots, cost;
       d. posterior means, standard deviations, medians, 95 % credible
          intervals and presence probabilities, per state and per cluster;
       e. the fitted spectrum with credible and predictive bands.
  4. Coverage: R further spectra drawn from each prior (only here are new
     spectra generated), on the states with log w < max_logw.

Use --replot to rebuild figures and tables from saved draws, --skip-* to
leave out parts, and --help for all settings. Nothing outside --out is written.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import experiments.deterministic_results as dr
from bayesian import plots, tables
from bayesian.config import (CoverageConfig, ExperimentConfig, NutsConfig, PriorConfig)
from bayesian.coverage import run_coverage, summarize_coverage, load_records
from bayesian.diagnostics import all_diagnostics, autocorrelation
from bayesian.ias import ias_nonnegative
from bayesian.nuts import SamplerRun, run_nuts, sampler_report, stan_reported
from bayesian.posterior import (bayes_metrics, chainwise_diagnostics, point_metrics,
                                posterior_summary, relevant_states)
from bayesian.problem import Problem, present_mask
from deterministic.solver import solver_FISTA_nn
from experiments.create_dummy_spectra import generate_spectrum, save_spectrum


# --------------------------------------------------------------- helpers ----

def _json(obj):
    if isinstance(obj, dict):
        return {str(k): _json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, obj):
    Path(path).write_text(json.dumps(_json(obj), indent=1))


def prepare_grid(args, out):
    """Energy grid file for the deterministic module (it reads dr.GRID_CSV)."""
    if args.grid_csv is not None:
        return args.grid_csv
    if dr.GRID_CSV.exists():
        return dr.GRID_CSV
    from deterministic.solve import MAX_ENERGY_EV, MIN_ENERGY_EV
    E = np.linspace(MIN_ENERGY_EV, MAX_ENERGY_EV, args.n_points + 2)[1:-1]
    path = out / "grid.csv"
    np.savetxt(path, np.column_stack([E, np.zeros_like(E), np.zeros_like(E)]), delimiter=",",
               header="energy (eV),alpha_clean (cm^-1),alpha_noisy (cm^-1)", comments="")
    print(f"No grid CSV found; using {args.n_points} uniform energies ({path}).", flush=True)
    return path


def save_run(path, run):
    arrays = {"x": run.x.astype(np.float64), **{f"sampler_{k}": v for k, v in run.sampler.items()},
              **{f"warmup_{k}": v for k, v in run.warmup.items()}}
    if run.theta is not None:
        arrays["theta"] = run.theta
    np.savez_compressed(path, settings=json.dumps(_json(run.settings)), prior=run.prior,
                        wall=run.wall_seconds, **arrays)
    if run.stan_summary is not None:
        run.stan_summary.to_csv(Path(path).with_suffix(".stan_summary.csv"))


def load_run(path):
    import pandas as pd
    d = np.load(path, allow_pickle=False)
    summary_path = Path(path).with_suffix(".stan_summary.csv")
    table = pd.read_csv(summary_path, index_col=0) if summary_path.exists() else None
    sampler = {k[8:]: d[k] for k in d.files if k.startswith("sampler_")}
    warmup = {k[7:]: d[k] for k in d.files if k.startswith("warmup_")}
    return SamplerRun(str(d["prior"]), d["x"], d["theta"] if "theta" in d.files else None,
                      sampler, warmup, table, float(d["wall"]), json.loads(str(d["settings"])))


def _worst(diag_groups, key, fn):
    vals = np.concatenate([np.ravel(g[key]) for g in diag_groups if g is not None])
    vals = vals[np.isfinite(vals)]
    return float(fn(vals)) if vals.size else np.nan


# ------------------------------------------------------- 1-2: data, MAP ----

def deterministic_part(args, out, P, problem):
    """Generate the spectrum and run (or skip) the deterministic experiment."""
    det_dir = out / "deterministic"
    det_dir.mkdir(parents=True, exist_ok=True)
    dr.OUT_DIR, dr.GAMMA, dr.REF_SIGMA, dr.REF_SEED = det_dir, args.gamma, args.sigma, args.seed
    npz = det_dir / "reference_solutions.npz"
    if not args.skip_deterministic and not args.replot:
        t0 = time.perf_counter()
        dr.run_reference()                       # generates the spectrum, all five methods, path
        dr.outputs_reference()                   # Figs. 1-4 and Tables 1, 2, 5 for this spectrum
        print(f"Deterministic experiment: {time.perf_counter() - t0:.0f} s", flush=True)
    elif not npz.exists():
        clean, noisy, comp = generate_spectrum(P["A"], P["constants"], P["weights"], args.gamma,
                                               sigma=args.sigma, seed=args.seed)
        save_spectrum(det_dir / "reference_spectra.csv", problem.E, clean, noisy, comp)
        c_true = np.array([c["concentration"] for c in comp])
        x = solver_FISTA_nn(problem.A_s, noisy, args.sigma**2 / args.gamma, problem.w_s,
                            max_iter=dr.MAX_ITER, tol=dr.TOL).ravel()
        np.savez(npz, c_true=c_true, energy=problem.E, clean=clean, noisy=noisy,
                 wL1_oracle=problem.to_c(x))
    d = np.load(npz)
    return {"c_true": d["c_true"], "E": d["energy"], "clean": d["clean"], "S": d["noisy"],
            "c_wl1_star": d["wL1_oracle"]}


def ias_part(args, out, problem, cfg, S):
    path = out / "bayesian" / "ias.npz"
    if args.replot and path.exists():
        d = np.load(path)
        return {k: d[k] for k in d.files}
    pc = cfg.prior
    vt = pc.vartheta(problem.weights) * problem.scales**2
    res = ias_nonnegative(problem.A_s, S, pc.sigma, pc.beta, vt, tol=cfg.ias.tol,
                          max_iter=cfg.ias.max_iter, qp_tol=cfg.ias.qp_tol)
    res["c"] = problem.to_c(res["x"])
    res["theta_c"] = res["theta"] / problem.scales**2
    np.savez(path, **{k: np.asarray(v) for k, v in res.items()})
    print(f"IAS: {res['iterations']} iterations, converged={res['converged']}, "
          f"{res['seconds']:.1f} s", flush=True)
    return res


# ---------------------------------------------------------- 3: NUTS ----

def sample_part(args, out, problem, cfg, S, model, x_map, theta_map):
    path = out / "bayesian" / f"{model}_draws.npz"
    if args.replot and path.exists():
        return load_run(path)
    print(f"NUTS {model}: {cfg.nuts.chains} chains x ({cfg.nuts.iter_warmup} + "
          f"{cfg.nuts.iter_sampling}) iterations, n = {problem.n} ...", flush=True)
    run = run_nuts(problem, model, S, cfg.prior, cfg.nuts, x_map, theta_map,
                   output_dir=out / "bayesian" / "stan_csv" / model)
    save_run(path, run)
    print(f"NUTS {model}: {run.wall_seconds:.0f} s", flush=True)
    return run


def diagnose(run, problem, idx, cfg):
    """Remark 4.21 items 2, 3, 5: diagnostics on QoIs and all components, cost."""
    d = chainwise_diagnostics(run, problem, idx)
    qoi = [d["state"], d["cluster"], d["lp"], d.get("log_theta")]
    stan_x = stan_reported(run.stan_summary, "x", problem.n)
    stan_all = [{"rhat": stan_x["rhat"], "ess_bulk": stan_x["ess_bulk"], "ess_tail": stan_x["ess_tail"]}]
    if run.theta is not None:
        stan_all.append(stan_reported(run.stan_summary, "theta", problem.n))
    lect_all = [d["all_states"]] + ([all_diagnostics(np.log(run.theta))] if run.theta is not None else [])
    have_stan = np.isfinite(stan_x["rhat"]).any()
    worst = {
        "rhat_lecture_qoi": _worst(qoi, "rhat_lecture", np.max),
        "rhat_lecture_all": _worst(lect_all, "rhat_lecture", np.max),
        "rhat_rank_lecture_qoi": _worst(qoi, "rhat_rank_lecture", np.max),
        "rhat_rank_lecture_all": _worst(lect_all, "rhat_rank_lecture", np.max),
        "ess_lecture_qoi": _worst(qoi, "ess_lecture", np.min),
        "ess_lecture_all": _worst(lect_all, "ess_lecture", np.min),
        # QoI: Stan's algorithms on c_i, cluster sums, lp__, log theta (our implementation);
        # all: CmdStan's own stansummary over every sampled component.
        "rhat_stan_qoi": _worst(qoi, "rhat_stan", np.max),
        "ess_bulk_qoi": _worst(qoi, "ess_bulk", np.min),
        "ess_tail_qoi": _worst(qoi, "ess_tail", np.min),
        "rhat_stan_all": _worst(stan_all, "rhat", np.max) if have_stan else _worst(lect_all, "rhat_stan", np.max),
        "ess_bulk_all": _worst(stan_all, "ess_bulk", np.min) if have_stan else _worst(lect_all, "ess_bulk", np.min),
        "ess_tail_all": _worst(stan_all, "ess_tail", np.min) if have_stan else _worst(lect_all, "ess_tail", np.min),
    }
    # Our implementation of Stan's algorithms versus CmdStan, on the same states.
    check = {}
    if have_stan:
        ours = d["state"]
        check = {"max_rel_diff_ess_bulk": float(np.nanmax(np.abs(ours["ess_bulk"] / stan_x["ess_bulk"][idx] - 1))),
                 "max_abs_diff_rhat": float(np.nanmax(np.abs(ours["rhat_stan"] - stan_x["rhat"][idx])))}
    nuts = sampler_report(run)
    cost = {"gradients_per_ess": nuts["gradients_sampling"] / worst["ess_bulk_qoi"],
            "gradients_per_ess_incl_warmup": (nuts["gradients_sampling"] + np.nan_to_num(nuts["gradients_warmup"]))
            / worst["ess_bulk_qoi"],
            "note": "one gradient = one product with A_s and one with A_s^T (one forward + one adjoint)"}
    passed = (worst["rhat_stan_qoi"] < cfg.thresholds.rhat and worst["ess_bulk_qoi"] > cfg.thresholds.ess
              and worst["ess_tail_qoi"] > cfg.thresholds.ess and nuts["divergences"] == 0)
    return {"chainwise": d, "diag": worst, "stan_check": check, "nuts": nuts, "cost": cost,
            "passed": bool(passed)}


def slowest_traces(run, problem, report, k=3):
    """Traces and autocorrelations of the k slowest QoIs (by bulk ESS) and lp__."""
    d = report["chainwise"]
    c = run.x / problem.scales
    # Labels use the rank of the state in the reported order (as in Fig. 3).
    cand = [(e, f"$\\log_{{10}} c_{{{r + 1}}}$", np.log10(np.maximum(c[:, :, i], 1e-300)))
            for r, (e, i) in enumerate(zip(d["state"]["ess_bulk"], d["states"]))]
    if run.theta is not None:
        cand += [(e, f"$\\log\\theta_{{{r + 1}}}$", np.log(run.theta[:, :, i]))
                 for r, (e, i) in enumerate(zip(d["log_theta"]["ess_bulk"], d["states"]))]
    cand = sorted(cand, key=lambda t: t[0])[:k]
    traces = [(f"{lab}\nESS {e:.0f}", tr) for e, lab, tr in cand]
    traces.append(("lp__", run.sampler["lp__"]))
    acfs = [(lab.split("\n")[0], autocorrelation(tr[:, :, None])) for lab, tr in traces]
    return traces, acfs


# ------------------------------------------------------------- main ----

def build_config(args):
    prior = PriorConfig(gamma=args.gamma, sigma=args.sigma, beta=args.beta)
    nuts = replace(NutsConfig(), chains=args.chains, iter_warmup=args.iter_warmup,
                   iter_sampling=args.iter_sampling, max_treedepth=args.max_treedepth,
                   adapt_delta=args.adapt_delta, seed=args.stan_seed)
    coverage = replace(CoverageConfig(), reps=args.coverage_reps,
                       max_logw=None if args.coverage_max_logw <= 0 else args.coverage_max_logw,
                       iter_warmup=args.coverage_warmup, iter_sampling=args.coverage_sampling)
    return ExperimentConfig(prior=prior, nuts=nuts, coverage=coverage)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=dr.PROJECT_DIR / "results" / "full_experiment")
    ap.add_argument("--grid-csv", type=Path, help="CSV with the energy grid (default: deterministic GRID_CSV)")
    ap.add_argument("--n-points", type=int, default=315, help="uniform grid size if no grid CSV exists")
    ap.add_argument("--gamma", type=float, default=1e18)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42, help="seed of the reference spectrum")
    ap.add_argument("--priors", nargs="+", default=["laplace", "hierarchical"],
                    choices=["laplace", "hierarchical", "hierarchical_centred"])
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--iter-warmup", type=int, default=1000)
    ap.add_argument("--iter-sampling", type=int, default=1000)
    ap.add_argument("--adapt-delta", type=float, default=0.9)
    ap.add_argument("--max-treedepth", type=int, default=12)
    ap.add_argument("--stan-seed", type=int, default=20261202)
    ap.add_argument("--coverage-reps", type=int, default=100)
    ap.add_argument("--coverage-max-logw", type=float, default=20.0, help="<= 0 uses all states")
    ap.add_argument("--coverage-warmup", type=int, default=500)
    ap.add_argument("--coverage-sampling", type=int, default=500)
    ap.add_argument("--skip-deterministic", action="store_true")
    ap.add_argument("--skip-bayesian", action="store_true")
    ap.add_argument("--skip-coverage", action="store_true")
    ap.add_argument("--replot", action="store_true", help="rebuild figures/tables from saved results")
    args = ap.parse_args()

    out = args.out.resolve()
    (out / "bayesian").mkdir(parents=True, exist_ok=True)
    (out / "coverage").mkdir(parents=True, exist_ok=True)
    cfg = build_config(args)
    write_json(out / "config.json", {"args": vars(args), "config": cfg.as_dict()})

    dr.GRID_CSV = prepare_grid(args, out)
    P = dr._init_problem()
    problem = Problem.from_deterministic(P, cfg.summary.cluster_cos)
    print(f"Problem: m = {problem.m}, n = {problem.n}, {problem.n_clusters} clusters", flush=True)

    data = deterministic_part(args, out, P, problem)
    if not args.skip_bayesian:
        bayesian_part(args, out, problem, cfg, data)
    if not args.skip_coverage:
        coverage_part(args, out, problem, cfg)
    print("wrote", out, flush=True)


def bayesian_part(args, out, problem, cfg, data):
    bdir = out / "bayesian"
    c_true, S, E, clean = data["c_true"], data["S"], data["E"], data["clean"]
    sc = cfg.summary
    true_present = present_mask(problem.to_x(c_true), sc.present_share)

    ias = ias_part(args, out, problem, cfg, S)
    plots.fig_ias(bdir / "ias.pdf", np.asarray(ias["J"]), np.asarray(ias["c"]), c_true)
    maps_c = {"laplace": data["c_wl1_star"], "hierarchical": np.asarray(ias["c"]),
              "hierarchical_centred": np.asarray(ias["c"])}
    maps_x = {"laplace": (problem.to_x(data["c_wl1_star"]), None),
              "hierarchical": (np.asarray(ias["x"]), np.asarray(ias["theta"])),
              "hierarchical_centred": (np.asarray(ias["x"]), np.asarray(ias["theta"]))}

    runs, summaries, reports = {}, {}, {}
    for model in args.priors:
        runs[model] = sample_part(args, out, problem, cfg, S, model, *maps_x[model])
        summaries[model] = posterior_summary(runs[model], problem, sc, cfg.prior.sigma)

    # States reported individually: truly present (by c_true) and detected false positives.
    p_any = np.max([s["p_present"] for s in summaries.values()], axis=0)
    idx_true, idx_fp = relevant_states(true_present, p_any, prob=sc.present_prob)
    idx_true = idx_true[np.argsort(-c_true[idx_true])]
    idx_fp = idx_fp[np.argsort(-p_any[idx_fp])]
    order = np.r_[idx_true, idx_fp].astype(int)

    for model, run in runs.items():
        reports[model] = diagnose(run, problem, order, cfg)
        traces, acfs = slowest_traces(run, problem, reports[model])
        d = reports[model]["chainwise"]
        rhat_curves = {"rank $\\hat R$ (lecture), all $c_i$": d["all_states"]["rhat_rank_lecture"],
                       "$\\hat R$ (Stan), all $c_i$": d["all_states"]["rhat_stan"]}
        plots.fig_diagnostics(bdir / f"diagnostics_{model}.pdf", traces, acfs, rhat_curves,
                              cfg.thresholds.rhat)
        print(f"{model}: diagnostics passed = {reports[model]['passed']}; worst {reports[model]['diag']}",
              flush=True)

    # Figures: states, clusters, histograms, spectrum.
    plots.fig_state_intervals(bdir / "states.pdf", order, len(idx_true), c_true, summaries, maps_c,
                              sc.floor, sc.present_prob)
    groups = np.unique(problem.clusters[order])
    M = problem.cluster_matrix()
    true_sums = c_true @ M
    groups = groups[np.argsort(-true_sums[groups])]
    plots.fig_cluster_intervals(bdir / "clusters.pdf", groups, np.bincount(problem.clusters),
                                true_sums, summaries, sc.floor)
    histogram_figure(bdir / "histograms.pdf", runs, problem, summaries, maps_c, c_true, idx_true)
    plots.fig_spectrum_band(bdir / "spectrum_band.pdf", E, S, clean, summaries, cfg.prior.sigma)

    # Tables.
    names = dr.defect_names(order)
    rows = [("MAP w$\\ell_1^\\star$ (Laplace)", point_metrics(maps_c["laplace"], c_true, problem), None),
            ("MAP IAS (hierarchical)", point_metrics(maps_c["hierarchical"], c_true, problem), None)]
    for model, s in summaries.items():
        bm = bayes_metrics(s, c_true, problem, sc)
        rows.append((f"{plots.LABEL[model]} posterior mean", point_metrics(s["c"]["mean"], c_true, problem), bm))
        rows.append((f"{plots.LABEL[model]} posterior median", point_metrics(s["c"]["median"], c_true, problem), bm))
        tables.table_states(bdir / f"table_states_{model}.tex", order, len(idx_true), problem, c_true,
                            s, maps_c[model], names)
    tables.table_metrics(bdir / "table_metrics.tex", rows)
    tables.table_sampler(bdir / "table_sampler.tex", reports)

    write_json(bdir / "summary.json", {
        "order": order, "n_true_present": len(idx_true), "ias": {k: ias[k] for k in ("J", "iterations", "converged", "seconds")},
        "metrics": {lab: {"point": pm, "bayes": bm} for lab, pm, bm in rows},
        "reports": {m: {k: v for k, v in r.items() if k != "chainwise"} for m, r in reports.items()},
        "per_state": {m: {"mean": s["c"]["mean"][order], "sd": s["c"]["sd"][order],
                          "median": s["c"]["median"][order], "lower": s["c"]["lower"][order],
                          "upper": s["c"]["upper"][order], "mcse_mean": s["c"]["mcse_mean"][order],
                          "p_present": s["p_present"][order]} for m, s in summaries.items()},
    })


def histogram_figure(path, runs, problem, summaries, maps_c, c_true, idx_true):
    """Three marginals (best and worst determined present state, the worst one's
    cluster sum) and the joint posterior of the worst state and its most
    anti-correlated partner in the same cluster."""
    first = next(iter(summaries))
    s = summaries[first]["c"]
    width = np.log10(np.maximum(s["upper"], 1e10) / np.maximum(s["lower"], 1e10))
    sizes = np.bincount(problem.clusters)
    best = idx_true[np.argmin(width[idx_true])]
    multi = [i for i in idx_true if sizes[problem.clusters[i]] > 1] or list(idx_true)
    worst = multi[int(np.argmax(width[multi]))]
    members = np.flatnonzero(problem.clusters == problem.clusters[worst])
    c_first = runs[first].pooled(runs[first].x) / problem.scales
    if members.size > 1:
        corr = [np.corrcoef(c_first[:, worst], c_first[:, j])[0, 1] if j != worst else np.inf for j in members]
        partner = members[int(np.argmin(np.nan_to_num(corr, nan=np.inf)))]
    else:
        corr = np.nan_to_num(np.corrcoef(c_first[:, idx_true].T), nan=np.inf)
        np.fill_diagonal(corr, np.inf)
        a, b = np.unravel_index(np.argmin(corr), corr.shape)
        worst, partner = idx_true[a], idx_true[b]
    rank = {i: r + 1 for r, i in enumerate(idx_true)}
    draws = {m: run.pooled(run.x) / problem.scales for m, run in runs.items()}
    M = problem.cluster_matrix()[:, problem.clusters[worst]]
    panels = [
        (f"State {rank[best]} (best determined)", {m: d[:, best] for m, d in draws.items()},
         c_true[best], {m: maps_c[m][best] for m in draws}),
        (f"State {rank[worst]} (worst determined)", {m: d[:, worst] for m, d in draws.items()},
         c_true[worst], {m: maps_c[m][worst] for m in draws}),
        (f"Cluster sum of state {rank[worst]} ({int(M.sum())} states)", {m: d @ M for m, d in draws.items()},
         c_true @ M, {m: maps_c[m] @ M for m in draws}),
    ]
    pair = (f"$c_{{{rank.get(worst, worst)}}}$", f"$c_{{{rank.get(partner, partner)}}}$",
            {m: (d[:, worst], d[:, partner]) for m, d in draws.items()}, (c_true[worst], c_true[partner]))
    plots.fig_histograms(path, panels, pair)


def coverage_part(args, out, problem, cfg):
    cov = cfg.coverage
    mask = (problem.log_weights < cov.max_logw) if cov.max_logw is not None else np.ones(problem.n, bool)
    sub = problem.subset(mask)
    print(f"Coverage on {sub.n} states (log w < {cov.max_logw}), {cov.reps} replicates per prior", flush=True)
    results = {}
    for model in args.priors:
        path = out / "coverage" / f"coverage_{model}.json"
        if args.replot and path.exists():
            results[model] = summarize_coverage(load_records(path), cov.levels, cov.n_ranks)
        else:
            results[model] = run_coverage(sub, model, cfg, out / "coverage")
    plots.fig_coverage(out / "coverage" / "coverage.pdf", results, cov.n_ranks)
    tables.table_coverage(out / "coverage" / "table_coverage.tex", results)
    write_json(out / "coverage" / "coverage_summary.json",
               {"n_states": sub.n, "max_logw": cov.max_logw, "results": results})


if __name__ == "__main__":
    main()
