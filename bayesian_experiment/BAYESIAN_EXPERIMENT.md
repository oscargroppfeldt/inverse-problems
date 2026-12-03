# Bayesian experiment

New files only; no existing file is changed.

```text
bayesian/
    config.py        # every setting of the experiment, with the reason for it
    problem.py       # A, column scaling x = s*c, weights, spectral clusters
    ias.py           # IAS MAP for the nonnegative hierarchical prior
    diagnostics.py   # ESS / R-hat: lecture versions and Stan's algorithms
    nuts.py          # CmdStan NUTS via CmdStanPy, NUTS diagnostics and cost
    posterior.py     # means, sd, medians, credible intervals, presence probabilities
    coverage.py      # coverage test / simulation-based calibration
    plots.py         # figures
    tables.py        # LaTeX tables
    stan/laplace.stan, stan/hierarchical_nc.stan, stan/hierarchical_c.stan
experiments/
    full_experiment.py   # runs everything on one spectrum
```

## Dependencies

- Python >= 3.10 with NumPy, SciPy, Matplotlib and pandas (all used already, except pandas, which CmdStanPy needs anyway)
- `cmdstanpy` >= 1.2 and **CmdStan >= 2.33**: from 2.33 on, CmdStan's summary reports `ESS_bulk`, `ESS_tail` and `R_hat`
- `httk` on `PYTHONPATH`, as for the deterministic code (the forward model imports it)
- a C++ toolchain to compile the Stan models (CmdStan's installer checks this)

```bash
pip install -r requirements-bayesian.txt
python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"   # once, compiles CmdStan
```

ArviZ is not needed: `bayesian/diagnostics.py` implements Stan's algorithms. They were checked against ArviZ (bulk ESS and R-hat agree to all printed digits; tail ESS agrees with ArviZ at Stan's 5 %/95 % quantiles; ArviZ 1.x defaults to 10 %/90 %).

## Running

```bash
# quick smoke test (minutes): short chains, no deterministic part, 5 coverage replicates
PYTHONPATH=$HOME/httk/src:. python -m experiments.full_experiment --out results/smoke \
    --skip-deterministic --iter-warmup 200 --iter-sampling 200 --coverage-reps 5

# full experiment (hours: deterministic ~10 min, NUTS per prior, then 2 x 100 coverage runs)
PYTHONPATH=$HOME/httk/src:. python -m experiments.full_experiment --out results/full

# rebuild figures and tables from saved results
PYTHONPATH=$HOME/httk/src:. python -m experiments.full_experiment --out results/full --replot
```

The energy grid is `results/dummy_spectra_truth.csv` (the deterministic `GRID_CSV`, m = 315) if it exists. Otherwise pass `--grid-csv`, or a uniform grid with `--n-points` points is written to `--out`. The defaults reproduce the reference spectrum of the report (gamma = 1e18, sigma = 0.1, seed 42). `--skip-deterministic`, `--skip-bayesian` and `--skip-coverage` leave parts out; `--priors laplace hierarchical_centred` uses the centred hierarchical model instead.

## Outputs (`--out`)

| File | Content |
|---|---|
| `deterministic/*` | Figs. 1–4 and Tables 1, 2 and 5 for this spectrum (`experiments.deterministic_results`) |
| `bayesian/ias.pdf` | IAS convergence and IAS MAP versus truth |
| `bayesian/states.pdf` | per state: 95 % CI, median, mean, MAP, truth; presence probabilities below |
| `bayesian/clusters.pdf` | the same for cluster sums of near-identical spectra |
| `bayesian/histograms.pdf` | marginals of the best and worst determined state, a cluster sum, and one joint pair |
| `bayesian/spectrum_band.pdf` | fitted spectrum with credible band and posterior predictive band |
| `bayesian/diagnostics_<prior>.pdf` | traces of the slowest quantities, autocorrelations, R-hat over all components |
| `bayesian/table_sampler.tex` | Remark 4.21 items 1, 2, 3 and 5 for both posteriors |
| `bayesian/table_metrics.tex` | MAPs, posterior means and medians on the metrics of Tables 1–2, plus detection and interval coverage |
| `bayesian/table_states_<prior>.tex` | per state: truth, MAP, mean ± sd, median, 95 % CI, P(present) |
| `bayesian/summary.json` | every number above, plus the check of our Stan-algorithm diagnostics against CmdStan |
| `bayesian/<prior>_draws.npz`, `stan_csv/` | full chains (sampling phase), sampler columns, CmdStan output |
| `coverage/coverage.pdf`, `table_coverage.tex` | calibration curves and rank histograms for both priors |
| `coverage/coverage_<prior>.json` | per-replicate records (checkpointed after every replicate) |

## Tested here

Without CmdStan: the QP solver of the IAS against SciPy (difference 3e-13); IAS on the real forward model (monotone objective, 7 iterations); all diagnostics against ArviZ and an AR(1) process with known autocorrelation time; the coverage code with an exact Gibbs sampler on a well-mixing toy problem (coverage at 50/80/90/95 % within Monte Carlo error, flat rank histograms); the whole pipeline end to end, with a stand-in sampler in place of Stan. The Stan programs and `bayesian/nuts.py` have not been run.
