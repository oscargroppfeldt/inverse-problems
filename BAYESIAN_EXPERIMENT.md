# Bayesian experiment

Open `experiments/full_experiment.ipynb` and run the cells from top to bottom. Each step cell sets its parameters, calls one function and saves its result in `results/full_experiment/`. Rerunning a cell loads the saved result instead of recomputing it; set `RERUN = True` in the setup cell to recompute. Use a new output folder when you change gamma, sigma, the seed or the grid.

| Notebook step | Function | Module |
|---|---|---|
| 1 Forward model | `Problem.from_deterministic` | `bayesian/problem.py` |
| 2 Spectrum and deterministic experiment | `run_reference`, `outputs_reference` | `experiments/deterministic_results.py` (unchanged) |
| 3 IAS MAP | `ias_map` | `bayesian/ias.py` |
| 4 NUTS | `run_nuts` | `bayesian/nuts.py`, `bayesian/stan/*.stan` |
| 5 Posterior summaries | `summarize`, `reported_states` | `bayesian/posterior.py` |
| 6 Diagnostics | `diagnose` | `bayesian/posterior.py`, `bayesian/diagnostics.py` |
| 7 Figures and tables | `fig_*`, `table_*` | `bayesian/plots.py`, `bayesian/tables.py` |
| 8 Coverage | `run_coverage` | `bayesian/coverage.py` |
| saving | `cached`, `save`, `save_json` | `bayesian/storage.py` |

## Dependencies

NumPy, SciPy, Matplotlib, pandas, Jupyter, `cmdstanpy` and CmdStan >= 2.33 (`python -c "import cmdstanpy; cmdstanpy.install_cmdstan()"`). `httk` must be importable; set `HTTK_SRC` in the setup cell. Add `bayesian/stan/*` executables (the compiled models, files without the `.stan` suffix) and `results/` to `.gitignore`.
