# Inverse problems

Existing code is organized by responsibility:

```text
forward_model/
    create_abs.py           # Transition sticks and absorption cross sections
    compute_tdms.py         # Transition dipoles from WAVECAR files
deterministic/
    solver.py               # FISTA solvers
    solve.py                # Concentration fitting
bayesian/
    models.py               # Formation weights and consistent column scaling
    priors.py               # Weighted Laplace, half-normal and inverse-gamma draws
    sampling.py             # Nonnegative Gibbs samplers
    solve.py                # Bayesian concentration fitting and saved chains
experiments/
    create_dummy_spectra.py # Synthetic mixtures and ground truth
    formation_energy.py    # Formation-energy evaluation and histograms
results/                   # Generated spectra and fit outputs
data/all_tdms_no_ipr.csv    # Shared transition data
data/formation_energy_consts.csv # Shared formation energy data
```

The Bayesian samplers are available as Python functions and through
`python -m bayesian.solve`. Prior-comparison
and spectral-overlap experiments are not implemented.

Run the modules from the project root using a Python environment with NumPy and SciPy installed
(Matplotlib is needed for plots; httk only for `forward_model.compute_tdms`). Shared physical
constants, host properties, model settings and default paths are defined in `constant.py`:

```bash
python3 -m deterministic.solve
python3 -m experiments.formation_energy
python3 -m forward_model.create_abs
python3 -m forward_model.compute_tdms
```

The transition-dipole command reads the configured external WAVECAR directory
and writes `data/all_tdms_no_ipr.csv`. The deterministic fit
reads `results/dummy_spectra.csv` and prints fitted concentrations; its existing
external defect-database path remains configured in `deterministic/solve.py`.

Generate a synthetic spectrum from the same forward model and nonnegative
weighted-Laplace prior used by the deterministic and default Bayesian solvers:

```bash
conda activate adaq3
python -m experiments.create_dummy_spectra \
    --gamma 1e18 --sigma 0.1 --seed 42 \
    --output results/example_spectra.csv \
    --plot

python -m deterministic.solve --spectrum results/example_spectra_truth.csv
```

Every defect state receives an independent exponential concentration with
mean `gamma / weights[i]` in cm^-3. Formation energies are evaluated at mid-gap;
weights, state ordering, the 1500 K line width, unshifted transition energies,
polarization and local-field correction come from the shared solver setup.
The old fixed defect count, log-uniform concentration bounds, formation-energy
cutoff and width/Fermi-level overrides have been removed.

`--gamma` is an explicit physical prior scale; `1e18` above is an example,
not a fitted value. Alternatively, use `--lambda` with positive `--sigma` to
set `gamma = sigma**2 / lambda` in the solver's unscaled convention. The
solver normally estimates this scale from observations. For Bayesian recovery
at the generating scale, pass the same `--gamma` and `--sigma` to
`python -m bayesian.solve`. Use `--gamma` with `--sigma 0` for noiseless data.

The default grid has 400 points strictly inside the 1.75--3.15 eV fitting
window and needs no input spectrum. Set `--n-points` or use `--grid-csv` to
reuse an experimental or raw truth CSV's unbinned grid. The default output is
`results/dummy_spectra.csv`, with all component concentrations, a raw truth
CSV and model settings JSON beside it. Add `--plot` to save a plot, or
`--show` to save and display it.

Fit the **raw `*_truth.csv`**, which preserves the independent Gaussian noise
in absorption coefficient units. The percentage export is clipped to
`0 <= absorption < 100` and can change the noise distribution.
Explicit command-line paths are relative to the current working directory;
default data paths are resolved from the project root.

## Nonnegative Bayesian formulation and the deterministic MAP

Run Bayesian inference on a current spectrum from the project root:

```bash
python -m bayesian.solve \
    --spectrum path/to/current_spectrum.csv \
    --n-iter 5000 --burn-in 1000 --seed 42
```

The spectrum path is required; the old generated spectra are not selected
automatically. The CLI shares the deterministic forward-model setup and
accepts the same experimental or raw coefficient CSV formats. `--sigma`
sets the fixed noise standard deviation (default 0.1 cm^-1). Optional
`--tdm-csv` and `--formation-energy-csv` override the input tables.

The default prior is nonnegative weighted Laplace. Supply `--gamma` or
`--lambda` to fix its scale. If neither is given, the CLI runs the same
deterministic discrepancy search and uses `gamma = sigma**2 / lambda`.
Posterior intervals are conditional on this chosen scale; its uncertainty
is not sampled. To run the inverse-gamma hierarchy instead:

```bash
python -m bayesian.solve \
    --spectrum path/to/current_spectrum.csv \
    --prior invgamma --beta 2 --vartheta 1e36 \
    --n-iter 5000 --burn-in 1000 --seed 42
```

Here `1e36` is an example **physical variance scale**, in (cm^-3)^2;
choose it for your concentration range. The CLI requires an explicit
`--vartheta` for this prior and applies that common scale to all defects.
It does not introduce a formation-energy mapping for the inverse-gamma
hyperprior. Column normalization rescales its variances internally.

Each run writes `results/bayesian_PRIOR.csv` with posterior means, standard
deviations, medians and 95% equal-tail credible intervals in cm^-3, plus
`results/bayesian_PRIOR.npz` with full chains (including burn-in), defect
identifiers, the observations, the fitted posterior mean and JSON settings.
Laplace archives contain `tau`, the variance of weighted concentrations;
inverse-gamma archives contain `theta` in physical concentration-squared
units. Use `--output path/to/run.csv` for separate runs; rerunning the same
output path replaces both files. Retained iterations are correlated MCMC
draws, and the CLI does not automatically establish convergence.

```python
import json
import numpy as np

with np.load("results/bayesian_laplace.npz") as result:
    settings = json.loads(result["metadata"].item())
    samples = result["concentrations"][settings["burn_in"]:]
```

Use `python -m bayesian.solve --help` for all options.

Use `transform="identity"` (the default) for priors on concentrations. Both
Gibbs samplers default to `nonnegative=True`. Each iteration updates every
coefficient from its scalar truncated-normal posterior conditional, then
updates the variances. The chain is retained between sweeps; these are not
independent joint posterior draws. Discard burn-in and assess convergence
and effective sample size, especially for overlapping spectra. Set
`nonnegative=False` to use the original signed Gaussian updates.

For a diagonal matrix `E = diag(weights)` with positive weights, the
weighted half-normal/exponential hierarchy is

```text
weights[i] * c[i] | tau[i] ~ HalfNormal(underlying variance=tau[i])
tau[i] ~ Exponential(rate=1/(2*gamma**2))
```

After integrating out `tau`, the prior is
`p(c) ∝ exp(-weights @ c / gamma)` on `c >= 0`. Its marginal MAP minimizes

```text
0.5 * ||A @ c - S||² + lambda * weights @ c,   c >= 0
lambda = sigma**2 / gamma
```

`solver_FISTA_nn` solves this objective. `choose_lambda` solves internally
with noise-standardized data but returns `lambda` in the unscaled convention
above. If you instead supply already standardized data directly to a solver,
the penalty coefficient is `lambda / sigma**2 = 1 / gamma`.

Column normalization must also transform the weights. For example, with
`A`, `S`, `sigma`, positive physical concentration weights `weights` and a
positive unscaled regularization parameter `lam` already defined:

```python
import numpy as np
from bayesian.models import scale_columns
from bayesian.sampling import gibbs_laplace, gibbs_hierarchical
from deterministic.solver import solver_FISTA_nn

A_fit, weights_fit, scales = scale_columns(A, weights)
c_map = solver_FISTA_nn(A_fit, S, lam, weights_fit).ravel() / scales
draws, tau = gibbs_laplace(
    A_fit, S, sigma, gamma=sigma**2 / lam, n_iter=12000,
    weights=weights_fit, rng=np.random.default_rng(42),
)
concentration_draws = draws[2000:] / scales
```

The inverse-gamma model is separate:

```text
c[i] | theta[i] ~ HalfNormal(underlying variance=theta[i])
theta[i] ~ InvGamma(shape=beta[i], scale=vartheta[i])
theta[i] | c[i], S ~ InvGamma(beta[i]+1/2, vartheta[i]+c[i]**2/2)
```

`beta` and `vartheta` accept scalars or arrays. Common values do not encode
defect-specific formation energies: supply a chosen mapping to per-defect
scales. Larger `vartheta` allows larger concentrations. If sampling normalized
coefficients `x = scales * c`, multiply physical `vartheta` and any `theta0`
by `scales**2`, then divide coefficient draws by `scales`. The marginal prior
is proportional to `product((vartheta[i]+c[i]**2/2)**(-beta[i]-1/2))` on
`c >= 0`; its MAP is **not** the weighted-Laplace FISTA solution.

In these formulas `theta` is the underlying Gaussian **variance**, so prior
draws use `abs(rng.normal(0, sqrt(theta)))`. The half-normal's own variance
is `theta * (1 - 2/pi)`. Taking absolute values of posterior Gaussian draws
does not give the truncated posterior. Each coefficient needs its own latent
variance to reproduce the componentwise L1 prior.
