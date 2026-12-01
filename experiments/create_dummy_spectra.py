"""Generate spectra from the solvers' nonnegative weighted-Laplace model.

Example (gamma is a concentration scale in cm^-3)::

    python -m experiments.create_dummy_spectra --gamma 1e18 --seed 42

Every (key, state) in the solver model receives an independent concentration
c[i] ~ Exponential(scale=gamma / weights[i]). The weights use the solver's
mid-gap formation energies and capped inverse relative Boltzmann abundances.
These continuous prior draws do not impose an exact number of nonzero defects.
The clean spectrum is A @ c in physical units, with the same 1500 K Gaussian
line width, unshifted transitions, polarization and local-field correction as
the solvers. Independent N(0, sigma^2) noise is added to alpha in cm^-1.

Supply --gamma or --lambda (gamma = sigma^2 / lambda); inference normally
estimates this scale from data, so there is no fixed solver default to copy.
Use --grid-csv to reuse a spectrum's grid, or --n-points for a uniform energy
grid strictly inside the solver's fitting window (default: 400 points).

Outputs, named from --output (default results/dummy_spectra.csv):
  dummy_spectra.csv: absorption (%) and wavelength (nm), clipped to [0, 100).
  dummy_spectra_components.csv: all states, concentrations, energies and weights.
  dummy_spectra_truth.csv: energy, clean alpha and raw noisy alpha (cm^-1).
  dummy_spectra_settings.json: model parameters and input paths.
  dummy_spectra.png: optional plot (--plot; --show also displays it).

Fit the raw *_truth.csv to retain the solver's Gaussian-noise assumption.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bayesian.priors import sample_laplace
from constant import (
    BANDGAP, DEPTH, EXP_CSV, FORMATION_ENERGY_CSV, KT, LOCAL_FIELD,
    MAX_ENERGY_EV, MAX_FORMATION_WEIGHT_LOG, MEASUREMENT_NOISE, MIN_ENERGY_EV,
    NM_TO_EV, POLARIZATION, TDM_CSV,
)
from deterministic.solve import load_experiment, load_forward_model


def load_energy_grid(path):
    """Read the solver's sorted, unbinned grid from either supported CSV format."""
    return load_experiment(path)[0]


def generate_spectrum(A, constants, weights, gamma, sigma=MEASUREMENT_NOISE, seed=None):
    """Draw physical concentrations from the prior, then add Gaussian noise.

    A, constants and weights must be in the order returned by load_forward_model.
    No column normalization is applied: gamma / weights has units of cm^-3.
    Return clean alpha, raw noisy alpha and one component record per state.
    """
    A = np.asarray(A, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (A.ndim != 2 or min(A.shape) == 0 or A.shape[1] != len(constants)
            or not np.all(np.isfinite(A))):
        raise ValueError("A must be a nonempty finite matrix with one column per state")
    if (weights.shape != (len(constants),) or not np.all(np.isfinite(weights))
            or np.any(weights <= 0)):
        raise ValueError("weights must contain one finite positive value per state")
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")

    # Changing the noise level leaves the concentrations and clean signal fixed.
    mixture_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
    concentrations = sample_laplace(
        len(constants), gamma, weights=weights, nonnegative=True,
        rng=np.random.default_rng(mixture_seed),
    )[0]
    clean = A @ concentrations
    noisy = clean + np.random.default_rng(noise_seed).normal(0.0, sigma, A.shape[0])
    if not np.all(np.isfinite(noisy)):
        raise ValueError("Generated absorption is not finite; reduce gamma or sigma")
    components = [
        {"key": key, "state": state, "concentration": float(concentration),
         "formation_energy": float(energy), "weight": float(weight)}
        for ((key, state), energy), concentration, weight in
        zip(constants.items(), concentrations, weights)
    ]
    return clean, noisy, components


def save_spectrum(output, E, clean, noisy, components):
    """Save solver input and ground truth; return paths and clipped point count."""
    output = Path(output)
    components_path = output.with_name(output.stem + "_components.csv")
    truth_path = output.with_name(output.stem + "_truth.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    # The percentage export is physical but cannot preserve all Gaussian draws.
    absorption = -100.0 * np.expm1(-DEPTH * np.maximum(noisy, 0.0))
    clipped = int(np.count_nonzero((noisy < 0) | (absorption >= 100.0)))
    absorption = np.minimum(absorption, np.nextafter(100.0, 0.0))
    np.savetxt(output, np.column_stack((absorption, NM_TO_EV / E)), delimiter=",",
               header="abs (%),lambda (nm)", comments="")
    np.savetxt(truth_path, np.column_stack((E, clean, noisy)), delimiter=",",
               header="energy (eV),alpha_clean (cm^-1),alpha_noisy (cm^-1)", comments="")
    with open(components_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "key", "state", "concentration", "formation_energy", "weight",
        ])
        writer.writeheader()
        writer.writerows(components)
    return components_path, truth_path, clipped


def plot_spectrum(path, E, clean, noisy, sigma, show=False):
    """Save the clean spectrum and raw noisy samples, optionally displaying them."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    ax.plot(E, noisy, ".", color="tab:blue", markersize=4, alpha=0.65,
            label="Noisy spectrum (unclipped)")
    ax.plot(E, clean, color="black", linewidth=1.8, label="Clean spectrum")
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(r"Absorption coefficient $\alpha$ (cm$^{-1}$)")
    ax.set_title(rf"Synthetic spectrum: noise $\sigma = {sigma:g}$ cm$^{{-1}}$")
    ax.grid(alpha=0.2)
    ax.legend()
    try:
        fig.savefig(path, dpi=200)
        if show:
            plt.show()
    finally:
        plt.close(fig)


def _nonnegative_float(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return value


def _positive_float(value):
    value = _nonnegative_float(value)
    if value == 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    scale = parser.add_mutually_exclusive_group(required=True)
    scale.add_argument("--gamma", type=_positive_float,
                       help="Physical prior scale in cm^-3; mean c[i] = gamma / weights[i]")
    scale.add_argument("--lambda", dest="lam", type=_positive_float,
                       help="Unscaled solver penalty; gamma = sigma^2 / lambda (requires sigma > 0)")
    parser.add_argument("--sigma", type=_nonnegative_float, default=MEASUREMENT_NOISE,
                        help="Gaussian noise standard deviation in cm^-1 (default: %(default)s; 0 disables noise)")
    parser.add_argument("--seed", type=int, help="Nonnegative random seed for reproducibility")
    grid = parser.add_mutually_exclusive_group()
    grid.add_argument("--grid-csv", type=Path,
                      help="Experimental or raw truth CSV supplying the solver's energy grid")
    grid.add_argument("--n-points", type=int, default=400,
                      help="Uniform grid size inside the fitting window (default: %(default)s)")
    parser.add_argument("--tdm-csv", type=Path, default=TDM_CSV)
    parser.add_argument("--formation-energy-csv", type=Path, default=FORMATION_ENERGY_CSV)
    parser.add_argument("--output", type=Path, default=EXP_CSV)
    parser.add_argument("--plot", action="store_true", help="Save a plot alongside the CSV files")
    parser.add_argument("--show", action="store_true", help="Save and display the plot")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.n_points < 1:
        parser.error("n-points must be positive")
    if args.lam is not None and args.sigma == 0:
        parser.error("--lambda requires sigma > 0; use --gamma for a noiseless spectrum")
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a .csv path")
    make_plot = args.plot or args.show
    plot_path = args.output.with_suffix(".png")
    settings_path = args.output.with_name(args.output.stem + "_settings.json")
    outputs = [args.output, settings_path,
               args.output.with_name(args.output.stem + "_components.csv"),
               args.output.with_name(args.output.stem + "_truth.csv")]
    if make_plot:
        outputs.append(plot_path)
    inputs = [args.tdm_csv, args.formation_energy_csv]
    if args.grid_csv is not None:
        inputs.append(args.grid_csv)
    if any(out.resolve() == source.resolve() for out in outputs for source in inputs):
        parser.error("Output files must not overwrite input data")

    try:
        gamma = args.gamma if args.gamma is not None else args.sigma**2 / args.lam
        if not np.isfinite(gamma) or gamma <= 0:
            raise ValueError("gamma = sigma^2 / lambda must be finite and positive")
        E = (load_energy_grid(args.grid_csv) if args.grid_csv is not None else
             np.linspace(MIN_ENERGY_EV, MAX_ENERGY_EV, args.n_points + 2)[1:-1])
        A, constants, weights = load_forward_model(E, args.tdm_csv, args.formation_energy_csv)
        clean, noisy, components = generate_spectrum(
            A, constants, weights, gamma, sigma=args.sigma, seed=args.seed,
        )
        components_path, truth_path, clipped = save_spectrum(
            args.output, E, clean, noisy, components,
        )
        settings = {
            "prior": "laplace", "nonnegative": True, "gamma": gamma,
            "lambda": args.sigma**2 / gamma, "sigma": args.sigma, "seed": args.seed,
            "concentration_units": "cm^-3", "width_eV": KT, "formation_kT_eV": KT,
            "fermi_level_eV": BANDGAP / 2, "polarization": POLARIZATION,
            "local_field": LOCAL_FIELD, "max_formation_weight_log": MAX_FORMATION_WEIGHT_LOG,
            "depth_cm": DEPTH, "energy_window_eV": [MIN_ENERGY_EV, MAX_ENERGY_EV],
            "n_points": len(E), "n_states": len(constants),
            "tdm_csv": str(args.tdm_csv.resolve()),
            "formation_energy_csv": str(args.formation_energy_csv.resolve()),
            "grid_csv": str(args.grid_csv.resolve()) if args.grid_csv is not None else None,
            "clipped_percentage_points": clipped,
        }
        settings_path.write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
        if make_plot:
            plot_spectrum(plot_path, E, clean, noisy, args.sigma, show=args.show)
    except (OSError, ValueError, KeyError, ImportError, OverflowError) as exc:
        parser.error(str(exc))

    print(f"Generated {len(E)} points from {len(components)} defect states; "
          f"gamma = {gamma:.6g} cm^-3, sigma = {args.sigma:g} cm^-1, "
          f"width = {KT:.6g} eV, seed = {args.seed}")
    print(f"Spectrum: {args.output}\nComponents: {components_path}\nGround truth: {truth_path}")
    print(f"Settings: {settings_path}")
    if make_plot:
        print(f"Plot: {plot_path}")
    if clipped:
        print(f"Clipped {clipped} points to 0 <= absorption < 100% in the percentage export.")
    print(f"Use --spectrum {truth_path} when fitting to preserve the Gaussian noise.")


if __name__ == "__main__":
    main()
