"""Run nonnegative Bayesian concentration inference: python -m bayesian.solve."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .models import scale_columns
from .sampling import gibbs_hierarchical, gibbs_laplace
from constant import (
    BANDGAP, FORMATION_ENERGY_CSV, KT, LOCAL_FIELD, MAX_FORMATION_WEIGHT_LOG,
    MEASUREMENT_NOISE, POLARIZATION, PROJECT_DIR, TDM_CSV,
)
from deterministic.solve import choose_lambda, load_problem


def _positive_float(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spectrum", type=Path, required=True,
                        help="Experimental absorption/wavelength CSV or a current raw *_truth.csv")
    parser.add_argument("--prior", choices=("laplace", "invgamma"), default="laplace")
    parser.add_argument("--sigma", type=_positive_float, default=MEASUREMENT_NOISE,
                        help="Fixed noise standard deviation in cm^-1 (default: %(default)s)")
    scale = parser.add_mutually_exclusive_group()
    scale.add_argument("--gamma", type=_positive_float, help="Laplace scale in physical concentration units")
    scale.add_argument("--lambda", dest="lam", type=_positive_float,
                       help="Unscaled deterministic penalty; gamma = sigma^2/lambda")
    parser.add_argument("--beta", type=_positive_float,
                        help="Inverse-gamma shape (default for invgamma: 2)")
    parser.add_argument("--vartheta", type=_positive_float,
                        help="Required for invgamma: common variance scale in (cm^-3)^2")
    parser.add_argument("--n-iter", type=int, default=5000,
                        help="Total iterations, including burn-in (default: %(default)s)")
    parser.add_argument("--burn-in", type=int, default=1000,
                        help="Initial iterations excluded from summaries (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tdm-csv", type=Path, default=TDM_CSV)
    parser.add_argument("--formation-energy-csv", type=Path, default=FORMATION_ENERGY_CSV)
    parser.add_argument("--output", type=Path,
                        help="Summary CSV path (default: results/bayesian_PRIOR.csv); also writes .npz")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n_iter < 2 or not 0 <= args.burn_in <= args.n_iter - 2:
        parser.error("n-iter must leave at least two iterations after burn-in")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.prior == "invgamma":
        if args.vartheta is None:
            parser.error("--prior invgamma requires --vartheta in physical concentration-squared units")
        if args.gamma is not None or args.lam is not None:
            parser.error("--gamma and --lambda apply only to the Laplace prior")
    elif args.beta is not None or args.vartheta is not None:
        parser.error("--beta and --vartheta apply only to --prior invgamma")

    output = args.output or PROJECT_DIR / "results" / f"bayesian_{args.prior}.csv"
    if output.suffix.lower() != ".csv":
        parser.error("--output must be a .csv path")
    archive = output.with_suffix(".npz")
    inputs = {p.resolve() for p in (args.spectrum, args.tdm_csv, args.formation_energy_csv)}
    if any(p.resolve() in inputs for p in (output, archive)):
        parser.error("output files must not overwrite input data")

    try:
        energy, observed, A, constants, weights = load_problem(
            args.spectrum, args.tdm_csv, args.formation_energy_csv,
        )
        A_fit, weights_fit, scales = scale_columns(A, weights)
        rng = np.random.default_rng(args.seed)
        gamma, lam, beta, vartheta = None, None, None, None
        if args.prior == "laplace":
            if args.gamma is not None:
                gamma, lam = args.gamma, args.sigma**2 / args.gamma
                scale_source = "gamma_argument"
            else:
                lam = args.lam
                scale_source = "lambda_argument"
                if lam is None:
                    print("Selecting lambda with the deterministic discrepancy search...", flush=True)
                    lam, _, _ = choose_lambda(A_fit, observed, weights_fit, args.sigma)
                    scale_source = "deterministic_discrepancy_search"
                if not np.isfinite(lam) or lam <= 0:
                    raise ValueError("The selected lambda is not positive; supply --gamma or --lambda explicitly")
                gamma = args.sigma**2 / lam
            print(f"Laplace prior: lambda={lam:.6g}, gamma={gamma:.6g}", flush=True)
        else:
            beta = 2.0 if args.beta is None else args.beta
            vartheta = args.vartheta
            scale_source = "common_vartheta_argument"
            print(f"Inverse-gamma prior: beta={beta:g}, common physical vartheta={vartheta:g}", flush=True)

        print(f"Sampling {args.n_iter} iterations for {A.shape[1]} concentrations "
              f"using {A.shape[0]} measurements (burn-in {args.burn_in})...", flush=True)
        if args.prior == "laplace":
            draws, latent = gibbs_laplace(
                A_fit, observed, args.sigma, gamma, args.n_iter,
                weights=weights_fit, rng=rng,
            )
            latent_name = "tau"
        else:
            draws, latent = gibbs_hierarchical(
                A_fit, observed, args.sigma, beta, vartheta * scales**2,
                args.n_iter, rng=rng,
            )
            latent /= scales**2
            latent_name = "theta"
        draws /= scales
        if not np.all(np.isfinite(draws)) or not np.all(np.isfinite(latent)):
            raise ValueError("Sampling produced nonfinite values; check the model scales")

        posterior = draws[args.burn_in:]
        mean, sd = posterior.mean(axis=0), posterior.std(axis=0, ddof=1)
        lower, median, upper = np.quantile(posterior, [0.025, 0.5, 0.975], axis=0)
        fitted = A @ mean
        chi2_per_point = float(np.mean(((fitted - observed) / args.sigma)**2))
        states = np.asarray(list(constants), dtype=str)
        metadata = {
            "prior": args.prior, "sigma": args.sigma, "gamma": gamma, "lambda": lam,
            "beta": beta, "vartheta": vartheta, "scale_source": scale_source,
            "n_iter": args.n_iter, "burn_in": args.burn_in, "seed": args.seed,
            "nonnegative": True, "transform": "identity",
            "concentration_units": "cm^-3", "credible_interval": 0.95,
            "latent_variance": "weighted concentration variance" if latent_name == "tau" else "concentration variance",
            "spectrum": str(args.spectrum.resolve()), "tdm_csv": str(args.tdm_csv.resolve()),
            "formation_energy_csv": str(args.formation_energy_csv.resolve()),
            "width_eV": KT, "formation_kT_eV": KT, "fermi_level_eV": BANDGAP / 2,
            "polarization": POLARIZATION, "local_field": LOCAL_FIELD,
            "max_formation_weight_log": MAX_FORMATION_WEIGHT_LOG,
            "posterior_mean_chi2_per_point": chi2_per_point,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["key", "state", "mean_cm^-3", "sd_cm^-3", "median_cm^-3",
                             "lower_95_cm^-3", "upper_95_cm^-3"])
            rows = zip(states, zip(mean, sd, median, lower, upper))
            writer.writerows((*state, *values) for state, values in
                             sorted(rows, key=lambda row: row[1][0], reverse=True))
        np.savez_compressed(
            archive, concentrations=draws, **{latent_name: latent},
            keys=states[:, 0], states=states[:, 1], column_scales=scales,
            formation_energies=np.asarray(list(constants.values())),
            **({"weights": weights} if args.prior == "laplace" else {}),
            energy_eV=energy, observed_alpha=observed, posterior_mean_alpha=fitted,
            metadata=np.asarray(json.dumps(metadata)),
        )
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))

    print(f"Retained {len(posterior)} iterations; posterior-mean chi^2 / point = {chi2_per_point:.6g}")
    print("Largest posterior means (cm^-3; 95% equal-tail credible intervals):")
    for i in np.argsort(mean)[-10:][::-1]:
        print(f"({states[i, 0]}, {states[i, 1]}): {mean[i]:.6g} [{lower[i]:.6g}, {upper[i]:.6g}]")
    print(f"Summary: {output}\nFull chain and settings: {archive}")
    print("Check chain mixing before interpreting the intervals; saved chains include burn-in.")


if __name__ == "__main__":
    main()
