"""Generate a random defect mixture using the same absorption model as match.py.

Example (sigma is the noise standard deviation in cm^-1, not a line width)::

    python3 create_dummy_spectra.py --n-defects 5 --sigma 0.1 --seed 42

Defects are sampled without replacement from those with an optically active
transition in the 1.75--3.15 eV fitting window. Optionally, a formation-energy
cutoff (using match.py's convention) further filters those defects; the cutoff
can be evaluated over a Fermi-level interval. Concentrations are log-uniform
between --concentration-min and --concentration-max (cm^-3). Line centres use
the prior's corrections and HSE offsets; other residual shifts are zero.

Outputs, named from --output (default dummy_spectra.csv):
  dummy_spectra.csv: absorption (%) and wavelength (nm), as read by match.py.
  dummy_spectra_components.csv: selected keys, states, concentrations and shifts.
  dummy_spectra_truth.csv: energy, clean alpha and raw noisy alpha (cm^-1).
  dummy_spectra.png: clean and noisy absorption coefficients versus energy.

The plot is saved by default. Use --show to also display it, or --no-plot to
generate only the CSV files. Plotting requires Matplotlib.

Independent N(0, sigma^2) noise is added to alpha before converting to percent
absorption. Only the experimental-format CSV is clipped to 0 <= absorption <
100; the truth CSV preserves the Gaussian noise, including negative values.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from create_abs import KINDS, L_Onsager, broaden, load_sticks

DATA_DIR = Path(__file__).resolve().parent
DEPTH = 500e-6 * 1e2  # 500 um in cm; matches match.py
NM_TO_EV = 1239.841984
MIN_ENERGY_EV, MAX_ENERGY_EV = 1.75, 3.15
KT = 8.617333262e-5 * 300  # eV
BANDGAP = 10.2465 - 8.0243  # eV; must match compute_tdms.py and match.py
VBM = 8.0243


def load_energy_grid(path):
    """Use the experimental wavelengths, sorted by energy, in the fitting window."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 2 or not len(data):
        raise ValueError(f"{path} must have absorption (%) and wavelength (nm) columns")
    wavelengths = data[:, 1]
    if not np.all(np.isfinite(wavelengths)) or np.any(wavelengths <= 0):
        raise ValueError("Wavelengths must be finite and positive")
    E = np.sort(NM_TO_EV / wavelengths)
    E = E[(E > MIN_ENERGY_EV) & (E < MAX_ENERGY_EV)]
    if not len(E):
        raise ValueError(f"No wavelengths between {MIN_ENERGY_EV} and {MAX_ENERGY_EV} eV")
    return E


def load_prior(path):
    with open(path) as f:
        prior = json.load(f)
    if tuple(prior["kinds"]) != KINDS:
        raise ValueError("Prior kind ordering does not match create_abs.KINDS")
    mu = np.asarray(prior["mu_by_kind"], dtype=float)
    sigma_w = float(prior["sigma_w"])
    offsets = {label: float(delta) for label, delta in prior.get("hse_offsets", {}).items()}
    if mu.shape != (len(KINDS),) or not np.all(np.isfinite(mu)):
        raise ValueError("Prior mu_by_kind must contain one finite shift per kind")
    if not np.isfinite(sigma_w) or sigma_w < 0:
        raise ValueError("Prior sigma_w must be finite and nonnegative")
    if not all(np.isfinite(delta) for delta in offsets.values()):
        raise ValueError("Prior HSE offsets must be finite")
    return mu, float(np.hypot(KT, sigma_w)), offsets


def load_formation_energies(path, fermi_level):
    """Read formation energies using match.py's Fermi-level convention.

    ``fermi_level`` is measured from the valence-band maximum.  The CSV stores
    the formation-energy constant, so the charge-dependent term is added here.
    """
    if not np.isfinite(fermi_level) or not 0 <= fermi_level <= BANDGAP:
        raise ValueError(f"fermi_level must be finite and between 0 and {BANDGAP:g} eV")
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        if not rows.fieldnames:
            raise ValueError(f"{path} must have a header")
        fields_lower = {name.lower(): name for name in rows.fieldnames}
        energy_field = next((fields_lower[name] for name in
                             ("formation_energy", "formation energy", "energy",
                              "formation_energy_const")
                             if name in fields_lower), None)
        key_field = fields_lower.get("key")
        state_field = fields_lower.get("state")
        if energy_field is None or key_field is None or state_field is None:
            raise ValueError(f"{path} must contain key, state, and formation_energy columns")

        energies = {}
        for row in rows:
            state = row[state_field].strip()
            charge_match = re.match(r"c((?:[pn])?)(\d+)", state)
            try:
                if charge_match is None:
                    raise ValueError("invalid charge state")
                charge = int(charge_match.group(2))
                if charge_match.group(1) == "n":
                    charge = -charge
                energies[(row[key_field].strip(), state)] = (
                    float(row[energy_field]) + charge * (VBM + fermi_level)
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid formation energy row in {path}: {row}") from exc
    return energies


def generate_spectrum(E, sticks, mu, width, offsets, n_defects=5,
                      concentration_min=1e15, concentration_max=1e17,
                      sigma=0.1, seed=None, formation_energies=None,
                      formation_energy_max=None):
    """Return clean alpha, noisy alpha and the sampled mixture's ground truth."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative")
    if not np.isfinite(width) or width <= 0:
        raise ValueError("width must be finite and positive")
    if (not np.isfinite(concentration_min) or not np.isfinite(concentration_max)
            or not 0 < concentration_min <= concentration_max):
        raise ValueError("Concentrations must satisfy 0 < minimum <= maximum and be finite")
    if n_defects < 1:
        raise ValueError("n_defects must be positive")
    if formation_energy_max is not None and (
            not np.isfinite(formation_energy_max)):
        raise ValueError("formation_energy_max must be finite")
    if formation_energies is not None and formation_energy_max is None:
        raise ValueError("formation_energy_max is required with formation_energies")

    candidates = []
    for group in sorted(sticks):
        st = sticks[group]
        delta = offsets.get("_".join(group), 0.0)
        centers = st.E + mu[st.kind] + delta
        if np.any((st.S > 0) & (centers >= E.min()) & (centers <= E.max())):
            candidates.append(group)
    if formation_energies is not None:
        candidates = [group for group in candidates
                      if formation_energies.get(group, np.inf) <= formation_energy_max]
        if not candidates:
            raise ValueError("No optically active defects meet the formation-energy cutoff")
    if n_defects > len(candidates):
        raise ValueError(f"Requested {n_defects} defects, but only {len(candidates)} "
                         "have active transitions in the energy window")

    # Separate streams keep the mixture and the noise reproducible independently.
    mixture_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(mixture_seed)
    chosen = rng.choice(len(candidates), size=n_defects, replace=False)
    concentrations = 10.0 ** rng.uniform(np.log10(concentration_min),
                                        np.log10(concentration_max), n_defects)
    clean = np.zeros_like(E, dtype=float)
    components = []
    for index, concentration in zip(chosen, concentrations):
        key, state = candidates[index]
        delta = offsets.get(f"{key}_{state}", 0.0)
        clean += concentration * broaden(E, sticks[(key, state)], mu, delta, width)
        components.append({"key": key, "state": state,
                           "concentration": float(concentration), "delta": delta})
    noisy = clean + np.random.default_rng(noise_seed).normal(0.0, sigma, len(E))
    if not np.all(np.isfinite(noisy)):
        raise ValueError("Generated absorption is not finite; reduce concentrations or sigma")
    return clean, noisy, components


def save_spectrum(output, E, clean, noisy, components):
    """Save matcher input and ground truth; return paths and clipped point count."""
    output = Path(output)
    components_path = output.with_name(output.stem + "_components.csv")
    truth_path = output.with_name(output.stem + "_truth.csv")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Clipping before expm1 avoids overflow for very negative noisy alpha.
    absorption = -100.0 * np.expm1(-DEPTH * np.maximum(noisy, 0.0))
    clipped = int(np.count_nonzero((noisy < 0) | (absorption >= 100.0)))
    absorption = np.minimum(absorption, np.nextafter(100.0, 0.0))
    np.savetxt(output, np.column_stack((absorption, NM_TO_EV / E)), delimiter=",",
               header="abs (%),lambda (nm)", comments="")
    np.savetxt(truth_path, np.column_stack((E, clean, noisy)), delimiter=",",
               header="energy (eV),alpha_clean (cm^-1),alpha_noisy (cm^-1)", comments="")
    with open(components_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "state", "concentration", "delta"])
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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sigma", type=float, default=0.1,
                        help="Gaussian noise standard deviation in cm^-1 (default: 0.1; 0 disables noise)")
    parser.add_argument("--n-defects", type=int, default=5,
                        help="Number of distinct defects in the mixture (default: 5)")
    parser.add_argument("--seed", type=int, help="Nonnegative random seed for reproducibility")
    parser.add_argument("--concentration-min", type=float, default=1e15,
                        help="Minimum concentration in cm^-3 (default: 1e15)")
    parser.add_argument("--concentration-max", type=float, default=1e19,
                        help="Maximum concentration in cm^-3 (default: 1e19)")
    parser.add_argument("--width", type=float,
                        help="Gaussian line width in eV (default: hypot(kT, prior sigma_w))")
    parser.add_argument("--tdm-csv", type=Path, default=DATA_DIR / "all_tdms_no_ipr.csv")
    parser.add_argument("--prior", type=Path, default=DATA_DIR / "prior.json")
    parser.add_argument("--formation-energy-csv", type=Path,
                        default=DATA_DIR / "formation_energy_consts.csv",
                        help="Formation-energy constants used to filter defects")
    parser.add_argument("--formation-energy-max", type=float,
                        help="Keep defects with formation energy at most this value (eV); "
                             "enables formation-energy selection")
    parser.add_argument("--fermi-level", type=float,
                        help=f"Fermi level from the VBM in eV (default: {BANDGAP / 2:g})")
    parser.add_argument("--fermi-level-wiggle", type=float, default=0.0,
                        help="Allow this Fermi-level wiggle when applying the cutoff (eV)")
    parser.add_argument("--grid-csv", type=Path, default=DATA_DIR / "N_abs.csv",
                        help="Experimental-format CSV supplying the wavelength grid")
    parser.add_argument("--output", type=Path, default=Path("dummy_spectra.csv"))
    plotting = parser.add_mutually_exclusive_group()
    plotting.add_argument("--show", action="store_true",
                          help="Also display the saved plot in a window")
    plotting.add_argument("--plot", action="store_true",
                          help="Skip plotting and generate only CSV files")
    args = parser.parse_args()
    plot_path = args.output.with_suffix(".png")

    try:
        # Check CLI values before reading the transition table.
        if not np.isfinite(args.sigma) or args.sigma < 0:
            raise ValueError("sigma must be finite and nonnegative")
        if args.seed is not None and args.seed < 0:
            raise ValueError("seed must be nonnegative")
        if args.n_defects < 1:
            raise ValueError("n_defects must be positive")
        fermi_level = BANDGAP / 2 if args.fermi_level is None else args.fermi_level
        if (not np.isfinite(fermi_level) or not 0 <= fermi_level <= BANDGAP):
            raise ValueError(f"fermi-level must be between 0 and {BANDGAP:g} eV")
        if not np.isfinite(args.fermi_level_wiggle) or args.fermi_level_wiggle < 0:
            raise ValueError("fermi-level-wiggle must be finite and nonnegative")
        if args.fermi_level_wiggle > min(fermi_level, BANDGAP - fermi_level):
            raise ValueError("fermi-level-wiggle must stay within the band gap")
        if (not np.isfinite(args.concentration_min) or not np.isfinite(args.concentration_max)
                or not 0 < args.concentration_min <= args.concentration_max):
            raise ValueError("Concentrations must satisfy 0 < minimum <= maximum and be finite")
        E = load_energy_grid(args.grid_csv)
        mu, default_width, offsets = load_prior(args.prior)
        width = default_width if args.width is None else args.width
        if not np.isfinite(width) or width <= 0:
            raise ValueError("width must be finite and positive")
        sticks = load_sticks(args.tdm_csv, local_field=L_Onsager, polarization="par_c")
        formation_energies = None
        if args.formation_energy_max is not None:
            # A cutoff is accepted anywhere in the requested Fermi-level
            # interval; this is the intended wiggle-room semantics.
            fermi_levels = (fermi_level - args.fermi_level_wiggle,
                            fermi_level + args.fermi_level_wiggle)
            energy_by_level = [load_formation_energies(args.formation_energy_csv, level)
                               for level in fermi_levels]
            formation_energies = {
                group: min(energies.get(group, np.inf) for energies in energy_by_level)
                for group in sticks
            }
        clean, noisy, components = generate_spectrum(
            E, sticks, mu, width, offsets, args.n_defects,
            args.concentration_min, args.concentration_max, args.sigma, args.seed,
            formation_energies, args.formation_energy_max)
        inputs = (args.tdm_csv, args.prior, args.grid_csv, args.formation_energy_csv)
        outputs = (args.output, args.output.with_name(args.output.stem + "_components.csv"),
                   args.output.with_name(args.output.stem + "_truth.csv"))
        if args.plot:
            outputs += (plot_path,)
        if len({out.resolve() for out in outputs}) != len(outputs):
            raise ValueError("Spectrum, ground truth and plot must have distinct output paths")
        if any(out.resolve() == source.resolve() for out in outputs for source in inputs):
            raise ValueError("Output files must not overwrite input data")
        components_path, truth_path, clipped = save_spectrum(
            args.output, E, clean, noisy, components)
        if args.plot:
            plot_spectrum(plot_path, E, clean, noisy, args.sigma, show=args.show)
    except (OSError, ValueError, KeyError, ImportError) as exc:
        parser.error(str(exc))

    print(f"Generated {len(E)} points from {len(components)} defects; "
          f"sigma = {args.sigma:g} cm^-1, width = {width:.6g} eV, seed = {args.seed}")
    print(f"Spectrum: {args.output}\nComponents: {components_path}\nGround truth: {truth_path}")
    if args.plot:
        print(f"Plot: {plot_path}")
    if clipped:
        print(f"Warning: clipped {clipped} points to 0 <= absorption < 100% in {args.output}; "
              "the truth CSV retains the unmodified Gaussian noise.")


if __name__ == "__main__":
    main()
