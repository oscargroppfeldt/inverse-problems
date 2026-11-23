import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

EPSILON_0 = 8.8541878128e-12      # F/m
H_BAR = 1.054571817e-34           # J s
C = 299792458.0                   # m/s
EV_TO_J = 1.602176634e-19         # J/eV
DEBYE_TO_CM = 3.33564e-30         # C m
M2_TO_CM2 = 1e4

DIELECTRIC_CONSTANT = 8.6
N = 2.6473

L_Lorentz = (DIELECTRIC_CONSTANT + 2) / 3
L_Onsager = 3 * DIELECTRIC_CONSTANT / (2 * DIELECTRIC_CONSTANT + 1)
L_Macro = 1.0

# Integer codes for transition kinds; index into mu_by_kind arrays.
KINDS = ("vb-def", "def-cb", "def-def")
KIND_CODE = {kind: i for i, kind in enumerate(KINDS)}

MU_LIMIT = 0.1 # Debye; transitions with |mu| < MU_LIMIT are ignored in the cross section.

@dataclass(frozen=True)
class Sticks:
    """Stick spectrum of one (key, state). All arrays have equal length."""
    E: np.ndarray        # PBE transition energy (eV)
    S: np.ndarray        # integrated cross section, int sigma dE (eV cm^2)
    kind: np.ndarray     # int, index into KINDS
    spin: np.ndarray     # 1 or 2
    E_start: np.ndarray  # PBE eigenvalue of initial state (eV)
    E_end: np.ndarray    # PBE eigenvalue of final state (eV)

    def __len__(self):
        return len(self.E)


def dipole_sq(mux, muy, muz, polarization):
    """Effective |mu|^2 (Debye^2). Assumes z || c in the supercell.

    perp_c : unpolarized light with E perpendicular to c (normal incidence on a c-plane wafer)
    par_c  : E || c
    aligned: field parallel to the dipole (the old |mu|^2 behaviour; upper bound)
    """
    if polarization == "perp_c":
        return 0.5 * (np.abs(mux)**2 + np.abs(muy)**2)
    if polarization == "par_c":
        return np.abs(muz)**2
    if polarization == "aligned":
        return np.abs(mux)**2 + np.abs(muy)**2 + np.abs(muz)**2
    raise ValueError(f"Unknown polarization '{polarization}'")


def integrated_cross_section(E_eV, mu2_debye2, local_field):
    """int sigma dE = pi L^2 E |mu|^2 / (n eps0 hbar c), returned in eV cm^2."""
    S_J = (
        local_field**2
        * np.pi * (E_eV * EV_TO_J)
        * (mu2_debye2 * DEBYE_TO_CM**2)
        / (N * EPSILON_0 * H_BAR * C)
    )
    S_J = np.where(mu2_debye2 < MU_LIMIT**2, 0.0, S_J)
    return S_J / EV_TO_J * M2_TO_CM2


def load_sticks(csv_path=DATA_DIR / "all_tdms_no_ipr.csv", local_field=L_Onsager, polarization="par_c"):
    """Return {(key, state): Sticks}. Keys and states are strings."""
    groups = defaultdict(list)
    seen = set()
    with open(csv_path, newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            uid = (row["key"], row["state"], row["spin"],
                   row["transition_start"], row["transition_end"])
            if uid in seen:
                raise ValueError(f"Duplicate transition {uid} in {csv_path}")
            seen.add(uid)
            groups[(row["key"], row["state"])].append(row)

    sticks = {}
    for group, rows in groups.items():
        E = np.array([float(r["dE"]) for r in rows])
        mux, muy, muz = (np.array([complex(r[c]) for r in rows]) for c in ("tdmx", "tdmy", "tdmz"))
        sticks[group] = Sticks(
            E=E,
            S=integrated_cross_section(E, dipole_sq(mux, muy, muz, polarization), local_field),
            kind=np.array([KIND_CODE[r["kind"]] for r in rows], dtype=int),
            spin=np.array([int(r["spin"]) for r in rows], dtype=int),
            E_start=np.array([float(r["E_start"]) for r in rows]),
            E_end=np.array([float(r["E_end"]) for r in rows]),
        )
    return sticks


def broaden(E_grid, sticks, mu_by_kind, delta, width, return_grad=False):
    """sigma_d(E; delta) in cm^2, Gaussian lines centred at E_t + mu_kind + delta.

    mu_by_kind: array of systematic PBE->HSE shifts, indexed by KIND_CODE (eV).
    delta:      scalar residual shift for this (key, state) (eV).
    If return_grad, also return d sigma / d delta.
    """
    centers = sticks.E + mu_by_kind[sticks.kind] + delta
    x = (E_grid[:, None] - centers[None, :]) / width
    g = np.exp(-0.5 * x**2) / (np.sqrt(2 * np.pi) * width)
    sigma = g @ sticks.S
    if not return_grad:
        return sigma
    return sigma, (g * x / width) @ sticks.S


if __name__ == "__main__":
    # Sanity check: integral of the broadened spectrum equals sum of S (the old TODO).
    sticks = load_sticks()
    mu0 = np.zeros(len(KINDS))
    E_fine = np.linspace(0.0, 6.0, 60001)
    for group, st in list(sticks.items())[:5]:
        integral = np.trapz(broaden(E_fine, st, mu0, 0.0, 0.0258), E_fine)
        print(group, len(st), f"sum S = {st.S.sum():.4e}", f"integral = {integral:.4e}")
