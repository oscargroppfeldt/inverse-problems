"""Shared constants: physical constants, 4H-SiC host properties, model settings and paths.

Import names from here (``from constant import KT``) rather than redefining them.
Experiment-specific settings (noise levels, seeds, prior scale gamma, DP tau,
plot styles) stay in the experiment scripts.

This module must not import anything beyond the standard library, so that it
can be used without httk or other heavy dependencies.
"""

from pathlib import Path

# ---------------------------------------------------------------- paths ----
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RESULTS_DIR = PROJECT_DIR / "results"

TDM_CSV = DATA_DIR / "all_tdms_no_ipr.csv"                 # written by forward_model.compute_tdms
FORMATION_ENERGY_CSV = DATA_DIR / "formation_energy_consts.csv"
EXP_CSV = RESULTS_DIR / "dummy_spectra.csv"                # default spectrum to fit
PRIOR_JSON = PROJECT_DIR / "prior.json"

# ------------------------------------------------- physical constants (SI) ----
EPSILON_0 = 8.8541878128e-12      # F/m
H_BAR = 1.054571817e-34           # J s
SPEED_OF_LIGHT = 299792458.0      # m/s
K_B = 8.617333262e-5              # eV/K

# --------------------------------------------------------- unit conversions ----
EV_TO_J = 1.602176634e-19         # J/eV
NM_TO_EV = 1239.841984            # E [eV] = NM_TO_EV / lambda [nm]
DEBYE_TO_CM = 3.33564e-30         # C m per Debye
M2_TO_CM2 = 1e4

# ---------------------------------------------------- host material: 4H-SiC ----
HOST_VBM = 8.0243                 # eV, absolute (PBE)
HOST_CBM = 10.2465                # eV, absolute (PBE)
BANDGAP = HOST_CBM - HOST_VBM     # eV
DIELECTRIC_CONSTANT = 8.6
REFRACTIVE_INDEX = 2.6473

# Local-field correction factors
L_Lorentz = (DIELECTRIC_CONSTANT + 2) / 3
L_Onsager = 3 * DIELECTRIC_CONSTANT / (2 * DIELECTRIC_CONSTANT + 1)
L_Macro = 1.0

# ----------------------------------------------------------- model settings ----
TEMPERATURE = 1500                # K, formation temperature
KT = K_B * TEMPERATURE            # eV; Boltzmann factor in the formation-energy weights
LINE_WIDTH = KT                   # eV; Gaussian line width (sigma) in the forward model
MAX_FORMATION_WEIGHT_LOG = 50.0   # cap the log inverse-Boltzmann penalty

DEPTH = 500e-6 * 1e2              # sample thickness: 500 um in cm
MIN_ENERGY_EV = 1.75              # fitting window
MAX_ENERGY_EV = 3.15              # below the 4H-SiC gap (~3.26 eV) to exclude band-edge absorption
CONCENTRATION_THRESHOLD = 1e10    # cm^-3
MEASUREMENT_NOISE = 0.1           # cm^-1; replace with an experimental estimate
MU_LIMIT = 0.1                    # Debye; transitions with |mu| < MU_LIMIT are ignored
LOCAL_FIELD = L_Onsager
POLARIZATION = "par_c"

# Transition kinds; their order defines the integer codes used in forward_model.create_abs
KIND_VB_DEF = "vb-def"            # valence band -> in-gap defect level
KIND_DEF_CB = "def-cb"            # in-gap defect level -> conduction band
KIND_DEF_DEF = "def-def"          # in-gap -> in-gap
KINDS = (KIND_VB_DEF, KIND_DEF_CB, KIND_DEF_DEF)
