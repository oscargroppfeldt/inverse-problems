import csv
import re
import sqlite3
import numpy as np

from solver import solver_FISTA_nn

from create_abs import KINDS, L_Onsager, broaden, load_sticks
from compute_tdms import BANDGAP, HOST_VBM, HOST_CBM

DEPTH = 500e-6 * 1e2              # 500 um in cm
NM_TO_EV = 1239.841984
MIN_ENERGY_EV = 1.75
MAX_ENERGY_EV = 3.15              # below the 4H-SiC gap (~3.26 eV) to exclude band-edge absorption
CONCENTRATION_THRESHOLD = 1e10    # cm^-3
KT = 8.617333262e-5 * 1500         # eV
MEASUREMENT_NOISE = 0.1           # cm^-1; replace with an experimental estimate
MAX_FORMATION_WEIGHT_LOG = 50.0   # avoid numerically negligible Boltzmann weights

EXP_CSV = "dummy_spectra.csv"
TDM_CSV = "all_tdms_no_ipr.csv"
PRIOR_JSON = "prior.json"
FORMATION_ENERGY_CSV = "formation_energy_consts.csv"
LOCAL_FIELD = L_Onsager           # must match fit_prior.py
POLARIZATION = "par_c"           # must match fit_prior.py

conn = sqlite3.connect("/dedur01/data/shared/ADAQ_data/4H-SiC/defects.sqlite")

# Utility to not have to look at defect-hash
def name_defect(key):
	row = conn.execute("SELECT defect_type FROM DefectInfo WHERE key = ? LIMIT 1", (key,)).fetchone()
	return row[0] if row and row[0] else f"unknown ({key})"


# Data fetching

def load_experiment(path=EXP_CSV, de=None):
	exp = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
	if exp.shape[1] != 2 or not np.all(np.isfinite(exp)):
		raise ValueError(f"{path} must contain finite absorption (%) and wavelength (nm) columns")
	abs_percent, wavelengths = exp.T
	if np.any(wavelengths <= 0) or np.any((abs_percent < 0) | (abs_percent >= 100)):
		raise ValueError("Wavelengths must be positive and 0 <= absorption (%) < 100")
	E = NM_TO_EV / wavelengths
	order = np.argsort(E)
	E, abs_percent = E[order], abs_percent[order]
	alpha = -np.log1p(-abs_percent / 100.0) / DEPTH
	mask = (E > MIN_ENERGY_EV) & (E < MAX_ENERGY_EV)
	if not np.any(mask):
		raise ValueError(f"No data between {MIN_ENERGY_EV} and {MAX_ENERGY_EV} eV")
	E, alpha = E[mask], alpha[mask]
	if de:  # bin-average to spacing de (eV); no information lost if de << line width
		bins = np.floor((E - E[0]) / de).astype(int)
		counts = np.bincount(bins)
		keep = counts > 0
		E = (np.bincount(bins, E)[keep] / counts[keep])
		alpha = (np.bincount(bins, alpha)[keep] / counts[keep])
	return E, alpha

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
					float(row[energy_field]) + charge * (HOST_VBM + fermi_level)
				)
			except (KeyError, TypeError, ValueError) as exc:
				raise ValueError(f"Invalid formation energy row in {path}: {row}") from exc
	return energies


def reorder_formation_energies_like_sticks(energies, path):
	"""Return formation energies in the row order used to load the sticks."""
	with open(path, newline="") as f:
		rows = csv.DictReader(f)
		if not rows.fieldnames:
			raise ValueError(f"{path} must have a header")
		fields_lower = {name.lower(): name for name in rows.fieldnames}
		key_field = next((fields_lower[name] for name in
						 ("key", "defect_key") if name in fields_lower), None)
		state_field = fields_lower.get("state")
		if key_field is None or state_field is None:
			raise ValueError(f"{path} must contain key and state columns")
		order = [(row[key_field].strip(), row[state_field].strip()) for row in rows]

	order = list(dict.fromkeys(order))
	if set(order) != set(energies):
		raise ValueError("Stick and formation-energy states do not match")
	return {state: energies[state] for state in order}


def estimate_noise(y):
	"""Estimate pointwise noise from first differences."""
	dy = np.diff(y)
	noise = 1.4826 * np.median(np.abs(dy - np.median(dy))) / np.sqrt(2)
	if noise == 0:
		noise = np.std(dy) / np.sqrt(2)
	return max(float(noise), np.finfo(float).eps)


def choose_lambda(A, b, weights, noise):
	"""Choose lambda by matching the noise-weighted residual to chi squared."""
	b_scaled = b / noise
	A_scaled = A / noise
	lambda_max = np.max(np.abs(A_scaled.T @ b_scaled) / weights)
	lambdas = np.logspace(np.log10(lambda_max * 1e-6),
						  np.log10(lambda_max), 25)
	target = len(b)
	best = None
	for lam in lambdas:
		print(f"Trying lambda = {lam:.6g} ...")
		result = solver_FISTA_nn(A_scaled, b_scaled, lam=lam, w=weights,
								 max_iter=2000, tol=1e-8)
		residual = A_scaled @ result.ravel() - b_scaled
		chi_squared = np.sum(residual ** 2)
		score = abs(chi_squared - target)
		if best is None or score < best[0]:
			best = score, lam, result, chi_squared
	lam, result, chi_squared = best[1:]
	return lam, result, chi_squared


def main():
	constants = load_formation_energies(FORMATION_ENERGY_CSV, fermi_level=BANDGAP / 2)
	E, alpha = load_experiment(EXP_CSV, de=0.005)
	sticks = load_sticks(TDM_CSV, local_field=LOCAL_FIELD, polarization=POLARIZATION)
	constants = reorder_formation_energies_like_sticks(constants, TDM_CSV)
	columns = [broaden(E, stick, np.zeros(len(KINDS)), 0.0, KT)
			   for stick in (sticks[state] for state in constants)]
	A = np.column_stack(columns)
	column_norms = np.linalg.norm(A, axis=0)
	column_scale = np.where(column_norms > 0, column_norms, 1.0)
	A_scaled = A / column_scale
	formation_energies = np.array(list(constants.values()))
	log_weights = -(formation_energies - formation_energies.min()) / KT
	weights = np.exp(np.maximum(log_weights, -MAX_FORMATION_WEIGHT_LOG))
	noise = MEASUREMENT_NOISE
	lam, result, chi_squared = choose_lambda(A_scaled, alpha, weights, noise)
	# The fit uses unit-norm columns, so convert coefficients back to the
	# concentrations corresponding to the original broadened spectra.
	concentrations = result.ravel() / column_scale
	print(f"lambda = {lam:.6g}, noise = {noise:.6g}, "
		  f"chi^2 / point = {chi_squared / len(alpha):.3f}")
	for state, concentration in zip(constants, concentrations):
		if concentration > 0:
			print(f"{state}: {concentration:.6g} cm^-3")
	


if __name__ == "__main__":
	main()
	
	