import argparse
import csv
import re
import sqlite3
import warnings
from pathlib import Path
import numpy as np

from .solver import solver_FISTA_nn
from bayesian.models import formation_penalty_weights, scale_columns

from forward_model.create_abs import KINDS, L_Onsager, broaden, load_sticks
from forward_model.compute_tdms import BANDGAP, HOST_VBM, HOST_CBM

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

DEPTH = 500e-6 * 1e2              # 500 um in cm
NM_TO_EV = 1239.841984
MIN_ENERGY_EV = 1.75
MAX_ENERGY_EV = 3.15              # below the 4H-SiC gap (~3.26 eV) to exclude band-edge absorption
CONCENTRATION_THRESHOLD = 1e10    # cm^-3
KT = 8.617333262e-5 * 1500         # eV
MEASUREMENT_NOISE = 0.1           # cm^-1; replace with an experimental estimate
MAX_FORMATION_WEIGHT_LOG = 50.0   # cap the log inverse-Boltzmann penalty

EXP_CSV = PROJECT_DIR / "results" / "dummy_spectra.csv"
TDM_CSV = DATA_DIR / "all_tdms_no_ipr.csv"
PRIOR_JSON = PROJECT_DIR / "prior.json"
FORMATION_ENERGY_CSV = DATA_DIR / "formation_energy_consts.csv"
LOCAL_FIELD = L_Onsager
POLARIZATION = "par_c"

# Utility to not have to look at defect-hash
def name_defect(key):
	with sqlite3.connect("file:/dedur01/data/shared/ADAQ_data/4H-SiC/defects.sqlite?mode=ro", uri=True) as conn:
		row = conn.execute("SELECT defect_type FROM DefectInfo WHERE key = ? LIMIT 1", (key,)).fetchone()
	return row[0] if row and row[0] else f"unknown ({key})"


# Data fetching

def load_experiment(path=EXP_CSV, de=None):
	"""Read experimental percentages or the generator's raw Gaussian-noise CSV.

	Use the raw energy/alpha_noisy columns for synthetic validation: clipped
	percentages lose information and no longer obey the Gaussian likelihood.
	"""
	with open(path, newline="") as f:
		header = next(csv.reader(f))
	exp = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
	if not np.all(np.isfinite(exp)):
		raise ValueError(f"{path} must contain finite values")
	if header == ["energy (eV)", "alpha_clean (cm^-1)", "alpha_noisy (cm^-1)"] and exp.shape[1] == 3:
		E, alpha = exp[:, 0], exp[:, 2]
		if np.any(E <= 0):
			raise ValueError("Energies must be positive")
	elif exp.shape[1] == 2:
		abs_percent, wavelengths = exp.T
		if np.any(wavelengths <= 0) or np.any((abs_percent < 0) | (abs_percent >= 100)):
			raise ValueError("Wavelengths must be positive and 0 <= absorption (%) < 100")
		if np.any(abs_percent >= np.nextafter(100.0, 0.0)):
			warnings.warn("Spectrum contains saturated absorption values; the Gaussian-noise "
			              "model is not valid for these clipped data. For generated spectra, "
			              "use --spectrum with the matching raw *_truth.csv.", stacklevel=2)
		E = NM_TO_EV / wavelengths
		alpha = -np.log1p(-abs_percent / 100.0) / DEPTH
	else:
		raise ValueError(f"{path} must contain absorption/wavelength columns or raw energy/alpha_clean/alpha_noisy columns")
	order = np.argsort(E)
	E, alpha = E[order], alpha[order]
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
	"""Read formation energies using the absolute-energy reference convention.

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


def choose_lambda(A, b, weights, noise, tau=1.1, decades=12, per_decade=2,
				  bisect=10, max_iter=20000, tol=1e-8):
	"""Choose lambda with the discrepancy principle, chi^2 <= tau^2 m.

	Returns the largest lambda whose fit reaches the noise level. Every
	lambda >= lambda_max gives c = 0, so the search walks a log grid *down*
	from lambda_max until chi^2 <= tau^2 m, then bisects in log(lambda)
	between the last grid point above the target and the first below it.
	tau > 1 is needed because the nonnegative fit cannot always reach
	chi^2 = m (the true concentrations give chi^2/m ~ 1.17 at sigma = 0.1).

	The internal solve is noise-standardized, but the returned lambda belongs
	to 0.5 ||A c-b||^2 + lambda * weights.T c, hence gamma=noise**2/lambda.
	"""
	if not np.isfinite(noise) or noise <= 0:
		raise ValueError("noise must be finite and positive")
	if not np.isfinite(tau) or tau <= 0:
		raise ValueError("tau must be finite and positive")
	b = np.asarray(b, dtype=float).ravel()
	b_scaled = b / noise
	A_scaled = A / noise
	lambda_max = np.max(np.maximum(A_scaled.T @ b_scaled, 0) / np.ravel(weights))
	if lambda_max == 0:
		return 0.0, np.zeros((A.shape[1], 1)), float(b_scaled @ b_scaled)
	target = tau**2 * len(b)

	def fit(lam):
		result = solver_FISTA_nn(A_scaled, b_scaled, lam=lam, w=weights,
								 max_iter=max_iter, tol=tol)
		residual = A_scaled @ result.ravel() - b_scaled
		return result, float(residual @ residual)

	lambdas = lambda_max * np.logspace(0, -decades, decades * per_decade + 1)
	above = None    # smallest grid lambda so far with chi^2 > target
	below = None    # (lam, result, chi^2), largest lambda with chi^2 <= target
	closest = None  # smallest chi^2 seen, returned if the target is never reached
	for lam in lambdas[1:]:  # lambdas[0] = lambda_max gives c = 0
		print(f"Trying lambda = {lam * noise**2:.6g} ...", flush=True)
		result, chi_squared = fit(lam)
		if closest is None or chi_squared < closest[2]:
			closest = lam, result, chi_squared
		if chi_squared <= target:
			below = lam, result, chi_squared
			break
		above = lam
	if below is None:
		warnings.warn(f"No lambda down to {lambdas[-1] * noise**2:.3g} reaches "
		              f"chi^2 <= tau^2 m (tau = {tau:g}). Check the noise level and the "
		              "forward model; returning the closest fit on the grid.", stacklevel=2)
		lam, result, chi_squared = closest
		return lam * noise**2, result, chi_squared
	hi = above if above is not None else lambdas[0]
	for _ in range(bisect):
		mid = np.sqrt(below[0] * hi)
		result, chi_squared = fit(mid)
		if chi_squared <= target:
			below = mid, result, chi_squared
		else:
			hi = mid
	lam, result, chi_squared = below
	return lam * noise**2, result, chi_squared


def load_forward_model(E, tdm_csv=TDM_CSV, formation_energy_csv=FORMATION_ENERGY_CSV):
	"""Build solver columns and prior weights on an unbinned energy grid.

	Shared with synthetic generation so the state ordering, broadening and
	formation-energy convention are identical in simulation and inference.
	"""
	E = np.asarray(E, dtype=float)
	if E.ndim != 1 or E.size == 0 or not np.all(np.isfinite(E)) or np.any(E <= 0):
		raise ValueError("E must be a nonempty vector of finite positive energies")
	constants = load_formation_energies(formation_energy_csv, fermi_level=BANDGAP / 2)
	sticks = load_sticks(tdm_csv, local_field=LOCAL_FIELD, polarization=POLARIZATION)
	constants = reorder_formation_energies_like_sticks(constants, tdm_csv)
	columns = [broaden(E, stick, np.zeros(len(KINDS)), 0.0, KT)
			   for stick in (sticks[state] for state in constants)]
	A = np.column_stack(columns)
	formation_energies = np.array(list(constants.values()))
	weights = formation_penalty_weights(formation_energies, KT, MAX_FORMATION_WEIGHT_LOG)
	return A, constants, weights


def load_problem(spectrum, tdm_csv=TDM_CSV, formation_energy_csv=FORMATION_ENERGY_CSV):
	"""Build the common forward model and physical concentration weights."""
	# Keep the original grid: binning changes the noise variance and would also
	# require averaging the design rows, not evaluating at bin-center energies.
	E, alpha = load_experiment(spectrum)
	A, constants, weights = load_forward_model(E, tdm_csv, formation_energy_csv)
	return E, alpha, A, constants, weights


def main():
	parser = argparse.ArgumentParser(description="Nonnegative weighted-Laplace MAP concentration fit")
	parser.add_argument("--spectrum", type=Path, default=EXP_CSV,
	                    help="Experimental absorption/wavelength CSV or generator's raw *_truth.csv")
	args = parser.parse_args()
	E, alpha, A, constants, weights = load_problem(args.spectrum)
	A_scaled, weights_scaled, column_scale = scale_columns(A, weights)
	noise = MEASUREMENT_NOISE
	lam, result, chi_squared = choose_lambda(A_scaled, alpha, weights_scaled, noise)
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
	
	
