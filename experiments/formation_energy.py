"""Compute defect formation energies from a constants CSV or Python module.

For a defect with charge ``q`` the convention used here is

	E_f(E_F) = E_f(const) + q * (E_VBM + E_F)

where ``E_F`` is measured from the VBM and ``E_f(const)`` is the
charge-independent formation-energy constant on the absolute-energy
reference. The loader also accepts constants stored as ``(E_f(0), q)`` pairs
or as mappings.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import re
from statistics import mean
from pathlib import Path
from typing import Any

from constant import BANDGAP, HOST_VBM


def _load_constants(path: Path) -> tuple[dict[str, Any], float | None]:
	if path.suffix.lower() == ".csv":
		return _load_csv_constants(path), None

	spec = importlib.util.spec_from_file_location("formation_energy_consts", path)
	if spec is None or spec.loader is None:
		raise ImportError(f"cannot import {path}")
	module = importlib.util.module_from_spec(spec)
	spec.loader.exec_module(module)

	names = ("FORMATION_ENERGY_CONSTANTS", "formation_energy_consts", "constants")
	constants = next((getattr(module, name) for name in names if hasattr(module, name)), None)
	if constants is None:
		constants = {
			name: value
			for name, value in vars(module).items()
			if not name.startswith("_") and isinstance(value, (dict, list, tuple))
		}
	if not isinstance(constants, dict):
		raise TypeError("formation-energy constants must be a mapping")

	fermi_level = next(
		(getattr(module, name) for name in ("FERMI_LEVEL", "fermi_level") if hasattr(module, name)),
		None,
	)
	return constants, fermi_level


def _load_csv_constants(path: Path) -> dict[str, Any]:
	with path.open(newline="") as csv_file:
		rows = csv.DictReader(csv_file)
		if not rows.fieldnames:
			raise ValueError(f"{path} must have a header")

		fields_lower = {name.lower(): name for name in rows.fieldnames}
		key_field = fields_lower.get("key")
		state_field = fields_lower.get("state")
		energy_field = next(
			(
				fields_lower[name]
				for name in (
					"formation_energy",
					"formation energy",
					"energy",
					"formation_energy_const",
				)
				if name in fields_lower
			),
			None,
		)
		if key_field is None or state_field is None or energy_field is None:
			raise ValueError(
				f"{path} must contain key, state, and formation-energy columns"
			)

		constants: dict[str, Any] = {}
		for row in rows:
			key = row[key_field].strip()
			state = row[state_field].strip()
			if not key or not state:
				raise ValueError(f"Invalid formation-energy row in {path}: {row}")
			charge_match = re.fullmatch(r"c([pn]?)(\d+)(?:-s\d+)?", state)
			if charge_match is None:
				raise ValueError(f"Invalid charge state {state!r} in {path}")
			charge = int(charge_match.group(2))
			if charge_match.group(1) == "n":
				charge = -charge
			try:
				energy = float(row[energy_field])
			except (TypeError, ValueError) as exc:
				raise ValueError(f"Invalid formation energy row in {path}: {row}") from exc
			constants[f"{key},{state}"] = {
				"formation_energy": energy,
				"charge": charge,
			}
	return constants


def _constant_and_charge(value: Any) -> tuple[float, float]:
	if isinstance(value, dict):
		energy_names = ("formation_energy", "formation_energy_const", "energy", "e0", "intercept")
		charge_names = ("charge", "q", "slope")
		energy = next((value[name] for name in energy_names if name in value), None)
		charge = next((value[name] for name in charge_names if name in value), 0.0)
		if energy is None:
			raise KeyError("constant entry has no formation-energy value")
		return float(energy), float(charge)
	if isinstance(value, (list, tuple)) and len(value) == 2:
		energy, charge = value
		if not isinstance(energy, (str, int, float)) or not isinstance(
			charge, (str, int, float)
		):
			raise TypeError("constant pair must contain numeric values")
		return float(energy), float(charge)
	if not isinstance(value, (str, int, float)):
		raise TypeError("constant must be numeric")
	return float(value), 0.0


def compute_formation_energies(
	constants: dict[str, Any], fermi_level: float
) -> dict[str, float]:
	"""Evaluate every formation-energy constant at ``fermi_level``."""
	return {
		name: e0 + charge * (HOST_VBM + fermi_level)
		for name, value in constants.items()
		for e0, charge in (_constant_and_charge(value),)
	}


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--constants",
		type=Path,
		default=Path(__file__).resolve().parents[1] / "formation_energy_consts.csv",
	)
	parser.add_argument(
		"--fermi-level",
		type=float,
		help="Fermi level above the VBM in eV (default: middle of the band gap)",
	)
	parser.add_argument(
		"--histogram",
		type=Path,
		metavar="PATH",
		help="save a histogram of the formation energies to PATH",
	)

	args = parser.parse_args()
	constants, module_fermi_level = _load_constants(args.constants)
	fermi_level = (
		args.fermi_level if args.fermi_level is not None else module_fermi_level
	)
	if fermi_level is None:
		fermi_level = BANDGAP / 2
	formation_energies = compute_formation_energies(constants, fermi_level)
	values = list(formation_energies.values())
	print(f"count: {len(values)}")
	if values:
		print(f"min: {min(values):.6f} eV")
		print(f"max: {max(values):.6f} eV")
		print(f"mean: {mean(values):.6f} eV")
		print(f"median: {sorted(values)[len(values) // 2]:.6f} eV")
		stddev = mean((v - mean(values)) ** 2 for v in values) ** 0.5
		print(f"stddev: {stddev:.6f} eV")
		print(
			f"skewness: {mean((v - mean(values)) ** 3 for v in values) / stddev ** 3:.6f}"
		)
	if args.histogram:
		import matplotlib.pyplot as plt

		if values:
			plt.hist(values, bins="auto", edgecolor="black")
		plt.xlabel("Formation energy (eV)")
		plt.ylabel("Count")
		plt.title("Defect formation-energy distribution")
		plt.tight_layout()
		plt.savefig(args.histogram, dpi=150)
		plt.show()
		plt.close()
		

if __name__ == "__main__":
	main()
