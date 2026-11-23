import httk.atomistic, httk.iface.vasp_if
import httk.atomistic.wavefunctionutils
import numpy as np
import csv
import glob
import re
import pathlib
from collections import defaultdict

DATA_DIR = pathlib.Path(__file__).resolve().parents[1] / "data"

BASE_RUN_DIR = "/dedur01/data/oscgr138/runs/tutorial/4H-SiC/N_defect_screen_orbitals"
DEFECT_REGEX = "ht.task.t--orb4.*.cleanup.0.unclaimed.2.finished"
STATE_REGEX = "ht.run.*/ht.task.any.*.cleanup.0.unclaimed.3.finished"
RUN_REGEX = "ht.run.*"

HOST_VBM = 8.0243
HOST_CBM = 10.2465
BANDGAP = HOST_CBM - HOST_VBM

# Transition kinds (string labels; forward_model.create_abs maps them to integer codes)
KIND_VB_DEF = "vb-def"    # valence band -> in-gap defect level
KIND_DEF_CB = "def-cb"    # in-gap defect level -> conduction band
KIND_DEF_DEF = "def-def"  # in-gap -> in-gap

key_pattern = re.compile(r"ht\.task\.t--orb4\.(-?\d+)\.cleanup\.0\.unclaimed\.2\.finished")
state_pattern = re.compile(r"ht\.task\.any.(c[pn]?\d(?:-s\d)?).cleanup.0.unclaimed.3.finished")


def classify_transition(start_energy, end_energy):
    """Return the transition kind, or None if it is not a defect excitation."""
    if end_energy <= start_energy:
        return None
    start_in_gap = HOST_VBM < start_energy < HOST_CBM
    end_in_gap = HOST_VBM < end_energy < HOST_CBM
    if start_in_gap and end_in_gap:
        return KIND_DEF_DEF
    if end_in_gap and start_energy <= HOST_VBM:
        return KIND_VB_DEF
    if start_in_gap and end_energy >= HOST_CBM:
        return KIND_DEF_CB
    return None


def select_transitions(energies, occupations):
    """Yield (start, stop, kind) for occupied-to-unoccupied defect excitations.

    Indices are 0-based within one spin channel's selected band window.
    """
    elect_count = int(sum(occupations))
    for start in range(elect_count):
        for stop in range(elect_count, len(occupations)):
            kind = classify_transition(energies[start], energies[stop])
            if kind is not None:
                yield start, stop, kind


def find_wavecar(run_dir):
    wfc_path = pathlib.Path(run_dir) / "WAVECAR.orbitals.gr"
    if wfc_path.exists():
        return wfc_path
    wfc_bz2_path = wfc_path.with_suffix(".bz2")
    if wfc_bz2_path.exists():
        return wfc_bz2_path
    return None


def collect_runs():
    """Group run directories by (key, state)."""
    runs = defaultdict(list)
    for run_dir in sorted(glob.glob(f"{BASE_RUN_DIR}/{DEFECT_REGEX}/{STATE_REGEX}/{RUN_REGEX}")):
        key_match = key_pattern.search(run_dir)
        state_match = state_pattern.search(run_dir)
        if key_match is None:
            print(f"Could not find key in {run_dir}")
            continue
        if state_match is None:
            print(f"Could not find state in {run_dir}")
            continue
        runs[(int(key_match.group(1)), state_match.group(1))].append(run_dir)
    return runs


def main():
    with open(DATA_DIR / "all_tdms_no_ipr.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "key", "state", "run", "spin", "kind",
            "transition_start", "start_occup", "E_start",
            "transition_end", "end_occup", "E_end",
            "tdm", "tdmx", "tdmy", "tdmz", "dE",
        ])

        for (key, state), run_dirs in sorted(collect_runs().items()):
            # Use exactly one run per (key, state): the last (sorted) run with a WAVECAR.
            # ASSUMPTION: lexicographic order of ht.run.* names is chronological.
            wfc_path, run_dir = None, None
            for candidate in reversed(run_dirs):
                wfc_path = find_wavecar(candidate)
                if wfc_path is not None:
                    run_dir = candidate
                    break
            if wfc_path is None:
                print(f"No WAVECAR.orbitals.gr(.bz2) for key={key} state={state}")
                continue
            if len(run_dirs) > 1:
                print(f"{len(run_dirs)} runs for key={key} state={state}; using {run_dir}")

            wfc = httk.iface.vasp_if.read_wavecar(str(wfc_path))
            run_name = pathlib.Path(run_dir).name
            for spin in (1, 2):
                occups = wfc.occups[spin - 1, 0]
                energies = [wfc.eigenval(spin, 1, band + 1) for band in range(len(occups))]
                for start, stop, kind in select_transitions(energies, occups):
                    tdm, dE = httk.atomistic.wavefunctionutils.calc_tdm(
                        wfc, 1, spin, stop + 1, spin, start + 1
                    )
                    writer.writerow([
                        key, state, run_name, spin, kind,
                        start, occups[start], energies[start],
                        stop, occups[stop], energies[stop],
                        np.linalg.norm(tdm), tdm[0], tdm[1], tdm[2], dE,
                    ])


if __name__ == "__main__":
    main()
