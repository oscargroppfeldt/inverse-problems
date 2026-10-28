"""Fit concentrations c_d >= 0 and per-defect energy shifts delta_d to the measured absorption.

Line centres: E_t^PBE + mu_kind(t) + delta_d
Objective:    0.5 * sum_i ((A(delta) c - y)_i / noise)^2 + 0.5 * sum_d delta_d^2 / s^2

Stage 1: shift dictionary + NNLS. This is a global, convex initialization of delta.
Stage 2: variable projection. L-BFGS-B over delta with NNLS for c inside, analytic gradient.
Defects in the HSE subset get a fixed delta_d (prior.json "hse_offsets").
"""
import argparse
import csv
import json
import re
import sqlite3
import time
import warnings
from dataclasses import fields


import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize, nnls
from scipy.stats import norm

from create_abs import KINDS, L_Onsager, broaden, load_sticks
from compute_tdms import BANDGAP, HOST_VBM, HOST_CBM

DEPTH = 500e-6 * 1e2              # 500 um in cm
NM_TO_EV = 1239.841984
MIN_ENERGY_EV = 1.75
MAX_ENERGY_EV = 3.15              # below the 4H-SiC gap (~3.26 eV) to exclude band-edge absorption
CONCENTRATION_THRESHOLD = 1e10    # cm^-3
KT = 8.617333262e-5 * 300         # eV

EXP_CSV = "dummy_spectra.csv"
TDM_CSV = "all_tdms_no_ipr.csv"
PRIOR_JSON = "prior.json"
FORMATION_ENERGY_CSV = "formation_energy_consts.csv"
LOCAL_FIELD = L_Onsager           # must match fit_prior.py
POLARIZATION = "par_c"           # must match fit_prior.py

conn = sqlite3.connect("/dedur01/data/shared/ADAQ_data/4H-SiC/defects.sqlite")

def name_defect(key):
    row = conn.execute("SELECT defect_type FROM DefectInfo WHERE key = ? LIMIT 1", (key,)).fetchone()
    return row[0] if row and row[0] else f"unknown ({key})"

# ---------------------------------------------------------------- input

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


def load_prior(path=PRIOR_JSON):
    with open(path) as f:
        p = json.load(f)
    if tuple(p["kinds"]) != KINDS:
        raise ValueError("Kind ordering in prior.json does not match create_abs.KINDS")
    return np.array(p["mu_by_kind"]), p["s"], p["sigma_w"], p.get("hse_offsets", {})


def load_formation_energies(path=FORMATION_ENERGY_CSV):
    """Read formation energies keyed by defect key and charge state."""
    with open(path, newline="") as f:
        rows = csv.DictReader(f)
        if not rows.fieldnames:
            raise ValueError(f"{path} must have a header")
        fields_lower = {name.lower(): name for name in rows.fieldnames}
        energy_field = next((fields_lower[name] for name in
                             ("formation_energy", "formation energy", "energy", "formation_energy_const")
                             if name in fields_lower), None)
        key_field = fields_lower.get("key")
        state_field = fields_lower.get("state")
        if energy_field is None or key_field is None or state_field is None:
            raise ValueError(f"{path} must contain key, state, and formation_energy columns")
        energies = {}
        for row in rows:
            try:
                charge = int(re.match(r"c((?:[pn])?)(\d+)", row[state_field].strip()).group(2))
                charge = -charge if row[state_field].strip().startswith("cn") else charge
                # assume fermi level is in middle of bandgap
                energies[(row[key_field].strip(), row[state_field].strip())] = (
                    float(row[energy_field]) + charge * (HOST_VBM + BANDGAP / 2)
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid formation energy row in {path}: {row}") from exc
    return energies


def estimate_noise(y):
    """Robust noise estimate from point-to-point differences (MAD)."""
    d = np.diff(y)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


# ---------------------------------------------------------------- model

def prune(st, keep):
    return type(st)(**{f.name: getattr(st, f.name)[keep] for f in fields(st)})


class Model:
    def __init__(self, E, sticks_list, mu_by_kind, width, margin=0.0, rel_s=0.0):
        """Drops sticks that cannot reach the data window (centre beyond 5 widths + max shift)
        and sticks weaker than rel_s * the strongest stick of the same defect."""
        self.E, self.mu, self.width = E, mu_by_kind, width
        lo, hi = E.min() - 5 * width - margin, E.max() + 5 * width + margin
        self.sticks = []
        for st in sticks_list:
            centers = st.E + mu_by_kind[st.kind]
            keep = (centers > lo) & (centers < hi)
            if rel_s > 0 and len(st):
                keep &= st.S >= rel_s * st.S.max()
            self.sticks.append(prune(st, keep))
        n_before = sum(len(st) for st in sticks_list)
        n_after = sum(len(st) for st in self.sticks)
        print(f"Sticks: {n_before} -> {n_after} after pruning", flush=True)

    def column(self, d, delta, grad=False):
        return broaden(self.E, self.sticks[d], self.mu, delta, self.width, return_grad=grad)

    def matrix(self, deltas):
        return np.column_stack([self.column(d, x) for d, x in enumerate(deltas)])


def solve_c(A, y, w):
    """NNLS with column scaling (A ~ 1e-17 cm^2, c ~ 1e15 cm^-3 is badly scaled)."""
    scale = np.linalg.norm(A, axis=0)
    scale[scale == 0] = 1.0
    c_scaled, _ = nnls(w * A / scale, w * y)
    return c_scaled / scale


def initial_shifts(model, y, w, free, fixed_delta, s):
    """Stage 1: one column per (defect, trial shift); delta0_d = c-weighted mean shift."""
    n = len(model.sticks)
    K = int(np.ceil(6 * s / (model.width / 2))) | 1      # odd, so the grid contains 0
    grid = np.linspace(-3 * s, 3 * s, K)
    cols, owner, shift = [], [], []
    for d in range(n):
        for x in (grid if free[d] else [fixed_delta[d]]):
            cols.append(model.column(d, x))
            owner.append(d)
            shift.append(x)
    owner, shift = np.array(owner), np.array(shift)
    print(f"Stage 1: {len(cols)} dictionary columns ({K} shifts per free defect)", flush=True)
    t0 = time.time()
    c = solve_c(np.column_stack(cols), y, w)
    weight = np.bincount(owner, c, n)
    delta0 = np.bincount(owner, c * shift, n) / np.where(weight > 0, weight, 1.0)
    delta0[~free] = fixed_delta[~free]
    print(f"Stage 1 done in {time.time() - t0:.0f} s; {np.sum(weight > 0)} defects active", flush=True)
    return delta0, weight


def refine(model, y, w, delta0, free, s, active, maxiter=200):
    """Stage 2: minimize over free delta, with c = NNLS(delta) (variable projection).

    Only defects active after stage 1 enter (NNLS keeps at most ~len(y) columns non-zero).
    Inactive free defects keep delta = 0; the final NNLS over all defects checks that.
    Envelope theorem: df/d delta_d = w^2 c_d r . d sigma_d / d delta_d + delta_d / s^2
    """
    act = np.flatnonzero(active)
    opt_cols = np.flatnonzero(free[act])          # positions within act that are optimized
    opt = act[opt_cols]
    delta = delta0.copy()
    A = np.empty((len(y), len(act)))
    for j, d in enumerate(act):                   # fixed columns never change
        if not free[d]:
            A[:, j] = model.column(d, delta[d])
    G = np.empty((len(y), len(opt)))
    t0, calls = time.time(), [0]
    print(f"Stage 2: {len(act)} active defects, {len(opt)} shifts optimized", flush=True)

    def objective(x):
        delta[opt] = x
        for j, (col, d) in enumerate(zip(opt_cols, opt)):
            A[:, col], G[:, j] = model.column(d, delta[d], grad=True)
        c = solve_c(A, y, w)
        r = A @ c - y
        f = 0.5 * w**2 * (r @ r) + 0.5 * np.sum(x**2) / s**2
        grad = w**2 * c[opt_cols] * (G.T @ r) + x / s**2
        calls[0] += 1
        if calls[0] % 10 == 0:
            print(f"  eval {calls[0]}: f = {f:.6e} ({time.time() - t0:.0f} s)", flush=True)
        return f, grad

    res = minimize(objective, delta0[opt], jac=True, method="L-BFGS-B",
                   bounds=[(-3 * s, 3 * s)] * len(opt), options={"maxiter": maxiter})
    delta[opt] = res.x
    return delta, res

def kind_fractions(model, c, delta):
    """Fraction of fitted integrated absorption inside the data window, per transition kind."""
    total = np.zeros(len(KINDS))
    for st, cd, dd in zip(model.sticks, c, delta):
        centers = st.E + model.mu[st.kind] + dd
        inside = (centers > model.E.min()) & (centers < model.E.max())
        total += cd * np.bincount(st.kind[inside], st.S[inside], len(KINDS))
    return total / total.sum() if total.sum() > 0 else total


def free_carriers(groups, c):
    """Calculate electron and hole concentrations from defect charge neutrality."""
    net_defect_charge = 0.0
    charge_re = re.compile(r"c((?:[pn])?)(\d+)")
    for (_, state), concentration in zip(groups, c):
        charge = state.split("_")[0]
        match = re.match(charge_re, charge)
        if match:
            sign = 1.0 if match.group(1) == "p" else -1.0
            net_defect_charge += sign * int(match.group(2)) * concentration
    return max(net_defect_charge, 0.0), max(-net_defect_charge, 0.0)


def report(model, groups, c, delta, free, s, y, w, formation_energies, out_csv):
    r = model.matrix(delta) @ c - y
    chi2 = (w * r) @ (w * r)
    penalty = np.sum(delta[free]**2) / s**2
    print(f"chi^2 / point = {chi2 / len(y):.3f}, prior penalty = {penalty:.3f}")
    print(f"Total concentration: {c.sum():.6e} cm^-3")
    electrons, holes = free_carriers(groups, c)
    print(f"Free carriers from charge neutrality: electrons = {electrons:.6e} cm^-3, "
            f"holes = {holes:.6e} cm^-3")
    print("Fraction of in-window absorption by kind:",
          dict(zip(KINDS, np.round(kind_fractions(model, c, delta), 3))))

    selected = np.flatnonzero(c > CONCENTRATION_THRESHOLD)
    selected = selected[np.argsort(c[selected])[::-1]]
    print(f"{len(selected)} concentrations > {CONCENTRATION_THRESHOLD:.0e} cm^-3 "
          f"(sum {c[selected].sum():.6e} cm^-3)")
    print(f"{'defect':30s} {'key_state':>18s} {'c (cm^-3)':>12s} {'delta (eV)':>10s}  flags")
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["key", "state", "name", "formation_energy", "concentration", "delta", "hse_fixed", "at_bound"])
        for d in selected:
            key, state = groups[d]
            at_bound = free[d] and abs(abs(delta[d]) - 3 * s) < 1e-6
            flags = ("HSE-fixed " if not free[d] else "") + ("AT-BOUND" if at_bound else "")
            name = name_defect(key) + '_' + state
            formation_energy = formation_energies.get((key, state), np.nan)
            print(f"{name:30s} {key + '_' + state:>18s} {c[d]:12.4e} {delta[d]:+10.4f}  {flags}")
            writer.writerow([key, state, name, formation_energy, c[d], delta[d], not free[d], at_bound])
    return selected


def plot(model, groups, c, delta, free, s, y, selected):
    E = model.E
    A = model.matrix(delta)
    fit, unshifted = A @ c, model.matrix(np.zeros_like(delta)) @ c
    labels = [name_defect(groups[d][0]) + '_' + groups[d][1] for d in selected]
    colors = plt.get_cmap("viridis")(np.linspace(0, 1, max(len(selected), 1), endpoint=False))

    for x_vals, x_label in ((E, "Energy (eV)"), (NM_TO_EV / E, "Wavelength (nm)")):
        plt.figure(figsize=(10, 6))
        plt.plot(x_vals, y, color="black", lw=2, label="Experimental")
        plt.plot(x_vals, fit, ls="--", label="Fit (shifted)")
        plt.plot(x_vals, unshifted, ls=":", label="Same c, delta = 0")
        plt.xlabel(x_label)
        plt.ylabel(r"Absorption coefficient (cm$^{-1}$)")
        plt.legend()
        plt.tight_layout()

        plt.figure(figsize=(12, 10))
        for color, d, label in zip(colors, selected, labels):
            peak = c[d] * A[:, d]
            plt.plot(x_vals, peak, color=color, label=label)
            i = np.argmax(peak)
            plt.annotate(label, (x_vals[i], peak[i]), xytext=(0, 5), textcoords="offset points",
                         ha="center", va="bottom", color=color)
        plt.xlabel(x_label)
        plt.ylabel(r"Absorption coefficient (cm$^{-1}$)")
        if len(selected):
            plt.legend(fontsize="x-small", ncol=2)
        plt.tight_layout()

    sel_free = [d for d in selected if free[d]]
    if sel_free:
        plt.figure(figsize=(6, 4))
        contrib = np.array([c[d] * model.sticks[d].S.sum() for d in sel_free])
        plt.hist(delta[sel_free], bins=15, range=(-3*s, 3*s), weights=contrib / contrib.sum(), density=True)
        xs = np.linspace(-3 * s, 3 * s, 200)
        plt.plot(xs, norm.pdf(xs, 0, s), label=f"prior N(0, {s:.3f}^2)")
        plt.xlabel(r"$\delta_d$ (eV)")
        plt.legend()
        plt.tight_layout()
    plt.show()

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--s", type=float, help="override per-defect prior width s (eV)")
    p.add_argument("--noise", type=float, help="override noise sigma of alpha (cm^-1)")
    p.add_argument("--width", type=float, help="override Gaussian line width (eV)")
    p.add_argument("--no-sigma-w", action="store_true", help="line width kT instead of hypot(kT, sigma_w)")
    p.add_argument("--no-refine", action="store_true", help="stop after stage 1")
    p.add_argument("--maxiter", type=int, default=500, help="L-BFGS-B iterations in stage 2")
    p.add_argument("--de", type=float, default=0.01, help="bin experimental data to this spacing (eV); 0 = off")
    p.add_argument("--prune", type=float, default=1e-3, help="drop sticks with S < prune * max S of the defect")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    E, y = load_experiment(de=args.de or None)
    sticks = load_sticks(TDM_CSV, local_field=LOCAL_FIELD, polarization=POLARIZATION)
    groups = list(sticks)
    formation_energies = load_formation_energies()
    mu, s, sigma_w, hse_offsets = load_prior()
    s = args.s if args.s is not None else s
    if s <= 0:
        raise ValueError("s must be > 0")
    width = args.width or (KT if args.no_sigma_w else float(np.hypot(KT, sigma_w)))
    noise = args.noise or estimate_noise(y)
    w = 1.0 / noise

    labels = [f"{k}_{st}" for k, st in groups]
    free = np.array([lab not in hse_offsets for lab in labels])
    fixed_delta = np.array([hse_offsets.get(lab, 0.0) for lab in labels])
    print(f"{len(groups)} defects ({(~free).sum()} HSE-fixed), {len(E)} data points", flush=True)
    print(f"mu = {dict(zip(KINDS, np.round(mu, 4)))} eV, s = {s:.4f} eV, "
          f"width = {width:.4f} eV, noise = {noise:.3e} cm^-1", flush=True)
    if (~free).sum() == 0:
        warnings.warn("No HSE-fixed defects: prior.json has no 'hse_offsets' or labels do not match.")
    if len(groups) > len(E):
        warnings.warn("More spectra than data points; concentrations not uniquely determined.",
                      RuntimeWarning)

    margin = max(3 * s, np.abs(fixed_delta).max())
    model = Model(E, [sticks[g] for g in groups], mu, width, margin=margin, rel_s=args.prune)
    delta, weight = initial_shifts(model, y, w, free, fixed_delta, s)
    refined = np.flatnonzero(weight > 0)
    
    active = weight > 0
    if not args.no_refine:
        for round_ in range(5):
            delta, res = refine(model, y, w, delta, free, s, active=active, maxiter=args.maxiter)
            c = solve_c(model.matrix(delta), y, w)
            new = (c > 0) & ~active
            print(f"Round {round_ + 1}: {res.message}; {new.sum()} newly active defects", flush=True)
            if not new.any():
                break
            active |= c > 0
    else:
        c = solve_c(model.matrix(delta), y, w)
    
    print(f"Final NNLS over all defects: {np.sum(c > 0)} active", flush=True)
    
    contrib = np.array([c[d] * model.sticks[d].S.sum() for d in range(len(c))])
    top = np.argsort(contrib)[::-1][:20]
    print(f"{'key_state':>18s} {'share':>7s} {'delta':>9s}  refined")
    for d in top:
        print(f"{groups[d][0] + '_' + groups[d][1]:>18s} {contrib[d] / contrib.sum():7.3f} "
            f"{delta[d]:+9.4f}  {d in refined}")
    print("Share of contribution with delta exactly 0 and not refined:",
        contrib[[d for d in range(len(c)) if delta[d] == 0 and d not in refined]].sum() / contrib.sum())

    selected = report(model, groups, c, delta, free, s, y, w, formation_energies,
                      out_csv=f"fit_results_s{s:.3f}.csv")
    if not args.no_plot:
        plot(model, groups, c, delta, free, s, y, selected)


if __name__ == "__main__":
    main()