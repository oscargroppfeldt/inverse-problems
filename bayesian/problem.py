"""The discretized problem in physical and column-scaled coordinates.

Physical model: S = A c + e with c >= 0 (cm^-3).
Scaled model:   S = A_s x + e with x = s * c, A_s = A diag(1/s), s_i = ||a_i||.
x_i = ||a_i|| c_i, so the "present" rule of Table 1 reads x_i >= share * sum_j x_j.
"""

from dataclasses import dataclass
from math import gamma as gamma_fn, pi

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .models import scale_columns


@dataclass
class Problem:
    E: np.ndarray           # energies (eV)
    A: np.ndarray           # forward operator (m, n)
    weights: np.ndarray     # formation-energy weights w >= 1
    states: list            # (key, state) per column
    cluster_cos: float = 0.999

    def __post_init__(self):
        self.A_s, self.w_s, self.scales = scale_columns(self.A, self.weights)
        # groups linked by chains of cosine similarity > cluster_cos
        self.n_clusters, self.clusters = connected_components(
            csr_matrix(self.A_s.T @ self.A_s > self.cluster_cos), directed=False)
        self.log_weights = np.log(self.weights)

    @property
    def m(self):
        return self.A.shape[0]

    @property
    def n(self):
        return self.A.shape[1]

    def to_x(self, c):
        return np.asarray(c) * self.scales

    def to_c(self, x):
        return np.asarray(x) / self.scales

    def cluster_matrix(self):
        """M[i, g] = 1 if state i is in cluster g; cluster sums are c @ M."""
        M = np.zeros((self.n, self.n_clusters))
        M[np.arange(self.n), self.clusters] = 1.0
        return M

    def subset(self, mask):
        mask = np.asarray(mask, bool)
        return Problem(self.E, self.A[:, mask], self.weights[mask],
                       [s for s, k in zip(self.states, mask) if k], self.cluster_cos)

    @classmethod
    def from_deterministic(cls, P, cluster_cos=0.999):
        """From the dict of experiments.deterministic_results._init_problem (same A)."""
        return cls(P["E"], P["A"], P["weights"], list(P["constants"]), cluster_cos)


def present_mask(x, share=1e-3):
    """Rule of Table 1 in scaled coordinates; states on the last axis."""
    x = np.abs(np.asarray(x, float))
    total = x.sum(axis=-1, keepdims=True)
    return np.where(total > 0, x >= share * total, False)


def matched_vartheta(weights, gamma, beta):
    """Inverse-gamma scales giving the hierarchical prior the Laplace prior mean gamma / w_i:
    E[c_i] = sqrt(2 vartheta_i / pi) Gamma(beta - 1/2) / Gamma(beta) = gamma / w_i."""
    return (pi / 2) * (gamma_fn(beta) / gamma_fn(beta - 0.5)) ** 2 * (gamma / np.asarray(weights)) ** 2


def stan_data(problem, model, S, sigma, gamma, beta, vartheta):
    """Data block for the Stan programs (scaled coordinates)."""
    data = {"m": problem.m, "n": problem.n, "A": problem.A_s, "S": np.asarray(S, float), "sigma": sigma}
    if model == "laplace":
        data["rate"] = problem.w_s / gamma
    else:
        data["beta"] = beta
        data["vartheta"] = np.broadcast_to(vartheta, (problem.n,)) * problem.scales**2
    return data
