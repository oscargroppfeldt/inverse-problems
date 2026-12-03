"""The discretized problem in physical and column-scaled coordinates.

Physical model:  S = A c + e,  c >= 0 in cm^-3.
Scaled model:    S = A_s x + e, x = s * c, A_s = A diag(1/s), s_i = ||a_i||_2.

x_i = ||a_i|| c_i is the contribution of state i to the spectrum norm, so the
"present" rule of Table 1 reads x_i >= share * sum_j x_j. Laplace weights map as
w_s = w / s (w_s^T x = w^T c), inverse-gamma scales as vartheta_s = s^2 vartheta.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .models import scale_columns


def spectral_clusters(A_s, cos=0.999):
    """Groups of states linked by chains of cosine similarity above `cos`."""
    n_clusters, labels = connected_components(csr_matrix(A_s.T @ A_s > cos), directed=False)
    return n_clusters, labels


@dataclass
class Problem:
    E: np.ndarray            # energies (eV), length m
    A: np.ndarray            # physical forward operator (m, n)
    weights: np.ndarray      # formation-energy weights w (>= 1)
    states: list             # (key, state) per column
    cluster_cos: float = 0.999

    def __post_init__(self):
        self.A_s, self.w_s, self.scales = scale_columns(self.A, self.weights)
        self.n_clusters, self.clusters = spectral_clusters(self.A_s, self.cluster_cos)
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
        """M[i, g] = 1 if state i belongs to cluster g, so cluster sums are c @ M."""
        M = np.zeros((self.n, self.n_clusters))
        M[np.arange(self.n), self.clusters] = 1.0
        return M

    def subset(self, mask):
        """Problem restricted to the states in `mask` (clusters recomputed)."""
        mask = np.asarray(mask, bool)
        return Problem(self.E, self.A[:, mask], self.weights[mask],
                       [s for s, k in zip(self.states, mask) if k], self.cluster_cos)

    @classmethod
    def from_deterministic(cls, P, cluster_cos=0.999):
        """Reuse the dictionary built by experiments.deterministic_results._init_problem."""
        return cls(P["E"], P["A"], P["weights"], list(P["constants"]), cluster_cos)

    @classmethod
    def build(cls, E, tdm_csv=None, formation_energy_csv=None, cluster_cos=0.999):
        from deterministic.solve import FORMATION_ENERGY_CSV, TDM_CSV, load_forward_model
        A, constants, weights = load_forward_model(
            E, tdm_csv or TDM_CSV, formation_energy_csv or FORMATION_ENERGY_CSV)
        return cls(np.asarray(E), A, weights, list(constants), cluster_cos)


def present_mask(x, share=1e-3):
    """Rule of Table 1 in scaled coordinates; x has states on the last axis."""
    x = np.abs(np.asarray(x, float))
    total = x.sum(axis=-1, keepdims=True)
    return np.where(total > 0, x >= share * total, False)
