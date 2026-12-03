"""Joint MAP estimate under the nonnegative hierarchical prior by the IAS.

Model in scaled coordinates (x = s * c, see bayesian.problem):

    S | x ~ N(A_s x, sigma^2 I),  x_i | theta_i ~ HN(0, theta_i),
    theta_i ~ InvGamma(beta, vartheta_i),

with vartheta_i = s_i^2 vartheta_c,i. The negative log joint posterior is the
lecture's (3.16) restricted to x >= 0,

    J(x, theta) = ||A_s x - S||^2 / (2 sigma^2)
                  + sum_i [ x_i^2 / (2 theta_i) + vartheta_i / theta_i
                            + (beta + 3/2) log theta_i ],   x >= 0,

since the half-normal density is 2 N(x_i; 0, theta_i) on x_i >= 0 and the
factor 2 is a constant. IAS (Algorithm 3.14) alternates

  x-step:     x = argmin_{x >= 0} ||A_s x - S||^2/(2 sigma^2) + x^T D_theta^{-1} x / 2,
  theta-step: theta_i = (x_i^2 / 2 + vartheta_i) / (beta + 3/2),

and every step decreases J. The x-step is solved in the variable
u = x / sqrt(theta) (u >= 0 iff x >= 0):

  min_{u >= 0} ||A_s diag(sqrt theta) u - S||^2 / (2 sigma^2) + ||u||^2 / 2,

whose Hessian H = diag(sqrt theta) A_s^T A_s diag(sqrt theta) / sigma^2 + I has all
eigenvalues >= 1. In x the prior precisions 1/theta_i range over dozens of
orders of magnitude (theta_i ~ 1e-40 for the states at the weight cap), which
would ruin the conditioning; in u they become the identity.
"""

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def nonneg_qp(H, h, u0=None, tol=1e-10, max_iter=200, armijo=1e-4):
    """Minimize q(u) = u^T H u / 2 - h^T u subject to u >= 0 (H SPD).

    Projected Newton method of Bertsekas (1982): Newton step on the free
    variables, scaled gradient step on the variables held at the bound, and an
    Armijo search along the projection arc. Converges in a few iterations
    once the active set is identified. Returns (u, n_iterations).
    """
    n = h.size
    u = np.zeros(n) if u0 is None else np.maximum(np.asarray(u0, float), 0.0)
    dH = np.diag(H).copy()
    scale = max(1.0, np.linalg.norm(h, np.inf))

    def q(v):
        return 0.5 * v @ (H @ v) - h @ v

    for it in range(1, max_iter + 1):
        g = H @ u - h
        pg = u - np.maximum(u - g, 0.0)          # projected gradient
        pg_norm = np.linalg.norm(pg, np.inf)
        if pg_norm <= tol * scale:
            return u, it
        eps = min(1e-3, pg_norm)
        bound = (u <= eps) & (g > 0)
        free = ~bound
        d = np.zeros(n)
        if free.any():
            idx = np.flatnonzero(free)
            d[idx] = -cho_solve(cho_factor(H[np.ix_(idx, idx)]), g[idx])
        d[bound] = -g[bound] / dH[bound]
        q0, alpha = q(u), 1.0
        while True:
            u_new = np.maximum(u + alpha * d, 0.0)
            required = armijo * (-alpha * g[free] @ d[free] + g[bound] @ (u[bound] - u_new[bound]))
            if q0 - q(u_new) >= required or alpha < 1e-14:
                break
            alpha *= 0.5
        u = u_new
    return u, max_iter


def objective(x, theta, A_s, S, sigma, beta, vartheta):
    r = A_s @ x - S
    return float(0.5 * r @ r / sigma**2
                 + np.sum(0.5 * x**2 / theta + vartheta / theta + (beta + 1.5) * np.log(theta)))


def ias_nonnegative(A_s, S, sigma, beta, vartheta, tol=1e-9, max_iter=500, qp_tol=1e-10,
                    theta0=None, verbose=False):
    """IAS for the nonnegative hierarchical prior in scaled coordinates.

    Returns dict with x, theta (scaled units), the objective history J and
    timing. Convert with c = x / s and theta_c = theta / s^2.
    """
    S = np.asarray(S, float)
    vartheta = np.broadcast_to(np.asarray(vartheta, float), (A_s.shape[1],))
    theta = vartheta / (beta + 1.0) if theta0 is None else np.asarray(theta0, float).copy()
    G = A_s.T @ A_s / sigma**2
    b = A_s.T @ S / sigma**2
    u = None
    J = [np.inf]
    qp_iters = []
    t0 = time.perf_counter()
    for k in range(max_iter):
        r = np.sqrt(theta)
        H = G * np.outer(r, r)
        H[np.diag_indices_from(H)] += 1.0
        u, it = nonneg_qp(H, r * b, u0=u, tol=qp_tol)
        qp_iters.append(it)
        x = r * u
        theta = (0.5 * x**2 + vartheta) / (beta + 1.5)
        J.append(objective(x, theta, A_s, S, sigma, beta, vartheta))
        if verbose:
            print(f"IAS {k + 1}: J = {J[-1]:.10g}, QP iterations {it}", flush=True)
        if abs(J[-2] - J[-1]) <= tol * abs(J[-1]):
            break
        u = x / np.sqrt(theta)               # warm start for the new theta
    return {"x": x, "theta": theta, "J": np.array(J[1:]), "qp_iterations": np.array(qp_iters),
            "iterations": len(J) - 1, "converged": len(J) - 1 < max_iter,
            "seconds": time.perf_counter() - t0}
