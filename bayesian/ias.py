"""Joint MAP under the nonnegative hierarchical prior by the IAS (notes, Algorithm 3.14).

In scaled coordinates x = s * c the negative log posterior is

    J(x, theta) = ||A_s x - S||^2 / (2 sigma^2)
                  + sum_i [x_i^2 / (2 theta_i) + vartheta_i / theta_i + (beta + 3/2) log theta_i],  x >= 0.

x-step: nonnegative Tikhonov problem, solved in u = x / sqrt(theta), where the
Hessian diag(sqrt theta) A_s^T A_s diag(sqrt theta) / sigma^2 + I is well conditioned.
theta-step: theta_i = (x_i^2 / 2 + vartheta_i) / (beta + 3/2). Every step decreases J.
"""

import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def nonneg_qp(H, h, u0=None, tol=1e-10, max_iter=200, armijo=1e-4):
    """min u^T H u / 2 - h^T u subject to u >= 0, H SPD (projected Newton, Bertsekas 1982)."""
    n = h.size
    u = np.zeros(n) if u0 is None else np.maximum(np.asarray(u0, float), 0.0)
    dH = np.diag(H).copy()
    scale = max(1.0, np.linalg.norm(h, np.inf))

    def q(v):
        return 0.5 * v @ (H @ v) - h @ v

    for it in range(1, max_iter + 1):
        g = H @ u - h
        pg = np.linalg.norm(u - np.maximum(u - g, 0.0), np.inf)    # projected gradient
        if pg <= tol * scale:
            return u, it
        bound = (u <= min(1e-3, pg)) & (g > 0)                       # held at the bound
        free = ~bound
        d = np.zeros(n)
        if free.any():
            idx = np.flatnonzero(free)
            d[idx] = -cho_solve(cho_factor(H[np.ix_(idx, idx)]), g[idx])
        d[bound] = -g[bound] / dH[bound]
        q0, alpha = q(u), 1.0
        while True:                                                  # Armijo along projection arc
            u_new = np.maximum(u + alpha * d, 0.0)
            need = armijo * (-alpha * g[free] @ d[free] + g[bound] @ (u[bound] - u_new[bound]))
            if q0 - q(u_new) >= need or alpha < 1e-14:
                break
            alpha *= 0.5
        u = u_new
    return u, max_iter


def ias_nonnegative(A_s, S, sigma, beta, vartheta, tol=1e-9, max_iter=500):
    """IAS in scaled coordinates, started at the hyper-prior mode theta = vartheta / (beta + 1)."""
    theta = vartheta / (beta + 1.0)
    G, b = A_s.T @ A_s / sigma**2, A_s.T @ S / sigma**2
    u, J, t0 = None, [np.inf], time.perf_counter()
    for _ in range(max_iter):
        r = np.sqrt(theta)
        H = G * np.outer(r, r)
        H[np.diag_indices_from(H)] += 1.0
        u, _ = nonneg_qp(H, r * b, u0=u)
        x = r * u
        theta = (0.5 * x**2 + vartheta) / (beta + 1.5)
        res = A_s @ x - S
        J.append(float(0.5 * res @ res / sigma**2
                       + np.sum(0.5 * x**2 / theta + vartheta / theta + (beta + 1.5) * np.log(theta))))
        if abs(J[-2] - J[-1]) <= tol * abs(J[-1]):
            break
        u = x / np.sqrt(theta)                                       # warm start
    return {"x": x, "theta": theta, "J": np.array(J[1:]), "iterations": len(J) - 1,
            "converged": len(J) - 1 < max_iter, "seconds": time.perf_counter() - t0}


def ias_map(problem, S, sigma, beta, vartheta, tol=1e-9, max_iter=500):
    """IAS with the matched prior scales; adds c and theta in physical units."""
    vt = np.broadcast_to(vartheta, (problem.n,)) * problem.scales**2
    res = ias_nonnegative(problem.A_s, np.asarray(S, float), sigma, beta, vt, tol, max_iter)
    res["c"] = problem.to_c(res["x"])
    res["theta_c"] = res["theta"] / problem.scales**2
    return res
