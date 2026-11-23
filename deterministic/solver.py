import numpy as np
import math as m

def obj(x, A, b, lam):
    error = A@x - b
    return 0.5*np.linalg.norm(error)**2 + lam*np.linalg.norm(x, ord=1)

def soft_thresholding(z, threshold):

    return np.sign(z) * np.maximum( np.abs(z) - threshold, 0)


def solver_FISTA(A, b, max_iter = 2000, tol=1e-8):
    """
        FISTA solver implementation:
        
        Parameters:
            A: numpy ndarray of size M x N
            b: numpy ndarray of size M x 1
            
        Output: 
            x_sol: numpy ndarray of size N x 1
    """
    
    
    N = np.size(A, axis=1)
    x = np.zeros((N, 1))
    y = np.zeros((N, 1))
    theta = 1.0
    lam = 0.05*np.linalg.norm(np.transpose(A)@b, ord=np.inf)

    step = 1.0/np.linalg.norm(A, ord=2)**2
    best_objective = obj(x, A, b, lam)
    x_sol = x.copy()
    

    for k in range(max_iter):
        
        # Gradient step
        grad_f = np.transpose(A) @ (A @ y - b)
        z = y - step * grad_f
        
        # Proximal step
        x_new = soft_thresholding(z, step * lam)
        theta_next = ( 1 + np.sqrt(1 + 4 * theta**2) ) / 2
        y_next = x_new + ( (theta - 1) / theta_next ) * (x_new - x)

        objective = obj(x_new, A, b, lam)

        # Given the stopping criteria, this algorithm might not converge on optimum. 
        if objective < best_objective:
            best_objective = objective.copy()
            x_sol = x_new.copy()


        if np.linalg.norm(x_new - x) < tol:
            break

        x = x_new.copy()
        theta = theta_next.copy()
        y = y_next.copy()

    return x_sol

def nnls_obj(c, A, S, lam, w):
    c, S, w = np.asarray(c).ravel(), np.asarray(S).ravel(), np.asarray(w).ravel()
    r = A @ c - S
    return 0.5 * float(r @ r) + lam * float(w @ c)

def solver_FISTA_nn(A, b, lam, w=None, max_iter = 2000, tol=1e-8):
    """Minimize 0.5 ||A c - b||^2 + lam * w.T c subject to c >= 0.

    This is the marginal MAP for the nonnegative weighted Laplace prior
    with gamma = sigma**2 / lam when A and b are not noise-standardized.
    Returns a column vector. Weights apply to these exact coefficient units.
    """
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float).reshape(-1, 1)
    if A.ndim != 2 or min(A.shape) == 0 or b.shape[0] != A.shape[0]:
        raise ValueError("A must be a nonempty matrix and b must match its rows")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(b)):
        raise ValueError("A and b must be finite")
    if not np.isfinite(lam) or lam < 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("lam must be nonnegative and tol must be positive")
    if not isinstance(max_iter, (int, np.integer)) or max_iter <= 0:
        raise ValueError("max_iter must be a positive integer")
    N = A.shape[1]
    w = np.ones((N, 1)) if w is None else np.asarray(w, dtype=float).reshape(-1, 1)
    if w.shape != (N, 1) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("w must contain one finite positive weight per column")

    x = np.zeros((N, 1))
    y = x.copy()
    theta = 1.0
    lipschitz = np.linalg.norm(A, 2)**2
    if lipschitz == 0:
        return x
    step = 1.0 / lipschitz
    thr = step * lam * w

    best_obj, x_sol = nnls_obj(x, A, b, lam, w), x.copy()

    for _ in range(max_iter):
        z = y - step * (A.T @ (A @ y - b))
        x_new = np.maximum(0, z - thr)
        theta_next = ( 1 + np.sqrt(1 + 4 * theta**2) ) / 2
        y = x_new + ( (theta - 1) / theta_next ) * (x_new - x)

        f = nnls_obj(x_new, A, b, lam, w)
        if f < best_obj:
            best_obj, x_sol = f, x_new.copy()
        threshold = tol * max(1.0, np.linalg.norm(x_new))
        if np.linalg.norm(x_new - x) < threshold:
            # Check stationarity at x_new, not only a small accelerated step.
            grad = A.T @ (A @ x_new - b) + lam * w
            if np.linalg.norm(x_new - np.maximum(0, x_new - step * grad)) < threshold:
                break
        x, theta = x_new, theta_next

    return x_sol

"""
def proximal_gradient_descent(A, b, max_iter = 2000, tol=1e-8):
    
    N = np.size(A, axis=1)
    x = np.zeros((N, 1))
    lam = 0.05*np.linalg.norm(np.transpose(A)@b, ord=np.inf)

    errors = []
    step = 1.0/np.linalg.norm(A, ord=2)**2

    for k in range(max_iter):
        
        # Gradient step
        grad_f = np.transpose(A) @ (A @ x - b)
        z = x - step * grad_f
        
        # Proximal step
        x_new = soft_thresholding(z, step * lam)
        errors.append(obj(x_new, A, b, lam))

        if np.linalg.norm(x_new - x) < tol:
            break

        x = x_new.copy()

    return x, errors

"""
