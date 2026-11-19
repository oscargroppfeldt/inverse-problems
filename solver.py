import numpy as  np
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
    r = A @ c - S
    return 0.5 * float(r.T @ r) + lam * float(w.T @ c)

def solver_FISTA_nn(A, b, lam, w=None, max_iter = 2000, tol=1e-8):
    N = A.shape[1]
    b = b.reshape(-1, 1)
    w = np.ones((N, 1)) if w is None else w.reshape(-1, 1)

    x = np.zeros((N, 1))
    y = x.copy()
    theta = 1.0
    step = 1.0/np.linalg.norm(A, 2)**2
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
        if np.linalg.norm(x_new - x) < tol:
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