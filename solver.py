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