"""
Linear-system solvers used by the time integrators in solvers/ode.py and
(eventually) solvers/pde.py.

Kept separate from the time-stepping logic so that:
  - the same solve routines can be reused by any physics problem
  - we can swap a slow direct solve for a faster reusable factorization,
    or an iterative method, without touching ode.py / pde.py

Three options are provided:
  1. direct_solve       - np.linalg.solve, simplest, refactorizes every call
  2. lu_factorize/lu_solve - factorize ONCE, reuse across many solves
                             (this is what a fixed-A time-stepper wants)
  3. conjugate_gradient  - iterative method for symmetric positive-definite
                            systems, useful for large sparse-like systems
                            where forming/factorizing a dense matrix is
                            wasteful
"""

import numpy as np
from scipy.linalg import lu_factor, lu_solve as _scipy_lu_solve


def direct_solve(M, rhs):
    """Solve M x = rhs directly. Refactorizes M every call — fine for
    one-off solves, wasteful if M is reused across many time steps."""
    return np.linalg.solve(M, rhs)


def lu_factorize(M):
    """Factorize M once. Returns an opaque factorization object to be
    passed into lu_solve. Use this when M (e.g. I - dt*A) stays constant
    across many time steps, as in backward Euler for a linear problem."""
    return lu_factor(M)


def lu_solve(factorization, rhs):
    """Solve using a factorization produced by lu_factorize. Much cheaper
    than direct_solve when called repeatedly with the same M."""
    return _scipy_lu_solve(factorization, rhs)


def conjugate_gradient(A, b, x0=None, tol=1e-10, max_iter=1000):
    """
    Solve A x = b for symmetric positive-definite A using the Conjugate
    Gradient method. Included because the project notes call for it
    explicitly as part of the numerical infrastructure, and because it
    scales better than a direct solve for large, sparse-like systems.

    Returns (x, n_iterations_used, converged: bool).
    """
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()

    r = b - A @ x
    p = r.copy()
    rs_old = r @ r

    if np.sqrt(rs_old) < tol:
        return x, 0, True

    for i in range(max_iter):
        Ap = A @ p
        alpha = rs_old / (p @ Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = r @ r

        if np.sqrt(rs_new) < tol:
            return x, i + 1, True

        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return x, max_iter, False