"""
Time integrators for linear ODE systems of the form

    du/dt = A u + b

Backward Euler is used for the full-order model because diffusion problems
are numerically stiff: an explicit method (Euler/RK4) would force an
extremely small time step as N grows (dt ~ dx^2). Backward Euler is
unconditionally stable, so we can pick dt based on how many snapshots we
want, not on stability limits.

RK4 (explicit) is provided too, since it's useful for the much smaller
reduced-order systems where stiffness is far less restrictive, and for
validating against the analytical solution in the ODE (Level 1) sandbox.
"""

import numpy as np

from solvers.linear import lu_factorize, lu_solve


def backward_euler(A, b, u0, t_final, n_steps):
    """
    Solve du/dt = A u + b with backward (implicit) Euler.
    Returns:
        times      : (n_steps+1,)
        snapshots  : (N, n_steps+1)  -- one column per time step, incl. t=0
    """
    N = len(u0)
    dt = t_final / n_steps
    I = np.eye(N)
    M = I - dt * A                  # constant across steps (A is constant)
    factorization = lu_factorize(M)  # factorize once, reuse every step

    snapshots = np.zeros((N, n_steps + 1))
    snapshots[:, 0] = u0
    u = u0.copy()
    for k in range(n_steps):
        rhs = u + dt * b
        u = lu_solve(factorization, rhs)
        snapshots[:, k + 1] = u

    times = np.linspace(0.0, t_final, n_steps + 1)
    return times, snapshots


def semi_implicit_euler(A_implicit, b_implicit, nonlinear_term_fn, u0, t_final, n_steps):
    """
    IMEX (implicit-explicit) Euler for

        du/dt = A_implicit u + b_implicit + nonlinear_term_fn(u)

    The linear part (A_implicit, b_implicit) — typically diffusion — is
    treated IMPLICITLY, so it doesn't force a tiny time step regardless of
    how stiff diffusion is. The nonlinear part — typically convection, via
    nonlinear_term_fn(u) — is treated EXPLICITLY at the current step,
    avoiding a full Newton-Raphson solve every step.

    This is the scheme used by Burgers' equation (physics/burgers.py):
    diffusion is linear and stiff -> implicit; convection u*du/dx is
    nonlinear but comparatively mild -> explicit.

    Returns:
        times      : (n_steps+1,)
        snapshots  : (N, n_steps+1)
    """
    N = len(u0)
    dt = t_final / n_steps
    I = np.eye(N)
    M = I - dt * A_implicit
    factorization = lu_factorize(M)  # A_implicit is constant -> factorize once

    snapshots = np.zeros((N, n_steps + 1))
    snapshots[:, 0] = u0
    u = u0.copy()
    for k in range(n_steps):
        rhs = u + dt * (b_implicit + nonlinear_term_fn(u))
        u = lu_solve(factorization, rhs)
        snapshots[:, k + 1] = u

    times = np.linspace(0.0, t_final, n_steps + 1)
    return times, snapshots


def rk4(A, b, u0, t_final, n_steps):
    """Explicit RK4 for du/dt = A u + b. Use for small/non-stiff systems."""
    N = len(u0)
    dt = t_final / n_steps

    def f(u):
        return A @ u + b

    snapshots = np.zeros((N, n_steps + 1))
    snapshots[:, 0] = u0
    u = u0.copy()
    for k in range(n_steps):
        k1 = f(u)
        k2 = f(u + 0.5 * dt * k1)
        k3 = f(u + 0.5 * dt * k2)
        k4 = f(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        snapshots[:, k + 1] = u

    times = np.linspace(0.0, t_final, n_steps + 1)
    return times, snapshots