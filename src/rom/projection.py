"""
Galerkin projection — takes a full-order linear system (A, b, u0) and a
POD basis Phi_r, and produces the reduced system a reduced-order solver
in solvers/ode.py can integrate directly.

    du/dt = A u + b            (full order, N unknowns)
    u ~= Phi_r a                (approximation)
    da/dt = A_r a + b_r         (reduced order, r unknowns)

where:
    A_r = Phi_r^T A Phi_r      (r x r)
    b_r = Phi_r^T b            (r,)
    a0  = Phi_r^T u0           (r,)   -- projected initial condition

This is "Galerkin" projection specifically because we project the
residual onto the same basis Phi_r used to approximate the solution
(as opposed to e.g. Petrov-Galerkin, which would use a different test
basis — not needed for this project, noted here for future reference).
"""


def build_reduced_model(A, b, u0, Phi_r):
    """Project (A, b, u0) onto the reduced basis Phi_r. Returns (A_r, b_r, a0)."""
    A_r = Phi_r.T @ A @ Phi_r
    b_r = Phi_r.T @ b
    a0 = Phi_r.T @ u0
    return A_r, b_r, a0


def project_nonlinear_term(nonlinear_term_fn, Phi_r):
    """
    Wrap a full-order nonlinear term (e.g. Burgers' convective_term(u),
    which expects/returns full-space N-vectors) into a reduced-order
    version usable inside solvers.ode.semi_implicit_euler's reduced loop:

        a -> Phi_r^T @ nonlinear_term_fn(Phi_r @ a)

    i.e. reconstruct to full space, evaluate the nonlinear physics there,
    then project the result back down to reduced coordinates. This is the
    simplest ("naive Galerkin") way to handle a nonlinear term in a ROM —
    it still costs an N-sized evaluation each step, which is a known
    limitation solved in the literature by hyper-reduction / DEIM (noted
    in the project plan as a Level 5 / future topic, not needed now).
    """
    def reduced_nonlinear_term(a):
        u = Phi_r @ a
        return Phi_r.T @ nonlinear_term_fn(u)
    return reduced_nonlinear_term