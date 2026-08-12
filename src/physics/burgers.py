"""
1D Burgers' equation:

    du/dt + u du/dx = nu d2u/dx2      on (0, L)
    u(0, t) = u_left
    u(L, t) = u_right
    u(x, 0) = initial_condition(x)

This is the "Level 3" problem from the project plan: it adds convection
and nonlinearity on top of the heat equation's pure diffusion, making it
much closer to a real CFD problem while still being a 1D, well-understood
test case.

Time-stepping choice
---------------------
Diffusion (nu * d2u/dx2) is linear but stiff — same reason the heat
equation needs an implicit method. Convection (u * du/dx) is nonlinear.
Rather than a full implicit Newton-Raphson solve every step (expensive,
and not needed just to get a working v0.1), this problem is solved with
solvers.ode.semi_implicit_euler: diffusion implicit, convection explicit.
That keeps the linear system solved each step constant (same LU
factorization reused throughout, exactly like the heat equation), while
still capturing the nonlinear convective behavior.

If explicit treatment of convection ever proves inaccurate/unstable for a
chosen dt, the physics here doesn't change — only the solver call in
examples/ would switch strategy.
"""

import numpy as np

from solvers.pde import second_derivative_operator, first_derivative_operator


class Burgers1D:
    def __init__(self, length, viscosity, n_nodes, bc_left, bc_right,
                 initial_condition, t_final, n_steps):
        """
        length            : domain length [m]
        viscosity         : nu, the diffusion coefficient [m^2/s]
        n_nodes           : number of INTERIOR grid points (the unknowns)
        bc_left, bc_right : Dirichlet boundary values for u
        initial_condition : callable x -> u0(x), or a scalar
        t_final           : total simulated time [s]
        n_steps           : number of time steps for the FULL-ORDER run
        """
        self.length = length
        self.nu = viscosity
        self.N = n_nodes
        self.bc_left = bc_left
        self.bc_right = bc_right
        self.t_final = t_final
        self.n_steps = n_steps

        self.dx = length / (n_nodes + 1)
        self.x_interior = np.linspace(self.dx, length - self.dx, n_nodes)
        self.x_full = np.linspace(0.0, length, n_nodes + 2)

        if callable(initial_condition):
            self.u0 = np.array([initial_condition(xi) for xi in self.x_interior])
        else:
            self.u0 = np.full(n_nodes, float(initial_condition))

        # implicit (linear) part: diffusion
        self.A_diff, self.b_diff = second_derivative_operator(
            n_nodes, self.dx, self.nu, bc_left, bc_right
        )

        # explicit (nonlinear) part: convection, built from the first-
        # derivative operator, evaluated as -u * du/dx each step
        self.D1, self.c1 = first_derivative_operator(
            n_nodes, self.dx, bc_left, bc_right
        )

    def convective_term(self, u):
        """-u * du/dx, evaluated at the current state u. Passed as the
        nonlinear_term_fn to solvers.ode.semi_implicit_euler."""
        du_dx = self.D1 @ u + self.c1
        return -(u * du_dx)

    def full_field(self, u_interior):
        """Reattach the (constant) boundary values for plotting."""
        return np.concatenate(([self.bc_left], u_interior, [self.bc_right]))