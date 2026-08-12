"""
1D Heat Equation problem definition.

    dT/dt = alpha * d2T/dx2      on (0, L)
    T(0, t) = T_left
    T(L, t) = T_right
    T(x, 0) = initial_condition(x)

Spatial discretization is delegated to solvers/pde.py so the same operator
builder is shared with other diffusive problems (e.g. Burgers' diffusion
term). This class just wires up the physical parameters and exposes
(A, b, u0) — a linear ODE system du/dt = A u + b — for a solver in
solvers/ode.py to integrate in time.
"""

import numpy as np

from solvers.pde import second_derivative_operator


class HeatEquation:
    def __init__(self, length, diffusivity, n_nodes, t_left, t_right,
                 initial_condition, t_final, n_steps):
        """
        length            : rod length [m]
        diffusivity       : thermal diffusivity alpha [m^2/s]
        n_nodes           : number of INTERIOR grid points (the unknowns)
        t_left, t_right   : Dirichlet boundary temperatures
        initial_condition : callable x -> T0(x), or a scalar
        t_final           : total simulated time [s]
        n_steps           : number of time steps used for the FULL-ORDER run
        """
        self.length = length
        self.alpha = diffusivity
        self.N = n_nodes
        self.t_left = t_left
        self.t_right = t_right
        self.t_final = t_final
        self.n_steps = n_steps

        # grid: N interior points, boundaries at x=0 and x=L are NOT unknowns
        self.dx = length / (n_nodes + 1)
        self.x_interior = np.linspace(self.dx, length - self.dx, n_nodes)
        self.x_full = np.linspace(0.0, length, n_nodes + 2)  # incl. boundaries

        # initial condition on interior nodes
        if callable(initial_condition):
            self.u0 = np.array([initial_condition(xi) for xi in self.x_interior])
        else:
            self.u0 = np.full(n_nodes, float(initial_condition))

        self.A, self.b = second_derivative_operator(
            n_nodes, self.dx, self.alpha, t_left, t_right
        )

    def full_field(self, u_interior):
        """Reattach the (constant) boundary values for plotting."""
        return np.concatenate(([self.t_left], u_interior, [self.t_right]))