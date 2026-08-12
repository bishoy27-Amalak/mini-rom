"""
Simplified pipe flow: transient, axisymmetric flow in a circular pipe
cross-section, starting from rest and developing toward the steady
Poiseuille (parabolic) velocity profile under a constant driving pressure
gradient.

    du/dt = nu * (d2u/dr2 + (1/r) du/dr) + G      on (0, R)
    du/dr(0, t) = 0        (symmetry at the centerline)
    u(R, t) = 0             (no-slip at the wall)
    u(r, 0) = 0              (starts from rest)

Simplification made here, stated explicitly (per the project plan, this
is v0.1's chosen scope, not an oversight):
  - The flow is treated as UNIFORM ALONG THE PIPE LENGTH — i.e. this is a
    developing-in-TIME, not developing-in-LENGTH, model. `length` is
    accepted as a parameter (kept for future 2D extensions / reference)
    but does not affect this 1D-radial solve.
  - `viscosity` is treated as kinematic viscosity (nu, m^2/s). `density`
    is stored but not needed by this formulation (it would matter if the
    driving parameter were a raw pressure gradient in Pa/m; instead we
    derive the driving term G from a target mean velocity, see below).

Why parameterize by mean_velocity instead of a raw pressure gradient:
the steady-state solution of this equation is exactly the classic
Poiseuille profile u(r) = G/(4 nu) (R^2 - r^2), whose mean velocity is
G R^2 / (8 nu). Inverting that lets a user specify a target mean velocity
(closer to the project notes' `inlet_velocity` parameter) and have G
derived automatically:

    G = 8 * nu * mean_velocity / R^2

This also gives a free validation case: run the FOM to a long t_final and
its steady profile should match steady_state_profile() below.
"""

import numpy as np

from solvers.pde import cylindrical_laplacian_operator


class PipeFlow1D:
    def __init__(self, radius, length, viscosity, density, mean_velocity,
                 n_nodes, t_final, n_steps):
        """
        radius        : pipe radius R [m]
        length        : pipe length [m] (stored for reference; not used
                         by this length-uniform 1D-radial formulation)
        viscosity     : kinematic viscosity nu [m^2/s]
        density       : fluid density [kg/m^3] (stored for reference;
                         not needed by this formulation)
        mean_velocity : target mean (bulk) velocity at steady state [m/s]
                         -- used to derive the driving pressure gradient
        n_nodes       : number of radial points from the centerline
                         (r=0, included as an unknown) out to just before
                         the wall
        t_final       : total simulated time [s]
        n_steps       : number of time steps for the FULL-ORDER run
        """
        self.R = radius
        self.length = length
        self.nu = viscosity
        self.density = density
        self.mean_velocity = mean_velocity
        self.N = n_nodes
        self.t_final = t_final
        self.n_steps = n_steps

        self.dr = radius / n_nodes
        self.r_interior = np.arange(n_nodes) * self.dr       # r_0 = 0, ..., r_{N-1}
        self.r_full = np.append(self.r_interior, radius)      # incl. wall

        # derive the constant driving term from the target mean velocity
        # via the steady Poiseuille relation: mean_u = G R^2 / (8 nu)
        self.G = 8.0 * self.nu * mean_velocity / radius ** 2

        self.u0 = np.zeros(n_nodes)  # starts from rest

        A_lap, b_wall = cylindrical_laplacian_operator(
            n_nodes, self.dr, self.nu, wall_value=0.0
        )
        self.A = A_lap
        self.b = b_wall + self.G * np.ones(n_nodes)  # + uniform forcing

    def steady_state_profile(self):
        """Analytical steady-state (Poiseuille) profile at the interior
        nodes, u(r) = G/(4 nu) (R^2 - r^2). Useful for validating the FOM
        by running it to a long t_final and comparing."""
        return (self.G / (4.0 * self.nu)) * (self.R ** 2 - self.r_interior ** 2)

    def full_field(self, u_interior):
        """Reattach the wall value (always 0, no-slip) for plotting."""
        return np.concatenate((u_interior, [0.0]))