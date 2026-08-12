"""
Generic finite-difference spatial discretization, shared by every physics
problem (heat.py now, burgers.py / pipe_flow.py later) so each one doesn't
re-derive its own operator matrices.

All problems here use N INTERIOR grid points on a domain [0, L], with
Dirichlet boundary conditions at both ends (the boundary values themselves
are not part of the unknown vector). Discretizing a spatial derivative
turns the PDE into a linear ODE system:

    du/dt = A u + b

where A is the (constant) discretized spatial operator and b carries the
constant boundary-condition contribution.

Currently provided:
  - second_derivative_operator : builds the diffusion term (d2/dx2), used
    by the heat equation now, and by the diffusive part of Burgers' later.
  - first_derivative_operator  : builds the convection term (d/dx, central
    difference), needed by Burgers' equation (u * du/dx). Not used yet by
    any problem, but lives here so burgers.py can reuse it directly.
"""

import numpy as np


def second_derivative_operator(n_nodes, dx, coeff, bc_left, bc_right):
    """
    Build (A, b) for the discretized term  coeff * d2u/dx2  on n_nodes
    interior points, with Dirichlet boundary values bc_left, bc_right.

    A is the constant tridiagonal (-2, 1, 1) operator scaled by coeff/dx^2.
    b carries the boundary contribution (nonzero only in the first and
    last entries, since only the nodes adjacent to a boundary "feel" it).
    """
    A = np.zeros((n_nodes, n_nodes))
    b = np.zeros(n_nodes)
    dx2 = dx ** 2

    for i in range(n_nodes):
        A[i, i] = -2.0
        if i - 1 >= 0:
            A[i, i - 1] = 1.0
        if i + 1 < n_nodes:
            A[i, i + 1] = 1.0

    A *= coeff / dx2

    b[0] += coeff / dx2 * bc_left
    b[-1] += coeff / dx2 * bc_right

    return A, b


def first_derivative_operator(n_nodes, dx, bc_left, bc_right):
    """
    Build (D, c) for the discretized term  du/dx  on n_nodes interior
    points, using a central difference, with Dirichlet boundary values
    bc_left, bc_right.

    D is the constant tridiagonal (0, -1, 1)/(2dx) operator.
    c carries the boundary contribution, same idea as in
    second_derivative_operator.

    Not used by any problem yet — added ahead of Burgers' equation, which
    needs this for its convection term u * du/dx.
    """
    D = np.zeros((n_nodes, n_nodes))
    c = np.zeros(n_nodes)

    for i in range(n_nodes):
        if i - 1 >= 0:
            D[i, i - 1] = -1.0
        if i + 1 < n_nodes:
            D[i, i + 1] = 1.0

    D /= (2.0 * dx)

    c[0] += -bc_left / (2.0 * dx)
    c[-1] += bc_right / (2.0 * dx)

    return D, c


def cylindrical_laplacian_operator(n_nodes, dr, coeff, wall_value):
    """
    Build (A, b) for the discretized axisymmetric radial term

        coeff * (d2u/dr2 + (1/r) du/dr)

    on n_nodes points from the pipe centerline r=0 out to (but not
    including) the wall, i.e. r_i = i*dr for i = 0, ..., n_nodes-1, with
    the wall at r = n_nodes*dr.

    Boundary conditions:
      - centerline (r=0, node 0): symmetry (du/dr = 0), NOT Dirichlet —
        handled via the standard ghost-point limit 2*u''(0), which
        discretizes to 4*(u_1 - u_0)/dr^2.
      - wall (r = n_nodes*dr): Dirichlet, value = wall_value (no-slip
        means wall_value is normally 0, kept general here anyway).

    Used by physics/pipe_flow.py. Kept separate from
    second_derivative_operator because the coordinate-singularity at r=0
    and the mixed (Neumann + Dirichlet) boundary conditions make this a
    genuinely different operator, not a special case of the Cartesian one.
    """
    A = np.zeros((n_nodes, n_nodes))
    b = np.zeros(n_nodes)

    # centerline node (i = 0): symmetry BC via ghost point (u_{-1} = u_1)
    A[0, 0] = -4.0 / dr ** 2
    A[0, 1] = 4.0 / dr ** 2

    # interior nodes (i = 1, ..., n_nodes-2)
    for i in range(1, n_nodes - 1):
        r_i = i * dr
        coeff_plus = 1.0 / dr ** 2 + 1.0 / (2.0 * r_i * dr)
        coeff_minus = 1.0 / dr ** 2 - 1.0 / (2.0 * r_i * dr)
        A[i, i] = -2.0 / dr ** 2
        A[i, i - 1] = coeff_minus
        A[i, i + 1] = coeff_plus

    # last node before the wall (i = n_nodes-1): u_{i+1} is the wall,
    # a known Dirichlet value -> goes into b, not A
    i = n_nodes - 1
    r_i = i * dr
    coeff_plus = 1.0 / dr ** 2 + 1.0 / (2.0 * r_i * dr)
    coeff_minus = 1.0 / dr ** 2 - 1.0 / (2.0 * r_i * dr)
    A[i, i] = -2.0 / dr ** 2
    A[i, i - 1] = coeff_minus
    b[i] += coeff_plus * wall_value

    A *= coeff
    b *= coeff

    return A, b