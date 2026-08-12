"""
Validation tests. These aren't just "does it crash" checks — each one
compares a solver/physics result against a known analytical answer, per
the project plan's requirement to validate before trusting a solver as
ground truth for ROM.

Run with: pytest tests/
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from solvers.ode import backward_euler, rk4
from solvers.linear import direct_solve, lu_factorize, lu_solve, conjugate_gradient
from solvers.pde import second_derivative_operator
from physics.heat import HeatEquation
from physics.pipe_flow import PipeFlow1D
from rom.pod import compute_pod_basis
from rom.projection import build_reduced_model
from rom.reconstruction import reconstruct, relative_error


def test_rk4_matches_analytical_decay():
    """du/dt = -k u has the exact solution u(t) = u0 * exp(-k t)."""
    k = 0.5
    u0 = np.array([1.0])
    A = np.array([[-k]])
    b = np.array([0.0])
    t_final = 5.0
    n_steps = 500

    times, snapshots = rk4(A, b, u0, t_final, n_steps)
    analytical = u0[0] * np.exp(-k * times)

    rel_err = np.linalg.norm(snapshots[0] - analytical) / np.linalg.norm(analytical)
    assert rel_err < 1e-6


def test_linear_solvers_agree():
    """direct_solve, lu_solve, and conjugate_gradient should all agree on
    a random SPD system."""
    rng = np.random.default_rng(0)
    M = rng.random((30, 30))
    M = M @ M.T + 30 * np.eye(30)
    rhs = rng.random(30)

    x_direct = direct_solve(M, rhs)
    x_lu = lu_solve(lu_factorize(M), rhs)
    x_cg, _, converged = conjugate_gradient(M, rhs, tol=1e-10, max_iter=500)

    assert converged
    assert np.allclose(x_direct, x_lu)
    assert np.allclose(x_direct, x_cg, atol=1e-6)


def test_pde_operator_matches_heat_equation():
    """solvers.pde.second_derivative_operator should build the exact same
    (A, b) that physics.heat.HeatEquation uses internally."""
    problem = HeatEquation(length=1.0, diffusivity=0.01, n_nodes=50,
                            t_left=100.0, t_right=0.0, initial_condition=20.0,
                            t_final=10.0, n_steps=100)
    A, b = second_derivative_operator(problem.N, problem.dx, problem.alpha,
                                       problem.t_left, problem.t_right)
    assert np.allclose(A, problem.A)
    assert np.allclose(b, problem.b)


def test_heat_equation_reaches_correct_steady_state():
    """As t -> large, the heat equation should approach the linear
    steady-state profile between the two boundary temperatures."""
    problem = HeatEquation(length=1.0, diffusivity=0.01, n_nodes=50,
                            t_left=100.0, t_right=0.0, initial_condition=20.0,
                            t_final=500.0, n_steps=1000)
    _, snapshots = backward_euler(problem.A, problem.b, problem.u0,
                                   problem.t_final, problem.n_steps)

    steady_numerical = snapshots[:, -1]
    steady_analytical = problem.t_left + (problem.t_right - problem.t_left) * (
        problem.x_interior / problem.length
    )

    rel_err = np.linalg.norm(steady_numerical - steady_analytical) / np.linalg.norm(steady_analytical)
    assert rel_err < 1e-3


def test_pipe_flow_reaches_poiseuille_profile():
    """Given enough time (several diffusion time scales R^2/nu), pipe
    flow should converge to the analytical parabolic Poiseuille profile."""
    pipe = PipeFlow1D(radius=0.05, length=2.0, viscosity=1e-6, density=1000,
                       mean_velocity=1.0, n_nodes=80, t_final=6000.0, n_steps=2000)
    _, snapshots = backward_euler(pipe.A, pipe.b, pipe.u0, pipe.t_final, pipe.n_steps)

    numerical_steady = snapshots[:, -1]
    analytical_steady = pipe.steady_state_profile()

    rel_err = np.linalg.norm(numerical_steady - analytical_steady) / np.linalg.norm(analytical_steady)
    assert rel_err < 1e-4


def test_pod_rom_converges_to_fom_as_modes_increase():
    """More POD modes should never make the ROM approximation worse."""
    problem = HeatEquation(length=1.0, diffusivity=0.01, n_nodes=200,
                            t_left=100.0, t_right=0.0, initial_condition=20.0,
                            t_final=10.0, n_steps=200)
    _, fom_snapshots = backward_euler(problem.A, problem.b, problem.u0,
                                       problem.t_final, problem.n_steps)
    Phi_full, _ = compute_pod_basis(fom_snapshots[:, 1:])

    errors = []
    for r in [2, 5, 10, 20]:
        Phi_r = Phi_full[:, :r]
        A_r, b_r, a0 = build_reduced_model(problem.A, problem.b, problem.u0, Phi_r)
        _, a_snap = backward_euler(A_r, b_r, a0, problem.t_final, problem.n_steps)
        rom_snapshots = reconstruct(Phi_r, a_snap)
        errors.append(relative_error(fom_snapshots, rom_snapshots))

    assert all(errors[i + 1] <= errors[i] + 1e-12 for i in range(len(errors) - 1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))