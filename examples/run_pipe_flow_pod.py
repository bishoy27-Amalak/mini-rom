"""
Third ROM experiment: a fixed, reproducible demo of the FOM -> POD -> ROM
pipeline for pipe flow (transient, axisymmetric, developing toward the
Poiseuille profile). Linear, like the heat equation, so it uses the same
run_linear_experiment shared runner.

Also reports a validation check "for free": since pipe_flow.py has a
known analytical steady-state solution, we compare the FOM's final state
to it before doing any ROM work.
"""

import sys
import os

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

for path in (PROJECT_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from physics.pipe_flow import PipeFlow1D
from solvers.ode import backward_euler
from rom.reconstruction import relative_error
from experiments.runner import run_linear_experiment

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def main():
    problem = PipeFlow1D(
        radius=0.05,
        length=2.0,
        viscosity=1e-6,       # water, kinematic viscosity
        density=1000,
        mean_velocity=1.0,
        n_nodes=200,
        t_final=6000.0,        # several diffusion time scales, R^2/nu = 2500s
        n_steps=600,
    )

    # validation-for-free: compare FOM's final state to the analytical
    # Poiseuille profile before running any ROM comparison
    _, fom_snapshots = backward_euler(problem.A, problem.b, problem.u0,
                                       problem.t_final, problem.n_steps)
    steady_check_err = relative_error(problem.steady_state_profile(), fom_snapshots[:, -1])
    print(f"FOM vs. analytical Poiseuille profile (validation check): "
          f"relative error = {steady_check_err:.3e}\n")

    mode_counts = [2, 5, 10, 20, 50]
    return run_linear_experiment(
        problem, mode_counts, field_name="velocity", unit="m/s",
        x_grid=problem.r_full, xlabel="Radial position r [m]", ylabel="Axial velocity [m/s]",
        output_prefix="pipe_flow_pod", results_dir=RESULTS_DIR,
    )


if __name__ == "__main__":
    main()
