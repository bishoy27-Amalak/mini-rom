"""
mini-rom command-line interface.

Lets a user pick a supported problem (heat equation / Burgers' equation /
pipe flow), enter its parameters (or accept defaults), and runs the full
FOM -> POD -> ROM -> compare pipeline via src/experiments/runner.py,
printing the selected-results summary and saving plots + a CSV table to
results/.

This file only handles input/menu concerns. The actual experiment logic
lives in src/experiments/runner.py and is shared with examples/run_*.py,
so there's exactly one implementation of the FOM/POD/ROM sweep, not one
per entry point.
"""

import sys
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

for path in (PROJECT_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from physics.heat import HeatEquation
from physics.burgers import Burgers1D
from physics.pipe_flow import PipeFlow1D
from experiments.runner import (
    run_linear_experiment, run_burgers_experiment, run_parameterized_linear_experiment,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ---------------------------------------------------------------------
# small input helpers
# ---------------------------------------------------------------------

def ask_float(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return float(raw) if raw else default


def ask_int(prompt, default):
    raw = input(f"{prompt} [{default}]: ").strip()
    return int(raw) if raw else default


def ask_mode_counts(default=(2, 5, 10, 20, 50)):
    raw = input(f"Mode counts to test, comma-separated [{','.join(map(str, default))}]: ").strip()
    if not raw:
        return list(default)
    return [int(x) for x in raw.split(",")]


# ---------------------------------------------------------------------
# menu-driven problem setup
# ---------------------------------------------------------------------

def setup_and_run_heat():
    print("\n--- 1D Heat Equation ---")
    problem = HeatEquation(
        length=ask_float("Rod length [m]", 1.0),
        diffusivity=ask_float("Thermal diffusivity alpha [m^2/s]", 0.01),
        n_nodes=ask_int("Number of interior nodes (FOM size)", 500),
        t_left=ask_float("Left boundary temperature [C]", 100.0),
        t_right=ask_float("Right boundary temperature [C]", 0.0),
        initial_condition=ask_float("Initial temperature [C]", 20.0),
        t_final=ask_float("Simulation time [s]", 10.0),
        n_steps=ask_int("Number of time steps", 400),
    )
    mode_counts = ask_mode_counts()
    run_linear_experiment(problem, mode_counts, field_name="temperature", unit="°C",
                           x_grid=problem.x_full, xlabel="Position x [m]",
                           ylabel="Temperature [°C]", output_prefix="heat",
                           results_dir=RESULTS_DIR)


def setup_and_run_burgers():
    print("\n--- 1D Burgers' Equation ---")
    length = ask_float("Domain length [m]", 1.0)
    bump_center = ask_float("Initial bump center position [m]", 0.4 * length)

    def bump(x):
        return 1.0 + 0.5 * pow(2.718281828, -((x - bump_center) ** 2) / 0.01)

    problem = Burgers1D(
        length=length,
        viscosity=ask_float("Viscosity nu [m^2/s]", 0.01),
        n_nodes=ask_int("Number of interior nodes (FOM size)", 300),
        bc_left=ask_float("Left boundary velocity [m/s]", 1.0),
        bc_right=ask_float("Right boundary velocity [m/s]", 1.0),
        initial_condition=bump,
        t_final=ask_float("Simulation time [s]", 0.4),
        n_steps=ask_int("Number of time steps", 400),
    )
    mode_counts = ask_mode_counts()
    run_burgers_experiment(problem, mode_counts, results_dir=RESULTS_DIR)


def setup_and_run_pipe_flow():
    print("\n--- Pipe Flow ---")
    problem = PipeFlow1D(
        radius=ask_float("Pipe radius [m]", 0.05),
        length=ask_float("Pipe length [m] (reference only)", 2.0),
        viscosity=ask_float("Kinematic viscosity nu [m^2/s]", 1e-6),
        density=ask_float("Density [kg/m^3] (reference only)", 1000.0),
        mean_velocity=ask_float("Target mean velocity [m/s]", 1.0),
        n_nodes=ask_int("Number of radial nodes (FOM size)", 200),
        t_final=ask_float("Simulation time [s] (needs several R^2/nu)", 6000.0),
        n_steps=ask_int("Number of time steps", 600),
    )
    mode_counts = ask_mode_counts()
    run_linear_experiment(problem, mode_counts, field_name="velocity", unit="m/s",
                           x_grid=problem.r_full, xlabel="Radial position r [m]",
                           ylabel="Axial velocity [m/s]", output_prefix="pipe_flow",
                           results_dir=RESULTS_DIR)


# ---------------------------------------------------------------------
# main menu loop
# ---------------------------------------------------------------------

MENU = """
========================================
 mini-rom -- FOM / POD-ROM experiment runner
========================================
 1) 1D Heat Equation
 2) 1D Burgers' Equation
 3) Pipe Flow
 4) Parameterized Heat Equation (train on several diffusivities,
    test on an unseen one)
 0) Exit
"""


def setup_and_run_parameterized_heat():
    print("\n--- Parameterized Heat Equation ---")
    print("Trains one POD basis pooled across several diffusivity values,\n"
          "then tests it on diffusivity values it never trained on.\n")

    length = ask_float("Rod length [m]", 1.0)
    n_nodes = ask_int("Number of interior nodes (FOM size)", 300)
    t_left = ask_float("Left boundary temperature [C]", 100.0)
    t_right = ask_float("Right boundary temperature [C]", 0.0)
    initial_condition = ask_float("Initial temperature [C]", 20.0)
    t_final = ask_float("Simulation time [s]", 10.0)
    n_steps = ask_int("Number of time steps", 300)

    raw = input("Training diffusivity values, comma-separated [0.005,0.01,0.015,0.02,0.025]: ").strip()
    training_alphas = [float(x) for x in raw.split(",")] if raw else [0.005, 0.010, 0.015, 0.020, 0.025]

    test_alpha_interp = ask_float("Test diffusivity (interpolation, inside training range)",
                                   sum(training_alphas) / len(training_alphas))
    test_alpha_extrap = ask_float("Test diffusivity (extrapolation, outside training range)",
                                   max(training_alphas) * 2)
    test_cases = [("interpolation", test_alpha_interp), ("extrapolation", test_alpha_extrap)]

    mode_counts = ask_mode_counts()

    def problem_factory(alpha):
        return HeatEquation(length=length, diffusivity=alpha, n_nodes=n_nodes,
                             t_left=t_left, t_right=t_right,
                             initial_condition=initial_condition,
                             t_final=t_final, n_steps=n_steps)

    run_parameterized_linear_experiment(
        problem_factory=problem_factory,
        training_param_values=training_alphas,
        test_cases=test_cases,
        mode_counts=mode_counts,
        get_grid=lambda problem: problem.x_full,
        xlabel="Position x [m]", ylabel="Temperature [°C]",
        output_prefix="parameterized_heat", results_dir=RESULTS_DIR,
    )


def main():
    while True:
        print(MENU)
        choice = input("Choose a problem: ").strip()

        if choice == "1":
            setup_and_run_heat()
        elif choice == "2":
            setup_and_run_burgers()
        elif choice == "3":
            setup_and_run_pipe_flow()
        elif choice == "4":
            setup_and_run_parameterized_heat()
        elif choice == "0":
            print("Goodbye.")
            break
        else:
            print("Not a valid option, try again.")
            continue

        again = input("\nRun another experiment? [y/N]: ").strip().lower()
        if again != "y":
            print("Goodbye.")
            break


if __name__ == "__main__":
    main()