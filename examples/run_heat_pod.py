"""
First ROM experiment (see project notes, section V): a fixed, reproducible
demo of the FOM -> POD -> ROM pipeline for the 1D heat equation.

The actual FOM/POD/ROM logic lives in experiments/runner.py (shared with
main.py's interactive heat-equation path) -- this script just fixes the
parameters and calls it.
"""

import sys
import os

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

for path in (PROJECT_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from physics.heat import HeatEquation
from experiments.runner import run_linear_experiment

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def main():
    problem = HeatEquation(
        length=1.0,
        diffusivity=0.01,
        n_nodes=500,          # N = 500 interior unknowns -> a "large" FOM
        t_left=100.0,
        t_right=0.0,
        initial_condition=20.0,
        t_final=10.0,
        n_steps=400,
    )
    mode_counts = [2, 5, 10, 20, 50]
    return run_linear_experiment(
        problem, mode_counts, field_name="temperature", unit="°C",
        x_grid=problem.x_full, xlabel="Position x [m]", ylabel="Temperature [°C]",
        output_prefix="heat_pod", results_dir=RESULTS_DIR,
    )


if __name__ == "__main__":
    main()
