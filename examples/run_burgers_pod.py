"""
Second ROM experiment: a fixed, reproducible demo of the FOM -> POD -> ROM
pipeline for Burgers' equation (Level 3 -- nonlinear, convection +
diffusion).

The actual FOM/POD/ROM logic (including the nonlinear-term projection)
lives in experiments/runner.py -- this script just fixes the parameters
and calls it.
"""

import sys
import os
import numpy as np

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

for path in (PROJECT_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from physics.burgers import Burgers1D
from experiments.runner import run_burgers_experiment

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")


def main():
    # smooth initial "bump" -> convection steepens it, diffusion smooths it
    def bump(x):
        return 1.0 + 0.5 * np.exp(-((x - 0.4) ** 2) / 0.01)

    problem = Burgers1D(
        length=1.0,
        viscosity=0.01,
        n_nodes=300,
        bc_left=1.0,
        bc_right=1.0,
        initial_condition=bump,
        t_final=0.4,
        n_steps=400,
    )
    mode_counts = [2, 5, 10, 20, 50]
    return run_burgers_experiment(problem, mode_counts, results_dir=RESULTS_DIR,
                                   output_prefix="burgers_pod")


if __name__ == "__main__":
    main()
