"""
Parameterized ROM experiment (Phase 3 / project-plan section O-P): a
fixed, reproducible demo answering "can a ROM trained on some parameter
values predict an unseen one?" for the 1D heat equation, with diffusivity
as the varying parameter.

The actual train/test logic lives in
experiments/runner.py:run_parameterized_linear_experiment (shared with
main.py's interactive parameterized-heat path) -- this script just fixes
the parameters and calls it.
"""

import sys
import os

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")

for path in (PROJECT_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from physics.heat import HeatEquation
from experiments.runner import run_parameterized_linear_experiment

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# fixed problem settings -- only diffusivity varies across runs
FIXED = dict(length=1.0, n_nodes=300, t_left=100.0, t_right=0.0,
             initial_condition=20.0, t_final=10.0, n_steps=300)

TRAINING_ALPHAS = [0.005, 0.010, 0.015, 0.020, 0.025]
TEST_CASES = [
    ("interpolation", 0.0175),  # inside [0.005, 0.025]
    ("extrapolation", 0.045),   # well outside the training range
]
MODE_COUNTS = [5, 10, 20, 40]


def main():
    def problem_factory(alpha):
        return HeatEquation(diffusivity=alpha, **FIXED)

    return run_parameterized_linear_experiment(
        problem_factory=problem_factory,
        training_param_values=TRAINING_ALPHAS,
        test_cases=TEST_CASES,
        mode_counts=MODE_COUNTS,
        get_grid=lambda problem: problem.x_full,
        xlabel="Position x [m]", ylabel="Temperature [°C]",
        output_prefix="parameterized_heat", results_dir=RESULTS_DIR,
    )


if __name__ == "__main__":
    main()
