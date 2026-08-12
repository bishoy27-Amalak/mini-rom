"""
Shared experiment orchestration: solve the FOM, build a POD basis, sweep
reduced dimensions, print the selected-results summary, and save plots +
a CSV table. This exists so main.py (interactive) and examples/run_*.py
(fixed demo scripts) call the SAME code instead of each having their own
copy of this loop.

Two entry points, matching the two families of physics problem in this
project:
  - run_linear_experiment  : anything reducible to du/dt = A u + b,
    solved with solvers.ode.backward_euler (heat equation, pipe flow).
  - run_burgers_experiment : Burgers' equation specifically, whose
    nonlinear convective term needs solvers.ode.semi_implicit_euler and
    rom.projection.project_nonlinear_term.

If a fourth linear or Burgers-like problem is added later, it should be
able to reuse one of these two functions rather than adding a third.
"""

import os
import time
import tracemalloc

from solvers.ode import backward_euler, semi_implicit_euler
from rom.pod import compute_pod_basis, energy_captured
from rom.projection import build_reduced_model, project_nonlinear_term
from rom.reconstruction import reconstruct, relative_error
from visualization.plots import (
    ensure_dir, plot_singular_values, plot_error_and_speedup_vs_modes,
    plot_field_comparison,
)
from visualization.report import build_row, print_summary, write_results_table


def run_linear_experiment(problem, mode_counts, field_name, unit, x_grid,
                           xlabel, ylabel, output_prefix, results_dir):
    """Run the FOM -> POD -> ROM sweep for a linear problem (heat, pipe
    flow). Prints the summary, saves plots + CSV to results_dir, and
    returns the list of per-r summary rows."""
    ensure_dir(results_dir)

    t0 = time.perf_counter()
    tracemalloc.start()
    _, fom_snapshots = backward_euler(problem.A, problem.b, problem.u0,
                                       problem.t_final, problem.n_steps)
    _, fom_peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    fom_runtime = time.perf_counter() - t0

    print(f"\nFOM: N={problem.N} DOF, {problem.n_steps} steps, "
          f"runtime={fom_runtime:.4f}s, peak_mem={fom_peak_mem/1e6:.3f} MB\n")

    snapshot_matrix = fom_snapshots[:, 1:]
    Phi_full, singular_values = compute_pod_basis(snapshot_matrix)

    rows = []
    for r in mode_counts:
        Phi_r = Phi_full[:, :r]
        A_r, b_r, a0 = build_reduced_model(problem.A, problem.b, problem.u0, Phi_r)

        t0 = time.perf_counter()
        tracemalloc.start()
        _, a_snap = backward_euler(A_r, b_r, a0, problem.t_final, problem.n_steps)
        _, rom_peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rom_runtime = time.perf_counter() - t0

        rom_snapshots = reconstruct(Phi_r, a_snap)
        row = build_row(
            r=r, fom_snapshots=fom_snapshots, rom_snapshots_reconstructed=rom_snapshots,
            rel_error=relative_error(fom_snapshots, rom_snapshots),
            fom_runtime=fom_runtime, rom_runtime=rom_runtime,
            fom_mem_MB=fom_peak_mem / 1e6, rom_mem_MB=rom_peak_mem / 1e6,
            energy_captured=energy_captured(singular_values, r),
        )
        rows.append(row)
        print_summary(row, field_name=field_name, unit=unit)
        print()

    _save_outputs(
        problem, rows, singular_values, mode_counts, Phi_full, fom_snapshots,
        x_grid, xlabel, ylabel, output_prefix, results_dir,
        solve_reduced=lambda A_r, b_r, a0: backward_euler(
            A_r, b_r, a0, problem.t_final, problem.n_steps),
        A=problem.A, b=problem.b, u0=problem.u0,
    )
    return rows


def run_burgers_experiment(problem, mode_counts, results_dir, output_prefix="burgers"):
    """Run the FOM -> POD -> ROM sweep for Burgers' equation (nonlinear
    convection + linear diffusion). Same contract as
    run_linear_experiment, but drives solvers.ode.semi_implicit_euler and
    projects the nonlinear convective term."""
    ensure_dir(results_dir)

    t0 = time.perf_counter()
    tracemalloc.start()
    _, fom_snapshots = semi_implicit_euler(
        problem.A_diff, problem.b_diff, problem.convective_term,
        problem.u0, problem.t_final, problem.n_steps)
    _, fom_peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    fom_runtime = time.perf_counter() - t0

    print(f"\nFOM: N={problem.N} DOF, {problem.n_steps} steps, "
          f"runtime={fom_runtime:.4f}s, peak_mem={fom_peak_mem/1e6:.3f} MB\n")

    snapshot_matrix = fom_snapshots[:, 1:]
    Phi_full, singular_values = compute_pod_basis(snapshot_matrix)

    rows = []
    for r in mode_counts:
        Phi_r = Phi_full[:, :r]
        A_r, b_r, a0 = build_reduced_model(problem.A_diff, problem.b_diff, problem.u0, Phi_r)
        reduced_convective_term = project_nonlinear_term(problem.convective_term, Phi_r)

        t0 = time.perf_counter()
        tracemalloc.start()
        _, a_snap = semi_implicit_euler(A_r, b_r, reduced_convective_term, a0,
                                         problem.t_final, problem.n_steps)
        _, rom_peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rom_runtime = time.perf_counter() - t0

        rom_snapshots = reconstruct(Phi_r, a_snap)
        row = build_row(
            r=r, fom_snapshots=fom_snapshots, rom_snapshots_reconstructed=rom_snapshots,
            rel_error=relative_error(fom_snapshots, rom_snapshots),
            fom_runtime=fom_runtime, rom_runtime=rom_runtime,
            fom_mem_MB=fom_peak_mem / 1e6, rom_mem_MB=rom_peak_mem / 1e6,
            energy_captured=energy_captured(singular_values, r),
        )
        rows.append(row)
        print_summary(row, field_name="velocity", unit="m/s")
        print()

    def solve_reduced(A_r, b_r, a0):
        reduced_convective_term = project_nonlinear_term(
            problem.convective_term, Phi_full[:, :a0.shape[0]])
        return semi_implicit_euler(A_r, b_r, reduced_convective_term, a0,
                                    problem.t_final, problem.n_steps)

    _save_outputs(
        problem, rows, singular_values, mode_counts, Phi_full, fom_snapshots,
        problem.x_full, "Position x [m]", "Velocity [m/s]", output_prefix, results_dir,
        solve_reduced=solve_reduced, A=problem.A_diff, b=problem.b_diff, u0=problem.u0,
    )
    return rows


def _save_outputs(problem, rows, singular_values, mode_counts, Phi_full,
                   fom_snapshots, x_grid, xlabel, ylabel, output_prefix,
                   results_dir, solve_reduced, A, b, u0):
    table_path = os.path.join(results_dir, f"{output_prefix}_results.csv")
    write_results_table(rows, table_path)
    print(f"Saved results table -> {table_path}")

    plot_singular_values(
        singular_values, os.path.join(results_dir, f"{output_prefix}_singular_values.png"),
        title=f"POD singular value decay — {output_prefix}",
    )
    plot_error_and_speedup_vs_modes(
        mode_counts, [row["rel_error"] for row in rows], [row["speedup"] for row in rows],
        os.path.join(results_dir, f"{output_prefix}_error_and_speedup_vs_modes.png"),
    )

    rom_fields_by_r = {}
    for r in mode_counts[:3]:
        Phi_r = Phi_full[:, :r]
        A_r, b_r, a0 = build_reduced_model(A, b, u0, Phi_r)
        _, a_snap = solve_reduced(A_r, b_r, a0)
        rom_fields_by_r[r] = problem.full_field(reconstruct(Phi_r, a_snap)[:, -1])

    plot_field_comparison(
        x_grid, problem.full_field(fom_snapshots[:, -1]), rom_fields_by_r,
        os.path.join(results_dir, f"{output_prefix}_fom_vs_rom_profile.png"),
        xlabel=xlabel, ylabel=ylabel,
        title=f"FOM vs. ROM profile at t={problem.t_final}s",
    )


def run_parameterized_linear_experiment(problem_factory, training_param_values, test_cases,
                                         mode_counts, get_grid, xlabel, ylabel,
                                         output_prefix, results_dir):
    """
    Parameterized ROM: train a POD basis pooled across several parameter
    values, then test it on UNSEEN parameter values by projecting each
    test case's own (A, b, u0) onto the training basis. Answers "does a
    ROM trained on some cases predict a new one?" rather than just
    reconstructing a case it already saw.

    problem_factory  : callable(param_value) -> a linear problem object
                        (must expose .A, .b, .u0, .t_final, .n_steps,
                        .full_field(u), and N via len(.u0))
    training_param_values : list of parameter values to train the basis on
    test_cases        : list of (label, param_value) tuples to test on
    mode_counts       : list of r values to sweep for each test case
    get_grid          : callable(problem) -> full grid array, for plotting
                         (problems differ in what they call their grid,
                         e.g. x_full vs r_full)

    Returns (rows, Phi_full, singular_values).
    """
    ensure_dir(results_dir)

    print("Training snapshots at parameter values =", training_param_values)
    training_snapshot_matrices = []
    for value in training_param_values:
        problem = problem_factory(value)
        _, snapshots = backward_euler(problem.A, problem.b, problem.u0,
                                       problem.t_final, problem.n_steps)
        training_snapshot_matrices.append(snapshots[:, 1:])  # skip t=0

    from rom.pod import stack_snapshots
    pooled_snapshots = stack_snapshots(*training_snapshot_matrices)
    Phi_full, singular_values = compute_pod_basis(pooled_snapshots)
    print(f"Pooled training snapshot matrix: {pooled_snapshots.shape} "
          f"({len(training_param_values)} runs)\n")

    plot_singular_values(
        singular_values, os.path.join(results_dir, f"{output_prefix}_singular_values.png"),
        title=f"POD singular value decay — pooled across training values ({output_prefix})",
    )

    rows = []
    for label, test_value in test_cases:
        problem_test = problem_factory(test_value)
        _, fom_snapshots_test = backward_euler(
            problem_test.A, problem_test.b, problem_test.u0,
            problem_test.t_final, problem_test.n_steps)

        print(f"--- Test case: {label}, parameter = {test_value} "
              f"(training range: [{min(training_param_values)}, {max(training_param_values)}]) ---")

        rom_fields_by_r = {}
        for r in mode_counts:
            Phi_r = Phi_full[:, :r]
            A_r, b_r, a0 = build_reduced_model(
                problem_test.A, problem_test.b, problem_test.u0, Phi_r)
            _, a_snap = backward_euler(A_r, b_r, a0, problem_test.t_final, problem_test.n_steps)
            rom_snapshots = reconstruct(Phi_r, a_snap)

            rel_err = relative_error(fom_snapshots_test, rom_snapshots)
            print(f"  r={r:3d}  relative error = {rel_err:.3e}")
            rows.append(dict(test_case=label, parameter=test_value, r=r, relative_error=rel_err))

            if r in mode_counts[:3]:
                rom_fields_by_r[r] = problem_test.full_field(rom_snapshots[:, -1])

        plot_field_comparison(
            get_grid(problem_test), problem_test.full_field(fom_snapshots_test[:, -1]),
            rom_fields_by_r,
            os.path.join(results_dir, f"{output_prefix}_{label}_profile.png"),
            xlabel=xlabel, ylabel=ylabel,
            title=f"Unseen-parameter prediction ({label}, value={test_value}) "
                  f"at t={problem_test.t_final}s",
        )
        print()

    table_path = os.path.join(results_dir, f"{output_prefix}_results.csv")
    write_results_table(rows, table_path)
    print(f"Saved results table -> {table_path}")

    return rows, Phi_full, singular_values