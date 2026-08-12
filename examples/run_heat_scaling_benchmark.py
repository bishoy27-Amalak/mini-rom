"""
Runtime scaling benchmark: how does the FOM-vs-ROM speedup actually behave
as problem size N grows, and how much does that number vary run-to-run at
a fixed size?

This exists because a single-run speedup number at one N is not a
defensible performance claim -- at these problem sizes, OS scheduling,
BLAS threading, and cache effects can swing a single measurement by more
than 5x (see the "noise" section below, which quantifies this directly).
The scaling trend across N, using the MEDIAN of several trials per size,
is far more robust and tells a more meaningful story: ROM online cost is
governed by r (fixed), not N, so as N grows the FOM's cost grows sharply
while the ROM's does not -- the speedup is not a fixed constant, it
compounds with problem size.

Saves results/heat_scaling_benchmark.csv and a runtime-vs-N plot.
"""

import sys
import os
import time
import statistics

PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
for path in (PROJECT_ROOT, SRC_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics.heat import HeatEquation
from solvers.ode import backward_euler
from rom.pod import compute_pod_basis
from rom.projection import build_reduced_model
from rom.reconstruction import reconstruct, relative_error
from visualization.plots import ensure_dir
from visualization.report import write_results_table

RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
N_VALUES = [100, 250, 500, 1000, 2000, 4000]
R = 10
N_TRIALS_PER_SIZE = 5
NOISE_TRIALS_AT_FIXED_N = 8


def run_once(n_nodes, r=R, n_steps=400):
    problem = HeatEquation(length=1.0, diffusivity=0.01, n_nodes=n_nodes,
                            t_left=100.0, t_right=0.0, initial_condition=20.0,
                            t_final=10.0, n_steps=n_steps)
    t0 = time.perf_counter()
    _, fom = backward_euler(problem.A, problem.b, problem.u0, problem.t_final, n_steps)
    fom_t = time.perf_counter() - t0

    Phi, _ = compute_pod_basis(fom[:, 1:], r=r)
    A_r, b_r, a0 = build_reduced_model(problem.A, problem.b, problem.u0, Phi)
    t0 = time.perf_counter()
    _, a_snap = backward_euler(A_r, b_r, a0, problem.t_final, n_steps)
    rom_t = time.perf_counter() - t0

    rom = reconstruct(Phi, a_snap)
    return fom_t, rom_t, relative_error(fom, rom)


def main():
    ensure_dir(RESULTS_DIR)

    # ---- 1. Quantify timing NOISE at a fixed size, so the scaling
    # numbers below are reported honestly, not as false precision ----
    print(f"=== Timing noise check: {NOISE_TRIALS_AT_FIXED_N} repeated trials "
          f"at N=500, r={R} (same problem, same code, run repeatedly) ===")
    speedups = []
    for i in range(NOISE_TRIALS_AT_FIXED_N):
        fom_t, rom_t, _ = run_once(500)
        speedups.append(fom_t / rom_t)
    print(f"speedup range across identical trials: "
          f"{min(speedups):.1f}x - {max(speedups):.1f}x "
          f"(mean {statistics.mean(speedups):.1f}x, stdev {statistics.stdev(speedups):.1f}x)")
    print("This is why a single-run number is not reported as THE speedup below --\n"
          "the scaling trend (median of several trials per size) is what's defensible.\n")

    # ---- 2. Scaling trend across N, median of several trials per size ----
    print(f"=== Scaling: median of {N_TRIALS_PER_SIZE} trials at each N, r={R} fixed ===")
    rows = []
    for N in N_VALUES:
        fom_times, rom_times, errs = [], [], []
        for _ in range(N_TRIALS_PER_SIZE):
            fom_t, rom_t, err = run_once(N)
            fom_times.append(fom_t)
            rom_times.append(rom_t)
            errs.append(err)

        fom_med = statistics.median(fom_times)
        rom_med = statistics.median(rom_times)
        row = dict(
            N=N, r=R,
            fom_runtime_median_s=fom_med,
            rom_runtime_median_s=rom_med,
            speedup_median=fom_med / rom_med,
            relative_error_median=statistics.median(errs),
        )
        rows.append(row)
        print(f"N={N:5d}  FOM_median={fom_med*1000:8.2f}ms  ROM_median={rom_med*1000:6.2f}ms  "
              f"speedup={row['speedup_median']:7.2f}x  rel_err={row['relative_error_median']:.3e}")

    table_path = os.path.join(RESULTS_DIR, "heat_scaling_benchmark.csv")
    write_results_table(rows, table_path)
    print(f"\nSaved -> {table_path}")

    # ---- 3. Plot: runtime vs N (log-log), and speedup vs N (log-y) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    Ns = [row["N"] for row in rows]
    fom_times = [row["fom_runtime_median_s"] * 1000 for row in rows]
    rom_times = [row["rom_runtime_median_s"] * 1000 for row in rows]

    ax1.loglog(Ns, fom_times, "o-", color="crimson", label="FOM (median)")
    ax1.loglog(Ns, rom_times, "o-", color="steelblue", label=f"ROM, r={R} (median)")
    ax1.set_xlabel("N (full-order degrees of freedom)")
    ax1.set_ylabel("Runtime [ms] (log scale)")
    ax1.set_title("Runtime vs. problem size")
    ax1.legend()
    ax1.grid(True, which="both", alpha=0.3)

    speedups_plot = [row["speedup_median"] for row in rows]
    ax2.semilogy(Ns, speedups_plot, "o-", color="darkgreen")
    ax2.set_xlabel("N (full-order degrees of freedom)")
    ax2.set_ylabel("Speedup, FOM/ROM (log scale)")
    ax2.set_title(f"Speedup grows with N (r={R} fixed)")
    ax2.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "heat_scaling_benchmark.png"), dpi=150)
    plt.close(fig)
    print(f"Saved -> {os.path.join(RESULTS_DIR, 'heat_scaling_benchmark.png')}")

    return rows


if __name__ == "__main__":
    main()
