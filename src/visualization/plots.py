"""
Plotting functions shared across every problem (heat now, Burgers/pipe
flow next). Kept generic — nothing here mentions "temperature" or
"velocity" specifically — so examples/run_*.py scripts stay short: they
just supply data + axis labels.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_singular_values(singular_values, save_path, title="POD singular value decay", max_modes_shown=50):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(np.arange(1, len(singular_values) + 1), singular_values, "o-")
    ax.set_xlabel("Mode index")
    ax.set_ylabel("Singular value (log scale)")
    ax.set_title(title)
    ax.set_xlim(1, min(max_modes_shown, len(singular_values)))
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_error_and_speedup_vs_modes(mode_counts, errors, speedups, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.semilogy(mode_counts, errors, "o-", color="crimson")
    ax1.set_xlabel("Number of ROM modes r")
    ax1.set_ylabel("Relative error (log scale)")
    ax1.set_title("Accuracy vs. reduced dimension")
    ax1.grid(True, alpha=0.3)

    ax2.plot(mode_counts, speedups, "o-", color="steelblue")
    ax2.set_xlabel("Number of ROM modes r")
    ax2.set_ylabel("Speedup (FOM runtime / ROM runtime)")
    ax2.set_title("Runtime speedup vs. reduced dimension")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_field_comparison(x, fom_field, rom_fields_by_r, save_path,
                           xlabel="Position", ylabel="Field value",
                           title="FOM vs. ROM field comparison"):
    """
    x               : (N_full,) grid coordinates
    fom_field       : (N_full,) FOM field at the point of interest (e.g. final time)
    rom_fields_by_r : dict {r: (N_full,) ROM field}, one curve per mode count
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, fom_field, "k-", linewidth=2.5, label="FOM")

    for r, field in rom_fields_by_r.items():
        ax.plot(x, field, "--", label=f"ROM (r={r})")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)