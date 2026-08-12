"""
"Selected results" reporting — what actually gets shown to the user,
as opposed to the full solution array. Two things live here:

  1. print_summary(...)     - a short, human-readable block for the
                                terminal: max/min field values, relative
                                error, speedup. This is the headline
                                output, per the requirement that we show
                                selected results (e.g. max/min stress,
                                max/min temperature) rather than dumping
                                the raw solution.
  2. write_results_table(...) - the same numbers, one row per mode count,
                                  saved as a CSV in results/ so the plots
                                  can be regenerated/reported on without
                                  rerunning the solve.
"""

from rom.reconstruction import field_extremes


def build_row(r, fom_snapshots, rom_snapshots_reconstructed, rel_error,
              fom_runtime, rom_runtime, fom_mem_MB, rom_mem_MB, energy_captured=None):
    """Assemble one summary row for a given mode count r. Field extremes
    are computed here (not passed in) so every caller reports them the
    same way."""
    fom_extremes = field_extremes(fom_snapshots)
    rom_extremes = field_extremes(rom_snapshots_reconstructed)

    row = dict(
        r=r,
        fom_max=fom_extremes["max"],
        fom_min=fom_extremes["min"],
        rom_max=rom_extremes["max"],
        rom_min=rom_extremes["min"],
        rel_error=rel_error,
        fom_runtime_s=fom_runtime,
        rom_runtime_s=rom_runtime,
        speedup=fom_runtime / rom_runtime,
        fom_mem_MB=fom_mem_MB,
        rom_mem_MB=rom_mem_MB,
    )
    if energy_captured is not None:
        row["energy_captured"] = energy_captured
    return row


def print_summary(row, field_name="field", unit=""):
    """Print the headline numbers for one mode count. This is what the
    user actually sees by default -- not the full solution array."""
    u = f" {unit}" if unit else ""
    print(f"--- r = {row['r']} modes ---")
    print(f"  FOM max {field_name}: {row['fom_max']:.4f}{u}   |  ROM max {field_name}: {row['rom_max']:.4f}{u}")
    print(f"  FOM min {field_name}: {row['fom_min']:.4f}{u}   |  ROM min {field_name}: {row['rom_min']:.4f}{u}")
    if "energy_captured" in row:
        print(f"  Energy captured: {row['energy_captured']*100:.4f}%")
    print(f"  Relative error (full history): {row['rel_error']:.3e}")
    print(f"  Runtime: FOM {row['fom_runtime_s']:.4f}s | ROM {row['rom_runtime_s']:.5f}s | speedup {row['speedup']:.1f}x")


def write_results_table(rows, csv_path):
    """Write the full set of summary rows to a CSV in results/."""
    if not rows:
        return
    columns = list(rows[0].keys())
    with open(csv_path, "w") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(_format(row[c]) for c in columns) + "\n")


def _format(value):
    if isinstance(value, float):
        return f"{value:.6e}"
    return str(value)