"""
Reconstruction — map reduced-order coordinates a(t) back to full space,
and measure how good that approximation is against a FOM reference.
"""

import numpy as np


def reconstruct(Phi_r, a_snapshots):
    """Map reduced coordinates a(t) (r, m) back to full space (N, m)."""
    return Phi_r @ a_snapshots


def relative_error(fom_snapshots, rom_snapshots_reconstructed):
    """
    ||u_FOM - u_ROM|| / ||u_FOM||, over the full snapshot history (matches
    the metric definition in the project plan). Pass reconstructed ROM
    snapshots (already mapped back to full space via reconstruct()) —
    this function doesn't do the reconstruction itself, so it can equally
    be used to compare two already-full-space fields.
    """
    return (np.linalg.norm(fom_snapshots - rom_snapshots_reconstructed)
            / np.linalg.norm(fom_snapshots))


def field_extremes(snapshots):
    """Max/min value reached anywhere in the snapshot history — the
    'selected results' summary (e.g. max/min temperature) rather than the
    full solution array."""
    return dict(max=float(np.max(snapshots)), min=float(np.min(snapshots)))