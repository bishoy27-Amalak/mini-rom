"""
Proper Orthogonal Decomposition (POD) — basis construction only.

Offline phase, step 1-2 of the ROM workflow:
    1. Collect FOM snapshots into a matrix U (N x m).
    2. SVD:  U = Phi Sigma V^T
    3. Keep the first r columns of Phi as the reduced basis Phi_r (N x r).

Galerkin projection onto this basis lives in rom/projection.py.
Mapping reduced coordinates back to full space + error metrics lives in
rom/reconstruction.py. Kept separate so each piece of the ROM pipeline can
be tested and reused independently.
"""

import numpy as np


def compute_pod_basis(snapshot_matrix, r=None):
    """
    snapshot_matrix : (N, m) array, one snapshot per column
    r               : number of modes to keep (None -> keep all)

    Returns Phi (N, r), singular_values (min(N,m),)
    """
    Phi, S, _ = np.linalg.svd(snapshot_matrix, full_matrices=False)
    if r is not None:
        Phi = Phi[:, :r]
    return Phi, S


def energy_captured(singular_values, r):
    """Fraction of snapshot 'energy' captured by the first r modes."""
    sv2 = singular_values ** 2
    return sv2[:r].sum() / sv2.sum()


def stack_snapshots(*snapshot_matrices):
    """
    Concatenate snapshots from multiple runs (e.g. different parameter
    values) into one matrix, column-wise, so a single POD basis can be
    computed that has 'seen' variation across parameters, not just across
    time within one run. Used for parameterized ROM (see
    examples/run_parameterized_heat_pod.py).
    """
    import numpy as np
    return np.concatenate(snapshot_matrices, axis=1)