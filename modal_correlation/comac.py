"""Coordinate Modal Assurance Criterion (COMAC).

The MAC scores a whole mode; COMAC scores a whole degree of freedom. For a set
of matched mode pairs it asks, at each measured DOF, how consistently the test
and analysis shapes agree across all modes. A low COMAC value points at the
sensor location (or the model region under it) responsible for poor correlation,
which is where model updating should start.

    COMAC(k) = ( sum_r phi_test[k,r] * phi_ana[k,r] )^2
               / ( sum_r phi_test[k,r]^2 * sum_r phi_ana[k,r]^2 )

with the sum over the ``r`` paired modes: a per-DOF MAC taken across modes.

The product keeps its sign, so a DOF where test and analysis disagree in sign on
some modes scores below 1. Because each eigenvector carries an arbitrary global
sign, every mode pair is first sign-aligned (analysis column flipped so it
correlates positively with the test column); without that step the meaningless
global signs would corrupt every DOF instead of the mismatched ones.
"""

import numpy as np

__all__ = ["comac"]


def comac(modes_test, modes_analysis):
    """COMAC value per DOF, an array in [0, 1] of length ``n_dof``.

    ``modes_test`` and ``modes_analysis`` are ``(n_dof, n_pairs)`` arrays whose
    columns are already paired: column ``r`` of one corresponds to column ``r``
    of the other. Pair them with :func:`modal_correlation.pair_modes` first.
    """
    T = np.asarray(modes_test, dtype=float)
    A = np.asarray(modes_analysis, dtype=float)
    if T.shape != A.shape:
        raise ValueError("paired mode arrays must have the same shape")
    if T.ndim != 2:
        raise ValueError("expected (n_dof, n_pairs) arrays")

    # Remove each mode's arbitrary global sign before comparing DOFs.
    align = np.sign(np.sum(T * A, axis=0))
    align[align == 0.0] = 1.0
    A = A * align

    num = np.sum(T * A, axis=1) ** 2
    den = np.sum(T ** 2, axis=1) * np.sum(A ** 2, axis=1)
    out = np.zeros_like(num)
    nz = den > 0.0
    out[nz] = num[nz] / den[nz]
    return out
