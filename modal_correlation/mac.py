"""Modal Assurance Criterion (MAC) and related mode-shape correlation metrics.

The MAC between two mode shapes phi_a and phi_b is

    MAC = |phi_a^H phi_b|^2 / ((phi_a^H phi_a)(phi_b^H phi_b)),

a value in [0, 1] that is 1 for identical shapes (up to scale) and 0 for
orthogonal ones. It is the standard tool for pairing a test mode with its
finite-element counterpart, because it ignores the arbitrary scaling and sign of
each eigenvector and only compares shape.
"""

import numpy as np

__all__ = ["mac", "mac_matrix", "auto_mac"]


def _as_2d_columns(modes):
    """Return modes as an (n_dof, n_modes) array; a 1D input becomes one column."""
    a = np.asarray(modes)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError("modes must be 1D (one shape) or 2D (columns of shapes)")
    return a


def mac(phi_a, phi_b):
    """MAC between two single mode shapes, a scalar in [0, 1]."""
    a = np.asarray(phi_a).ravel()
    b = np.asarray(phi_b).ravel()
    if a.shape != b.shape:
        raise ValueError("mode shapes must have the same number of DOFs")
    denom = np.vdot(a, a).real * np.vdot(b, b).real
    if denom == 0.0:
        raise ValueError("a mode shape is all zeros; MAC is undefined")
    return float(np.abs(np.vdot(a, b)) ** 2 / denom)


def mac_matrix(modes_a, modes_b):
    """Cross-MAC matrix between two mode sets.

    ``modes_a`` and ``modes_b`` are ``(n_dof, n_modes)`` arrays whose columns are
    mode shapes measured at the same DOFs. Returns an
    ``(n_a, n_b)`` matrix with entry ``[i, j] = MAC(a_i, b_j)``.
    """
    A = _as_2d_columns(modes_a)
    B = _as_2d_columns(modes_b)
    if A.shape[0] != B.shape[0]:
        raise ValueError("both mode sets must be sampled at the same DOFs")

    # Vectorised: numerator |A^H B|^2 over the per-column norms.
    cross = np.abs(A.conj().T @ B) ** 2
    na = np.einsum("ij,ij->j", A.conj(), A).real
    nb = np.einsum("ij,ij->j", B.conj(), B).real
    if np.any(na == 0.0) or np.any(nb == 0.0):
        raise ValueError("a mode shape is all zeros; MAC is undefined")
    return cross / np.outer(na, nb)


def auto_mac(modes):
    """MAC of a mode set against itself.

    The diagonal is 1 by construction; large off-diagonal terms flag modes the
    sensor layout cannot tell apart (spatial aliasing).
    """
    return mac_matrix(modes, modes)
