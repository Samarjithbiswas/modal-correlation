"""Pair test modes with analysis modes by mode-shape correlation.

Modal solvers return eigenvectors sorted by frequency, but a test mode and its
finite-element counterpart do not always come out in the same order: modes swap,
some are missed, and closely spaced modes trade places. Pairing by MAC rather
than by index is the standard fix.
"""

import numpy as np

from .mac import mac_matrix

__all__ = ["pair_modes"]


def pair_modes(modes_test, modes_analysis, mac_threshold=0.0):
    """Greedy best-MAC pairing of test modes to analysis modes.

    Each test mode is matched to the analysis mode with the highest MAC, taking
    the strongest pairs first and never reusing an analysis mode. Pairs whose MAC
    falls below ``mac_threshold`` are dropped and reported as unpaired.

    Returns a dict with:
      - ``pairs``:      list of ``(i_test, j_analysis, mac_value)``, MAC-sorted
      - ``unpaired``:   list of test-mode indices with no acceptable match
      - ``mac_matrix``: the full cross-MAC matrix used
    """
    M = mac_matrix(modes_test, modes_analysis)
    n_test, n_analysis = M.shape

    # Rank every (test, analysis) cell by MAC, assign greedily without reuse.
    order = np.dstack(np.unravel_index(np.argsort(M, axis=None)[::-1], M.shape))[0]
    used_test, used_analysis, pairs = set(), set(), []
    for i, j in order:
        i, j = int(i), int(j)
        if i in used_test or j in used_analysis:
            continue
        if M[i, j] < mac_threshold:
            continue
        pairs.append((i, j, float(M[i, j])))
        used_test.add(i)
        used_analysis.add(j)
        if len(used_test) == n_test or len(used_analysis) == n_analysis:
            break

    unpaired = [i for i in range(n_test) if i not in used_test]
    return {"pairs": pairs, "unpaired": unpaired, "mac_matrix": M}
