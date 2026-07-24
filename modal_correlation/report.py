"""Frequency comparison and a combined correlation table."""

import numpy as np

from .pairing import pair_modes

__all__ = ["frequency_error", "correlation_table", "format_table"]


def frequency_error(f_test, f_analysis):
    """Signed percentage error ``100 (f_ana - f_test) / f_test`` per pair."""
    ft = np.asarray(f_test, dtype=float)
    fa = np.asarray(f_analysis, dtype=float)
    if ft.shape != fa.shape:
        raise ValueError("frequency arrays must have the same length")
    if np.any(ft == 0.0):
        raise ValueError("test frequencies must be non-zero")
    return 100.0 * (fa - ft) / ft


def correlation_table(modes_test, freq_test, modes_analysis, freq_analysis,
                      mac_threshold=0.0):
    """Pair modes, then tabulate matched frequency and MAC.

    Returns a list of dict rows, one per matched pair, sorted by test frequency,
    each with the test/analysis mode indices, both frequencies, the signed
    frequency error in percent, and the MAC.
    """
    result = pair_modes(modes_test, modes_analysis, mac_threshold=mac_threshold)
    ft = np.asarray(freq_test, dtype=float)
    fa = np.asarray(freq_analysis, dtype=float)

    rows = []
    for i, j, m in result["pairs"]:
        err = 100.0 * (fa[j] - ft[i]) / ft[i] if ft[i] != 0 else np.inf
        rows.append({
            "test_mode": i, "analysis_mode": j,
            "f_test": float(ft[i]), "f_analysis": float(fa[j]),
            "freq_error_pct": float(err), "mac": m,
        })
    rows.sort(key=lambda r: r["f_test"])
    return rows


def format_table(rows):
    """Render :func:`correlation_table` rows as a fixed-width text table."""
    header = ("test  ana   f_test    f_ana    df%     MAC")
    lines = [header, "-" * len(header)]
    for r in rows:
        lines.append("%4d %4d %9.3f %8.3f %7.2f %6.3f" % (
            r["test_mode"], r["analysis_mode"], r["f_test"],
            r["f_analysis"], r["freq_error_pct"], r["mac"]))
    return "\n".join(lines)
