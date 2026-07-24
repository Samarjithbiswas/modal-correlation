"""Checks for the MAC, pairing, COMAC and frequency-error routines."""

import numpy as np
import pytest

from modal_correlation import (
    mac, mac_matrix, auto_mac, pair_modes, comac,
    frequency_error, correlation_table,
)


def _random_modes(n_dof, n_modes, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_dof, n_modes))


# ------------------------------- MAC -------------------------------------

def test_mac_of_a_mode_with_itself_is_one():
    phi = np.array([1.0, -2.0, 3.0, 0.5])
    assert mac(phi, phi) == pytest.approx(1.0)


def test_mac_is_invariant_to_scaling_and_sign():
    phi = np.array([1.0, -2.0, 3.0, 0.5])
    assert mac(phi, -7.3 * phi) == pytest.approx(1.0)


def test_mac_of_orthogonal_shapes_is_zero():
    a = np.array([1.0, 0.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0, 0.0])
    assert mac(a, b) == pytest.approx(0.0)


def test_mac_matrix_is_symmetric_for_auto_mac_with_unit_diagonal():
    modes = _random_modes(12, 5, seed=1)
    M = auto_mac(modes)
    assert np.allclose(np.diag(M), 1.0)
    assert np.allclose(M, M.T)
    assert np.all(M >= -1e-12) and np.all(M <= 1.0 + 1e-12)


def test_mac_matches_scalar_mac_entrywise():
    A = _random_modes(10, 3, seed=2)
    B = _random_modes(10, 4, seed=3)
    M = mac_matrix(A, B)
    for i in range(3):
        for j in range(4):
            assert M[i, j] == pytest.approx(mac(A[:, i], B[:, j]))


def test_mac_rejects_mismatched_dof_counts():
    with pytest.raises(ValueError):
        mac(np.ones(4), np.ones(5))


def test_mac_undefined_for_zero_mode():
    with pytest.raises(ValueError):
        mac(np.zeros(4), np.ones(4))


# ----------------------------- pairing -----------------------------------

def test_pairing_recovers_a_known_permutation():
    analysis = _random_modes(20, 6, seed=10)
    perm = [3, 0, 5, 1, 4, 2]
    # Test modes are the analysis modes shuffled, rescaled and sign-flipped.
    scales = np.array([2.0, -1.0, 0.5, -3.0, 1.5, -0.7])
    test = analysis[:, perm] * scales

    result = pair_modes(test, analysis)
    recovered = {i: j for i, j, _ in result["pairs"]}
    for i, j in enumerate(perm):
        assert recovered[i] == j
    assert all(m == pytest.approx(1.0) for _, _, m in result["pairs"])
    assert result["unpaired"] == []


def test_pairing_never_reuses_an_analysis_mode():
    test = _random_modes(15, 4, seed=11)
    analysis = _random_modes(15, 4, seed=12)
    result = pair_modes(test, analysis)
    js = [j for _, j, _ in result["pairs"]]
    assert len(js) == len(set(js))


def test_pairing_threshold_leaves_weak_matches_unpaired():
    # Two clean modes plus one that has no good analysis partner.
    base = _random_modes(30, 2, seed=20)
    orphan = _random_modes(30, 1, seed=99)
    test = np.column_stack([base, orphan])
    analysis = base  # only two analysis modes exist
    result = pair_modes(test, analysis, mac_threshold=0.5)
    assert len(result["pairs"]) == 2
    assert 2 in result["unpaired"]


# ------------------------------ COMAC ------------------------------------

def test_comac_is_one_everywhere_for_identical_shapes():
    modes = _random_modes(8, 5, seed=30)
    c = comac(modes, modes)
    assert np.allclose(c, 1.0)


def test_comac_drops_at_a_corrupted_dof():
    modes = _random_modes(8, 6, seed=31)
    analysis = modes.copy()
    # Corrupt one DOF in the analysis set: flip its sign in half the modes.
    analysis[3, ::2] *= -1.0
    c = comac(modes, analysis)
    assert c[3] == min(c)          # the bad DOF has the lowest COMAC
    assert c[3] < 0.9
    good = np.delete(c, 3)
    assert np.all(good > 0.99)


def test_comac_requires_matching_shapes():
    with pytest.raises(ValueError):
        comac(_random_modes(8, 5, 1), _random_modes(8, 4, 2))


# --------------------------- frequency -----------------------------------

def test_frequency_error_sign_and_magnitude():
    err = frequency_error([100.0, 200.0], [102.0, 198.0])
    assert err[0] == pytest.approx(2.0)
    assert err[1] == pytest.approx(-1.0)


def test_correlation_table_is_sorted_and_complete():
    analysis = _random_modes(25, 4, seed=40)
    fa = np.array([120.0, 45.0, 300.0, 210.0])
    perm = [2, 0, 3, 1]
    test = analysis[:, perm] * np.array([1.0, -2.0, 0.3, 1.7])
    ft = fa[perm] * 0.99          # test 1% below analysis

    rows = correlation_table(test, ft, analysis, fa)
    assert len(rows) == 4
    freqs = [r["f_test"] for r in rows]
    assert freqs == sorted(freqs)
    for r in rows:
        assert r["mac"] == pytest.approx(1.0)
        assert r["freq_error_pct"] == pytest.approx(100.0 * (1.0 / 0.99 - 1.0), rel=1e-3)
