"""Synthetic checks for training-only reduction of pathway and band positions."""
import numpy as np
import pytest

from reports.phase0_baseline_20261226.m6b_kv_align_v1.src import folds


def test_m6b_fit_is_source_only_and_zone_separable():
    x = np.random.default_rng(42).normal(size=(21, 24, 8))
    train = np.arange(14)
    z, retained = folds.compress(x, train)
    assert z.dtype == np.float32 and z.shape == (21, 8, 8)
    np.testing.assert_allclose(z[train].mean(0), 0., atol=1.e-7)
    np.testing.assert_allclose(z[train].std(0), 1., atol=2.e-7)
    changed = x.copy()
    changed[14:] *= 200
    other, energies = folds.compress(changed, train)
    np.testing.assert_array_equal(other[train], z[train])
    assert retained == energies
    changed = x.copy()
    changed[:, :12] = changed[::-1, :12]
    other, energies = folds.compress(changed, train)
    np.testing.assert_array_equal(other[:, 4:], z[:, 4:])
    assert energies[1] == retained[1]


def test_m6b_dual_pca_matches_rectangular_svd():
    train = np.arange(11)
    x = np.random.default_rng(21).normal(size=(16, 20, 6))
    z, retained = folds.compress(x, train)
    for i, zone in enumerate(np.split(x, 2, axis=1)):
        centered = zone-zone[train].mean(0)
        a = centered[train].transpose(1, 0, 2).reshape(10, -1)
        u, s, _ = np.linalg.svd(a, full_matrices=False)
        w = u[:, :4].T
        y = (w * np.sign(w[np.arange(4), np.argmax(np.abs(w), axis=1)])[:, None]) @ centered
        expected = (y-y[train].mean(0))/y[train].std(0)
        np.testing.assert_allclose(z[:, i*4:i*4+4], expected, atol=1.e-6)
        assert retained[i] == pytest.approx((s[:4]**2).sum()/(s**2).sum())


def test_m6b_reject_bad_split_and_bad_zone():
    x = np.ones((11, 20, 4))
    with pytest.raises(ValueError, match='rank'):
        folds.compress(x, np.arange(10))
    with pytest.raises(ValueError, match='design'):
        folds.compress(x, np.array([2, 2, 3]))
    with pytest.raises(ValueError, match='design'):
        folds.compress(x[:, :-1], np.arange(10))


def test_m6b_explicit_transfer_roles_and_no_target_in_training():
    study = np.repeat(np.arange(9), folds.SIZES)
    for tag, primary, target in [('hz', [3, 4], 7), ('es', [0, 1, 2], 8)]:
        t, q, n = folds.rows(tag, study, None)
        assert np.array_equal(np.unique(study[t[:n]]), primary)
        assert set(t) == set(range(526))
        assert (study[q] == target).all()
    t, q, n = folds.rows('all', study, None)
    assert n == 693 and set(t) == set(range(693)) and set(q) == set(range(693, 874))
    with pytest.raises(ValueError, match='unknown'):
        folds.rows('invalid', study, None)
