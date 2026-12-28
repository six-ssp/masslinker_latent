"""Synthetic checks for fold isolation, pair roles and exact gradients."""
import numpy as np
import pytest

from reports.phase0_baseline_20261226.fm2_triplet_v22.src import head


def examples():
    x = np.random.default_rng(12).normal(size=(40, 7))
    site = np.repeat([1, 2, 3], 8)
    y = np.arange(24) % 2
    refs = np.array([[(np.arange(1, 11)+i) % 16 for i in range(16)]])
    return x, site, y, refs


def test_pair_roles():
    _, s, y, _ = examples()
    a, p, n = head.triplets(y, s, np.ones(len(y))/len(y), np.random.default_rng(0))
    assert ((s[a] != s[p]) & (y[a] == y[p])).all()
    assert ((s[a] == s[n]) & (y[a] != y[n])).all()
    a, p, n = head.triplets(y, s*0, np.ones(len(y))/len(y), np.random.default_rng(0))
    assert ((p != a) & (y[p] == y[a]) & (y[n] != y[a])).all()
    with pytest.raises(ValueError):
        head.triplets(y[:2], s[:2]*0, np.ones(2)/2, np.random.default_rng(0))


def test_no_target_fit():
    x, site, y, ref = examples()
    def predict():
        return head.score((x @ x.T,), np.arange(24), np.arange(24, 40), y, site, 16, ref)
    p = predict()
    x[-1] *= 1.e5
    q = predict()
    for k in (0, 5, 10):
        np.testing.assert_allclose(p[k][..., 0], q[k][..., 0], atol=1.e-9)
    ref[0, 0, 0] = 0
    with pytest.raises(ValueError):
        predict()


def test_training_pca_matches_input_gram():
    x, _, _, _ = examples()
    z, v = head.pca(x @ x.T, np.arange(24), np.arange(24, 40))
    all_z = np.vstack([z, v])
    x -= x[:24].mean(0)
    np.testing.assert_allclose(all_z @ all_z.T, x @ x.T, atol=1.e-11)
    with pytest.raises(ValueError):
        head.pca(x @ x.T, np.arange(24), np.arange(23, 40))


def test_exact_derivative():
    rng = np.random.default_rng(3)
    w, x = rng.normal(size=(9, 3)), rng.normal(size=(12, 9))
    ix = rng.integers(0, 12, (3, 31))
    delta = rng.normal(size=w.shape)
    _, g = head.derivative(w, x, *ix)
    def scalar(eps):
        return head.derivative(w+delta*eps, x, *ix)[0]
    np.testing.assert_allclose((scalar(1.e-6)-scalar(-1.e-6))/2.e-6, (g*delta).sum(), atol=1.e-7)
