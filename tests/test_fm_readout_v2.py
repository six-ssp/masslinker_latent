import numpy as np
import pytest

from masslinker_latent.fm.evaluation import frozen_scores, source_cut, _weights
from masslinker_latent.fm.evaluation.readout_v2 import ALPHAS, select, source_fit, source_grid


def fixture():
    rng = np.random.default_rng(81262)
    x = rng.normal(size=(32, 256*2))
    sites = np.repeat([0, 1, 2], 8)
    labels = np.tile([0, 1], 12)
    return x, sites, labels


def test_frozen_score_parity_and_holdout_independence():
    x, sites, y = fixture()
    a, b = x[:24], x[24:]
    head = source_grid((a,), y, sites, 16)[1.]
    expected = frozen_scores(a.reshape(24, 256, 2), b.reshape(8, 256, 2),
                             y, sites, 16, train_groups=np.arange(24),
                             query_groups=np.arange(24, 32))
    np.testing.assert_allclose(head.predict((b,)), expected, atol=1e-10)
    np.testing.assert_allclose(head.train_scores, head.predict((a,)), atol=1e-10)
    b[1:] *= -1e5
    assert head.predict((b,))[0] == pytest.approx(expected[0], abs=1e-10)
    assert head.predict((b[:1],))[0] == pytest.approx(expected[0], abs=1e-10)


def test_balancing_is_source_only_and_invariant_to_units():
    x, sites, y = fixture()
    a, b = x[:, :10], x[:, 10:]
    head = source_fit((a[:24], b[:24]), y, sites, 16, .1)
    expected = head.predict((a[24:], b[24:]))
    for u, v in zip((a, b), head.scales):
        w = _weights(sites, y, 16)
        diff = (u[:24] - w @ u[:24])*v
        assert w @ np.sum(diff*diff, axis=1) == pytest.approx(1.)
    h = source_fit((b[:24]*7, a[:24]/100), y, sites, 16, .1)
    np.testing.assert_allclose(h.predict((b[24:]*7, a[24:]/100)), expected, atol=1e-10)
    with pytest.raises(ValueError):
        source_fit((a[:24], b[:24] * 0), y, sites, 16, .1)


@pytest.mark.parametrize("count", [5, 10])
def test_reference_explicit_prediction(count):
    x, sites, y = fixture()
    head = source_fit((x[:24],), y, sites, 24, 10)
    pool = np.random.default_rng(11).normal(size=(42, x.shape[1]))
    refs = np.random.default_rng(7).random((20, 8, len(pool))).argsort(-1)[..., :count]
    got = head.qc_scores((x[24:],), (pool,), refs)
    for i in [0, 8, 19]:
        manual = x[24:] - pool[refs[i]].mean(1) + head.means[0]
        np.testing.assert_allclose(got[i], head.predict((manual,)), atol=1e-10)
    refs[:, :, 0] = refs[:, :, 1]
    with pytest.raises(ValueError):
        head.qc_scores((x[24:],), (pool,), refs)


@pytest.mark.parametrize("n_folds", [2, 3])
def test_grid_uses_only_validation_folds(n_folds):
    y = np.array([0, 1, 1, 0, 1, 1])
    target = 2 * y - 1.
    poor = [(-target, y)] * n_folds
    good = [(target + .1*i, y) for i in range(n_folds)]
    grid = {alpha: poor for alpha in ALPHAS}
    assert select(grid) == max(ALPHAS)
    grid[10.] = good
    assert select(grid) == 10.
    assert np.isfinite(source_cut(grid[select(grid)]))
    grid[1.] = [(target, 1-y)] * n_folds
    with pytest.raises(ValueError):
        select(grid)


def test_all_alphas_agree_with_weighted_primal():
    x, sites, y = fixture()
    a = x[:, :9]
    w = _weights(sites, y, 16)
    u = a - w @ a[:24]
    u /= np.linalg.norm(u, axis=1)[:, None]
    center = w @ u[:24]
    z = (u[:24] - center)
    for alpha, h in source_grid((a[:24],), y, sites, 16).items():
        mat = z.T @ (w[:, None]*z) + alpha/len(y)*np.eye(z.shape[1])
        beta = np.linalg.solve(mat, z.T @ (w*(2*y-1)))
        result = (u-center) @ beta
        result /= max(.2, np.sqrt(w @ result[:24]**2))
        np.testing.assert_allclose(h.predict((a[24:],)), result[24:], atol=1e-10)


def test_validation_errors():
    x, sites, y = fixture()
    for invalid in [x[:24]*np.nan, x[:8], x[:24, :0], x[:24].astype(int)]:
        with pytest.raises(ValueError):
            source_grid((invalid,), y, sites, 16)
    with pytest.raises(ValueError):
        source_fit((x[:24],), y, sites, 16, 3.)
