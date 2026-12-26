import numpy as np
import pytest

from masslinker_latent.fm.evaluation import frozen_scores, source_cut


def test_fixed_scores_against_feature_space_ridge():
    rng = np.random.default_rng(59)
    x = rng.normal(size=(17, 6))
    y = np.array([0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1])
    study = np.repeat([1, 2, 3], [3, 4, 5])
    keys = np.arange(17)
    w = np.repeat([.175 / 2, .175, .175, .175 / 3, .15 / 3, .15 / 2], [2, 1, 1, 3, 3, 2])
    z = x - w @ x[:12]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    z = np.c_[z, np.ones(len(z))]
    matrix = (z[:12].T * w) @ z[:12] + np.diag([1 / 12] * 6 + [0.])
    pred = z @ np.linalg.solve(matrix, z[:12].T @ (w * (2 * y - 1)))
    mu = w @ pred[:12]
    expected = (pred[12:] - mu) / max(.2, np.sqrt(w @ (pred[:12] - mu) ** 2))
    # Put features into multiple Gram chunks.
    a = np.zeros((17, 256, 12))
    a[:, ::50, 0] = x

    def run(q):
        return frozen_scores(a[:12], a[q], y, study, 7, train_groups=keys[:12], query_groups=keys[q])

    rows = keys[12:]
    np.testing.assert_allclose(run(rows), expected, atol=1e-12)
    np.testing.assert_allclose(run(rows[:1]), expected[:1], atol=1e-12)
    np.testing.assert_allclose(run(rows[::-1]), expected[::-1], atol=1e-12)
    with pytest.raises(ValueError, match="overlap"):
        run(keys[11:])


def test_constant_inputs_and_bad_splits():
    x = np.ones((4, 256, 1))
    groups = dict(train_groups=np.arange(4), query_groups=[4])
    args = x, x[:1], [0, 1, 1, 0], [1, 1, 2, 2], 4
    np.testing.assert_allclose(frozen_scores(*args, **groups), 0., atol=1e-14)
    with pytest.raises(ValueError, match="classes"):
        frozen_scores(x, x[:1], [0, 0, 0, 1], [1, 1, 2, 2], 4, **groups)
    x[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        frozen_scores(*args, **groups)


def test_cut_weights_folds_equally():
    folds = [([-.5, .6], [0, 1]), ([-.3, .8], [0, 1]), ([.9, 1., .4], [0, 0, 1])]
    for n in (2, 3):
        def loss(t):
            result = 0.
            for score, y in folds[:n]:
                z = (np.array(score) - t) * (1 - 2 * np.array(y)) * 2
                result += np.mean([np.logaddexp(0., z[np.array(y) == k]).mean() for k in [0, 1]])
            return result / n + .2 * t ** 2
        assert source_cut(folds[:n]) == min(np.arange(-16, 17) * .025, key=loss)
    with pytest.raises(ValueError):
        source_cut(folds[:1])
    with pytest.raises(ValueError):
        source_cut([([1., 0.], [1, 1])] * 2)
