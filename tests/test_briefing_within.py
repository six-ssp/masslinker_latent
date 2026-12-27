"""Synthetic same-study checks. No private files or trained models required."""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from masslinker_latent.fm.evaluation import briefing_within as b


def fake():
    rng = np.random.default_rng(723)
    groups = np.repeat(np.arange(20), np.tile([3, 1, 1, 2], 5))
    y = groups % 2
    blocks = [rng.normal(size=(len(y), w)) + y[:, None] for w in (21, 9, 14)]
    return blocks, y, groups


def test_outer_and_inner_groups_and_oof():
    blocks, y, groups = fake()
    visits = np.zeros_like(groups)
    for i, (t, q) in enumerate(b.split(y, groups, 5, b.SEED)):
        visits[q] += 1
        assert not set(groups[t]).intersection(groups[q])
        assert sorted(y[np.unique(groups, return_index=True)[1]]) == [0]*10 + [1]*10
        assert len(set(groups[q][y[q] == 1])) == len(set(groups[q][y[q] == 0])) == 2
        for train, valid in b.split(y[t], groups[t], 3, b.SEED+101+i):
            assert not set(groups[t[train]]).intersection(groups[t[valid]])
    assert np.all(visits == 1)
    z, sizes = b.out_of_fold(blocks, y, groups)
    assert sum(sizes) == len(y)
    assert np.all(np.isfinite(z))
    np.testing.assert_array_equal(z[:, 3], .5*(z[:, 1] + z[:, 2]))


def test_no_query_batch_adaptation_or_fitted_holdout_keys():
    blocks, y, groups = fake()
    t, q = next(b.split(y, groups, 5, b.SEED))
    train = [x[t] for x in blocks]
    queries = [x[q] for x in blocks]
    args = train, y[t], groups[t]
    baseline = b.predict_fold(*args, queries, groups[q], 29)
    for u in queries:
        u[1:] *= 1.e7
    modified = b.predict_fold(*args, queries, groups[q], 29)
    np.testing.assert_allclose(modified[0], baseline[0], atol=1.e-12)
    contaminated = groups[q].copy()
    contaminated[0] = groups[t[0]]
    with pytest.raises(ValueError, match="shared outer group"):
        b.predict_fold(*args, queries, contaminated, 29)
    with pytest.raises(ValueError, match="degenerate"):
        b.predict_fold([np.zeros_like(x) for x in train], y[t], groups[t], queries, groups[q], 29)


def test_reject_ineligible_registries():
    _, y, groups = fake()
    conflict = y.copy()
    conflict[0] = 1
    with pytest.raises(ValueError, match="conflicting"):
        list(b.split(conflict, groups, 5, 29))
    with pytest.raises(ValueError, match="insufficient"):
        list(b.split(y, groups, 11, 29))
    with pytest.raises(ValueError, match="empty"):
        list(b.split(y, np.full_like(groups, " ", dtype="U2"), 5, 29))


def test_paired_replicates_ties_threshold_and_group_multiplicity():
    _, y, groups = fake()
    s = np.round(np.sin(groups))
    scores = np.column_stack((s, s, -s, 0*s))
    values, counts = b.statistics(y, groups, scores, draws=50)
    np.testing.assert_array_equal(values[0], values[1])
    np.testing.assert_allclose(values[0, :, 0] + values[2, :, 0], 1.)
    np.testing.assert_allclose(values[0, 0, 0], roc_auc_score(y, s))
    np.testing.assert_allclose(values[3, :, 0], .5)
    np.testing.assert_array_equal(counts[3], [y.sum(), len(y)-y.sum(), 0, 0])
    w = b.weights(groups, 40, np.random.default_rng(20))
    np.testing.assert_array_equal(w[:, 0], w[:, 2])
    assert np.all(w[:, np.unique(groups, return_index=True)[1]].sum(1) == 20)


def test_counts_and_study_weighting_do_not_pool_scores():
    def evaluate(y, yhat):
        return b.statistics(y, np.arange(len(y)), np.tile(yhat, (4, 1)).T, draws=50)

    first = evaluate([1, 0], [6., 5.])
    second = evaluate([1, 0, 1, 0], [-5., -6., -5., -6.])
    row = b.summary(b.combine([first, second]))["raw"]
    assert row["auc"] == [1., 1., 1.]
    assert row["acc"] == [.5, .5, .5]
    assert [row[k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 2, 2]
