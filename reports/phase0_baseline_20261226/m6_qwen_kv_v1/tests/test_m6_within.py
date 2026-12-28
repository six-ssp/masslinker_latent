"""Synthetic inputs only. Do not require private studies or a GPU."""
import numpy as np
import pytest

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import within as m


def sample():
    rng = np.random.default_rng(61)
    group = np.repeat(np.arange(30), np.tile([1, 1, 2], 10))
    y = group % 2
    blocks = [rng.normal(size=(len(y), d)) + .07 * y[:, None] for d in (12, 11, 8)]
    return y, group, blocks


def test_old_folds_single_heads_and_shared_bootstrap():
    y, groups, blocks = sample()
    i = 3
    scores, sizes = m.cv.out_of_fold(blocks, y, groups, m.cv.SEED + i)
    old, cm = m.cv.statistics(y, groups, scores, 26001227 + i, draws=90)
    result, size = m.evaluate(i, y, groups, *blocks, draws=90)
    assert size['queries'] == sizes and size['groups'] == 30
    np.testing.assert_array_equal(result[0][[0, 1, 3]], old[:3])
    np.testing.assert_array_equal(result[1][[0, 1, 3]], cm[:3])
    summary = m.summarize(result)
    assert summary['t2_raw']['n'] == len(y)
    delta = old[1, 1:, 0] - old[0, 1:, 0]
    np.testing.assert_array_equal(summary['t2-raw']['auc'][1:], np.quantile(delta, [.025, .975]))


def test_joint_ridge_is_fit_local_even_with_held_out_outlier():
    y, groups, blocks = sample()
    tr, te = next(m.cv.split(y, groups, 5, m.cv.SEED))
    train, queries = [b[tr] for b in blocks], [b[te] for b in blocks]
    args = train, y[tr], groups[tr]
    held = groups[te]
    baseline = m.predict(*args, queries, held, 93)
    for b in queries:
        b[1:] *= 1.e5
    after = m.predict(*args, queries, held, 93)
    np.testing.assert_allclose(after[0], baseline[0], atol=1.e-12)
    train[1] *= 20
    queries[1] *= 20
    again = m.predict(*args, queries, held, 93)
    np.testing.assert_allclose(again[:, 2], after[:, 2], atol=1.e-12)
    held[0] = groups[tr[0]]
    with pytest.raises(ValueError, match='shared outer group'):
        m.predict(*args, queries, held, 93)


def test_duplicate_input_paired_null_and_inconsistent_registry():
    y, groups, blocks = sample()
    result, _ = m.evaluate(0, y, groups, blocks[0], blocks[0], blocks[2], draws=40)
    row = m.summarize(result)
    assert row['t2-raw']['auc'] == row['t2-raw']['acc'] == [0., 0., 0.]
    y[2] ^= 1
    with pytest.raises(ValueError, match='conflicting labels'):
        m.evaluate(0, y, groups, *blocks, draws=40)
