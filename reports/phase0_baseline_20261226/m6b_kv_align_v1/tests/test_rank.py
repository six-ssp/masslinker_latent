"""No external archives needed for rank-head or same-panel Ridge checks."""
import numpy as np
import pytest

from reports.phase0_baseline_20261226.m6b_kv_align_v1.src import rank


def test_m6b_label_change_in_held_source_cannot_change_its_teacher():
    rng = np.random.default_rng(1)
    raw = rng.normal(size=(32, 260, 2))
    x = raw.reshape(len(raw), -1)
    study = np.repeat(np.arange(4), 8)
    train, test = np.arange(24), np.arange(24, 32)
    y = train % 2
    first, _ = rank.teachers(x, raw, study, train, test, y, 8)
    y[:8] = 1-y[:8]
    other, _ = rank.teachers(x, raw, study, train, test, y, 8)
    np.testing.assert_array_equal(first[:8], other[:8])
    assert not np.allclose(first[8:], other[8:])
    with pytest.raises(ValueError, match='outer fold'):
        rank.teachers(x, raw, study, train, test-1, y, 8)


def test_m6b_training_groups_kept_whole_and_primary_can_be_absent():
    sites = np.repeat([0, 1, 2], [4, 6, 8])
    rows = list(rank.inner_rows(sites, 4))
    assert [n for _, _, n in rows] == [14, 4, 4]
    for fit, query, _ in rows:
        assert set(sites[fit]).isdisjoint(sites[query])
        assert set(fit) | set(query) == set(range(len(sites)))
    with pytest.raises(ValueError, match='overlapping'):
        list(rank.inner_rows(sites, 3))


def test_m6b_one_affine_head_all_tokens_and_permutation_equivariance():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(12, 32, 128))
    target = x[:, :, 3]+.55*x[:, :, 7]+.03
    w, b = rank.linear_head(x, target)
    assert len(w) == 128 and isinstance(b, float)
    p = rng.permutation(32)
    other_w, other_b = rank.linear_head(x[:, p], target[:, p])
    np.testing.assert_allclose(w, other_w, atol=1.e-11)
    assert b == pytest.approx(other_b)
    assert np.mean((x @ w+b-target)**2) < 1.e-4


def test_m6b_reference_indices_are_local_and_isolated():
    refs = np.array([[1], [0], [3], [2]])
    np.testing.assert_array_equal(rank.query_refs(np.array([3, 2]), refs), [[[1], [0]]])
    with pytest.raises(ValueError, match='outside'):
        rank.query_refs(np.array([0, 3]), refs)


def test_m6b_top_three_by_magnitude_and_paired_recall():
    effect = np.array([[4., -5., .2, 3., -1., 0.], [.01, .02, .03, 1., -3., -2.]])
    t = rank.top(effect)
    np.testing.assert_array_equal(t, [[1, 0, 3], [4, 5, 3]])
    names = np.array(['b', 'd', 'a', 'q', 'g', 'c'])
    freq = rank.frequency(effect, 2, names)
    np.testing.assert_array_equal(freq, [[3, 0, 5], [3, 0, 5]])
    rows = rank.paired(dict(real=t, freq=freq, swap=t[::-1]), t, 17)
    assert rows['real'].shape == (5001,)
    assert np.allclose(rows['real-swap'], 2/3)
    assert np.allclose(rows['real-freq'], 1/3)
