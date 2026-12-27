import numpy as np
import pytest

from masslinker_latent.fm.evaluation.conditional_ranking import conditional_ranks


def test_composition_and_directions_are_distinct():
    t = np.array([0, 3, 10, 1, 2, 22])
    y = [1, 1, 1, 0, 0, 0]
    scores = np.array([[t], [-t], [np.ones_like(t)]])
    out = conditional_ranks(y, scores, t, 2, repeats=0)
    assert (out.cases, out.controls, out.pairs) == (2, 2, 4)
    assert (out.earlier, out.later, out.tied) == (2, 2, 0)
    np.testing.assert_allclose(out.unrestricted, [4/9, 5/9, .5])
    np.testing.assert_allclose(out.balanced, [.5, .5, .5])
    assert out.interval(0) is None
    q = conditional_ranks(y, scores, t, 1, repeats=0, strata=[1, 1, 2, 1, 2, 3])
    assert q.pairs == 1 and q.later == 0 and np.isnan(q.balanced).all()


def test_equal_exposure_is_not_equal_scores():
    y = [1, 0, 1, 0, 0]
    t = [1, 1, 2, 2, 2]
    x = np.array([[[5, 4, 2, 1, 2]]])
    out = conditional_ranks(y, x, t, 0)
    assert out.tied == out.pairs == 3
    assert out.restricted[0] == pytest.approx(2.5/3)
    assert out.participants[0] == pytest.approx(4.5/6)
    assert np.isnan(out.balanced[0])


def test_no_overlap_and_rare_overlap_are_explicit():
    t = np.arange(12)
    y = t % 2
    out = conditional_ranks(y, t[None, None], t, 0, repeats=250)
    assert out.pairs == 0 and out.interval(0) is None
    assert np.isnan(out.participants).all() and np.isnan(out.restricted).all()
    t[0] = t[1]
    out = conditional_ranks(y, t[None, None], t, 0, repeats=250)
    assert out.pairs == 1 and out.interval(0) is None
    assert np.isnan(out.draws).any()


def test_roster_average_and_specimen_bootstrap_brute_force():
    y = np.array([True, False, True, False, True, False])
    t = np.array([0, 1, 1, 2, 4, 3])
    v = np.array([[1, 4, 0, 3, 6, 5], [-60, -50, -30, -70, -20, -40]])
    out = conditional_ranks(y, np.stack((v, v, -v)), t, 2, seed=23, repeats=90)
    rng = np.random.default_rng(23)
    a, b = np.flatnonzero(y), np.flatnonzero(~y)
    wa, wb = (rng.multinomial(3, [1/3]*3, 90) for _ in range(2))
    for j in range(90):
        scores = []
        for c in np.repeat(a, wa[j]):
            for d in np.repeat(b, wb[j]):
                if abs(t[c] - t[d]) <= 2:
                    scores.append((v[:, c] > v[:, d]).mean())
        if scores:
            assert out.draws[j, 0] == pytest.approx(np.mean(scores))
            assert out.draws[j, 0] + out.draws[j, 2] == pytest.approx(1)
        else:
            assert np.isnan(out.draws[j, 0])
    assert out.interval(0, 1) == (0., 0.)


def test_invalid_exposure_scores_or_classes_are_refused():
    for y, x, e, d in [
        ([1, 1], [[[0, 1]]], [1, 2], 1),
        ([1, 0], [[[0, 1]]], [1, np.nan], 1),
        ([1, 0], [[[0, np.inf]]], [1, 2], 1),
        ([1, 0], [[0, 1]], [1, 2], 1),
        ([1, 0], [[[0, 1]]], [1, 2], -1),
    ]:
        with pytest.raises(ValueError):
            conditional_ranks(y, x, e, d)
