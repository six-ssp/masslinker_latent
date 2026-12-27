"""Synthetic test of the M1 kernel and isolated panel interventions."""
import numpy as np
import pytest

from masslinker_latent.fm.evaluation.readout_v2 import source_fit
from masslinker_latent.fm2.eval_seven import Roster, STUDIES, score, swap_index


def fixture():
    rng = np.random.default_rng(713)
    x = [rng.normal(size=(49, 26)), 23*rng.normal(size=(49, 32))]
    y = np.tile([0, 1, 1, 1], 8)
    st = np.repeat(np.arange(4), 8)
    train, query = np.arange(32), np.arange(32, 49)
    panels = np.asarray([[rng.choice(np.arange(17)[np.arange(17) != k], 10, replace=False)
                          for k in range(17)] for _ in range(20)])
    return x, y, st, train, query, panels


@pytest.mark.parametrize("count", [1, 2])
def test_matches_source_head(count):
    x, y, st, train, query, panels = fixture()
    blocks = x[:count]
    grams = tuple(m @ m.T for m in blocks)
    pred = score(grams, train, query, y, st, 24, panels)
    old = source_fit(tuple(m[train] for m in blocks), y, st, 24, 1.)
    q = tuple(m[query] for m in blocks)
    np.testing.assert_allclose(pred[0], old.predict(q), atol=1e-12)
    for b in (5, 10):
        np.testing.assert_allclose(pred[b], old.qc_scores(q, q, panels[:, :, :b]), atol=2e-12)
    # Changing the other targets cannot affect training or a singleton prediction.
    for m in blocks:
        m[query[1:]] *= 1000
    verify = score(tuple(a @ a.T for a in blocks), train, query, y, st, 24)
    np.testing.assert_allclose(pred[0][0], verify[0][0], atol=1e-12)


def test_source_query_overlap_rejected():
    x, y, st, train, query, panels = fixture()
    grams = (x[0] @ x[0].T,)
    with pytest.raises(ValueError):
        score(grams, train, np.r_[query, train[1]], y, st, 24)
    panels[0, 0, 0] = 0
    with pytest.raises(ValueError):
        score(grams, train, query, y, st, 24, panels)
    with pytest.raises(ValueError):
        score(grams, train, query, np.r_[y, 1], st, 24)


def test_donors_do_not_cross_validation():
    sites = np.repeat(STUDIES, 25)
    folds = {(0, 2, 0): (np.r_[1:20, 25:50], np.r_[0:1, 20:25], 19),
             (0, 2, 2): (np.r_[0:50], np.r_[50:75], 25)}
    r = Roster(np.arange(len(sites)), sites, [], folds, [])
    subsets, mapping, _ = swap_index(r)
    for trial in range(3):
        _, t, trial_id = next(k for k in mapping if k[2] == trial)
        a = mapping[(0, 2, 0), t, trial_id]
        b = mapping[(0, 2, 2), t, trial_id]
        assert not np.intersect1d(a[:19], b[:25]).size
        np.testing.assert_array_equal(a[19:], b[25:])
        np.testing.assert_array_equal(a[:19], subsets[trial, tuple(range(1, 20))])


def test_paired_bootstrap_exact_averaging_with_ties():
    from masslinker_latent.fm2.eval_seven import draws, metrics
    y = np.array([1, 1, 0, 0], bool)
    pred = np.array([[1., 1., 0., 0.], [0., 0., 0., 0.]])
    w = draws(y, 3, n=100)
    a, by_roster = metrics(pred[None, ...], y, w)
    # One panel is perfectly ordered and the other tied. Both predict positive.
    np.testing.assert_allclose(a, np.tile([.75, .5, .5, 1.], (101, 1)))
    np.testing.assert_allclose(by_roster, [[.75, .5]])
    np.testing.assert_allclose(metrics(pred.mean(0)[None, :], y, w)[0][:, 0], 1.)


def test_directions_use_own_cut_and_donor_set():
    from masslinker_latent.fm2.eval_seven import direction, gram
    from masslinker_latent.fm.evaluation import source_cut
    rng = np.random.default_rng(100)
    rows = np.arange(128)
    site = np.repeat(STUDIES, 16)
    src = np.arange(16, 32)
    folds = {(0, 0, 0): (src[8:], src[:8], 8), (0, 0, 1): (src[:8], src[8:], 8),
             (0, 0, 2): (src, np.arange(16), 16)}
    ref = np.asarray([[np.roll(np.arange(16), -k-1)[:10] for k in range(16)]]*20)
    groups = [np.arange(16)]
    r = Roster(rows, site, groups, folds, [ref])
    _, swap, n = swap_index(r)
    x = rng.normal(size=(n, 32))
    # Content of swapped rows is not used in computing any real-arm margin.
    base = gram(x[:128])
    blocks = {"raw": (base,), "fm": (base,)}
    keys = "0_"+STUDIES[0]
    g = {keys+"_"+str(k): rng.normal(size=len(q)) for (_, _, k), (_, q, _) in folds.items()}
    inner = []
    for i in range(2):
        t, q, m = folds[0, 0, i]
        inner.append((score((base,), t, q, t%2, site[t], m)[0], q%2))
    cfg = {keys: dict(sd_gate=np.std(np.r_[g[keys+"_0"], g[keys+"_1"]]),
                      sd_bin=np.std(np.concatenate([r[0] for r in inner])), cut_b=source_cut(inner))}
    src_labels = {s: s%2 for s in src}
    one = direction(0, 0, r, src_labels, blocks, x, swap, g, cfg)
    for b in (0, 5, 10):
        np.testing.assert_array_equal(one["fm_gate", b], one["a0", b])
    with pytest.raises(ValueError):
        direction(0, 0, r, {**src_labels, 8: 1}, blocks, x, swap, g, cfg)
