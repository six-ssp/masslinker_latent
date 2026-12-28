"""Artificial source roles, reference lists and score tables. No file access."""
import numpy as np
import pytest

from masslinker_latent.fm2 import eval_seven, eval_spain as old
from reports.phase0_baseline_20261226.fm2_triplet_v22.src import spain


@pytest.mark.parametrize('swap', [False, True])
def test_head_calibration_replays_ridge_with_clean_validation(swap):
    rng = np.random.default_rng(471)
    sites = np.repeat(old.SITES, 12)
    n = len(sites)
    y = np.tile([0, 1], n//2)
    roster = dict(first=list(range(14)), second=list(range(20, 32)))
    x = rng.normal(size=(n*(1+swap)+26, 22))
    grams = (old.gram(x),)
    expected, original = old.fit_readout(grams, y, sites, roster, training_swap=swap)
    seen = []

    def spy(grams, fit, q, labels, studies, main, refs=None):
        np.testing.assert_array_equal(y[fit], labels)
        np.testing.assert_array_equal(sites[fit], studies)
        assert np.all(fit < n)
        assert main == np.isin(studies, old.SITES[:3]).sum()
        if refs is None:
            held = q-n*swap
            assert len(np.unique(sites[held])) == 1
            assert len(set(held) & set(fit)) == 0
            assert len(held)+len(fit) == n
            seen.append(sites[held[0]])
        else:
            assert q.min() >= n*(1+swap) and len(fit) == n
            assert refs.shape == (20, len(q), 10)
            assert (refs != np.arange(len(q))[None, :, None]).all()
            assert refs.min() >= 0 and refs.max() < len(q)
        return eval_seven.score(grams, fit, q, labels, studies, main, refs)

    actual, calibration = spain._head_fit(grams, y, sites, roster, spy, swap, workers=3)
    assert set(seen) == set(old.SITES[:3])
    assert calibration == original
    for panel in roster:
        for tag in old.BUDGET.values():
            np.testing.assert_allclose(actual[panel][tag], expected[panel][tag], atol=1.e-12, rtol=0)


def test_swap_is_independent_by_site_and_preserves_masks():
    rng = np.random.default_rng(812)
    sites = np.repeat(old.SITES, 6)
    x = rng.uniform(1., 2., size=(len(sites), 8192))
    x[:, 50:] = 0
    x[2:5, 3:8] = 0
    altered = spain._swap_training(x, sites, 2)
    np.testing.assert_array_equal(x > 0, altered > 0)
    for site in old.SITES:
        use = sites == site
        expected, _ = old.swap_values(x[use], np.zeros_like(x[use]), sites[use], seed=12270702)
        np.testing.assert_array_equal(altered[use], expected)


def _scores():
    y = np.tile([0, 1], 8)
    correct = (2*y-1).astype(float)
    zero = np.zeros_like(correct)
    scores, archive = {}, {}
    rs = spain.stats._Resamples(y)
    for tag in old.BUDGET.values():
        for model in spain.MODELS:
            scores[model+'_'+tag] = zero if model in ('raw', 'e0', 'he0', 'hraw') else correct
        for model in spain.CONTROLS:
            for i, scale in enumerate((.25, -2., -.25)):
                scores[model+str(i)+'_'+tag] = correct*scale
        archive['z_b_'+tag] = spain.stats._summary(rs.series(zero))
        archive['a0_'+tag] = spain.stats._summary(rs.series(correct))
    return y, scores, archive


def test_stratified_interventions_are_averaged_after_scoring():
    y, scores, archive = _scores()
    result = spain._panel(y, scores, archive)
    assert set(result) == {'0', '5', '10'}
    for panel in result.values():
        assert set(panel) == set(spain.MODELS+spain.CONTROLS+spain.CONTRASTS)
        for metric in ('auc', 'acc'):
            np.testing.assert_allclose(panel['hfm-raw'][metric], [.5]*3)
            np.testing.assert_allclose(panel['hfm-htrain'][metric], [2./3]*3)
            np.testing.assert_allclose(panel['hraw-hraw_test'][metric], [1./6]*3)
            np.testing.assert_allclose(panel['fm_gate-a0'][metric], [0.]*3)
            np.testing.assert_allclose(panel['train'][metric], [1./3]*3)


def test_archive_and_bank_integrity_guards():
    y, scores, archive = _scores()
    archive['z_b_single']['ci']['acc'][1] += .01
    with pytest.raises(AssertionError):
        spain._panel(y, scores, archive)
    scores['hraw_train1_single'][0] = np.nan
    with pytest.raises(ValueError, match='invalid margin'):
        spain._panel(y, scores, archive)
    sites = np.repeat(old.SITES, 12)
    with pytest.raises(ValueError, match='head Gram layout'):
        spain._head_fit((np.eye(80),), np.tile([0, 1], 30), sites,
                        {'demo': list(range(20))}, eval_seven.score, training_swap=True)
