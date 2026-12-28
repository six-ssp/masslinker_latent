"""Synthetic only. No frozen spectra, model weights or clinical files."""
import numpy as np
import pytest

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import inputs as m


def test_m6_inputs_swap_stays_within_study_and_excludes_same_key():
    site = np.repeat(np.arange(4), 14)
    person = np.tile(np.arange(14), 4)
    swap = m.permutation(site, person)
    np.testing.assert_array_equal(m.permutation(site, person), swap)
    np.testing.assert_array_equal(site[swap], site)
    assert (person[swap] != person).all()
    np.testing.assert_array_equal(np.sort(swap), np.arange(len(swap)))
    person[0] = person[1]
    with pytest.raises(ValueError, match='ambiguous'):
        m.permutation(site, person)


def test_m6_inputs_reference_panels_are_query_specific():
    x = np.arange(13*12, dtype='f').reshape(13, 4, 3)
    refs = (np.arange(len(x))[:, None]+np.arange(1, 11)) % len(x)
    centered = m.center(x, refs)
    expected = (x-x[refs].mean(1, dtype=np.float64)).astype(x.dtype)
    np.testing.assert_array_equal(centered, expected)
    x[12] *= 100
    np.testing.assert_array_equal(m.center(x, refs)[0], centered[0])
    with pytest.raises(ValueError, match='reference'):
        m.center(x, refs[:, :5])
    refs[0, 2] = 0
    with pytest.raises(ValueError, match='reference'):
        m.center(x, refs)


def test_m6_inputs_analytic_drop_matches_rescoring_with_training_center():
    rng = np.random.default_rng(110)
    x = rng.normal(size=(54, 12, 6))
    y = np.arange(len(x)) % 2
    site = np.repeat(np.arange(3), 18)
    model = m.source_fit((x[:36].reshape(36, -1),), y[:36], site[:36], 36, 1.)
    refs = (np.arange(18)[:, None] + np.arange(1, 11)) % 18
    centered = m.center(x[36:], refs)
    delta = m.effects(centered, model.coefficient, model.sd, 7)
    score = model.qc_scores((x[36:].reshape(18, -1),), (x[36:].reshape(18, -1),), refs)
    for token in range(7):
        changed = centered.copy()
        changed[:, token] = 0.
        actual = model.predict((changed.reshape(18, -1)+model.means[0],))
        np.testing.assert_allclose(score-actual, delta[:, token], atol=1.e-10)


def test_m6_inputs_lung_holdout_and_out_of_study_teachers():
    site = np.repeat(np.arange(9), 12)
    train, test = m.fold('lung', site)
    rng = np.random.default_rng(108)
    x = rng.normal(size=(len(site), 9, 4))
    names = np.array([f'hsa{i:05d}' for i in range(5)])
    y = train % 2
    old = m.targets('lung', site, y, x, x, names)
    changed = np.where(site[train] == 3, 1-y, y)
    new = m.targets('lung', site, changed, x, x, names)
    np.testing.assert_array_equal(old['top3'][site == 3], new['top3'][site == 3])
    assert (old['top3'][site >= 7] == '').all()
    assert (old['top3'][test] != '').all()
    with pytest.raises(ValueError, match='overlap'):
        m.semantics(x, x, site, train, train[:1], y, names)


def test_m6_inputs_four_fold_scopes():
    site = np.repeat(np.arange(9), [151, 63, 40, 17, 255, 138, 29, 101, 80])
    for fold, target in dict(lung=(439, 254), pancreas=(421, 373),
                             kidney=(526, 167), all=(693, 181)).items():
        t, q = m.fold(fold, site)
        assert (len(t), len(q)) == target
        assert (site[t] < 7).all()
        assert set(site[t]).isdisjoint(site[q])
    np.testing.assert_array_equal(m.fold('all', site)[1], np.arange(693, 874))
