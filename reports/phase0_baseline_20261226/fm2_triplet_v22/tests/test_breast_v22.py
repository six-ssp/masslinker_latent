"""CPU-only checks with small artificial cohorts and generated covariates."""
import json

import numpy as np
import pytest

from reports.phase0_baseline_20261226.fm2_triplet_v22.src import breast as b


def toy():
    rng = np.random.default_rng(7781)
    studies = np.repeat(b.old.STUDIES, 16)
    ids = np.array([f'synthetic-{i}' for i in range(len(studies))])
    y = np.arange(len(studies)) % 2
    x = rng.standard_normal((4, len(y), 26))
    x[0, :, 0] += 1.4*y
    x[1:, :, 2] -= y
    return studies, ids, y, x


def test_v22_breast_reference_scores_and_swaps_match_locked_primal():
    site, ids, y, x = toy()
    target = b.old.STUDIES[1]
    te = site == target
    sy = {s: y[site == s] for s in b.old.STUDIES if s != target}
    refs = b.old.reference_panels(ids[te], 1)
    grams = (b._gram(*x),)
    calls = []

    def spy(blocks, t, q, labels, studies, main, panels):
        assert target not in studies and not set(site[q % len(site)]).intersection(studies)
        np.testing.assert_array_equal(y[t % len(y)], labels)
        if panels is None:
            assert q.max() < len(y)  # inner queries never change
        else:
            source = q[None, :, None] // len(y)
            assert np.all(q[panels] // len(y) == source)
        calls.append(len(t))
        return b.ridge(blocks, t, q, labels, studies, main, panels)

    args = site, sy, target, grams, refs, spy
    views, cut, scale = b._fit(*args, swap_queries=True)
    assert calls == [32, 32, 32, 48]
    head, original_cut, original_scale, scores = b.old.fold(site, (x[0],), (x[0],), sy, target, refs)
    np.testing.assert_allclose([cut, scale], [original_cut, original_scale], rtol=0., atol=1.e-10)
    for j, row in enumerate(views):
        want = scores if not j else b.old.ref_margins(head, (x[j, te],), refs, original_cut)
        for track in b.old.TRACKS:
            np.testing.assert_allclose(row[track], want[track], rtol=0., atol=1.e-10)
        if j:
            (fit,), _, _ = b._fit(*args, train_view=j)
            _, _, _, expected = b.old.fold(site, (x[j],), (x[0],), sy, target, refs)
            for track in b.old.TRACKS:
                np.testing.assert_allclose(fit[track], expected[track], rtol=0., atol=1.e-10)
    with pytest.raises(ValueError, match='only three'):
        b._fit(site, {**sy, target: y[te]}, target, grams, refs, spy)
    with pytest.raises(ValueError, match='one intervention'):
        b._fit(*args, train_view=1, swap_queries=True)


def test_v22_breast_outer_heads_share_identical_design():
    site, ids, y, x = toy()
    target = b.old.STUDIES[0]
    source = {s: y[site == s] for s in b.old.STUDIES if s != target}
    # A stand-in using the registered ridge API isolates wiring from head training.
    grams = b._gram(*x), b._gram(x[2]), b._gram(*x[::-1])
    scores, params = b._outer(0, site, ids, source, x[-1], x[0, :, 1], grams, b.ridge)
    assert params['fm'] == params['hfm']
    for tag in b.old.TRACKS:
        for pair in [('hraw', 'raw'), ('hfm', 'fm'), ('he0', 'e0')]:
            np.testing.assert_allclose(*(scores[key+'_'+tag] for key in pair), rtol=0, atol=1.e-10)
        for side in b.SIDES:
            assert all(f'{side}{j}_{tag}' in scores for j in b.old.TRIALS)
        for side in ('train', 'test'):
            for j in b.old.TRIALS:
                key = f'{side}{j}_{tag}'
                np.testing.assert_array_equal(scores[key], scores['h'+key])


def test_v22_breast_legacy_bootstrap_clean_and_same_day(monkeypatch):
    monkeypatch.setattr(b.old, 'SIZES', (12, 14, 16, 18))
    studies = np.repeat(b.old.STUDIES, b.old.SIZES)
    y = np.arange(len(studies)) % 2
    days = np.arange(18)//2 % 3
    rng = np.random.default_rng(44)
    pred, baseline = {}, {}
    keys = dict(raw='raw', fm='fm2', fm_raw='plus_raw', e0='epoch0', fm_gate='plus_gate', a0='raw_gate')
    for tag in b.old.TRACKS:
        for name in (*keys, 'hfm', 'hraw', 'he0'):
            v = rng.normal(size=len(y) if tag == 'single' else (len(y), 20))
            if name == 'fm':
                v = (2*y-1)*np.where(studies == b.old.STUDIES[-1], -1, 1)
            pred[name+'_'+tag] = v
            if name in keys:
                baseline[keys[name]+'_'+tag] = v
        for side in b.SIDES:
            for j in b.old.TRIALS:
                key = f'{side}{j}_{tag}'
                pred[key] = (2*y-1)*(-1 if j == 2 else 1)
                if side in ('train', 'test'):
                    baseline[key] = pred[key]
    got = b.summarize(studies, y, pred, days, workers=2, draws=61)
    prior = b.old.summary(studies, y, baseline, days, draws=61)
    assert b._check_legacy(got, prior) == 252
    json.dumps(got, allow_nan=False)
    for key in ('0', '5', '10'):
        assert got['breast_clean'][key]['fm']['auc'] == [1., 1., 1.]
        assert got['breast'][key]['fm']['auc'][0] == pytest.approx(.7)
        assert got['breast_macro'][key]['fm']['acc'][0] == .75
        assert got['breast_day'][key]['fm'] == {'auc': [0., 0., 0.]}
        assert got['breast'][key]['htrain']['auc'][0] == pytest.approx(2/3)
        assert got['breast'][key]['hfm-htrain']['auc'][0] == pytest.approx(
            got['breast'][key]['hfm']['auc'][0]-2/3)


def test_v22_breast_resume_binds_predictions_inputs_and_code(tmp_path, monkeypatch):
    from reports.phase0_baseline_20261226.fm2_triplet_v22.src import head

    with monkeypatch.context() as m:
        m.setattr(b, '_sha', lambda p: p.name)
        pins = b._pins(tmp_path, tmp_path, tmp_path, head.score)
    assert 'head.py' in pins['code'].values()
    assert set(['z_real', 'z_swap2', 'area', 'labels', 'gate.npz']) <= set(pins['inputs'])
    assert b._resume(tmp_path, pins) is None
    f = tmp_path/'predictions.npz'
    np.savez(f, test=np.arange(6))
    with pytest.raises(ValueError, match='incomplete'):
        b._resume(tmp_path, pins)
    b._write(tmp_path/'receipt.json', dict(pins=pins, predictions=b._sha(f)))
    np.testing.assert_array_equal(b._resume(tmp_path, pins)['test'], np.arange(6))
    for key in ('inputs', 'code'):
        with pytest.raises(ValueError, match='changed breast'):
            b._resume(tmp_path, {**pins, key: {}})
    np.savez(f, test=np.arange(7))
    with pytest.raises(ValueError, match='changed breast'):
        b._resume(tmp_path, pins)
