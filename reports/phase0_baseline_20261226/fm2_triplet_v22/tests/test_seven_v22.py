"""Synthetic-only checks of roster scoring and bootstrap aggregation."""
from types import SimpleNamespace

import numpy as np
import pytest

from masslinker_latent.fm2 import eval_seven as old
from reports.phase0_baseline_20261226.fm2_triplet_v22.src import seven


def _panels(n):
    rng = np.random.default_rng(7)
    return np.array([[rng.choice(np.delete(np.arange(n), i), 10, replace=False)
                      for i in range(n)] for _ in range(20)])


def test_joint_queries_reproduce_four_independent_fits_and_reference_budgets():
    rng = np.random.default_rng(34)
    x = rng.normal(size=(24+4*12, 11))
    t = np.arange(24)
    q = np.arange(24, len(x)).reshape(4, 12)
    args = np.arange(24) % 2, np.repeat(['a', 'b'], 12), 24
    refs = _panels(12)
    _, _, _, result = seven._batched_queries(x, t, q, refs, args, old.score)
    for idx, out in zip(q, result):
        expected = old.score((old.gram(x),), t, idx, *args, refs)
        for budget in old.BUDGETS:
            np.testing.assert_allclose(out[budget], expected[budget], atol=1e-11)
    with pytest.raises(ValueError, match='overlapping'):
        seven._batched_queries(x, t, [q[0]]*4, refs, args, old.score)


def test_new_direction_agrees_with_original_ridge_and_source_cut_for_all_swaps():
    rng = np.random.default_rng(772)
    base = np.arange(36)
    rows, q = base[:24], base[24:]
    folds = {(0, 0, 2): (rows, q, 24), (0, 0, 0): (rows[12:], rows[:12], 12),
             (0, 0, 1): (rows[:12], rows[12:], 12)}
    roster = SimpleNamespace(folds=folds, refs=[_panels(12)],
                             site=np.repeat(['source', 'query'], [24, 12]))
    swaps = {(tag, side, i): (i+1)*36 + ix for tag, (t, v, _) in folds.items()
             for side, ix in [('train', t), ('test', v)] for i in range(3)}
    source = {i: i % 2 for i in rows}
    features = {'fm': rng.normal(size=(144, 23)), 'raw': rng.normal(size=(144, 9))}
    blocks = {k: (old.gram(x[:36]),) for k, x in features.items()}
    blocks.update(fm_raw=blocks['fm'] + blocks['raw'], e0=(old.gram(rng.normal(size=(36, 7))),))
    name = '0_' + old.STUDIES[0]
    gate = {name + '_' + str(i): rng.normal(size=12) for i in range(3)}
    folds_raw = []
    for i in (0, 1):
        tag = 0, 0, i
        pred = old.readout(tag, roster, source, blocks, features['fm'], swaps)
        folds_raw.append((pred['raw'][0], folds[tag][1] % 2))
    cfg = {name: dict(sd_gate=np.std(np.r_[gate[name+'_0'], gate[name+'_1']]),
                      sd_bin=np.std(np.concatenate([p[0] for p in folds_raw])),
                      cut_b=old.source_cut(folds_raw))}
    expected = old.direction(0, 0, roster, source, blocks, features['fm'], swaps, gate, cfg)
    actual = seven._direction(0, 0, roster, source, blocks, features, swaps, gate, cfg, old.score)
    assert set(actual) == {(m, b) for m in seven.ARMS for b in old.BUDGETS}
    for (m, b), values in expected.items():
        np.testing.assert_allclose(actual[m, b], values, atol=1e-11)
        if m in ('fm', 'raw', 'e0') or m in old.SWAPS:
            np.testing.assert_allclose(actual['h'+m, b], values, atol=1e-11)
    for i in range(3):
        assert seven._cut_key(f'hraw_train{i}') == f'hraw_train{i}'
        assert seven._cut_key(f'hraw_test{i}') == 'hraw'
    bad = {**source, 24: 0}
    with pytest.raises(ValueError, match='source projection'):
        seven._direction(0, 0, roster, bad, blocks, features, swaps, gate, cfg, old.score)


def test_paired_tables_aliases_and_six_study_aggregation(monkeypatch):
    original = old.draws
    assert original(np.array([True, False]), 0)[0].shape == (5001, 1)
    monkeypatch.setattr(old, 'draws', lambda y, j: original(y, j, n=32))
    groups = np.arange(32).reshape(8, 4)
    roster = SimpleNamespace(groups=groups)
    y = np.arange(32) % 2
    sign = 2*y - 1
    pred = {}
    for b in old.BUDGETS:
        for arm in seven.ARMS:
            x = sign.copy()
            if arm in ('hfm', 'fm'):
                x[groups[4]] *= -1
            pred[arm, b] = np.broadcast_to(x, (5, 2, len(x)) if b else (5, len(x)))
    result = seven.summarize(roster, y, pred)
    assert result['hz'] == result[old.STUDIES[-1]]
    for b in ('0', '5', '10'):
        assert result['six'][b]['fm']['auc'][0] == pytest.approx(1.)
        assert result['seven'][b]['fm']['acc'][0] == pytest.approx(438/693)
        assert result['macro'][b]['hfm']['auc'][0] == pytest.approx(6/7)
        assert result['seven'][b]['hfm-fm']['auc'] == [0., 0., 0.]
        assert result['macro'][b]['hraw-hraw_test']['acc'] == [0., 0., 0.]
        assert result['seven'][b]['hfm-htrain']['acc'][0] == pytest.approx(-255/693)
