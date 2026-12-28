"""No files, trained models, labels or hardware are needed for these checks."""
import json

import numpy as np
import pytest

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import score_a as s

IDS = ('hsa00001', 'hsa00002', 'hsa00003', 'hsa00004', 'hsa00005', 'hsa00006')


def text(pos):
    return (' elevated ' if pos else ' baseline ') + ' '.join(IDS[3:] if pos else IDS[:3])


def examples():
    y = np.arange(10) % 2
    donor = np.arange(len(y)) ^ 1
    truth = [IDS[3:] if pos else IDS[:3] for pos in y]
    real = [(text(x), True, float(2 * x - 1)) for x in y]
    rows = dict(real=real, zero=[(text(False), True, -.125)] * len(y),
                swap=[real[i] for i in donor], epoch0=[(text(True), True, .1)] * len(y))
    return y, truth, donor, rows


def test_class_greedy_parse_and_separate_strict_format():
    assert s.parse(text(True), True, set(IDS)) == (1, IDS[3:])
    assert s.parse(text(False), True, set(IDS)) == (0, IDS[:3])
    assert s.parse(text(False), False, set(IDS)) == (0, ())
    assert s.parse(text(False)[1:], True, set(IDS)) == (0, ())
    assert s.parse(text(True).replace(IDS[3], IDS[4]), True, set(IDS)) == (1, ())
    assert s.parse(text(True), True, set(IDS[:3])) == (1, ())
    assert s.parse(' elevatedx', True, set(IDS)) == (-1, ())


def test_coverage_excludes_training_rows_and_malformed_margins():
    test = [15, 32]
    records = [[i, a, text(True), True, .25] for i in test for a in s.ARMS]
    assert len(s.index_predictions(records, test)) == 8
    for bad in (records[:-1], records + [records[-1]],
                [[99] + records[0][1:]] + records[1:],
                [records[0][:-1] + [float('nan')]] + records[1:]):
        with pytest.raises(ValueError):
            s.index_predictions(bad, test)


def test_tied_control_own_vs_donor_metrics_and_paired_drops():
    values, zero = s.study_draws(*examples(), set(IDS), 0, 50)
    r = s.summary(values, 10)
    assert s.verdict(r)['passed']
    assert zero['spread'] == 0 and zero['distinct_margins'] == 1
    for key, expected in [('real', 1), ('zero', .5), ('swap', 0), ('real-swap', 1)]:
        np.testing.assert_allclose(r[key]['auc'], expected, atol=1e-12)
    for key in ('donor_margin_closer', 'donor_top3', 'donor_top3_gain',
                'donor_acc', 'donor_class_agreement'):
        np.testing.assert_allclose(r['swap'][key], 1., atol=1e-12)
    assert r['swap']['donor_margin_mae'] == [0.] * 3
    assert r['swap']['top3'] == [0.] * 3
    with pytest.raises(ValueError, match='unmatched donor'):
        y, truth, _, rows = examples()
        s.study_draws(y, truth, np.arange(10), rows, set(IDS), 0, 50)


def test_greedy_errors_are_not_margin_errors_zero_variation_is_recorded():
    y, truth, donor, rows = examples()
    rows['real'][0] = ('', False, -2.)
    rows['real'][1] = (' elevated', False, 2.)
    rows['zero'][2] = (' baseline', False, .25)
    values, zero = s.study_draws(y, truth, donor, rows, set(IDS), 2, 20)
    r = s.summary(values, 10)
    assert zero == dict(distinct_margins=2, spread=.375, distinct_texts=2, distinct_classes=1)
    assert r['real']['auc'][0] == pytest.approx(1.)
    assert r['real']['acc'][0] == pytest.approx(.9)
    assert r['real']['format'][0] == r['real']['top3'][0] == pytest.approx(.8)


def test_complete_cv_and_unified_hz_kept_separate_and_no_serialized_answers():
    y, truth, _, rows = examples()
    # Interleave the studies to exercise the donor re-indexing.
    study = np.tile(np.arange(9), len(y))
    y = np.repeat(y, 9)
    truth = np.repeat(np.array(truth), 9, axis=0)
    ix = np.arange(len(y))
    meta = dict(study=study, medium=np.full(len(y), 'serum'),
                polarity=np.full(len(y), 'positive'), swap=(ix // 9 ^ 1) * 9 + study)
    folds = {}
    for k, fold in s.FOLDS.items():
        test = np.flatnonzero(np.isin(study, s.inp.FOLDS[fold]))
        data = {(i, a): rows[a][i // 9] for a in s.ARMS for i in test}
        # Only the unified Hangzhou epoch-0 control ties the real ranking.
        if k == 'A0':
            for i in test[study[test] == 7]:
                data[i, 'epoch0'] = data[i, 'real']
        folds[k] = test, truth, data
    out = s.score(folds, meta, y, set(IDS), draws=40)
    assert out['panels']['seven']['n'] == out['panels']['macro']['n'] == 70
    assert out['panels']['hz_all']['n'] == out['panels']['hz_cv']['n'] == 10
    assert out['decision']['cv_pass'] and not out['decision']['unified_pass']
    assert not out['decision']['strict_pass']
    assert 'hsa' not in json.dumps(out, allow_nan=False)
    meta['swap'][0] = 1
    with pytest.raises(ValueError, match='cross-study'):
        s.score(folds, meta, y, set(IDS), draws=40)
