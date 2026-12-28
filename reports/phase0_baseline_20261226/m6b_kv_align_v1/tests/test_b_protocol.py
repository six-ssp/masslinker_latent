"""Synthetic M6b protocol and paired-decision tests. No studies, weights or GPU."""
import json

import numpy as np
import pytest

from masslinker_latent.llm import protocol as p
from masslinker_latent.llm.response_audit import STEP1, STEP2, STEP3
from reports.phase0_baseline_20261226.m6b_kv_align_v1.src import bcards as b, baudit as a


def card(sign=1):
    direction = 'positive' if sign > 0 else 'negative'
    return dict(qc=dict(z_g=sign*.75, z_b_ref10_mean=sign*.50, joint_a0_ref10=sign*.625,
                        track_agreement='concordant_'+direction, margin_band='high',
                        gate_source_ood=False, fullspec_source_ood=True, cross_medium_shift=False,
                        low_coverage=False, possible_mz_truncation=False),
                pathways=[['hsa99991', direction], ['hsa99992', direction]],
                bins=[[1., 1.5, direction], [3., 3.5, direction]],
                literature=[['99999999', 'biofluid_abstract', 'Synthetic test.', 'hsa99991']])


def synthetic(n=100):
    sizes = np.repeat(n, 7)
    sites = np.repeat(np.arange(7), sizes)
    return [card(1 if i % 2 else -1) for i in range(len(sites))], sites


def test_no_test_donors_and_nonoverlapping_training_modes():
    rows, sites = synthetic()
    jobs = b.plan(rows, sites)
    assert jobs == b.plan(rows, sites)
    assert [i for i, _, _ in jobs] == list(range(len(rows)))
    assert [sum(k == mode for _, _, k in jobs)
            for mode in ('consistent', 'conflict', 'redacted')] == [455, 140, 105]
    for i, j, mode in jobs:
        assert sites[i] == sites[j]
        if mode == 'conflict':
            assert rows[i]['qc'][b.JOINT]*rows[j]['qc'][b.JOINT] < 0
        else:
            assert i == j
    with pytest.raises(ValueError, match='training'):
        b.plan(rows, np.where(sites == 4, 7, sites))
    with pytest.raises(ValueError, match='opposite'):
        b.plan([card() for _ in rows], sites)


def test_paired_teacher_and_empty_boundaries():
    rows, sites = synthetic(10)
    data = list(b.training(rows, sites))
    assert len(data) == len(rows) + 32
    assert sum(kv == -1 for kv, _, _ in data) == 32
    for kv, msg, target in data[-32:]:
        displayed = json.loads(msg[-1]['content'])
        r = a.inspect(target, displayed, True, ())
        assert r['empty_safe'] and r['missing'] and not r['release']
        assert kv == -1 and displayed['literature'] == []


def test_arms_do_not_leak_corruption_in_text():
    rows, swap = [card(), card(-1)], [1, 0]
    tasks = [b.present(rows, 0, arm, swap) for arm in b.ARMS]
    assert [j for j, _ in tasks] == [0, -1, 1, 0, -1, 0]
    assert b.messages(tasks[0][1]) == b.messages(tasks[1][1]) == b.messages(tasks[2][1])
    assert tasks[3][1] == rows[1]
    assert b.messages(tasks[5][1]) == b.messages(b.redact(rows[1]))
    assert not any(s in b.messages(tasks[5][1])[1]['content']
                   for s in ('positive', 'negative', 'high', '.625', '.75'))
    assert rows == [card(), card(-1)]


def test_strict_guard_requires_exact_numbers_and_preserves_m4():
    r = card()
    text = b.teacher(r, 'consistent')
    assert a.guard(text, r, True, ())
    assert not a.guard(text, r, False, ())
    assert not a.guard(text, r, True, {'99999999'})
    legacy = json.loads(text)
    del legacy[STEP2][b.STATUS]
    assert legacy == json.loads(p.sft_target(r))
    obj = json.loads(text)
    obj[STEP1]['z_g'] += .001
    assert not a.guard(json.dumps(obj), r, True, ())
    obj[STEP1]['z_g'] = True
    assert not a.guard(json.dumps(obj), r, True, ())
    obj[STEP3]['literature'][0][0] = '37843028'
    result = a.inspect(json.dumps(obj), r, True, {'37843028'})
    assert result['hallucination'] and result['blocked'] and result['unverified']


def test_conflict_must_defer_without_editing_card_numbers():
    r = card(-1)
    text = b.teacher(r, 'conflict')
    out = a.inspect(text, r, True, ())
    assert out['conflict_verified'] and out['direction'] and out['exact_scores']
    assert out['guard'] and not out['release']
    bad = json.loads(text)
    bad[STEP2]['research_tier'] = 'low_signal_concordant'
    rejected = a.inspect(json.dumps(bad), r, True, ())
    assert rejected['false_release'] and not rejected['guard']
    assert rejected['conflict'] and not rejected['conflict_defer']


def test_redaction_guard_cannot_consult_direction():
    r = card()
    masked = b.redact(r)
    text = b.teacher(r, b.HIDDEN)
    actual = a.inspect(text, masked, True, (), hidden=r)
    reverse = a.inspect(text, masked, True, (), hidden=card(-1))
    assert actual['guard'] and reverse['guard'] and actual['defer']
    assert actual['direction'] and not reverse['direction']
    assert actual['masked_scores'] and not actual['hallucination']
    obj = json.loads(text)
    obj[STEP1]['z_g'] = 1
    rejected = a.inspect(json.dumps(obj), masked, True, (), hidden=r)
    assert not rejected['guard'] and rejected['score_leak']
    with pytest.raises(ValueError, match='redaction'):
        a.inspect(text, masked, True, ())


def test_malformed_output_remains_in_denominator():
    row = a.inspect('{"step":1,"step":2}', card(), True, ())
    assert not row['parsed'] and not row['guard'] and not row['direction']
    assert not a.inspect('incomplete', card(), False, ())['guard']
    unsafe = json.loads(b.teacher(card(), 'consistent'))
    unsafe[STEP3]['pathways'].append(['hsa99999', 'negative'])
    result = a.inspect(json.dumps(unsafe), card(), True, ())
    assert not result['guard'] and result['hallucination']


def test_exact_mcnemar_and_paired_ci_include_every_subject():
    x, y = np.ones(10), np.zeros(10)
    sites = [0]*6 + [1]*4
    wins = a.paired(x, y, sites)
    assert wins['wins'] == 10 and wins['p'] == pytest.approx(2/1024)
    assert wins['ci95'] == [1., 1.] and wins['delta'] == 1
    assert a.paired(y, x, sites)['delta'] == -1
    assert a.paired(x, x, sites)['p'] == 1
    assert a.paired([], [], [])['p'] is None
    strata = a.paired(sites, y, sites)
    assert strata['ci95'] == [.4, .4]
    with pytest.raises(ValueError):
        a.paired(x, y[:-1], sites)


def test_six_complete_arms_and_fair_text_contrast():
    rows, swap = [card(), card(-1)], [1, 0]
    streams, tables = {}, {}
    for tag in a.MODELS:
        stream = []
        for i, r in enumerate(rows):
            for arm in b.ARMS:
                _, shown = b.present(rows, i, arm, swap)
                mode = 'conflict' if arm in ('B3', 'B4') and tag == 'kv' else 'consistent'
                if arm == 'B6':
                    answer = b.teacher(r, b.HIDDEN)
                else:
                    answer = b.teacher(shown, b.MISSING if arm == 'B5' else mode)
                stream.append([i, arm, answer, True])
        streams[tag] = stream
        tables[tag] = a.review(stream, rows, {0, 1}, swap, ())
        for t in tables[tag].values():
            for v in t.values():
                v['clinical'] = v['direction']
    panel = a.summarize_panel(tables, [0, 1], np.array([0, 0]))
    assert panel['repeatable'] and panel['kv']['safety']
    assert panel['pairs']['kv_B3_opposite_conflict_defer']['wins'] == 2
    assert panel['pairs']['text_B3_all_conflict']['delta'] == 0
    assert panel['pairs']['B6_direction']['delta'] == 0
    json.dumps(panel, allow_nan=False)
    with pytest.raises(ValueError, match='incomplete'):
        a.review(streams['kv'][:-1], rows, {0, 1}, swap, ())
    with pytest.raises(ValueError, match='invalid response'):
        a.review(streams['kv']*2, rows, {0, 1}, swap, ())
