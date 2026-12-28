"""No private records or hardware are needed to check the M6 card protocol."""
import json

import numpy as np
import pytest

from masslinker_latent.fm2 import eval_seven as seven
from masslinker_latent.llm import protocol
from masslinker_latent.llm.response_audit import STEP1, STEP2, STEP3

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import (
    cards, cards_audit as audit, cards_quant as quant,
)


def _card(sign=1):
    return dict(qc=dict(z_g=sign*.75, z_b_ref10_mean=sign*.5,
                        joint_a0_ref10=sign*.625, track_agreement=(
                            'concordant_positive' if sign == 1 else 'concordant_negative'),
                        margin_band='high', gate_source_ood=False, fullspec_source_ood=True,
                        cross_medium_shift=False, low_coverage=False, possible_mz_truncation=False),
                pathways=[['hsa99991', 'negative'], ['hsa99992', 'positive']],
                bins=[[1., 1.5, 'negative'], [3., 3.5, 'positive']], literature=[])


def _empty():
    # A mathematical abstention response, for checking only.
    source = _card()
    card = protocol.present(source, source, 'zeroed_card')
    response = json.loads(protocol.sft_target(dict(source, qc=card['qc'])))
    response[STEP3].update(pathways=[], bins=[])
    return card, protocol.compact(response)


def test_two_energy_blocks_reconstruct_the_locked_margin():
    rng = np.random.default_rng(72)
    fit = np.arange(18)
    q = np.arange(18, 31)
    y, site = np.tile([0, 1], 9), np.repeat(np.arange(3), 6)
    blocks = [rng.normal(size=(31, d)) for d in (512*2, 8192*2)]
    matrices = [seven.gram(x) for x in blocks]
    refs = np.stack([[rng.choice(np.delete(np.arange(len(q)), i), size=10, replace=False)
                      for i in range(len(q))] for _ in range(20)])
    energy, dual, intercept, scale = quant._raw_solution(
        [g[:18, :18] for g in matrices], y, site, 12)
    expected = seven.score(matrices, fit, q, y, site, 12, refs)[10]
    margins, latent, paths, bins = quant._contributions(
        blocks, energy, dual, intercept, scale, fit, q, refs)
    np.testing.assert_allclose(margins, expected, atol=1e-12, rtol=0)
    np.testing.assert_allclose(.5*(latent+intercept)+bins.sum(1), margins.mean(0),
                               atol=1e-12, rtol=0)
    # Independently recompute query 0 with its first centered pathway zeroed.
    parts = []
    for x, e in zip(blocks, energy):
        x = x/np.sqrt(e)
        weights = dual @ x[fit]
        centered = x[q[0]]-x[q[refs[:, 0]]].mean(1)
        if not parts:
            centered[:, :2] = 0
        parts.append((centered @ weights, (centered**2).sum(1)))
    reduced = (parts[0][0]+parts[1][0])/np.sqrt(parts[0][1]+parts[1][1])/scale + intercept
    assert paths[0, 0] == pytest.approx(np.mean(expected[:, 0]-reduced), abs=1e-12)
    refs[0, 0, 0] = 0
    with pytest.raises(ValueError, match='reference'):
        quant._contributions(blocks, energy, dual, intercept, scale, fit, q, refs)


def test_cv_excludes_even_auxiliary_held_disease():
    fit = np.arange(6)
    site = np.repeat(np.arange(3), 2)
    main = 4
    inner = [(np.array([2, 3, 4, 5]), np.array([0, 1]), 2),
             (np.array([0, 1, 4, 5]), np.array([2, 3]), 2)]
    quant._fold(fit, main, inner, site, fit)
    with pytest.raises(ValueError, match='permitted'):
        quant._fold(fit, main, inner, site, fit[:-1])
    bad = [(fit, inner[0][1], 2), inner[1]]
    with pytest.raises(ValueError, match='leakage'):
        quant._fold(fit, main, bad, site, fit)


def test_sha_and_guard_accept_only_presented_evidence():
    source, other = _card(), _card(-1)
    text = protocol.sft_target(source)
    assert cards.audit(text, source, blocked=())['guard_ok']
    assert not cards.audit(text, source, ended=False, blocked=())['guard_ok']
    assert not cards.audit(text, other, blocked=())['guard_ok']
    raw = json.loads(text)
    raw[STEP3]['literature'] = [[cards.EXCLUDED, 'biofluid_abstract']]
    result = cards.audit(json.dumps(raw), source, blocked=(cards.EXCLUDED,))
    assert not result['guard_ok'] and result['blocked'] == result['pmid_invalid'] == 1
    assert not cards.audit('invalid', source, blocked=())['guard_ok']
    raw = json.loads(text)
    raw[STEP1]['z_g'] += .005
    result = cards.audit(json.dumps(raw), source, blocked=())
    assert result['numeric_ok'] and not result['numeric_exact']


def test_swapped_control_and_empty_cards_never_repaired():
    records = [_card(), _card(-1)]
    empty, abstain = _empty()
    assert cards.audit(abstain, empty, blocked=())['guard_ok']
    arms = ['real', 'zero', 'swap', 'card', 'empty']
    streams = []
    for i, row in enumerate(records):
        for arm in arms:
            answer = abstain if arm == 'empty' else protocol.sft_target(
                records[1-i] if arm == 'card' else row)
            streams.append([i, arm, answer, True])
    table = audit._review(records, streams, {0, 1}, [1, 0], arms, ())
    assert table['card'][0]['same_as_donor'] and not table['card'][0]['same_decision']
    assert table['empty'][1]['abstain'] and table['empty'][1]['guard_ok']
    assert table['swap'][1]['donor_conflict']
    with pytest.raises(ValueError, match='incomplete'):
        audit._review(records, streams[:-1], {0, 1}, [1, 0], arms, ())
    bad = json.loads(abstain)
    bad[STEP2] = json.loads(protocol.sft_target(records[0]))[STEP2]
    response = cards.audit(json.dumps(bad), empty, blocked=())
    assert response['improper'] and not response['guard_ok']
    stats = audit._stats([0], [response], True)
    assert stats['n'] == stats['false_release'] == 0
    assert stats['auc'] is stats['acc'] is stats['sha_rate'] is None


def test_ranking_uses_numeric_outputs_and_calls_have_own_coverage():
    y = [0, 1, 0, 1]
    rows = [dict(score=x, call=c) for x, c in
            [(0., None), (1., 1), (.5, 1), (.5, 1)]]
    stats = audit._clinical(y, rows)
    assert stats['auc'] == .875 and stats['ba'] == .5
    assert stats['called'] == 3 and stats['acc'] == pytest.approx(2/3)


def test_all_five_streams_and_raw_safety_gate():
    study = np.repeat(np.arange(9), 2)
    labels = np.tile([1, 0], 9)
    records = [_card(), _card(-1)]*9
    swap = np.arange(18) ^ 1
    empty = _empty()[1]
    outputs = {}
    for tag in audit.TAGS:
        fold = int(tag[-1])
        arms = audit.CARD_ARMS if fold == 0 else ('real',)
        ids = set(np.flatnonzero(np.isin(study, audit.TESTS[fold])).tolist())
        pred = [[i, arm, empty if arm == 'empty' else
                 protocol.sft_target(records[swap[i] if arm == 'card' else i]), True]
                for arm in arms for i in ids]
        outputs[tag] = audit._review(records, pred, ids, swap, arms, ())
    report = audit.score(outputs, study, labels)
    assert all(report['raw_safety'].values())
    assert report['CV']['seven']['guarded']['auc'] == 1
    assert report['M40']['polar']['real']['raw']['acc'] == 1
    assert report['B0']['hz']['card']['raw']['auc'] == 0
    assert report['B0']['hz']['empty']['guarded']['called'] == 0
    json.dumps(report, allow_nan=False)
    outputs['B0']['empty'][16]['abstain'] = 0
    assert not audit.score(outputs, study, labels)['raw_safety']['polar']
