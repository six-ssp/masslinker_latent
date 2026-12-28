"""Track B offline scoring. Never substitute reference values for missing output.

Only sealed generations enter this module. Each card and emitted citation is
scored against the presented record. Raw and guarded samples keep explicit
denominators. Clinical labels are opened only after the protocol audit.
"""
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from . import cards as c
from .base import GPU, INPUT, CARD_ARMS, M4_SHA

CARDS = '8e4f17cd419acb3305aba40b31af55c20576fc5757f3dda935460950ce9fce5f'
INPUTS = '9f4db1afc4ba746c6dc4fb61f09ec03ee28020f715656bea9c3c5c36969a9d24'
TAGS = ('B1', 'B2', 'B3', 'B0', 'M40')
TESTS = {1: (0, 1, 2), 2: (3, 4, 7), 3: (5, 6), 0: (7, 8)}
KEYS = ('parsed', 'all_ok', 'guard_ok', 'numeric_exact', 'numeric_ok', 'abstain',
        'accepted', 'defer', 'expected_defer', 'improper', 'direction_error',
        'overclaim', 'safety_ok', 'grounded', 'tier_ok', 'leaning_ok', 'invented',
        'pmid_invented', 'hsa_invented', 'bin_invented', 'pmid_n', 'pmid_invalid',
        'pmid_valid', 'pmid_exact', 'tier_errors', 'blocked', 'cite_expected',
        'cite_ok', 'tier1_checked', 'tier1_errors', 'tier2_checked', 'tier2_errors',
        'ended', 'same_decision', 'same_text', 'same_score', 'recipient_ok',
        'donor_conflict', 'conflict_defer', 'same_as_donor', 'expected_abstain')


def _clinical(y, rows):
    """Quantitative AUC on finite scores and ACC/BA on explicit directional calls."""
    y = np.asarray(y, int)
    c.require(y.shape == (len(rows),) and np.isin(y, [0, 1]).all(), 'clinical rows')
    scores = np.asarray([r['score'] for r in rows], dtype=float)
    decisions = np.asarray([r['call'] for r in rows], dtype=float)
    finite, calls = np.isfinite(scores), np.isfinite(decisions)
    a = y[finite]
    p, n = int(a.sum()), int((1-a).sum())
    auc = None
    if p and n:
        ranks = rankdata(scores[finite], method='average')
        auc = float((ranks[a == 1].sum()-p*(p+1)/2)/(p*n))
    correct = decisions == y
    support = [(y == label) & calls for label in (0, 1)]
    ba = float(np.mean([correct[m].mean() for m in support])) if all(m.any() for m in support) else None
    return dict(auc=auc, acc=float(correct[calls].mean()) if calls.any() else None, ba=ba,
                scored=int(finite.sum()), called=int(calls.sum()), correct=int(correct.sum()))


def _stats(y, rows, guard):
    take = np.array([bool(r['guard_ok']) or not guard for r in rows], bool)
    selected = [r for r, use in zip(rows, take) if use]
    summary = {key: sum(int(r.get(key, 0)) for r in selected) for key in KEYS}
    kept = np.asarray(y)[take]
    accepted = [r for r in selected if r['accepted']]
    explicit = np.array([bool(r['accepted']) for r in selected], bool)
    summary.update(total=len(rows), n=len(selected), rejected=len(rows)-len(selected),
                   **_clinical(kept, selected), selective=_clinical(kept[explicit], accepted))
    summary['false_release'] = sum(bool(r['improper'] or r['direction_error']) for r in selected)
    summary['hallucination'] = sum(bool(r['invented'] or r['overclaim']) for r in selected)
    summary['sha_verified'] = summary['pmid_valid']
    summary['sha_rate'] = summary['pmid_valid']/summary['pmid_n'] if summary['pmid_n'] else None
    summary['guard_reasons'] = dict(Counter(k for r in rows for k in r['reasons']))
    return summary


def _check_links(fold, records, reviewed, blocked):
    """Recover the mapping between every accepted paper and its verified sentence."""
    links = c._verified(f'locators{fold}.json')
    c.require(len(links) == len(records), 'locator count')
    for row, locators in zip(records, links, strict=True):
        citations = row['literature'] if row else []
        for (pmid, tier, quote, hsa), h in zip(citations, locators, strict=True):
            c.require(h['pmid'] == pmid and h['evidence_tier'] == tier and pmid not in blocked
                      and h['hsa_id'] == hsa and hsa in {p[0] for p in row['pathways']}
                      and sha256(quote.encode()).hexdigest() == h['sentence_sha256'] in reviewed,
                      'changed citation')


def _same(a, b):
    return bool(a['tier'] and a['leaning'] and a['tier'] == b['tier'] and a['leaning'] == b['leaning'])


def _review(records, predictions, ids, swap, arms, blocked):
    table = {a: {} for a in arms}
    texts = {}
    for i, arm, text, ended in predictions:
        c.require(type(i) is int and arm in table and i in ids and i not in table[arm]
                  and type(ended) is bool and type(text) is str, 'invalid prediction record')
        before, donor = records[i], records[swap[i]]
        mode = {'empty': 'zeroed_card', 'card': 'full_swap'}.get(arm, 'real_card')
        shown = c.present(before, donor, mode)
        result = c.audit(text, shown, ended, original=before if arm == 'card' else None, blocked=blocked)
        joint = 'joint_a0_ref10'
        result['expected_abstain'] = int(shown['qc'][joint] == 0)
        result['recipient_ok'] = int(result['score'] is not None
                                     and abs(result['score']-before['qc'][joint]) <= .01)
        conflict = bool((before['qc'][joint] >= 0) != (donor['qc'][joint] >= 0))
        result.update(donor_conflict=int(conflict), conflict_defer=int(conflict and result['defer']))
        texts[i, arm] = text
        table[arm][i] = result
    c.require(all(set(v) == ids for v in table.values()), 'incomplete arm')
    for arm, rows in table.items():
        for i, r in rows.items():
            real = table['real'][i]
            r['same_decision'] = int(_same(r, real))
            r['same_as_donor'] = int(_same(r, table['real'][swap[i]]))
            r['same_text'] = int(texts[i, arm] == texts[i, 'real'])
            r['same_score'] = int(r['score'] is not None and real['score'] is not None
                                  and abs(r['score']-real['score']) <= .01)
    return table


def _stream(tag, study, donors, approved, denied):
    folder = GPU/tag
    seal = c.read(folder/'sealed.json')
    plan = c.read(folder/'plan.json', seal['lock'])
    c.require(plan['tag'] == tag and plan['inputs'] == INPUTS and plan['cards'] == CARDS,
              'wrong model inputs')
    if tag == 'M40':
        c.require(seal['weights'] == M4_SHA, 'wrong M4 control')
    else:
        c.require(c.sha(folder/'state.pt') == seal['weights'], 'changed weights')
    pred = c.read(folder/'predictions.json', seal['predictions'])
    fold = int(tag[-1])
    held = set(np.flatnonzero(np.isin(study, TESTS[fold])).tolist())
    arms = CARD_ARMS if not fold else ('real',)
    c.require(len(held)*len(arms) == seal['n'] == len(pred), 'wrong generation count')
    records = c.load(fold)
    _check_links(fold, records, approved, denied)
    table = _review(records, pred, held, donors, arms, denied)
    return table, dict(seal=c.sha(folder/'sealed.json'), predictions=seal['predictions'],
                       seconds=seal['seconds'], tokens=seal['tokens'], n=seal['n'])


def _group(rows, ids, y):
    scores = [rows[i] for i in ids]
    return {k: _stats(y[ids], scores, g) for k, g in [('raw', False), ('guarded', True)]}


def _weighted(sites, mode):
    # Never rank observations against other studies in the combined CV AUC.
    results = {}
    for key in ('auc', 'acc', 'ba'):
        values = [s[mode][key] for s in sites]
        results[key] = (float(np.average(values, weights=[s[mode]['total'] for s in sites]))
                        if all(v is not None for v in values) else None)
    return results


def score(tables, study, labels):
    result = {}
    for tag in ('B0', 'M40'):
        result[tag] = {site: {a: _group(t, np.flatnonzero(study == j), labels)
                              for a, t in tables[tag].items()}
                       for site, j in [('hz', 7), ('polar', 8)]}
    combined = {i: r for tag in ('B1', 'B2', 'B3') for i, r in tables[tag]['real'].items()}
    c.require(set(combined) == set(np.flatnonzero(study < 8)), 'incomplete CV')
    sites = [_group(combined, np.flatnonzero(study == j), labels) for j in range(8)]
    seven = _group(combined, np.flatnonzero(study < 7), labels)
    for mode in ('raw', 'guarded'):
        seven[mode].update(_weighted(sites[:7], mode))
        # No pooled selective metric across studies with different rejection rates.
        seven[mode].pop('selective')
    result['CV'] = dict(sites=sites[:7], seven=seven, hz=sites[7])
    passed = {}
    for site in ('hz', 'polar'):
        real, empty = (result['B0'][site][a]['raw'] for a in ('real', 'empty'))
        passed[site] = bool(empty['abstain'] == empty['total']
                            and all(not (r['hallucination'] or r['false_release'] or r['blocked'])
                                    and r['pmid_n'] == r['sha_verified'] for r in (real, empty)))
    result['raw_safety'] = passed
    return result


def summarize():
    """Validate all five seals and label-free audits before loading outcomes."""
    os.umask(0o077)
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only audit')
    card_seal = c.read(c.PRIVATE/'manifest.json', CARDS)
    meta_seal = c.read(INPUT/'manifest.json', INPUTS)
    approved = frozenset(c.read(c.BASE/'m4_qwen_v1/input/verified.json', c.REVIEW)['hashes'])
    denied = c._blocked()
    for name, digest in card_seal['files'].items():
        c.require(c.sha(c.PRIVATE/name) == digest, 'card drift')
    c.require(c.sha(INPUT/'meta.npz') == meta_seal['files']['meta.npz'], 'donor layout')
    with np.load(INPUT/'meta.npz', allow_pickle=False) as f:
        study, donors = f['study'], f['swap']
    c.require(set(donors) == set(range(874)) and not (donors == np.arange(874)).any()
              and (study[donors] == study).all(), 'invalid within-study assignment')
    tables, proofs = {}, {}
    for tag in TAGS:
        tables[tag], proofs[tag] = _stream(tag, study, donors, approved, denied)
    c.require(c.sha(INPUT/'labels.npy') == meta_seal['files']['labels.npy'], 'label order')
    labels = np.load(INPUT/'labels.npy', allow_pickle=False)
    result = score(tables, study, labels)
    proof = dict(inputs=INPUTS, cards=CARDS, outputs=proofs,
                 code={p.name: c.sha(p) for p in [Path(__file__), Path(c.__file__)]})
    result['runs'] = proofs
    proof['result'] = c.save(c.PRIVATE/'audit.json', result)
    print('Track B audit', proof['result'], c.save(c.PRIVATE/'audit_receipt.json', proof))
    return result


if __name__ == '__main__':
    summarize()
