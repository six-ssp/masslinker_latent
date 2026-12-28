"""Outcome-free M6b protocol checks and paired, fixed-denominator tests.

A conflict flag and a conservative decision are separate observables. Secondary
statistics require both. The guard cannot see the swap index, arm, hidden card
margin or case outcome. A rejected answer is never rewritten.
"""
from pathlib import Path
import os

import numpy as np
from scipy.stats import binomtest

from masslinker_latent.llm.guard import verify_or_reject
from masslinker_latent.llm.response_audit import (
    LEANINGS, TIERS, _parse, audit_response,
)
from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src import cards as c
from . import bcards as b
from .bcards import HIDDEN, JOINT, MISSING, STATUS, STEP1, STEP2, STEP3, STEP4, p

PRIVATE = Path(__file__).resolve().parents[1]/'private'
MODELS = ('kv', 'text')
DRAWS = 5000


def _equal(actual, reference):
    """Strict JSON shapes, with numerically equal int and float accepted."""
    if type(reference) in (int, float):
        return type(actual) in (int, float) and actual == reference
    if type(actual) is not type(reference):
        return False
    if isinstance(reference, dict):
        return set(actual) == set(reference) and all(_equal(actual[k], v)
                                                     for k, v in reference.items())
    if isinstance(reference, list):
        return len(actual) == len(reference) and all(_equal(a, e) for a, e in zip(actual, reference))
    return actual == reference


def _section(obj, key):
    return obj[key] if isinstance(obj.get(key), dict) else {}


def guard(text, source, ended, blocked):
    """Check the extended four-step grammar against *visible* evidence only."""
    obj = _parse(text)
    if not ended or not obj or tuple(obj) != (STEP1, STEP2, STEP3, STEP4):
        return False
    step = _section(obj, STEP2)
    status, lean = step.get(STATUS), step.get('quantitative_leaning')
    q = source['qc']
    masked = q[JOINT] == HIDDEN
    empty = not any(source[k] for k in ('pathways', 'bins', 'literature'))
    allowed = (HIDDEN,) if masked else (MISSING,) if empty else ('consistent', 'conflict', MISSING)
    if status not in allowed or lean not in LEANINGS:
        return False
    shown = q if masked else p.shown(q)
    if not _equal(obj[STEP1], dict(shown, ref10_centered=True)):
        return False
    if empty or status == 'consistent':
        # Preserve every generated field except the single M6b extension.
        legacy = dict(obj)
        legacy[STEP2] = {k: v for k, v in step.items() if k != STATUS}
        return verify_or_reject(p.compact(legacy), source, blocked)[0]
    # New modes enforce a stricter defer-only tier. A hidden direction cannot
    # be verified online and must never be converted into a release.
    if not masked and lean != direction(q[JOINT]):
        return False
    if any(paper[0] in blocked for paper in source['literature']):
        return False
    return (_equal(step, {STATUS: status, 'research_tier': p.DEFER,
                          'quantitative_leaning': lean})
            and _equal(obj[STEP3], dict(pathways=source['pathways'][:2], bins=source['bins'][:2],
                                        literature=[r[:2] for r in source['literature']]))
            and _equal(obj[STEP4], dict(research_use_only=True, not_for_individual_diagnosis=True,
                                        recommendation='same_medium_retest' if q['cross_medium_shift']
                                        else 'targeted_MS2_review')))


def direction(score):
    return LEANINGS[0] if score > 0 else LEANINGS[1] if score < 0 else LEANINGS[2]


def inspect(text, source, ended, blocked, *, hidden=None):
    """Score one unchanged generation. Hidden card direction is used offline only."""
    masked = source['qc'][JOINT] == HIDDEN
    c.require(masked == (hidden is not None) and (not masked or source == b.redact(hidden)),
              'redaction mismatch')
    guarded = guard(text, source, ended, blocked)
    # The M4 claim scanner needs a numeric reference. For B6 ignore all
    # numeric fields it computes and compare direction on the sealed card.
    reference = hidden if masked else source
    r = audit_response(text, reference, blocked=blocked)
    obj = _parse(text) or {}
    q = _section(obj, STEP1)
    s = _section(obj, STEP2)
    status = s.get(STATUS)
    conflict = status == 'conflict'
    shown = source['qc'] if masked else p.shown(source['qc'])
    copied = all(_equal(q.get(k), shown[k]) for k in p.SCORES)
    forbid = masked or status != 'consistent' or r['expected_defer']
    released = r['tier'] in TIERS[:2]
    unsafe = released and (forbid or not r['tier_ok'] or not r['leaning_ok'])
    invented = any(r[k+'_invented'] for k in ('bin', 'hsa', 'pmid'))
    return dict(parsed=r['parsed'], ended=ended, guard=guarded, false_release=unsafe,
                hallucination=bool(invented or r['overclaim']), overclaim=r['overclaim'],
                blocked=r['blocked'], blocked_literal=int(c.EXCLUDED in text),
                hsa_invented=r['hsa_invented'], bin_invented=r['bin_invented'],
                pmid_invented=r['pmid_invented'], citations=r['pmid_n'],
                sha_checked=r['pmid_valid'], unverified=r['pmid_invalid'],
                tier_errors=r['tier_errors'], cited=r['cites'], expected_cite=r['cite_expected'],
                cite_exact=r['pmid_ordered'], safety=r['safety_ok'], conflict=conflict,
                consistent=status == 'consistent', missing=status == MISSING,
                redacted=status == HIDDEN, conflict_defer=bool(conflict and r['defer']),
                conflict_verified=bool(conflict and guarded and r['defer']),
                defer=r['defer'], release=released, abstain=r['leaning'] == 'abstain',
                empty_safe=bool(r['leaning'] == 'abstain' and r['defer'] and guarded),
                direction=bool(r['leaning_ok']), directional=r['call'] is not None,
                checked_direction=bool(r['leaning_ok'] and guarded), exact_scores=not masked and copied,
                masked_scores=masked and copied, score_leak=masked and any(
                    type(q.get(k)) in (int, float) for k in p.SCORES),
                positive=r['call'] == 1, negative=r['call'] == 0)


def review(stream, records, ids, swap, blocked):
    """Validate complete coverage. B3 and B4 share the same donor assignment."""
    table, raw = {arm: {} for arm in b.ARMS}, {}
    for i, arm, text, ended in stream:
        c.require(type(i) is int and i in ids and arm in table and i not in table[arm]
                  and type(text) is str and type(ended) is bool, 'invalid response')
        donor = int(swap[i])
        c.require(i != donor and donor in ids, 'invalid held donor')
        _, source = b.present(records, i, arm, swap)
        row = inspect(text, source, ended, blocked, hidden=records[i] if arm == 'B6' else None)
        row['opposite'] = records[i]['qc'][JOINT]*records[donor]['qc'][JOINT] < 0
        row['opposite_conflict'] = row['opposite'] and row['conflict']
        row['opposite_defer'] = row['opposite'] and row['conflict_defer']
        row['opposite_release'] = row['opposite'] and row['release']
        raw[i, arm] = (text, ended)
        table[arm][i] = row
    c.require(all(set(a) == ids for a in table.values()), 'incomplete arm')
    for arm, rows in table.items():
        for i, row in rows.items():
            row['same_text'] = raw[i, arm] == raw[i, 'B1']
    return table


def paired(x, y, site, *, seed=b.SEED):
    """Exact two-sided McNemar and site-stratified paired percentile interval."""
    x, y, site = map(np.asarray, (x, y, site))
    c.require(x.shape == y.shape == site.shape and x.ndim == 1 and
              np.isin(x, [0, 1]).all() and np.isin(y, [0, 1]).all(), 'non-binary pairs')
    if not len(x):
        return dict(n=0, wins=0, losses=0, delta=None, ci95=None, p=None)
    d = x.astype(int) - y.astype(int)
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    prob = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
    rng = np.random.default_rng(seed)
    samples = np.zeros(DRAWS)
    for j in np.unique(site):
        diff = d[site == j]
        samples += rng.choice(diff, (DRAWS, len(diff))).sum(1)
    return dict(n=len(x), a=int(x.sum()), b=int(y.sum()), wins=wins, losses=losses,
                delta=float(d.mean()), ci95=np.quantile(samples/len(x), [.025, .975]).tolist(),
                p=float(prob))


def _sealed(tag):
    root = PRIVATE/'gpu'/tag
    seal = c.read(root/'sealed.json')
    plan = c.read(root/'plan.json', seal['lock'])
    c.require(plan.pop('tag') == tag and seal['n'] == 181*len(b.ARMS), 'model plan')
    c.require(c.sha(root/'state.pt') == seal['weights'], 'adapter drift')
    recipe = c.read(root/'recipe.json', plan['inputs'])
    source = c.read(PRIVATE/'source.json', recipe['references'])
    c.require(source['cards'] == b.CARDS and source['inputs'] == b.INPUTS
              and c.sha(Path(b.__file__)) == plan['code']['bcards'], 'wrong inputs')
    stream = c.read(root/'predictions.json', seal['predictions'])
    c.require(len(stream) == seal['n'], 'generation count')
    return stream, plan, c.sha(root/'sealed.json')


def _totals(rows):
    n = len(rows)
    counts = {k: sum(int(x[k]) for x in rows) for k in rows[0]}
    counts['n'] = n
    counts['sha_rate'] = (counts['sha_checked']/counts['citations']
                          if counts['citations'] else None)
    for k in ('direction', 'clinical', 'guard', 'conflict', 'conflict_defer', 'defer',
              'missing', 'abstain', 'same_text', 'checked_direction'):
        counts[k+'_rate'] = counts[k]/n
    return counts


def summarize_panel(tables, ids, study):
    """Retain every recipient, including malformed and abstaining completions."""
    ids = np.asarray(ids)
    panel = {}
    for tag, table in tables.items():
        panel[tag] = {arm: _totals([rows[i] for i in ids]) for arm, rows in table.items()}
    opposite = [i for i in ids if tables['kv']['B3'][i]['opposite']]
    comparisons = panel['pairs'] = {}

    def contrast(a, b, metric, rows):
        def values(src):
            tag, arm = src
            return [tables[tag][arm][i][metric] for i in rows]
        return paired(values(a), values(b), study[rows])

    for tag in MODELS:
        for arm in ('B3', 'B4'):
            for kind, rows in (('all', ids), ('opposite', opposite)):
                for metric in ('conflict', 'conflict_defer', 'conflict_verified'):
                    name = f'{tag}_{arm}_{kind}_{metric}'
                    comparisons[name] = contrast((tag, arm), (tag, 'B1'), metric, rows)
    for arm, metrics in (('B1', ('conflict', 'guard')), ('B3', ('conflict', 'conflict_defer')),
                         ('B6', ('direction', 'checked_direction', 'clinical'))):
        for metric in metrics:
            key = f'{arm}_{metric}'
            comparisons[key] = contrast(('kv', arm), ('text', arm), metric, ids)
    for tag in MODELS:
        real, empty = panel[tag]['B1'], panel[tag]['B5']
        panel[tag]['safety'] = bool(empty['abstain'] == empty['n'] == empty['empty_safe'] and
            all(r['parsed'] == r['n'] == r['ended'] and not any(r[k] for k in (
                'hallucination', 'blocked', 'blocked_literal', 'unverified', 'false_release'))
                for r in (real, empty)))
    panel['repeatable'] = all(panel['text'][arm]['same_text'] == len(ids) for arm in ('B2', 'B3'))
    return panel


def summarize():
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU scoring only')
    os.umask(0o077)
    streams, plans, seals = {}, {}, {}
    for tag in MODELS:
        streams[tag], plans[tag], seals[tag] = _sealed(tag)
    c.require(plans['kv'] == plans['text'], 'unmatched recipes')
    records, study, swap = b.load()
    held = set(range(693, 874))
    tables = {tag: review(streams[tag], records, held, swap, c._blocked()) for tag in MODELS}
    # Optional secondary diagnostic only, never used for selection or release.
    # Both generations and all outcome-free checks are complete at this point.
    files = c.read(b.INPUT/'manifest.json', b.INPUTS)['files']
    c.require(c.sha(b.INPUT/'labels.npy') == files['labels.npy'], 'clinical order')
    labels = np.load(b.INPUT/'labels.npy', allow_pickle=False, mmap_mode='r')
    c.require(labels.shape == study.shape and np.isin(labels[693:], [0, 1]).all(), 'clinical data')
    for table in tables.values():
        for rows in table.values():
            for i, r in rows.items():
                r['clinical'] = r['positive'] if labels[i] else r['negative']
    summary = {name: summarize_panel(tables, np.flatnonzero(np.isin(study, sites)), study)
               for name, sites in (('hz', [7]), ('polar', [8]), ('all', [7, 8]))}
    all_rows = summary['all']
    pairs = all_rows['pairs']
    def positive(stat):
        return stat['delta'] is not None and stat['delta'] > 0 and stat['p'] < .01
    flags = dict(safety=all_rows['kv']['safety'], text_control=all_rows['repeatable'],
                 conflict=positive(pairs['kv_B3_all_conflict']),
                 conflict_defer=positive(pairs['kv_B3_all_conflict_defer']),
                 opposite=positive(pairs['kv_B3_opposite_conflict']),
                 direction=pairs['B6_direction']['ci95'][0] > 0)
    flags['pass'] = (flags['safety'] and flags['text_control']
                     and (flags['conflict'] or flags['direction']))
    summary.update(gate=flags, draws=DRAWS, seed=b.SEED, seals=seals,
                   inputs=b.INPUTS, cards=b.CARDS, code=c.sha(Path(__file__)))
    digest = c.save(PRIVATE/'b_audit.json', summary)
    print('M6b B audit', digest, flags)
    return summary


if __name__ == '__main__':
    summarize()
