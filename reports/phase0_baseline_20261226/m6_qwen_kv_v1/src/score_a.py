"""CPU-only Track A scoring. Input and output remain private.

One margin is log P(elevated) minus log P(baseline) at the first token.
AUC counts ties as half a win. ACC uses the generated class independently
of the trailing IDs. Missing classes count as errors. Top-3 set recall uses
all queries and assigns zero to invalid or incomplete triples. All paired
intervals condition on the fitted models and fixed donor assignment.
"""
from pathlib import Path
import os
import re

import numpy as np
from threadpoolctl import threadpool_limits

from . import base as b, inputs as inp

MANIFEST = '9f4db1afc4ba746c6dc4fb61f09ec03ee28020f715656bea9c3c5c36969a9d24'
RIDGE = dict(seven='24397ffcfa29074f022df195ad9954f8e57e63a4b7ff6fb8b95927583d018aa2',
             spain='92a80e4d9ff0ee8a7b2c7a2be07c635867981f9cf8ceb0e43428cf7751068885')
ARMS = ('real', 'zero', 'swap', 'epoch0')
FOLDS = {'A1': 'lung', 'A2': 'pancreas', 'A3': 'kidney', 'A0': 'all'}
SEVEN = inp.seven.STUDIES[:7]
PANELS = ('seven', 'macro', 'hz_cv', 'hz_all', 'polar')
CLASS = re.compile(r'^ ?(elevated|baseline)(?=\s|$)')
EXACT = re.compile(r' (elevated|baseline)' + r' (hsa[0-9]{5})' * 3)
N_BOOT = 5000


def ridge():
    """Published 10-reference pure T2 LODO results. Not a paired CV test."""
    root = inp.BASE / 'fm2_audit_t235/private/stage2/T2_full'
    old = {k: inp.read(root / k / 'result.json', v) for k, v in RIDGE.items()}
    r = {k: old['seven'][k]['10']['fm'] for k in (*SEVEN, 'seven', 'macro')}
    r['hz_all'] = r['hz_cv'] = old['seven']['hz']['10']['fm']
    r['polar'] = old['spain']['polar']['10']['fm']
    for key, value in (('seven', .7197), ('hz_cv', .8009), ('polar', .7408)):
        b.check(round(r[key]['auc'][0], 4) == value, 'unexpected frozen T2 reference')
    return r


def index_predictions(rows, test):
    """Reject non-test rows, duplicate arms, incomplete runs or nonfinite margins."""
    wanted = {(int(i), arm) for i in test for arm in ARMS}
    seen = {}
    for item in rows:
        b.check(isinstance(item, list) and len(item) == 5, 'prediction shape')
        i, arm, text, ended, score = item
        b.check(type(i) is int and type(arm) is str and (i, arm) in wanted
                and (i, arm) not in seen, 'duplicate or off-fold prediction')
        b.check(type(text) is str and type(ended) is bool
                and type(score) in (float, int) and np.isfinite(score), 'prediction fields')
        seen[i, arm] = text, ended, float(score)
    b.check(seen.keys() == wanted, 'incomplete predictions')
    return seen


def parse(text, ended, vocabulary):
    """Strict format includes the leading space and exactly three distinct IDs."""
    first = CLASS.match(text)
    label = int(first[1] == 'elevated') if first else -1
    match = EXACT.fullmatch(text)
    terms = match.groups()[1:] if match else ()
    good = bool(ended and len(set(terms)) == 3 and set(terms) <= vocabulary)
    return label, terms if good else ()


def overlap(a, b):
    return np.array([len(set(u).intersection(v)) / 3 for u, v in zip(a, b, strict=True)])


def study_draws(y, truth, donor, rows, vocabulary, study, draws=N_BOOT):
    """Per-study metrics. Donor indices refer to positions within this study."""
    y, donor = np.asarray(y), np.asarray(donor)
    n = len(y)
    b.check(y.shape == (n,) and set(y) == {0, 1} and len(truth) == n, 'binary study')
    b.check(donor.shape == (n,) and donor.dtype.kind in 'iu'
            and np.array_equal(np.sort(donor), np.arange(n))
            and (donor != np.arange(n)).all(), 'unmatched donor')
    b.check(all(len(z) == len(set(z)) == 3 and set(z) <= vocabulary for z in truth),
            'teacher targets')
    b.check(set(rows) == set(ARMS) and all(len(r) == n for r in rows.values()), 'arm layout')
    pos = y.astype(bool)
    u, v = inp.seven.draws(pos, study, n=draws)
    w = np.empty((draws + 1, n))
    w[:, pos], w[:, ~pos] = u * pos.mean(), v * (~pos).mean()
    scores, labels, results = {}, {}, {}
    for arm in ARMS:
        texts, ends, margins = zip(*rows[arm])
        parsed = [parse(t, e, vocabulary) for t, e in zip(texts, ends)]
        terms = [z[1] for z in parsed]
        lab = labels[arm] = np.array([z[0] for z in parsed])
        x = scores[arm] = np.asarray(margins, dtype=np.float64)
        b.check(np.isfinite(x).all(), 'nonfinite margin')
        p, q = x[pos, None], x[None, ~pos]
        wins = (p > q) + .5 * (p == q)
        hit = lab == y
        top = overlap(terms, truth)
        syntax = [EXACT.fullmatch(t) for t in texts]
        literal = [m.groups()[1:] if m else () for m in syntax]
        result = {
            'auc': ((u @ wins) * v).sum(1),
            'acc': w @ hit,
            'ba': .5 * (u @ hit[pos] + v @ hit[~pos]),
            'positive': w @ (lab == 1),
            'class_parsed': w @ (lab >= 0),
            'ended': w @ np.asarray(ends),
            'syntax': w @ np.array([bool(m and e) for m, e in zip(syntax, ends)]),
            'unknown_id': w @ np.array([bool(set(ids) - vocabulary) for ids in literal]),
            'duplicate_id': w @ np.array([len(ids) != len(set(ids)) for ids in literal]),
            'format': w @ np.array([len(z) == 3 for z in terms]),
            'top3': w @ top,
            'top3_exact': w @ (top == 1),
            'logp_acc': w @ ((x >= 0) == y),
            'ties': w @ (x == 0),
        }
        if arm == 'swap':
            target = [truth[d] for d in donor]
            donor_top = overlap(terms, target)
            gap = np.abs(x - scores['real'][donor])
            own = np.abs(x - scores['real'])
            result.update(
                donor_top3=w @ donor_top, donor_top3_gain=w @ (donor_top - top),
                donor_top3_closer=w @ (donor_top > top),
                donor_top3_tied=w @ (donor_top == top),
                donor_acc=w @ (lab == y[donor]),
                donor_acc_gain=w @ ((lab == y[donor]).astype(float) - hit),
                donor_class_agreement=w @ ((lab == labels['real'][donor]) & (lab >= 0)),
                donor_same_truth=w @ (y == y[donor]),
                donor_teacher_overlap=w @ overlap(truth, target),
                donor_margin_mae=w @ gap, own_margin_mae=w @ own,
                donor_margin_closer=w @ (gap < own), donor_margin_tied=w @ (gap == own))
        results[arm] = result
    z = scores['zero']
    zero = dict(distinct_margins=len(np.unique(z)), spread=float(np.ptp(z)),
                distinct_texts=len({r[0] for r in rows['zero']}),
                distinct_classes=len(np.unique(labels['zero'])))
    return results, zero


def aggregate(items, weights):
    """Average study-specific performance, never pool scores across hospitals."""
    return {a: {k: np.average([r[a][k] for r in items], axis=0, weights=weights)
                for k in items[0][a]} for a in ARMS}


def ci(v):
    return [float(v[0]), *np.quantile(v[1:], [.025, .975]).tolist()]


def summary(values, n):
    out = {a: {k: ci(s) for k, s in v.items()} for a, v in values.items()}
    for other in ARMS[1:]:
        out['real-' + other] = {k: ci(s - values[other][k]) for k, s in values['real'].items()}
    out['n'] = int(n)
    return out


def verdict(row):
    # Only zero and swapped require positive paired lower bounds in the plan.
    gates = {'zero': row['real-zero']['auc'][1] > 0,
             'swap': row['real-swap']['auc'][1] > 0,
             'epoch0': row['real-epoch0']['auc'][0] > 0}
    return dict(**gates, passed=all(gates.values()))


def decisions(panels):
    tested = {k: verdict(panels[k]) for k in PANELS}

    def passed(k):
        return tested[k]['passed']

    return dict(panels=tested, cv_pass=passed('seven') and passed('hz_cv'),
                unified_pass=passed('seven') and passed('hz_all'),
                strict_pass=all(passed(k) for k in ('seven', 'hz_cv', 'hz_all')))


def score(folds, meta, y, vocabulary, draws=N_BOOT):
    """CV Hangzhou and unified Hangzhou are distinct evaluations, not pooled."""
    studies, swap = meta['study'], meta['swap']
    b.check(np.array_equal(studies[swap], studies), 'cross-study swap')
    counts, estimates, zero = {}, {}, {}
    for key, (held, top, predicted) in folds.items():
        for s in inp.FOLDS[FOLDS[key]]:
            panel = (SEVEN[s] if s < 7 else 'polar' if s == 8 else
                     'hz_all' if key == 'A0' else 'hz_cv')
            ix = np.flatnonzero(studies == s)
            b.check(panel not in estimates and np.isin(ix, held).all(), 'bad panel roster')
            b.check(len(set(meta['medium'][ix])) == len(set(meta['polarity'][ix])) == 1,
                    'nonconstant metadata within study')
            donor = np.searchsorted(ix, swap[ix])
            b.check(np.array_equal(ix[donor], swap[ix]), 'donor rows')
            rows = {a: [predicted[i, a] for i in ix] for a in ARMS}
            counts[panel] = len(ix)
            estimates[panel], zero[panel] = study_draws(
                y[ix], top[ix], donor, rows, vocabulary, s, draws)
    b.check(set(estimates) == set(SEVEN) | {'hz_all', 'hz_cv', 'polar'}, 'study coverage')
    for panel in ('seven', 'macro'):
        counts[panel] = sum(counts[k] for k in SEVEN)
        weights = [counts[k] if panel == 'seven' else 1 for k in SEVEN]
        estimates[panel] = aggregate([estimates[k] for k in SEVEN], weights)
    panels = {k: summary(v, counts[k]) for k, v in estimates.items()}
    return dict(panels=panels, decision=decisions(panels), zero=zero, paired_draws=draws)


def run(pins=None):
    """Verify all four prediction files before loading the assessment labels."""
    b.check(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU only')
    os.umask(0o077)
    code = b.sha(Path(__file__))
    outputs = {name: b.GPU / name / 'predictions.json' for name in FOLDS}
    receipts = {k: path.with_name('sealed.json') for k, path in outputs.items()}
    seals = {k: b.sha(path) for k, path in receipts.items()}
    records = {k: inp.read(path, seals[k]) for k, path in receipts.items()}
    digests = {k: r['predictions'] for k, r in records.items()}
    b.check(pins is None or pins == digests, 'prediction receipts')
    manifest = inp.read(b.INPUT / 'manifest.json', MANIFEST)
    b.check(manifest['n'] == 874 and manifest['panel'] == 0 and manifest['refs'] == 10
            and manifest['pins']['export'] == inp.EXPORT and manifest['pins']['epoch'] == 38,
            'unexpected pilot input')

    def locked(name):
        return b.require(b.INPUT / name, manifest['files'][name])

    schema = inp.read(b.ROOT.parents[2] / 'assets/schema.json', manifest['pins']['schema'])
    vocabulary = set(schema['pathways'])
    b.check(len(vocabulary) == 256, 'vocabulary')
    with np.load(locked('meta.npz'), allow_pickle=False) as f:
        meta = {k: f[k] for k in ('study', 'medium', 'polarity', 'swap')}
    b.check(np.array_equal(np.bincount(meta['study']), (*inp.seven.COUNTS, 80)), 'study sizes')
    folds = {}
    for key, name in FOLDS.items():
        train, test = inp.fold(name, meta['study'])
        config = inp.read(b.GPU / key / 'plan.json', records[key]['lock'])
        b.check(config['tag'] == key and config['inputs'] == MANIFEST and config['cards'] is None
                and config['classes'] == [31289, 25869] and records[key]['n'] == len(test) * 4,
                'Track A protocol')
        b.require(b.GPU / key / 'state.pt', records[key]['weights'])
        with np.load(locked(name + '.npz'), allow_pickle=False) as z:
            b.check(np.array_equal(train, z['train']) and np.array_equal(test, z['test']),
                    'fold isolation')
            top = z['top3']
        predictions = index_predictions(inp.read(outputs[key], digests[key]), test)
        folds[key] = test, top, predictions
    labels = np.load(locked('labels.npy'), allow_pickle=False)
    with threadpool_limits(limits=1):
        result = score(folds, meta, labels, vocabulary)
    for panel, reference in ridge().items():
        result['panels'][panel]['ridge'] = reference
    for k, path in outputs.items():
        b.require(path, digests[k])
        b.require(receipts[k], seals[k])
    b.require(Path(__file__), code)
    dest = b.LOCAL / 'score_a'
    dest.mkdir(mode=0o700, exist_ok=True)
    digest = b.store(dest / 'result.json', result)
    receipt = b.store(dest / 'receipt.json', dict(predictions=digests, seals=seals, result=digest, script=code,
                                                 inputs=MANIFEST, ridge=RIDGE))
    print('Track A aggregate', digest, 'receipt', receipt)
    return result


if __name__ == '__main__':
    run()
