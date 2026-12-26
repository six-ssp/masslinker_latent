"""Source-level metrics for the locked PD transport diagnostic.

No fitting or threshold selection occurs in this module. The positive class is
Parkinson's disease and exact probability ties at 0.5 go to control, consistently
with the two-class argmax used by the existing probes.
"""
import hashlib
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from .probe_diagnostics import aggregate, scores, source_key, stratified_picks

CLASSES = {'control': 0, 'parkinson': 1}


def canonical_hash(x, valid):
    canonical = np.array(x, dtype='<f4', order='C', copy=True)
    canonical[canonical == 0] = 0
    h = hashlib.sha256(canonical.tobytes())
    h.update(np.asarray(valid, dtype=np.uint8).tobytes())
    return h.hexdigest()


def validate_cohort(rows, study, split, counts):
    ids, groups = set(), {}
    for r in rows:
        if r['sample_id'] in ids or r['study_id'] != study or r['split'] != split:
            raise ValueError('Duplicate acquisition or wrong cohort/split')
        ids.add(r['sample_id'])
        if r['label'] not in CLASSES or r['polarity'] not in {'positive', 'negative'}:
            raise ValueError('Reviewed binary label and polarity required')
        group = groups.setdefault(source_key(r), [])
        if group and group[0]['label'] != r['label']:
            raise ValueError('Conflicting source labels')
        group.append(r)
    if Counter(v[0]['label'] for v in groups.values()) != Counter(counts):
        raise ValueError('Source class counts differ from the locked protocol')
    if any(len(v) != 2 or {r['polarity'] for r in v} != {'positive', 'negative'} for v in groups.values()):
        raise ValueError('Each reviewed source requires exactly two paired polarities')
    return groups


def score_predictions(rows, probabilities, repeats=2000, seed=42):
    if set(probabilities) != {'raw_rbf', 'clean_window_pca'}:
        raise ValueError('Both locked methods must be reported')
    sources = {name: aggregate(rows, p, CLASSES) for name, p in probabilities.items()}
    keys = sorted(sources['raw_rbf'])
    if sorted(sources['clean_window_pca']) != keys:
        raise ValueError('Methods must cover identical sources')
    truth = np.array([sources['raw_rbf'][k]['truth'] for k in keys])
    if set(truth) != {0, 1}:
        raise ValueError('Both source classes required for AUROC')
    positive = {name: np.array([v[k]['probabilities'][1] for k in keys]) for name, v in sources.items()}

    def metrics(p, ix):
        pred = (p[ix] > .5).astype(int)
        y = truth[ix]
        return dict(balanced_accuracy=float(np.mean([np.mean(pred[y == c] == c) for c in (0, 1)])),
                    AUROC=float(roc_auc_score(y, p[ix])))

    full = np.arange(len(keys))
    result = {}
    for name, p in positive.items():
        result[name] = scores(truth, (p > .5).astype(int), 2)
        result[name].update(metrics(p, full))
    boot = {name: {k: [] for k in ('balanced_accuracy', 'AUROC')} for name in positive}
    for ix in stratified_picks(truth, repeats, seed):
        for name, p in positive.items():
            for key, value in metrics(p, ix).items():
                boot[name][key].append(value)
    paired = {}
    for key in ('balanced_accuracy', 'AUROC'):
        for name in positive:
            result[name][key+'_ci95'] = np.percentile(boot[name][key], [2.5, 97.5]).tolist()
        delta = np.array(boot['clean_window_pca'][key])-np.array(boot['raw_rbf'][key])
        paired[key] = dict(difference=result['clean_window_pca'][key]-result['raw_rbf'][key],
                           conditional_ci95=np.percentile(delta, [2.5, 97.5]).tolist())
    return dict(n_sources=len(keys), class_counts=np.bincount(truth, minlength=2).tolist(),
                metrics=result, window_pca_minus_raw=paired, sources=sources,
                uncertainty='Class-stratified source bootstrap, conditional on the fixed fitted models'), sources
