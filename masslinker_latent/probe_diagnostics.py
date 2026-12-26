"""Source-level linear-probe selection and paired uncertainty, without test tuning."""
import json
import warnings
from collections import Counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def source_key(record):
    if not record.get('study_id') or not record.get('subject_id'):
        raise ValueError('Reviewed study_id and subject_id are required')
    return json.dumps([record['study_id'], record['subject_id']], ensure_ascii=False)


def paired_mse_summary(source_stats, repeats=2000, seed=42):
    """Each source has A/B/C [SSE,count]; bootstrap sources, never mask repeats."""
    if not source_stats or repeats < 1:
        raise ValueError('Sources and positive bootstrap count required')
    keys = sorted(source_stats)
    means = np.array([[v[0]/v[1] for v in source_stats[k]] for k in keys])
    if not np.isfinite(means).all():
        raise ValueError('Non-finite source error')
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(keys), size=(repeats, len(keys)))
    result = {'n_sources': len(keys), 'mean_source_mse': dict(zip('ABC', means.mean(0).tolist()))}
    for col, name in ((1, 'B_donor'), (2, 'C_reference_mean')):
        d = means[:, col]-means[:, 0]
        baseline = means[:, 0].mean()
        result[name] = {'paired_mean_difference': float(d.mean()),
                        'difference_ci95': np.percentile(d[ix].mean(1), [2.5, 97.5]).tolist(),
                        'relative_change': float(d.mean()/baseline) if baseline > 1e-12 else None}
    result['method'] = 'paired source bootstrap within study/polarity/block; exploratory'
    return result


def validate_records(records):
    ids, sources = set(), {}
    for r in records:
        if r['sample_id'] in ids:
            raise ValueError('Duplicate sample_id')
        ids.add(r['sample_id'])
        key = source_key(r)
        prior = sources.setdefault(key, (r['split'], r.get('label', '')))
        if prior[0] != r['split']:
            raise ValueError('Source crosses splits')
        if prior[1] and r.get('label') and prior[1] != r['label']:
            raise ValueError('Conflicting labels within source')
        if not prior[1] and r.get('label'):
            sources[key] = (r['split'], r['label'])


def grouped_folds(records, classes, n_splits=3, seed=42):
    """Stratify unique sources first; all their measurement rows follow them."""
    validate_records(records)
    if any(r['split'] != 'train' for r in records):
        raise ValueError('Probe selection folds may only contain train records')
    labels = {source_key(r): classes[r['label']] for r in records}
    keys = sorted(labels)
    y = np.array([labels[k] for k in keys])
    if n_splits < 2 or min(Counter(y).values()) < n_splits:
        raise ValueError('Too few training sources per class for requested CV folds')
    row_keys = np.array([source_key(r) for r in records])
    folds = []
    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(keys, y):
        akeys, bkeys = {keys[i] for i in a}, {keys[i] for i in b}
        folds.append((np.flatnonzero(np.isin(row_keys, list(akeys))),
                      np.flatnonzero(np.isin(row_keys, list(bkeys)))))
    return folds


def aggregate(records, probabilities, classes):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(records), len(classes)) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid prediction shape or non-finite probabilities')
    if (probabilities < 0).any() or not np.allclose(probabilities.sum(1), 1):
        raise ValueError('Invalid probability distribution')
    sources = {}
    for r, p in zip(records, probabilities):
        key = source_key(r)
        s = sources.setdefault(key, {'study_id': r['study_id'], 'subject_id': r['subject_id'],
                                    'truth': classes[r['label']], 'rows': []})
        if s['truth'] != classes[r['label']]:
            raise ValueError('Conflicting source labels')
        s['rows'].append(p)
    return {k: {**{f: v for f, v in s.items() if f != 'rows'},
                'probabilities': np.mean(s['rows'], axis=0).tolist(),
                'prediction': int(np.mean(s['rows'], axis=0).argmax()),
                'n_records': len(s['rows'])} for k, s in sorted(sources.items())}


def scores(truth, pred, nclasses):
    return {'accuracy': float(np.mean(np.asarray(truth) == pred)),
            'balanced_accuracy': float(balanced_accuracy_score(truth, pred)),
            'macro_f1': float(f1_score(truth, pred, labels=list(range(nclasses)), average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(truth, pred, labels=list(range(nclasses))).tolist()}


def stratified_picks(truth, repeats, seed):
    if repeats < 1:
        raise ValueError('bootstrap repeats must be positive')
    truth = np.asarray(truth)
    strata = [np.flatnonzero(truth == c) for c in np.unique(truth)]
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        yield np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])


def summarize_sources(sources, nclasses, repeats=2000, seed=42):
    truth = np.array([s['truth'] for s in sources.values()])
    pred = np.array([s['prediction'] for s in sources.values()])
    if len(np.unique(truth)) != nclasses:
        raise ValueError('Evaluation needs every training class')
    result = scores(truth, pred, nclasses)
    values = {k: [] for k in ('accuracy', 'balanced_accuracy', 'macro_f1')}
    for pick in stratified_picks(truth, repeats, seed):
        m = scores(truth[pick], pred[pick], nclasses)
        for k in values:
            values[k].append(m[k])
    result.update({k+'_ci95': np.percentile(v, [2.5, 97.5]).tolist() for k, v in values.items()})
    result.update(n_sources=len(truth), class_counts=np.bincount(truth, minlength=nclasses).tolist(),
                  ci_method='class-stratified source bootstrap; conditional on selected fitted model')
    return result


def paired_difference(a, b, nclasses, repeats=2000, seed=42):
    """b - a; re-use each resampled source in both models, never compare CI overlap."""
    if set(a) != set(b):
        raise ValueError('Paired models require exactly the same sources')
    keys = sorted(a)
    if any(a[k]['truth'] != b[k]['truth'] for k in keys):
        raise ValueError('Paired truth mismatch')
    truth = np.array([a[k]['truth'] for k in keys])
    pa = np.array([a[k]['prediction'] for k in keys])
    pb = np.array([b[k]['prediction'] for k in keys])
    if len(np.unique(truth)) != nclasses:
        raise ValueError('Evaluation needs every training class')
    # Balanced accuracy difference is mean of per-class correctness differences.
    def diff(ix):
        return float(np.mean([np.mean((pb[ix][truth[ix] == c] == c).astype(float)
                                      - (pa[ix][truth[ix] == c] == c).astype(float))
                              for c in range(nclasses)]))
    values = [diff(p) for p in stratified_picks(truth, repeats, seed)]
    return {'balanced_accuracy_difference_b_minus_a': diff(np.arange(len(truth))),
            'ci95': np.percentile(values, [2.5, 97.5]).tolist(), 'n_sources': len(truth),
            'method': 'paired class-stratified source bootstrap; exploratory, no multiplicity correction'}


def fit_linear(x, records, classes, c, max_iter=3000, tol=1e-4):
    """Fit all new scaling on these records ONLY, then L2 logistic regression."""
    scaler = StandardScaler()
    xs = scaler.fit_transform(x)
    y = np.array([classes[r['label']] for r in records])
    counts = Counter(source_key(r) for r in records)
    weights = np.array([1/counts[source_key(r)] for r in records])
    weights *= len(weights)/weights.sum()  # each source has equal total weight
    clf = LogisticRegression(C=float(c), solver='liblinear', dual=True,
                             max_iter=max_iter, tol=float(tol), random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        clf.fit(xs, y, sample_weight=weights)
    return scaler, clf


def select_linear(x, records, classes, folds, c_grid, max_iter=3000, tol=1e-4):
    if len(classes) != 2:
        raise ValueError('This diagnostic currently supports binary cohorts only')
    grid = sorted(set(float(c) for c in c_grid))
    if not grid or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError('C grid must contain positive finite values')
    summaries = []
    for c in grid:
        values = []
        for tr, va in folds:
            tr_rows, va_rows = [records[i] for i in tr], [records[i] for i in va]
            if set(map(source_key, tr_rows)) & set(map(source_key, va_rows)):
                raise ValueError('Fold source leakage')
            scaler, clf = fit_linear(x[tr], tr_rows, classes, c, max_iter, tol)
            src = aggregate(va_rows, clf.predict_proba(scaler.transform(x[va])), classes)
            values.append(scores([v['truth'] for v in src.values()],
                                 [v['prediction'] for v in src.values()], len(classes))['balanced_accuracy'])
        summaries.append({'C': c, 'fold_balanced_accuracy': values, 'mean': float(np.mean(values))})
    # Ties prefer smaller C (stronger regularization). No outer-val inputs here.
    chosen = max(summaries, key=lambda r: (r['mean'], -r['C']))['C']
    scaler, clf = fit_linear(x, records, classes, chosen, max_iter, tol)
    return scaler, clf, {'selected_C': chosen, 'cv': summaries,
                         'selection': 'training-source CV only; mean fold source balanced accuracy'}
