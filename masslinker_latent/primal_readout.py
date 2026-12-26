"""Primal L2 logistic probes for correlated full-token latent features.

The loss, source weights, scaling and C selection match the existing linear
probe. Only liblinear's numerical solver changes from dual to primal.
"""
from collections import Counter
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .probe_diagnostics import aggregate, scores, source_key, validate_records


def fit_linear(x, records, classes, c, max_iter=10000, tol=1e-3):
    validate_records(records)
    x = np.asarray(x)
    if len(classes) != 2 or any(r['split'] != 'train' for r in records):
        raise ValueError('Primal probes require binary training records')
    if x.ndim != 2 or len(x) != len(records) or not np.isfinite(x).all():
        raise ValueError('Invalid probe features')
    if not np.isfinite(c) or c <= 0:
        raise ValueError('Positive finite C required')
    scaler = StandardScaler().fit(x)
    counts = Counter(source_key(r) for r in records)
    weights = np.array([1 / counts[source_key(r)] for r in records])
    weights *= len(weights) / weights.sum()
    clf = LogisticRegression(C=float(c), solver='liblinear', dual=False,
                             max_iter=max_iter, tol=tol, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        clf.fit(scaler.transform(x), [classes[r['label']] for r in records],
                sample_weight=weights)
    return scaler, clf


def select_linear(x, records, classes, folds, c_grid, max_iter=10000, tol=1e-3):
    validate_records(records)
    if any(r['split'] != 'train' for r in records):
        raise ValueError('Selection may only contain training records')
    grid = sorted(set(float(c) for c in c_grid))
    if not grid or any(not np.isfinite(c) or c <= 0 for c in grid):
        raise ValueError('C grid must contain positive finite values')
    summaries = []
    for c in grid:
        values = []
        for tr, va in folds:
            train_rows, val_rows = [records[i] for i in tr], [records[i] for i in va]
            if set(map(source_key, train_rows)) & set(map(source_key, val_rows)):
                raise ValueError('Fold source leakage')
            scaler, clf = fit_linear(x[tr], train_rows, classes, c, max_iter, tol)
            sources = aggregate(val_rows, clf.predict_proba(scaler.transform(x[va])), classes)
            values.append(scores([s['truth'] for s in sources.values()],
                                 [s['prediction'] for s in sources.values()], 2)['balanced_accuracy'])
        summaries.append(dict(C=c, fold_balanced_accuracy=values, mean=float(np.mean(values))))
    chosen = max(summaries, key=lambda r: (r['mean'], -r['C']))['C']
    scaler, clf = fit_linear(x, records, classes, chosen, max_iter, tol)
    return scaler, clf, dict(selected_C=chosen, cv=summaries,
        selection='Training-source CV only; mean fold source balanced accuracy; smaller C wins ties',
        solver='liblinear', dual=False, max_iter=max_iter, tol=tol,
        final_iterations=clf.n_iter_.tolist(), converged=True)
