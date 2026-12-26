"""Single-spectrum M1 readout for fixed, source-disjoint folds."""
import numpy as np
from scipy.linalg import solve


def _labels(y, n):
    y = np.asarray(y)
    if y.shape != (n,) or y.dtype.kind not in "biuf" or not np.isin(y, [0, 1]).all():
        raise ValueError("binary source labels required")
    return y.astype(np.float64)


def _ids(group, n):
    x = np.asarray(group)
    if x.shape != (n,) or x.dtype.kind not in "iuU" or (x.dtype.kind == "U" and (x == "").any()):
        raise ValueError("provide one nonempty grouping key per row")
    return x.astype(str)


def _weights(study, y, primary):
    n = len(y)
    if not isinstance(primary, (int, np.integer)) or isinstance(primary, bool) or not 0 < primary <= n:
        raise ValueError("invalid primary source count")
    study = _ids(study, n)
    weights = np.zeros(n)
    for rows, mass in ((np.arange(primary), 1. if primary == n else .7),
                       (np.arange(primary, n), .3)):
        strata = np.unique(study[rows])
        for s in strata:
            group = rows[study[rows] == s]
            for label in (0, 1):
                cell = group[y[group] == label]
                if not len(cell):
                    raise ValueError("each source study must include both classes")
                weights[cell] = .5 * mass / len(strata) / len(cell)
    return weights


def frozen_scores(train, query, labels, study, primary, *, train_groups, query_groups):
    """Fit once on source rows, then score separate queries with no target labels.

    Both arrays have shape [N, 256, D] in the same pathway order. Put primary
    studies before auxiliary sources. Use audited grouping keys to detect
    overlap, including repeated acquisitions. A caller still needs to enforce
    the original study/time holdouts and the pretraining exclusion manifest.
    Refit separately inside each source fold before selecting the cut.
    """
    a, b = np.asarray(train), np.asarray(query)
    if (a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]
            or a.shape[1] != 256 or not a.size or not b.size
            or a.dtype.kind != "f" or b.dtype.kind != "f"):
        raise ValueError("expected matching floating [N, 256, D] features")
    n = len(a)
    if np.intersect1d(_ids(train_groups, n), _ids(query_groups, len(b))).size:
        raise ValueError("source and query groups overlap")
    y = _labels(labels, n)
    w = _weights(study, y, primary)
    a, b = a.reshape(n, -1), b.reshape(len(b), -1)
    gram = np.zeros((n + len(b), n))
    diagonal = np.zeros(len(gram))
    # Bound the width of the float64 workspace. No query-query products.
    for start in range(0, a.shape[1], 2048):
        cols = slice(start, start + 2048)
        x = np.concatenate((a[:, cols], b[:, cols])).astype(np.float64, order="C", copy=False)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite features")
        gram += x @ x[:n].T
        diagonal += np.einsum("ij,ij->i", x, x)
    mean = gram @ w
    center = w @ mean[:n]
    length = np.sqrt(np.maximum(diagonal - 2 * mean + center, 0))
    cutoff = np.sqrt(np.maximum(1., diagonal + center) * 1e-13)
    inv = np.divide(1., length, out=np.zeros_like(length), where=length > cutoff)
    g = (gram - mean[:, None] - mean[None, :n] + center) * inv[:, None] * inv[None, :n]
    matrix = .5 * (g[:n] + g[:n].T) + np.diag(1 / (n * w))
    v, ones = solve(matrix, np.column_stack((2 * y - 1, np.ones(n))), assume_a="pos").T
    bias = v.sum() / ones.sum()
    scores = g @ (v - bias * ones) + bias
    mu = w @ scores[:n]
    sd = max(.2, float(np.sqrt(w @ (scores[:n] - mu) ** 2)))
    if not np.isfinite(scores).all():
        raise ValueError("invalid readout scores")
    return (scores[n:] - mu) / sd


def source_cut(folds):
    """Return the cut using exactly two or three source validation folds.

    Input is a sequence of (scores, labels) pairs from separate inner fits.
    Use two for the main and time panels, three for breast. Classify an
    outer score as positive when it is greater than or equal to this cut.
    """
    if len(folds) not in (2, 3):
        raise ValueError("two or three inner folds required")
    grid = np.arange(-16, 17) * .025
    losses = []
    for scores, labels in folds:
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim != 1 or not np.isfinite(scores).all():
            raise ValueError("invalid inner fold scores")
        positive = _labels(labels, len(scores)).astype(bool)
        if not positive.any() or positive.all():
            raise ValueError("both classes required per validation fold")
        z = 2 * (scores[None, :] - grid[:, None])
        losses.append(.5 * (np.logaddexp(0, -z[:, positive]).mean(1)
                             + np.logaddexp(0, z[:, ~positive]).mean(1)))
    loss = np.mean(losses, axis=0) + .2 * grid ** 2
    return float(grid[np.argmin(loss)])
