"""Pathway interventions on a frozen representation, not physical window deletion."""

import numpy as np
from scipy.linalg import solve

from ..fm.evaluation import _ids, _labels, _weights


def _inverse_length(squared, diagonal, center):
    length = np.sqrt(np.maximum(squared, 0.))
    cutoff = np.sqrt(np.maximum(1., diagonal + center) * 1e-13)
    return np.divide(1., length, out=np.zeros_like(length), where=length > cutoff)


def _without_each(values):
    """Sum all other rows without subtracting a possibly dominant term."""
    out = np.zeros_like(values)
    out[:, 1:] = np.cumsum(values[:, :-1], axis=1)
    out[:, :-1] += np.cumsum(values[:, :0:-1], axis=1)[:, ::-1]
    return out


def pathway_occlusion(train, query, labels, study, primary, *, train_groups, query_groups):
    """Fit the fixed M1 readout once and return signed query score differences.

    Arguments follow frozen_scores. Both arrays are floating [N, 256, D] in
    the same pathway order. "scores" is the original [N_query] result. Each
    [N_query, 256] entry of "zero" or "mean" is original minus the score
    after replacing just that query row with raw zero or the weighted source
    center, then renormalizing the whole query. Positive means the original
    row raised the score. The encoder, other rows and fitted head stay fixed.
    This says nothing about the effect of deleting shared spectral windows.
    """
    a, b = np.asarray(train), np.asarray(query)
    if (a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]
            or a.shape[1] != 256 or not a.size or not b.size
            or a.dtype.kind != "f" or b.dtype.kind != "f"):
        raise ValueError("expected matching floating [N, 256, D] features")
    n, rows, width = a.shape
    m = len(b)
    if np.intersect1d(_ids(train_groups, n), _ids(query_groups, m)).size:
        raise ValueError("source and query groups overlap")
    y = _labels(labels, n)
    w = _weights(study, y, primary)

    # Match frozen_scores' Gram blocks, including its handling of tiny norms.
    a, b = a.reshape(n, -1), b.reshape(m, -1)
    gram = np.zeros((n + m, n))
    diagonal = np.zeros(n + m)
    for start in range(0, a.shape[1], 2048):
        cols = slice(start, start + 2048)
        x = np.concatenate((a[:, cols], b[:, cols])).astype(np.float64, order="C", copy=False)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite features")
        gram += x @ x[:n].T
        diagonal += np.einsum("ij,ij->i", x, x)
    mean = gram @ w
    center = w @ mean[:n]
    inv = _inverse_length(diagonal - 2 * mean + center, diagonal, center)
    g = (gram - mean[:, None] - mean[None, :n] + center) * inv[:, None] * inv[None, :n]
    matrix = .5 * (g[:n] + g[:n].T) + np.diag(1 / (n * w))
    v, ones = solve(matrix, np.column_stack((2 * y - 1, np.ones(n))), assume_a="pos").T
    bias = v.sum() / ones.sum()
    alpha = v - bias * ones
    scores = g @ alpha + bias
    mu = w @ scores[:n]
    sd = max(.2, float(np.sqrt(w @ (scores[:n] - mu) ** 2)))
    original = (scores[n:] - mu) / sd

    # Convert the single dual fit to feature weights in blocks. For a raw
    # query q and source center c, the numerator is (q-c) @ theta. For
    # replacement by c the row contributes zero. Raw zero contributes -c.
    beta = alpha * inv[:n]
    projection = np.empty((m, rows))
    raw_sq = np.empty_like(projection)
    centered_sq = np.empty_like(projection)
    source_center = np.empty((rows, width))
    center_sq = np.empty(rows)
    center_dot = np.empty(rows)
    block = max(1, 2048 // width)
    for start in range(0, rows, block):
        end = min(start + block, rows)
        ids = slice(start, end)
        cols = slice(start * width, end * width)
        x = np.asarray(a[:, cols], dtype=np.float64, order="C")
        c = w @ x
        theta = (beta @ (x - c)).reshape(-1, width)
        c = c.reshape(-1, width)
        source_center[ids] = c
        q = np.asarray(b[:, cols], dtype=np.float64).reshape(m, -1, width)
        z = q - c
        projection[:, ids] = np.einsum("ijk,jk->ij", z, theta)
        raw_sq[:, ids] = np.einsum("ijk,ijk->ij", q, q)
        centered_sq[:, ids] = np.einsum("ijk,ijk->ij", z, z)
        center_sq[ids] = np.einsum("ij,ij->i", c, c)
        center_dot[ids] = np.einsum("ij,ij->i", c, theta)

    def boundary_score(i, j, mode):
        # For a query almost identical to a nonzero source center, the
        # reference's subtraction of large Gram terms can flip the cutoff.
        # Replay just this modified query in the reference order, retaining
        # the original fit. Workspace is one query and one Gram row.
        q = b[i].astype(np.float64, copy=True)
        q.reshape(rows, width)[j] = source_center[j] if mode == "mean" else 0.
        row = np.zeros(n)
        diag = 0.
        for start in range(0, q.size, 2048):
            cols = slice(start, start + 2048)
            x = np.asarray(a[:, cols], dtype=np.float64, order="C")
            row += q[cols] @ x.T
            diag += np.einsum("i,i->", q[cols], q[cols])
        cross = row @ w
        scale = _inverse_length(diag - 2 * cross + center, diag, center)
        kernel = (row - cross - mean[:n] + center) * scale * inv[:n]
        return (kernel @ alpha + bias - mu) / sd

    remaining = _without_each(projection)
    raw = _without_each(raw_sq)
    squared = _without_each(centered_sq)
    result = {"scores": original}
    for key, dot, norm2, diag, unchanged in (
        ("zero", remaining - center_dot, squared + center_sq, raw, raw_sq == 0),
        ("mean", remaining, squared, raw + center_sq, centered_sq == 0),
    ):
        updated = (dot * _inverse_length(norm2, diag, center) + bias - mu) / sd
        # Only the cancellation-prone band from 0.5 to 100 cutoff lengths
        # needs replay. Exact no-ops and clearly subthreshold norms stay fast.
        if center > 0.:
            cutoff_sq = np.maximum(1., diag + center) * 1e-13
            near = (~unchanged & (norm2 >= .25 * cutoff_sq) & (norm2 <= 1e4 * cutoff_sq)
                    & (norm2 <= 1e-6 * (diag + center)))
            for i, j in zip(*np.nonzero(near)):
                updated[i, j] = boundary_score(i, j, key)
        result[key] = np.where(unchanged, 0., original[:, None] - updated)
    if not all(np.isfinite(x).all() for x in result.values()):
        raise ValueError("invalid readout scores")
    return result
