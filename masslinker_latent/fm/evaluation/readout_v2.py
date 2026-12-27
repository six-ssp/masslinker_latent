"""Source-only, study-balanced ridge readout for fixed M1 development folds.

The outer driver must verify disjoint source/group keys and keep all holdouts
out of fitting and selection. No outer labels enter this module. For fusion,
fit a separate energy scale on the actual source rows inside each fold.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from . import _labels, _weights, source_cut

ALPHAS = (.1, 1., 10., 100., 1000.)


def _blocks(xs, widths=None):
    if not isinstance(xs, (list, tuple)) or not 1 <= len(xs) <= 2:
        raise ValueError("pass one or two feature blocks")
    out = []
    for block in xs:
        a = np.asarray(block)
        if (a.ndim != 2 or not a.size or a.dtype.kind != "f"
                or (out and len(out[0]) != len(a)) or not np.isfinite(a).all()):
            raise ValueError("expected aligned finite floating feature matrices")
        out.append(np.asarray(a, dtype=np.float64, order="C"))
    if widths is not None and tuple(x.shape[1] for x in out) != widths:
        raise ValueError("query and source layouts differ")
    return tuple(out)


def _unit(x, mean):
    delta = x - mean
    norm = np.linalg.norm(delta, axis=1)
    cutoff = np.sqrt(np.maximum(1., np.einsum("ij,ij->i", x, x) + mean @ mean) * 1e-13)
    inv = np.divide(1., norm, out=np.zeros_like(norm), where=norm > cutoff)
    return delta * inv[:, None]


@dataclass(frozen=True)
class SourceHead:
    alpha: float
    means: tuple
    scales: tuple
    coefficient: np.ndarray
    intercept: float
    mu: float
    sd: float
    train_scores: np.ndarray

    @property
    def widths(self):
        return tuple(len(m) for m in self.means)

    def predict(self, query_blocks):
        """Single-spectrum prediction. Other queries cannot affect this score."""
        blocks = _blocks(query_blocks, self.widths)
        q = np.concatenate([x * s for x, s in zip(blocks, self.scales)], axis=1)
        mean = np.concatenate([m * s for m, s in zip(self.means, self.scales)])
        score = (_unit(q, mean) @ self.coefficient + self.intercept - self.mu) / self.sd
        if not np.isfinite(score).all():
            raise ValueError("nonfinite predictions")
        return score

    def qc_scores(self, query_blocks, pool_blocks, refs):
        """Predict after subtracting the indicated references, then recentering.

        The driver supplies indices into an audited unlabeled pool. It must
        exclude the query and its aliases, enforce study identity and freeze
        all reference lists in advance. No query labels or new cut are used.
        """
        query = _blocks(query_blocks, self.widths)
        pool = _blocks(pool_blocks, self.widths)
        ix = np.asarray(refs)
        if (ix.ndim not in (2, 3) or not ix.size or ix.dtype.kind not in "iu"
                or ix.shape[-2] != len(query[0]) or ix.shape[-1] not in (5, 10)
                or ix.min() < 0 or ix.max() >= len(pool[0])
                or (np.diff(np.sort(ix, axis=-1), axis=-1) == 0).any()):
            raise ValueError("expected distinct, in-range 5/10 references per query")
        n, count = ix.shape[-2:]
        scores = np.empty(ix.size // count)
        flat = ix.reshape(-1, count)
        for start in range(0, len(flat), 128):
            take = flat[start:start + 128]
            rows = np.arange(start, start + len(take)) % n
            corrected = tuple(q[rows] - p[take].mean(axis=1) + m
                              for q, p, m in zip(query, pool, self.means))
            scores[start:start + len(take)] = self.predict(corrected)
        return scores.reshape(ix.shape[:-1])


def _fit(blocks, y_train, site_train, main, alphas):
    blocks = _blocks(blocks)
    n = len(blocks[0])
    y = _labels(y_train, n)
    w = _weights(site_train, y, main)
    means = tuple(w @ x for x in blocks)
    scales = [1.]
    if len(blocks) == 2:
        scales = []
        for x, mean in zip(blocks, means):
            d = x - mean
            energy = float(w @ np.einsum("ij,ij->i", d, d))
            if not np.isfinite(energy) or energy <= 1e-13 * max(1., float(mean @ mean)):
                raise ValueError("cannot balance a constant or degenerate block")
            scales.append(energy ** -.5)
    design = _unit(np.concatenate([x*s for x, s in zip(blocks, scales)], axis=1),
                   np.concatenate([m*s for m, s in zip(means, scales)]))
    gram = design @ design.T
    rhs = np.column_stack((2*y-1, np.ones(n)))
    out = {}
    for alpha in alphas:
        a, b = solve(gram + np.diag(alpha/(n*w)), rhs, assume_a="pos").T
        bias = float(a.sum()/b.sum())
        beta = a - bias*b
        raw = gram @ beta + bias
        mu = float(w @ raw)
        sd = max(.2, float(np.sqrt(w @ (raw-mu)**2)))
        out[alpha] = SourceHead(float(alpha), means, tuple(scales), design.T @ beta,
                                bias, mu, sd, (raw-mu)/sd)
    return out


def source_grid(blocks, y_train, site_train, main):
    """Share the identical training geometry across the five regularizers."""
    return _fit(blocks, y_train, site_train, main, ALPHAS)


def source_fit(blocks, y_train, site_train, main, alpha):
    if isinstance(alpha, (bool, np.bool_)) or alpha not in ALPHAS:
        raise ValueError("alpha outside the fixed grid")
    return _fit(blocks, y_train, site_train, main, (alpha,))[alpha]


def select(inside):
    """Choose regularization by the M1 cut objective on source folds only.

    Supply {alpha: [(raw_validation_scores, binary_labels), ...]} on the
    same two or three source validation folds, in the same order. Near ties
    within 1e-12 favor the stronger regularizer. Refit on all sources, keeping
    the inner cut for the selected alpha.
    """
    if set(inside) != set(ALPHAS) or any(isinstance(k, (bool, np.bool_)) for k in inside):
        raise ValueError("provide one result per alpha")
    losses = {}
    ref = inside[ALPHAS[0]]
    for alpha in ALPHAS:
        folds = inside[alpha]
        if len(folds) != len(ref) or any(not np.array_equal(a[1], b[1])
                                         for a, b in zip(folds, ref)):
            raise ValueError("validation labels or fold order differ across alphas")
        cut = source_cut(folds)
        costs = []
        for scores, labels in folds:
            pos = np.asarray(labels, dtype=bool)
            z = 2 * (np.asarray(scores, dtype=np.float64) - cut)
            costs.append(.5 * (np.logaddexp(0, -z[pos]).mean()
                               + np.logaddexp(0, z[~pos]).mean()))
        losses[alpha] = np.mean(costs) + .2 * cut**2
    return max(a for a in ALPHAS if losses[a] <= min(losses.values()) + 1e-12)
