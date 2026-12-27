"""Post-fit rank diagnostics on one study at a time. No fitting or prediction."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PairAudit:
    """Arrays index methods. Replicates are shared by all frozen models."""

    pairs: int
    cases: int
    controls: int
    later: int
    earlier: int
    tied: int
    unrestricted: np.ndarray
    participants: np.ndarray
    restricted: np.ndarray
    balanced: np.ndarray
    draws: np.ndarray

    def interval(self, method, comparator=None):
        """Percentile interval. Suppress if over 5% of draws have no eligible pair."""
        values = self.draws[:, method]
        if comparator is not None:
            values = values - self.draws[:, comparator]
        good = values[np.isfinite(values)]
        if not len(good) or len(good) < .95 * len(values):
            return None
        return tuple(float(x) for x in np.quantile(good, [.025, .975]))


def conditional_ranks(y, scores, exposure, limit, *, strata=None, repeats=5000, seed=76085):
    """Restrict case/control comparisons by exposure distance and optional strata.

    Inputs are from one held-out study. Compare within each roster before averaging.
    'participants' compares every case and control who occurs at least once in
    the eligible set, including their noneligible pairs. 'balanced' gives equal
    weight to the two strict exposure directions, omitting tied exposures. It
    needs both directions. Absent support produces NaN, never a chance score.

    Resample cases and controls separately, sharing each specimen's multiplicity
    across its incident pairs. No predictions or reference pools are refitted.
    This is a sensitivity analysis, not a correction for confounding.
    """
    y, scores, exposure = map(np.asarray, (y, scores, exposure))
    if (y.ndim != 1 or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2
            or scores.ndim != 3 or not scores.size or scores.shape[-1] != len(y)
            or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all()):
        raise ValueError("expected both classes and finite [method, roster, specimen] scores")
    if (exposure.shape != y.shape or exposure.dtype.kind not in "iuf"
            or not np.isfinite(exposure).all() or not np.isscalar(limit)
            or not np.isfinite(limit) or limit < 0):
        raise ValueError("need complete numeric exposure and a nonnegative distance")
    if (not isinstance(repeats, (int, np.integer)) or isinstance(repeats, bool)
            or repeats < 0):
        raise ValueError("expected nonnegative integer repeats")
    a, b = np.flatnonzero(y), np.flatnonzero(y == 0)
    gap = exposure[a, None].astype(float) - exposure[b].astype(float)
    match = np.abs(gap) <= limit
    if strata is not None:
        g = np.asarray(strata)
        if (g.shape != y.shape or g.dtype.kind not in "Uiu"
                or (g.dtype.kind == "U" and (g == "").any())):
            raise ValueError("expected one complete stratum per specimen")
        match &= g[a, None] == g[b]
    participants = match.any(1)[:, None] & match.any(0)
    later, earlier = match & (gap > 0), match & (gap < 0)
    credit = np.empty((len(scores), len(a), len(b)), dtype=float)
    for j, x in enumerate(scores):
        left, right = x[:, a, None], x[:, None, b]
        credit[j] = ((left > right) + .5 * (left == right)).mean(axis=0)

    def rate(mask):
        if not mask.any():
            return np.full(len(credit), np.nan)
        return credit[:, mask].mean(axis=1)

    draws = np.full((repeats, len(credit)), np.nan)
    if match.any() and repeats:
        rng = np.random.default_rng(seed)
        wa = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), repeats)
        wb = rng.multinomial(len(b), np.full(len(b), 1 / len(b)), repeats)
        r, c = np.nonzero(match)
        kernel = credit[:, r, c].T.copy()
        batch = max(1, min(512, 1_000_000 // len(r)))
        for first in range(0, repeats, batch):
            part = slice(first, first + batch)
            mass = (wa[part, r] * wb[part, c]).astype(float)
            total = mass.sum(1, keepdims=True)
            np.divide(mass @ kernel, total, where=total > 0, out=draws[part])
    return PairAudit(
        pairs=int(match.sum()), cases=int(match.any(1).sum()), controls=int(match.any(0).sum()),
        later=int(later.sum()), earlier=int(earlier.sum()), tied=int((match & (gap == 0)).sum()),
        unrestricted=credit.mean((1, 2)), participants=rate(participants),
        restricted=rate(match), balanced=.5 * (rate(later) + rate(earlier)), draws=draws,
    )
