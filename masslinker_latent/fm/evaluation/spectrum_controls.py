"""Single-spectrum controls and fold-local numeric interventions for positive MS1 bins."""

import numpy as np
from scipy.stats import rankdata

from .untargeted import N_BINS, features, _other_sum


def _areas(area):
    a = np.asarray(area)
    if (a.ndim != 2 or a.shape[1] != N_BINS or a.dtype.kind not in "iuf"
            or not np.isfinite(a).all() or (a < 0).any()):
        raise ValueError("expected finite nonnegative [N,8192] intensities")
    return a


def _inputs(area, center):
    a = _areas(area)
    t = np.asarray(center)
    if (t.shape != a.shape or t.dtype.kind not in "iuf" or not np.isfinite(t).all()
            or (t < 0).any() or (t > 1).any()):
        raise ValueError("expected aligned normalized retention times in [0,1]")
    return a, t


def common_span(area_fit):
    """Intersect first-to-last occupied spans on a training subset only.

    Interior gaps remain possible. This measures observed extent, which may
    differ from an instrument's declared acquisition range. Refit in every
    fold and apply the same Boolean vector to both sides before encoding:

        keep = common_span(area_fit)
        x = encode(np.where(keep, area, 0), np.where(keep, center, 0))
    """
    occupied = _areas(area_fit) > 0
    if not len(occupied) or not occupied.any(axis=1).all():
        raise ValueError("every fit spectrum needs at least one occupied bin")
    first = occupied.argmax(axis=1).max()
    stop = N_BINS - occupied[:, ::-1].argmax(axis=1).max()
    if first >= stop:
        raise ValueError("no common occupied span")
    return (np.arange(N_BINS) >= first) & (np.arange(N_BINS) < stop)


def coarsen(area, center):
    """Merge consecutive 0.5 Da bins to 1 Da by conserving mass and first RT moment."""
    a, t = _inputs(area, center)
    a = a.astype(np.float64, copy=False)
    t = t.astype(np.float64, copy=False)
    with np.errstate(over="ignore"):
        mass = a[:, ::2] + a[:, 1::2]
        moment = (a[:, ::2] * t[:, ::2]) + (a[:, 1::2] * t[:, 1::2])
    if not (np.isfinite(mass).all() and np.isfinite(moment).all()):
        raise ValueError("nonfinite merged MS1 mass or moment")
    return mass, np.divide(moment, mass, out=np.zeros_like(mass), where=mass > 0)


def _local(a, t):
    """Mid-rank quantiles for intensity and normalized RT, local contrasts only."""
    z = np.zeros((*a.shape, 2), dtype=np.float32)
    for start in range(0, len(a), 32):
        take = slice(start, start + 32)
        seen = a[take] > 0
        ranks = np.zeros(seen.shape, dtype=np.float64)
        for i, mask in enumerate(seen):
            if mask.any():
                ranks[i, mask] = (rankdata(a[start + i, mask], method="average") - .5) / mask.sum()
        n = _other_sum(seen)
        for k, (x, scale) in enumerate(((ranks, 1.), (np.where(seen, t[take], 0.), .14))):
            avg = _other_sum(x) / n.clip(min=1)
            z[take, :, k] = np.where(seen & (n > 0), np.tanh((x - avg) / scale), 0.)
    return z


def encode(area, center, mode="real"):
    """Return flattened float32 rows. Inputs use 8192 bins on [0,4096) Da.

    real: historical four channels per 0.5 Da bin.
    mask: a positive-area indicator for every 0.5 Da bin.
    local: rank and time differences to other occupied bins within ±5 Da.
    coarse: same four channels as real, for 1 Da bins with the same radius.
    """
    a, t = _inputs(area, center)
    if mode == "mask":
        return (a > 0).astype(np.float32)
    if mode == "real":
        return features(a, t).reshape(len(a), N_BINS * 4)
    if mode == "local":
        return _local(a, t).reshape(len(a), N_BINS * 2)
    if mode == "coarse":
        # Leave odd positions empty. A radius of ten original positions
        # then compares five merged bins on either side, without changing
        # the historical variance floors, clipping or float32 conventions.
        out = np.empty((len(a), N_BINS * 2), dtype=np.float32)
        for start in range(0, len(a), 32):
            take = slice(start, start + 32)
            mass, time = coarsen(a[take], t[take])
            ap = np.zeros(a[take].shape, dtype=np.float64)
            tp = np.zeros_like(ap)
            ap[:, ::2], tp[:, ::2] = mass, time
            out[take] = features(ap, tp)[:, ::2, :].reshape(len(ap), N_BINS * 2)
        return out
    raise ValueError("mode must be real, mask, local or coarse")


def swap_values(area, center, study, *, seed):
    """Rotate area and RT jointly among observations in each study and bin.

    Pass only one partition at a time, e.g. a fit subset without its
    validation or prediction rows. Never swap across fold boundaries.
    Occupied rows retain their input order within each bin. Independent
    random nonzero circular offsets preserve each observed multiset. A
    singleton cannot be changed. Recompute features after the intervention.
    """
    a, t = _inputs(area, center)
    group = np.asarray(study)
    if (group.shape != (len(a),) or group.dtype.kind not in "iuU"
            or (group.dtype.kind == "U" and (np.char.strip(group) == "").any())):
        raise ValueError("expected one nonempty study code per row")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    rng = np.random.default_rng(seed)
    p, q = a.copy(), t.copy()
    for s in np.unique(group):
        rows = np.flatnonzero(group == s)
        # Work in blocks to limit temporary index storage in dense spectra.
        for start in range(0, N_BINS, 512):
            col, i = np.nonzero(a[rows, start:start + 512].T > 0)
            count = np.bincount(col, minlength=512)
            offset = rng.integers(1, count.clip(min=2))
            first = count.cumsum() - count
            j = first[col] + (np.arange(len(col)) - first[col] + offset[col]) % count[col]
            col += start
            p[rows[i], col] = a[rows[i[j]], col]
            q[rows[i], col] = t[rows[i[j]], col]
    return p, q
