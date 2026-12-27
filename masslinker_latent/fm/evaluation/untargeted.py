"""Fixed full-MS1 bins and single-acquisition contrasts, without file or cohort access."""

import numpy as np


BIN_WIDTH = 0.5
N_BINS = 8192
MAX_MZ = BIN_WIDTH * N_BINS
_RADIUS = 10


def _real(values, ndim):
    x = np.asarray(values)
    if x.ndim != ndim or x.dtype.kind not in "iuf":
        raise ValueError("expected real numeric input with the requested dimensions")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite MS1 values")
    return x


def accumulate(scans):
    """Stream (rt_seconds, mz, intensity) records of one MS1 acquisition.

    The caller selects MS1 scans and supplies a single time unit. Blank scans
    still define run bounds. Repeated times represent separate scans. A scan
    contributes at most once per bin to count, regardless of peak multiplicity.
    Only positive intensities contribute to area, the centroid or TIC. Area
    denotes recorded intensity sums, without integration over elapsed time.
    """
    area = np.zeros(N_BINS)
    count = np.zeros(N_BINS, dtype=np.int64)
    center = np.zeros(N_BINS)
    total = 0.
    first, last, n = None, -1., 0
    for rt_seconds, mz, intensity in scans:
        rt = float(_real(rt_seconds, 0))
        if rt < 0 or rt < last:
            raise ValueError("MS1 retention times must be nonnegative and nondecreasing")
        if first is None:
            first = rt
        last = rt
        n += 1
        x, y = _real(mz, 1), _real(intensity, 1)
        if x.shape != y.shape:
            raise ValueError("unaligned m/z and intensity")
        active = y > 0.
        if not active.any():
            continue
        x, y = x[active], y[active]
        if (x < 0.).any() or (x >= MAX_MZ).any():
            raise ValueError("positive signal outside [0, 4096) Da")
        # Unsorted m/z and repeated positions within a scan are both valid.
        index = (x / BIN_WIDTH).astype(np.intp)
        mass = np.bincount(index, weights=y, minlength=N_BINS)
        hit = mass > 0.
        count += hit
        # Online intensity-weighted average of elapsed RT avoids forming
        # large raw time-intensity products and subtracting large offsets.
        with np.errstate(over="ignore"):
            total += float(y.sum())
        if not np.isfinite(total):
            raise ValueError("MS1 intensity sum overflow")
        area += mass
        np.divide(mass, area, where=hit, out=mass)
        center += mass * ((rt - first) - center)

    if n == 0:
        raise ValueError("no MS1 scans")
    if total > 0.:
        if last == first:
            raise ValueError("nonempty MS1 scans need a positive retention-time span")
        center /= last - first
    if (not np.isfinite(center).all() or (center < -1.e-12).any()
            or (center > 1. + 1.e-12).any()):
        raise ValueError("invalid MS1 centroid")
    if (not np.isclose(area.sum(), total, rtol=1.e-10, atol=0.)
            or not np.array_equal(count > 0, area > 0)):
        raise ValueError("MS1 positive-intensity conservation failed")
    return dict(area=area, center=center.clip(0., 1.), count=count, scans=n, tic=total)


def _other_sum(x):
    """Sum ten positions on either side. Never wrap around or include self."""
    prefix = np.zeros((len(x), N_BINS + 1), dtype=np.float64)
    np.cumsum(x, axis=1, dtype=np.float64, out=prefix[:, 1:])
    i = np.arange(N_BINS)
    return ((prefix[:, i] - prefix[:, np.maximum(0, i - _RADIUS)])
            + (prefix[:, np.minimum(N_BINS, i + 1 + _RADIUS)] - prefix[:, i + 1]))


def features(area, center):
    """Transform aligned [N,8192] arrays into float32 [N,8192,4].

    The first two columns follow W_A scaling, including its float32 profile
    cache precision, population variance floors and clipping. The last two
    contrast each occupied bin with the mean unscaled log area and time of
    occupied neighbors within ±5 Da. Missing bins receive four zeros. No
    eligible neighbor means zero contrast even for an occupied bin.
    """
    area, center = np.asarray(area), np.asarray(center)
    if (area.ndim != 2 or area.shape[1] != N_BINS or center.shape != area.shape
            or area.dtype.kind not in "iuf" or center.dtype.kind not in "iuf"):
        raise ValueError("expected aligned [N, 8192] real arrays")
    out = np.zeros((*area.shape, 4), dtype=np.float32)
    # Limit temporary memory independently of the size of the evaluation panel.
    for start in range(0, len(area), 32):
        block = slice(start, start + 32)
        amount, timing = _real(area[block], 2), _real(center[block], 2)
        if (amount < 0).any() or (timing < 0).any() or (timing > 1).any():
            raise ValueError("expected nonnegative area and a centroid in [0, 1]")
        observed = amount > 0.
        size = observed.sum(axis=1, keepdims=True).clip(min=1)
        neighbors = _other_sum(observed)
        for k, (source, floor, scale) in enumerate(((np.log1p(amount), .025, 2.),
                                                   (timing, .01, .14))):
            x = np.where(observed, source, 0.).astype(np.float32).astype(np.float64)
            delta = np.where(observed, x - x.sum(axis=1, keepdims=True) / size, 0.)
            variance = np.square(delta).sum(axis=1, keepdims=True) / size
            z = delta / np.sqrt(np.maximum(variance, floor ** 2))
            out[block, :, k] = z.clip(-5., 5.)
            average = _other_sum(x) / neighbors.clip(min=1)
            out[block, :, k + 2] = np.where(observed & (neighbors > 0),
                                             np.tanh((x - average) / scale), 0.)
    return out
