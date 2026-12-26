"""Conditional time-bin moments on supported adjacent scan intervals only.

Unlike legacy full-duration contributions, each bin's mean/RMS is normalized by
its own observed duration. Availability and time coverage must travel with the
values; zeros in unavailable bins are storage placeholders, not observations.
"""
import numpy as np
from masslinker_latent.supported_trace_features_v1 import supported_trace_features


def supported_trace_bins(rt, values, support, *, edges=None, max_gap_seconds=3.):
    rt = np.asarray(rt, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    support = np.asarray(support)
    whole = supported_trace_features(rt, values, support, max_gap_seconds=max_gap_seconds)
    if rt[0] < 0:
        raise ValueError('Nonnegative retention times required')
    edges = np.linspace(0., rt[-1], 9) if edges is None else np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any():
        raise ValueError('Strictly increasing finite bin edges required')
    if edges[0] > rt[0] or edges[-1] < rt[-1]:
        raise ValueError('Bins must cover the complete recorded retention-time interval')
    y = np.where(support, values, 0.)
    dt = np.diff(rt)[:, None]
    known_edge = support[:-1] & support[1:] & (dt <= max_gap_seconds)
    shape = (values.shape[1], len(edges)-1)
    duration, area, square = (np.zeros(shape) for _ in range(3))
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        left = np.maximum(rt[:-1], lo)[:, None]
        right = np.minimum(rt[1:], hi)[:, None]
        span = np.maximum(0., right-left)
        good = known_edge & (span > 0)
        alpha = np.clip((left-rt[:-1,None])/dt, 0., 1.)
        beta = np.clip((right-rt[:-1,None])/dt, 0., 1.)
        a = np.where(good, (1-alpha)*y[:-1]+alpha*y[1:], 0.)
        b = np.where(good, (1-beta)*y[:-1]+beta*y[1:], 0.)
        measured = np.where(good, span, 0.)
        duration[:, k] = measured.sum(0)
        area[:, k] = (.5*(a+b)*measured).sum(0)
        # Square of the piecewise-linear signal, not linear interpolation of y².
        square[:, k] = ((a*a+a*b+b*b)*measured/3.).sum(0)
    available = duration > 0
    mean = np.divide(area, duration, out=np.zeros_like(area), where=available)
    rms = np.sqrt(np.divide(square, duration, out=np.zeros_like(square), where=available))
    coverage = duration/np.diff(edges)[None, :]
    if not all(np.isfinite(a).all() for a in [duration, area, square, mean, rms, coverage]):
        raise FloatingPointError('Nonfinite supported-bin moment')
    if (coverage < 0).any() or (coverage > 1+1e-12).any():
        raise ValueError('Supported time exceeds its bin')
    coverage = np.clip(coverage, 0., 1.)  # Roundoff only, after checking the bound.
    for bins, expected in [(duration, whole['supported_duration_seconds']),
                           (area, whole['observed_area']), (square, whole['observed_square_area'])]:
        np.testing.assert_allclose(bins.sum(1), expected, rtol=1e-12, atol=1e-9)
    return dict(mean=mean, rms=rms, observed_area=area, observed_square_area=square,
                supported_duration_seconds=duration, coverage_fraction=coverage,
                available=available, edges_seconds=edges, whole=whole)
