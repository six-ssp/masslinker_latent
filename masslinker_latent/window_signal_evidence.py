"""Summarize strength within the measured windows of a single acquisition."""

import numpy as np


def observed_median(intensity, observed):
    if intensity.shape != observed.shape or not np.isfinite(intensity).all():
        raise ValueError('Window strengths and observation flags must be aligned and finite')
    if not np.array_equal(intensity > 0, observed):
        raise ValueError('Positive window means and observation flags disagree')
    if not np.all(observed.any(axis=-1)):
        raise ValueError('An observed window is required for a within-spectrum median')
    return np.nanmedian(np.where(observed, intensity, np.nan), axis=-1, keepdims=True)


def relative_strength(intensity, observed, window):
    if not observed[window]:
        return None
    median = observed_median(intensity, observed).item()
    reference = intensity[observed]
    value = intensity[window]
    rank = (np.count_nonzero(reference < value) + .5*np.count_nonzero(reference == value))/len(reference)
    return dict(observed_window_count=len(reference), percentile=float(100*rank),
                below_observed_median=bool(value < median))
