"""Preserve consecutive-scan support when compressing a measured window trace."""

import numpy as np


CHANNELS = ('input_three_scan_log_support', 'filtered_three_scan_log_support')


def add_consecutive_support(waveform, raw, filtered):
    """Append the largest three-scan minimum centered inside each original time bin."""
    waveform = np.asarray(waveform)
    raw, filtered = np.asarray(raw), np.asarray(filtered)
    if (waveform.ndim != 2 or waveform.shape[1] != 5 or raw.ndim != 1 or raw.shape != filtered.shape
            or not 0 < len(waveform) <= len(raw) or not np.issubdtype(waveform.dtype, np.floating)
            or not np.isfinite(waveform).all() or np.any(waveform < 0)
            or not np.isfinite(raw).all() or not np.isfinite(filtered).all() or np.any(filtered < 0)
            or np.any(filtered > raw)):
        raise ValueError('Use the five-channel window waveform and its two finite scan traces')
    bins = len(waveform)
    signal = np.column_stack((raw, filtered))
    centers = np.zeros_like(signal)
    centers[1:-1] = np.minimum(np.minimum(signal[:-2], signal[1:-1]), signal[2:])
    longest = np.stack([np.max(bin_, axis=0) for bin_ in np.array_split(centers, bins)])
    return np.concatenate((waveform, np.log1p(longest).astype(waveform.dtype)), axis=1)


def parse_states(waveforms):
    """Read the four measured peak states from a waveform with consecutive support."""
    waves = np.asarray(waveforms)
    if waves.ndim < 2 or waves.shape[-1] != 7 or not np.isfinite(waves).all() or np.any(waves < 0):
        raise ValueError('Expected a finite seven-channel window waveform')
    evidence = waves.max(axis=-2) > 0
    retained, triplet, raw = evidence[..., 1], evidence[..., 5], evidence[..., 0]
    return np.select((retained, triplet, raw), (0, 1, 2), default=3)
