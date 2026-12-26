"""Convert between physical retention time and MassLinker's per-run RBF coordinates."""

import numpy as np


def _run_bounds(first_scan, last_scan):
    first = np.asarray(first_scan, dtype=np.float64)
    last = np.asarray(last_scan, dtype=np.float64)
    if not (np.isfinite(first).all() and np.isfinite(last).all()):
        raise ValueError("Scan times must be finite")
    if np.any(first < 0) or np.any(last <= first):
        raise ValueError("Expected a nonnegative first scan and a later last scan")
    return first, last


def to_encoder_time(time, first_scan, last_scan):
    """Use one physical unit throughout. The C++ denominator is the last scan time."""
    first, last = _run_bounds(first_scan, last_scan)
    return (np.asarray(time, dtype=np.float64) - first) / last * 1800.0


def from_encoder_time(coordinate, first_scan, last_scan):
    """Return a time in the same unit as the two supplied scan times."""
    first, last = _run_bounds(first_scan, last_scan)
    return np.asarray(coordinate, dtype=np.float64) / 1800.0 * last + first
