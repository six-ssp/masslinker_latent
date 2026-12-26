"""Matched-count controls for missing windows in held-out, label-free spectra."""

import numpy as np


def cap_support(observed, limit, *, seed, shared=False):
    """Keep up to limit observed windows per spectrum with no replacement.

    In independent mode each spectrum has its own uniform draw. In shared
    mode one random ordering of window IDs applies across the entire array.
    Both modes keep exactly min(limit, observed_count) per row. Neither mode
    infers what happened below the instrument's detection threshold.
    """
    x = np.asarray(observed)
    if x.ndim != 2 or x.dtype.kind != "b" or not x.shape[1]:
        raise ValueError("expected a boolean spectra by windows matrix")
    if isinstance(limit, (bool, np.bool_)) or not isinstance(limit, (int, np.integer)):
        raise ValueError("limit must be a positive integer")
    if not 1 <= limit <= x.shape[1] or not isinstance(shared, bool):
        raise ValueError("invalid window count or sharing flag")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("provide a nonnegative integer seed")
    limit = int(limit)
    rng = np.random.default_rng(int(seed))
    keep = x.copy()
    priority = rng.permutation(x.shape[1]) if shared else None
    for row in keep:
        ids = np.flatnonzero(row)
        if len(ids) <= limit:
            continue
        if shared:
            discard = ids[np.argpartition(priority[ids], limit)[limit:]]
        else:
            discard = rng.choice(ids, len(ids) - limit, replace=False)
        row[discard] = False
    return keep
