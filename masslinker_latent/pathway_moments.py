"""Pathway tokens that retain visible member dispersion as well as the mean.

These are moments of signal descriptors, not measured pathway activities.
The same source visibility vector must be used for every pathway alias.
"""
import numpy as np


def pool_moments(features, counts, visible):
    features = np.asarray(features, dtype=np.float64)
    visible = np.asarray(visible, dtype=bool)
    if features.shape != (counts.shape[1], 2) or visible.shape != features.shape[:1]:
        raise ValueError('Two signal summaries and one shared visibility vector required')
    if not np.isfinite(features[visible]).all():
        raise ValueError('Visible descriptors must be finite')
    sizes = np.asarray(counts.sum(1)).ravel()
    if (sizes <= 0).any() or not np.all(counts.data == 1):
        raise ValueError('Nonempty unique binary pathway membership required')
    observed = np.asarray(counts @ visible.astype(np.float64)).ravel()
    clean = np.where(visible[:, None], features, 0)
    mean = (counts @ clean) / np.maximum(observed[:, None], 1)
    # Center before squaring: stable even for large nearly equal descriptors.
    std = np.zeros_like(mean)
    maximum = np.zeros_like(mean)
    for p in range(len(sizes)):
        ids = counts.indices[counts.indptr[p]:counts.indptr[p + 1]]
        ids = ids[visible[ids]]
        if len(ids):
            values = features[ids]
            std[p] = np.sqrt(np.square(values - mean[p]).mean(0))
            maximum[p] = values.max(0)
    return (np.concatenate([mean, std, maximum], -1).astype(np.float32),
            (observed / sizes).astype(np.float32))
