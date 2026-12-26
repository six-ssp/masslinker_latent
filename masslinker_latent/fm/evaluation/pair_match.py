"""Paired, two-source matching without an estimated gallery mean."""
import numpy as np


def match_differences(a, b, c, d):
    """Return cosine and assignment credit per pair of independent sources.

    Inputs follow A+, B+, A-, B- in the same coordinate system. All axes
    after the batch axis are flattened. The dot product of the two differences
    equals the matched minus the crossed sum of inner products. This is a
    within-pair audit, not a single-spectrum embedding or a retrieval rank.
    """
    inputs = [np.asarray(x) for x in (a, b, c, d)]
    shape = inputs[0].shape
    if len(shape) < 2 or not all(shape) or any(x.shape != shape for x in inputs):
        raise ValueError("expected four matching nonempty batches")
    if any(x.dtype.kind not in "fiub" or not np.isfinite(x).all() for x in inputs):
        raise ValueError("finite real features required")

    def unit_difference(left, right):
        x, y = (v.reshape(shape[0], -1).astype(np.float64, copy=False)
                for v in (left, right))
        with np.errstate(over="ignore"):
            delta = x - y
        if not np.isfinite(delta).all():
            raise ValueError("feature difference overflow")
        # The normalization remains defined for exactly coincident inputs.
        peak = np.abs(delta).max(axis=1, keepdims=True)
        delta /= np.where(peak > 0, peak, 1.0)
        length = np.linalg.norm(delta, axis=1, keepdims=True)
        return delta / np.where(length > 0, length, 1.0)

    pos = unit_difference(*inputs[:2])
    neg = unit_difference(*inputs[2:])
    cosine = (pos * neg).sum(axis=1).clip(-1., 1.)
    correct = np.where(np.abs(cosine) <= 1e-10, 0.5, (cosine > 0).astype(np.float64))
    return cosine, correct
