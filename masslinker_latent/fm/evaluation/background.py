"""Geometry diagnostics on same-assay spectra from distinct validation sources."""

import numpy as np


def _correlations(sums, squares, products, count):
    # Match the channel floors in members.common.common_reference.
    n = count.clip(min=1)
    floors = np.array([.025, .01, .01, .01, .01])[:, None, None]
    variance = np.maximum(squares - sums * sums / n, n * floors**2)
    numerator = products - sums * sums.swapaxes(1, 2) / n
    result = numerator / np.sqrt(variance * variance.swapaxes(1, 2))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite channel similarity")
    return result.clip(-1., 1.).mean(0).astype(np.float32)


def background_pairs(values, visible):
    """Compare curves before and after subtracting a shared background.

    Call only on a validation block of distinct sources, one polarity and one
    study. For each pair of spectra, estimate every window's background using
    the other visible sources in that block. Use at least three such sources.
    Restrict both targets to exactly the same windows.

    Returns ordinary and background-adjusted similarities, total joint counts
    and eligible joint counts. Use off-diagonal entries only. Apply the minimum
    overlap rule to the last matrix before calculating any relationships.
    Nothing from this diagnostic should enter single-spectrum inference.
    """
    values, visible = np.asarray(values), np.asarray(visible)
    if (visible.dtype != bool or visible.ndim != 2 or not 1 <= len(visible) <= 64
            or values.shape != (*visible.shape, 5) or values.dtype.kind != "f"):
        raise ValueError("expected 1 to 64 spectra with five channels and boolean support")
    n = visible.sum(axis=0)
    keep = visible & (n >= 5)
    mask = visible.astype(np.float64)
    joint = mask @ mask.T
    f = keep.astype(np.float64)
    count = f @ f.T
    x = np.ascontiguousarray(np.where(keep[..., None], values, 0).transpose(2, 0, 1),
                             dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite eligible measurement")

    def tr(a):
        return a.swapaxes(1, 2)

    ordinary = _correlations(x @ f.T, (x * x) @ f.T, x @ tr(x), count)
    # Let d_i be a window value centered on all n observers. Subtracting
    # the other n-2 observers' mean gives (n-1)d_i/(n-2) + d_j/(n-2).
    # This identity avoids materializing a [pairs, windows, channels] array.
    centered = (x - x.sum(1, keepdims=True) / np.maximum(n, 1)) * f
    b = centered / np.maximum(n - 2, 1)
    a = centered + b
    sums = a @ f.T + tr(b @ f.T)
    squares = (a * a) @ f.T + tr((b * b) @ f.T) + 2 * (a @ tr(b))
    cross = (a * b) @ f.T
    products = a @ tr(a) + b @ tr(b) + cross + tr(cross)
    residual = _correlations(sums, squares, products, count)
    return ordinary, residual, joint, count
