"""Within-study, two-specimen comparisons on named pathway contrasts."""
import numpy as np
import torch

from .direction import direction_loss


def draw_comparisons(strata, count, rng):
    """Draw distinct rows in the same stratum. The caller checks specimen uniqueness.

    For paired assays use a separate stratum for each (study, polarity).
    For paired polarities use study. Each row represents one two-view specimen.
    """
    strata = np.asarray(strata)
    if (strata.ndim != 1 or strata.dtype.kind not in "Uiu" or count < 1
            or not isinstance(rng, np.random.Generator)):
        raise ValueError("expected a stratum per pair, positive count and NumPy RNG")
    _, index, sizes = np.unique(strata, return_inverse=True, return_counts=True)
    index = index.ravel()
    eligible = np.flatnonzero(sizes[index] > 1)
    if not len(eligible):
        raise ValueError("no two specimens in any stratum")
    order = np.argsort(index, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    start = np.cumsum(sizes) - sizes
    a = rng.choice(eligible, count, replace=True)
    base = start[index[a]]
    offset = rng.integers(1, sizes[index[a]])
    b = order[base + (rank[a] - base + offset) % sizes[index[a]]]
    return np.stack([a, b], axis=1)


def compare_views(output, support):
    """Score A1−B1 versus A2−B2 on four-way support after independent encoding.

    Shapes are [comparison, specimen, view, pathway, channel] and the same
    shape minus channel. Zero-norm differences receive half credit.
    """
    if (output.ndim != 5 or output.shape[1:] != (2, 2, 256, 2)
            or support.shape != output.shape[:-1] or support.dtype != torch.bool
            or not output.is_floating_point() or not torch.isfinite(output).all()):
        raise ValueError("expected two pairs of named finite contrasts and Boolean support")
    common = support.all(1).all(1)
    masked = output.masked_fill(~common[:, None, None, :, None], 0.)
    loss, stats = direction_loss(masked.transpose(1, 2).flatten(1, 2))
    stats["empty"] = (~common.any(1)).sum()
    return loss, stats
