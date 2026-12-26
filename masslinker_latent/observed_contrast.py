"""Matched negatives for paired measurement batches with partial coverage."""
import torch
from torch.nn import functional as F


def _check(mask):
    if mask.ndim != 2 or not mask.size(0) or mask.size(0) % 2:
        raise ValueError("Expected fitted mask [2 * pairs, windows]")
    if mask.dtype != torch.bool:
        raise TypeError("Expected a boolean fitted mask")


def nearest_masks(mask, limit=6):
    """Return negative indices for both directions, sorted by Jaccard overlap.

    Rows are the first measurement of each specimen followed by the paired
    second measurements in the same order. Each returned index is relative
    to the opposite half. Matching uses that half's observed positions only.
    """
    _check(mask)
    if limit < 1:
        raise ValueError("limit must be positive")
    result = []
    for side in reversed(mask.chunk(2)):
        fitted = side.float()
        count = fitted.sum(1)
        common = fitted @ fitted.T
        score = common / (count[:, None] + count[None, :] - common).clamp_min(1)
        score.fill_diagonal_(-1)
        result.append(score.argsort(dim=1, descending=True, stable=True)[:, :min(limit, len(side) - 1)])
    return torch.cat(result)


def exchange_observed(values, mask):
    """Rotate measured vectors within each assay and window.

    Shuffle paired specimens together before batching. Supply only the signal
    channels to exchange. Fitted masks and reference statistics stay separate.
    Singletons and unobserved entries retain their original values.
    """
    _check(mask)
    if values.ndim != 3 or values.shape[:2] != mask.shape or values.device != mask.device:
        raise ValueError("Expected aligned [2 * pairs, windows, features] values")
    out = values.clone()
    n = mask.size(0) // 2
    for offset in (0, n):
        window, row = torch.where(mask[offset:offset + n].T)
        if not window.numel():
            continue
        counts = torch.unique_consecutive(window, return_counts=True)[1]
        end = counts.cumsum(0)
        donor = torch.arange(len(row), device=row.device) + 1
        donor[end - 1] = end - counts
        out[offset + row, window] = values[offset + row[donor], window]
    return out


def paired_margin(encoded, exchanged, temperature, margin=0.5):
    """Penalize a swapped partner scoring as high as a real partner.

    Pass unit-normalized codes from the same encoder on the original and
    exchanged batches. The margin is in units of temperature.
    """
    if temperature <= 0 or encoded.shape != exchanged.shape or encoded.ndim < 2:
        raise ValueError("Need a positive temperature and equal shapes")
    if not len(encoded) or len(encoded) % 2:
        raise ValueError("Expected two equally sized nonempty measurement batches")
    a, b = encoded.flatten(1).chunk(2)
    x, y = exchanged.flatten(1).chunk(2)
    gap = torch.cat([((y - b) * a).sum(1), ((x - a) * b).sum(1)])
    return F.softplus(gap / temperature + margin).mean()
