"""Construct masked window supervision offline. Never called at inference."""
import numpy as np


def member_deviations(values, measured, assay, exclusion, train):
    """Return float32 targets, boolean eligibility and training RMS scales.

    Inputs are numpy arrays in a common bank order. The last dimension of
    values is (signed log area, log RMS), before any spectrum-wide scaling.
    Assay codes are twice the study ID plus a polarity bit. Exclusion IDs
    must cover entire sources and any potentially duplicated acquisitions.
    In addition to this function, check the bank split and the window order
    against the source manifest before training.

    Each other observed group contributes one vote. Background references
    for validation use only that partition, for scoring only. No references
    or validation outcomes are needed to encode a new spectrum.
    """
    if (values.ndim != 3 or values.shape[-1] != 2
            or not np.issubdtype(values.dtype, np.floating)
            or measured.shape != values.shape[:2] or measured.dtype != np.bool_):
        raise ValueError("expected two curve measurements and a boolean observation mask")
    n, windows = measured.shape
    if train.shape != (n,) or train.dtype != np.bool_ or train.all() or not train.any():
        raise ValueError("two nonempty partitions required")
    for codes in (assay, exclusion):
        if codes.shape != (n,) or not np.issubdtype(codes.dtype, np.integer):
            raise ValueError("provide integer assay and exclusion codes per row")
    for groups in (assay // 2, exclusion):
        if np.intersect1d(groups[train], groups[~train]).size:
            raise ValueError("study or exclusion group crosses the partition")

    def blocks(partition):
        for key in np.unique(assay[partition]):
            rows = np.flatnonzero(partition & (assay == key))
            order = rows[np.argsort(exclusion[rows], kind="stable")]
            start = np.r_[0, 1 + np.flatnonzero(np.diff(exclusion[order]))]
            group = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(rows)]))
            width = max(32, 480_000 // len(rows))
            for lo in range(0, windows, width):
                col = slice(lo, lo + width)
                obs = measured[order, col]
                x = values[order, col].astype(np.float64, copy=True)
                x[~obs] = 0
                if not np.isfinite(x).all():
                    raise ValueError("nonfinite measured curve value")
                count = np.add.reduceat(obs, start, axis=0, dtype=np.int64)
                means = np.add.reduceat(x, start, axis=0) / np.maximum(count, 1)[..., None]
                # For a measured anchor its own group is present exactly once.
                others = np.count_nonzero(count, axis=0) - 1
                valid = obs & (others >= 3)
                reference = (means.sum(axis=0) - means) / np.maximum(others, 1)[:, None]
                x -= reference[group]
                x[~valid] = 0
                yield order, col, valid, x

    squared = np.zeros(2, dtype=np.float64)
    count = 0
    for _, _, valid, x in blocks(train):
        squared += np.einsum("ijk,ijk->k", x, x)
        count += int(valid.sum())
    if not count:
        raise ValueError("no eligible training positions")
    scale = np.maximum(np.sqrt(squared / count), 0.025)
    if not np.isfinite(scale).all():
        raise ValueError("invalid training scale")
    target = np.empty(values.shape, dtype=np.float32)
    eligible = np.empty_like(measured)
    for partition in (train, ~train):
        for rows, col, valid, x in blocks(partition):
            target[rows, col] = np.clip(x / scale, -5, 5)
            eligible[rows, col] = valid
    return target, eligible, scale
