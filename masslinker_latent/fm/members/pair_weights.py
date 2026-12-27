"""Study weights for the paired auxiliary loss, computed from training masks."""
import numpy as np
import torch

from .differences import pair_indices


def study_weights(counts):
    """Map integer [batch, study] pair counts to weights with an epoch mean of 1.

    Each nonempty batch contributes one unit before weighting. Temper the
    resulting study exposure, cap multipliers at three, and give absent
    studies zero weight. The number of active batches is preserved in total.
    """
    counts = np.asarray(counts)
    if counts.ndim != 2 or counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError("expected nonnegative integer pair counts")
    counts = counts.astype(np.float64)
    total = counts.sum(1)
    active = total > 0
    exposure = (counts[active] / total[active, None]).sum(0)
    seen = exposure > 0
    result = np.zeros_like(exposure)
    if not seen.any():
        return result
    e = exposure[seen]
    root = np.sqrt(e)
    lo, hi = 0., 3 * root.max()
    for _ in range(70):
        mid = (lo + hi) / 2
        if np.sum(np.minimum(3., mid / root) * e) < e.sum():
            lo = mid
        else:
            hi = mid
    result[seen] = np.minimum(3., hi / root)
    return result


def paired_epoch_weights(bank, batches, first_seed):
    """Return CPU row weights for the exact anchor order of a training epoch.

    The seed passed to paired_step for batch j must be first_seed + j.
    Compute eligibility without sorting the hidden positions. A common
    mask can hide a window iff at least nine positions were measured.
    Bank rows with no eligible partner, including validation, receive zero.
    """
    train, assay, mask = (bank[k] for k in ("train", "assay", "measured"))
    if (train.dtype != torch.bool or train.ndim != 1 or not train.any()
            or assay.shape != train.shape or assay.dtype != torch.long
            or mask.ndim != 2 or len(mask) != len(train) or mask.dtype != torch.bool
            or any(x.device.type != "cpu" for x in (train, assay, mask))):
        raise ValueError("expected CPU split, assay codes and measured windows")
    study = torch.zeros_like(assay)
    groups, codes = torch.unique(assay[train] // 2, return_inverse=True)
    study[train] = codes
    used = torch.zeros_like(train)
    paired = torch.zeros_like(train)
    counts = []
    for j, (u, _) in enumerate(batches):
        pairs = pair_indices(bank, u, True, first_seed + j + 12345)
        if used[u].any():
            raise ValueError("training anchor repeated")
        used[u] = True
        pairs = pairs[mask[pairs].all(1).sum(1) >= 9]
        paired[pairs.flatten()] = True
        counts.append(torch.bincount(study[pairs[:, 0]], minlength=len(groups)))
    if not torch.equal(used, train):
        raise ValueError("incomplete training epoch")
    factors = torch.from_numpy(study_weights(torch.stack(counts).numpy()))
    weights = torch.zeros(len(train), dtype=torch.float64)
    weights[paired] = factors[study[paired]]
    return weights


def weighted_pair_loss(pred, truth, active, weights):
    """Return the weighted delta-arm auxiliary term using the original pair count.

    Pass consecutive rows (A, B) on one device. Each pair must have equal
    weights and identical nonempty targets. No within-batch renormalization.
    """
    if (pred.shape != truth.shape or pred.ndim != 3 or len(pred) % 2
            or not len(pred) or active.shape != pred.shape[:2]
            or active.dtype != torch.bool or not active.any(1).all()
            or weights.shape != (len(pred),) or not torch.isfinite(weights).all()
            or (weights <= 0).any() or (weights > 3).any()
            or not torch.equal(active[::2], active[1::2])
            or not torch.equal(weights[::2], weights[1::2])):
        raise ValueError("invalid paired targets or weights")
    err = (pred - truth).masked_fill(~active[..., None], 0)
    left, right = err[::2], err[1::2]
    cells = (left.square() + right.square() + (left - right).square()) / 4
    per_pair = cells.mean(-1).sum(1) / active[::2].sum(1)
    return (weights[::2].to(per_pair) * per_pair).mean()
