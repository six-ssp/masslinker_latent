"""Paired measurements for training, with no query-time reference or pair IDs."""
import numpy as np
import torch

from ..flow.observations import hidden_endpoints, observation_error
from .geometry import geometry_step
from .profiles import scale_profiles


def pair_indices(bank, rows, training, seed):
    """Disjoint within-assay pairs of unrelated sources from one anchor batch.

    Randomly order exclusion groups and split opposite halves. Drop the
    middle row for odd counts and any pairs that share an exclusion or source.
    These indices and all split/assay metadata remain on the CPU.
    """
    if (rows.ndim != 1 or not len(rows) or rows.dtype != torch.long
            or rows.device.type != "cpu" or len(rows.unique()) != len(rows)
            or rows.min() < 0 or rows.max() >= len(bank["train"])):
        raise ValueError("expected distinct valid CPU anchor indices")
    if not (bank["train"][rows] == training).all():
        raise ValueError("wrong partition")
    a, e, s = (bank[key][rows].numpy() for key in ("assay", "excl", "source"))
    rng = np.random.default_rng(seed)
    groups, inverse = np.unique(e, return_inverse=True)
    order = np.lexsort((rng.random(len(rows)), rng.random(len(groups))[inverse], a))
    pairs = []
    for ix in np.split(order, np.flatnonzero(np.diff(a[order])) + 1):
        n = len(ix) // 2
        if n:
            left, right = ix[:n], ix[-n:]
            ok = (e[left] != e[right]) & (s[left] != s[right])
            pairs.append(np.stack((left[ok], right[ok]), axis=1))
    if not pairs:
        return rows.new_empty((0, 2))
    return rows[torch.from_numpy(np.concatenate(pairs))]


def common_masks(measured, pairs, seed):
    """Keep at least eight common windows and hide 30% rounded down if possible."""
    if (measured.dtype != torch.bool or measured.ndim != 2
            or measured.device.type != "cpu" or pairs.device.type != "cpu"
            or pairs.dtype != torch.long or pairs.ndim != 2 or pairs.shape[1] != 2
            or (pairs < 0).any() or (pairs >= len(measured)).any()
            or pairs.numel() != pairs.unique().numel()):
        raise ValueError("expected disjoint pairs and Boolean CPU support")
    common = measured[pairs].all(dim=1)
    eligible = common.sum(dim=1) >= 9
    common = common[eligible]
    n = common.sum(dim=1)
    hide = torch.minimum(n - 8, 3 * n // 10)
    keys = torch.rand(common.shape, generator=torch.Generator().manual_seed(seed))
    order = keys.masked_fill(~common, 2).argsort(dim=1)
    selected = torch.arange(common.shape[1])[None, :] < hide[:, None]
    hidden = torch.zeros_like(common).scatter_(1, order, selected)
    return pairs[eligible], common, common & ~hidden


def difference_error(pred, truth, support):
    """Half the mean squared error of (A - B), using adjacent matched rows.

    Half makes the expected scale equal to single-row error for independent
    zero-mean errors with equal variances. Do not fit a variance per study.
    """
    if (pred.ndim != 3 or len(pred) % 2 or truth.shape != pred.shape
            or support.shape != pred.shape[:2] or support.dtype != torch.bool
            or not torch.equal(support[::2], support[1::2])):
        raise ValueError("expected consecutive pairs with identical support")
    delta = (pred - truth).masked_fill(~support[..., None], 0)
    residual = delta[::2] - delta[1::2]
    return observation_error(residual, torch.zeros_like(residual), support[::2]) / 2


def paired_step(model, head, bank, u, v, representatives, seed, *, mode, weight=.10):
    """Keep the original paired-view loss and add a separate common-mask pass.

    The same hidden point loss is used in all arms. Half the auxiliary weight
    can instead target differences on hidden or on visible measurements. The
    latter is explicitly a retention task. Its targets never enter the hidden
    position score. An individual spectrum is still sufficient at inference.
    """
    if mode not in ("point", "delta", "visible"):
        raise ValueError("unknown paired objective")
    pairs = pair_indices(bank, u, model.training, seed + 12345)
    pairs, common, keep = common_masks(bank["measured"], pairs, seed + 39121)
    core, stats = geometry_step(model, bank, u, v, representatives, seed)
    device = core.device
    rows = pairs.flatten()
    if not len(rows):
        aux = sum(p.flatten()[0] * 0 for p in head.parameters())
        point = diff = retained = zero = power = swap = aux.detach()
        windows = core.new_zeros(())
    else:
        common = common.repeat_interleave(2, dim=0).to(device)
        keep = keep.repeat_interleave(2, dim=0).to(device)
        pole = (bank["assay"][rows] % 2).to(device)
        x = bank["values"][rows].to(device)
        with torch.no_grad():
            target, active = hidden_endpoints(x, common, keep)
            observed = scale_profiles(x, keep)[..., :2]
        # Discard every non-visible value before *any* feature projection.
        z = model.encoder(x.masked_fill(~keep[..., None], 0), keep, pole)
        condition = head.condition(z, pole)
        # No noise or target values enter either call. The time coordinate
        # distinguishes the hidden and visible tasks for the shared head.
        pred = head(torch.zeros_like(target), x.new_zeros(len(x)), condition)
        reconstruction = head(torch.zeros_like(target), x.new_ones(len(x)), condition)
        point = observation_error(pred, target, active)
        diff = difference_error(pred, target, active)
        retained = difference_error(reconstruction, observed, keep)
        secondary = {"point": point, "delta": diff, "visible": retained}[mode]
        aux = (point + secondary) / 2
        with torch.no_grad():
            zero = observation_error(torch.zeros_like(pred), target, active)
            power = difference_error(torch.zeros_like(pred), target, active)
            swap = observation_error(pred.view(len(pairs), 2, *pred.shape[1:]).flip(1).flatten(0, 1),
                                     target, active)
            windows = active.sum()
    total = core + weight * aux
    stats.update(core=core.detach(), total=total.detach(), auxiliary=aux.detach(),
                 moved=0, eligible=len(rows), windows=windows, auxiliary_zero=zero,
                 paired_rows=len(rows), matched=point.detach(), mismatched=swap,
                 recovery=point.detach(), difference=diff.detach(),
                 retention=retained.detach(), power=power)
    return total, stats
