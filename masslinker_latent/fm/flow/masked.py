"""Masked, within-stratum transport for two-channel window targets."""

import numpy as np
import torch


@torch.no_grad()
def masked_noise_order(noise: torch.Tensor, target: torch.Tensor,
                       active: torch.Tensor, strata: torch.Tensor) -> torch.Tensor:
    """Return noise indices minimizing the sum of per-target mean squared errors.

    For float32 inputs [N, W, 2], row i scores noise[j] on active[i] only,
    averaging over both channels and all selected windows. Strata are int64
    identifiers. Empty rows keep their own noise and cannot donate it.
    Use noise[order] without permuting targets, masks or conditions.
    """
    from scipy.optimize import linear_sum_assignment

    tensors = (noise, target, active, strata)
    if (not all(isinstance(x, torch.Tensor) and x.layout == torch.strided for x in tensors)
            or noise.ndim != 3 or noise.shape[-1] != 2 or target.shape != noise.shape
            or noise.dtype != torch.float32 or target.dtype != torch.float32
            or active.dtype != torch.bool or active.shape != noise.shape[:2]
            or strata.dtype != torch.long or strata.shape != (len(noise),)
            or noise.device.type not in ("cpu", "cuda")
            or any(x.device != noise.device for x in tensors)):
        raise ValueError("expected same-device float32 [N,W,2], bool [N,W] and int64 [N]")

    n = len(noise)
    if not n or not noise.shape[1]:
        return torch.arange(n, device=noise.device)

    # Mask before arithmetic. A donor may be scored at a window absent from
    # its own target, so validate noise on the recipient's support instead.
    x = target.double().masked_fill_(~active[..., None], 0)
    invalid = ~torch.isfinite(noise).all(-1)
    y = noise.double().masked_fill_(invalid[..., None], 0)
    weights = active.double()
    count = active.sum(dim=1)

    # Three squared-distance terms via matrix products, O(NW + N²) storage.
    # The noise norm varies with both i and j and cannot be dropped.
    cost = weights @ y.square().sum(-1).T
    cost.add_(x.square().sum((1, 2))[:, None])
    cost.addmm_(x.flatten(1), y.flatten(1).T, alpha=-2)
    cost.clamp_min_(0).div_(2 * count.clamp_min(1)[:, None])
    cost.masked_fill_((weights @ invalid.double().T) > 0, float("nan"))

    # One contiguous device-to-host copy, preserving all 64 bits of group IDs.
    packed = torch.cat((cost.view(torch.int64), strata[:, None], count[:, None]), dim=1)
    host = packed.cpu().numpy()
    costs = host[:, :n].view(np.float64)
    labels, used = host[:, n], host[:, n + 1] > 0
    order = np.arange(n, dtype=np.int64)
    for key in np.unique(labels[used]):
        ids = np.flatnonzero(used & (labels == key))
        block = costs[np.ix_(ids, ids)]
        if not np.isfinite(block).all():
            raise ValueError("nonfinite value on a scored window")
        if len(ids) > 1:
            rows, columns = linear_sum_assignment(block)
            order[ids[rows]] = ids[columns]
    return torch.from_numpy(order).to(noise.device)
