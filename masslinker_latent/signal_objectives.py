"""Optional W-only objectives for controlled signal-retention experiments."""
import math

import numpy as np
import torch


def normalized_zero(normalizer):
    """Match EncodedDataset's float64 arithmetic followed by float32 storage."""
    mean = np.asarray(normalizer['mean'], dtype=np.float64)
    std = np.asarray(normalizer['std'], dtype=np.float64)
    if mean.shape != std.shape or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Invalid retained normalizer')
    return torch.from_numpy((-mean/std).astype(np.float32))


def w_reconstruction_loss(prediction, target, mask, valid, zero_reference,
                          visible_weight=.5, balanced=False):
    """W MSE through the unchanged latent bottleneck; optional active/zero balance.

    Active means a W vector differs from the normalized raw-zero vector. The
    target-derived partition only weights the loss and never enters the model.
    Each acquisition gives equal weight to its available active/zero strata.
    C/B outputs receive no direct loss under this experimental objective.
    """
    if (prediction.shape != target.shape or target.ndim != 3 or target.shape[-1] % 3
            or zero_reference.shape != target.shape[1:]):
        raise ValueError('Unexpected RBF shapes')
    if (mask.shape != valid.shape or valid.shape != target.shape[:2] or mask.dtype != torch.bool
            or valid.dtype != torch.bool or (mask & ~valid).any()):
        raise ValueError('Masks must select valid windows')
    if not math.isfinite(visible_weight) or not 0 <= visible_weight < 1:
        raise ValueError('visible_weight must be finite in [0,1)')
    k = target.shape[-1]//3
    t = target[..., :k].float().masked_fill(~valid[..., None], 0)
    p = prediction[..., :k].float().masked_fill(~valid[..., None], 0)
    errors = (p-t).square().mean(-1)
    baseline = t.square().mean(-1)
    active = (t != zero_reference[..., :k].to(t)).any(-1)

    def reduce(values, selected):
        if not selected.any():
            raise ValueError('Empty reconstruction target partition')
        if not balanced:
            return values[selected].mean()
        sums = torch.zeros(len(values), device=values.device, dtype=values.dtype)
        strata = torch.zeros_like(sums)
        for active_value in (False, True):
            chosen = selected & (active == active_value)
            count = chosen.sum(-1)
            present = count > 0
            sums = sums + values.masked_fill(~chosen, 0).sum(-1)/count.clamp_min(1)
            strata = strata + present
        return (sums/strata.clamp_min(1))[selected.any(-1)].mean()

    visible = valid & ~mask
    masked_loss, visible_loss = reduce(errors, mask), reduce(errors, visible)
    loss = (1-visible_weight)*masked_loss + visible_weight*visible_loss
    return loss, dict(masked_loss=masked_loss.detach(), masked_mse=masked_loss.detach(),
        masked_baseline=reduce(baseline, mask).detach(), masked_count=int(mask.sum())*k,
        visible_loss=visible_loss.detach(), visible_mse=visible_loss.detach(),
        visible_baseline=reduce(baseline, visible).detach(), visible_count=int(visible.sum())*k)
