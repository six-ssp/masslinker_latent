"""Study-conditioned losses. None of these targets are used at inference."""
import torch
from torch.nn import functional as F


def shared_mask(support, representatives, *, generator=None, probability=0.25):
    """Identical pathway member sets share the same Bernoulli draw."""
    if support.ndim != 2 or representatives.shape != support.shape[1:]:
        raise ValueError("provide a representative row index per pathway")
    flag = torch.rand(support.shape, generator=generator, device=support.device) < probability
    return flag.index_select(1, representatives) & (support > 0)


def dev_mim(pred, target, weights):
    """For each spectrum, average masked errors over eligible observed paths."""
    mass = weights.sum(1)
    error = (pred.float() - target.float()).square().mean(-1)
    per_sample = (weights * error).sum(1) / mass.clamp_min(1e-8)
    return per_sample.sum() / (mass > 0).sum().clamp_min(1)


def physiology(pred, values, weights):
    """Return three separate terms. Missing columns have zero gradient."""
    err = F.smooth_l1_loss(pred.float(), values.masked_fill(weights == 0, 0), reduction="none")
    return (err * weights).sum(0) / weights.sum(0).clamp_min(1e-8)


def invariance(a, b, exclusion_id, assay_a, assay_b, temperature=0.14):
    """Symmetric InfoNCE. Only compete against independent sources in the
    matched candidate's study and polarity. Empty negative sets contribute zero.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    with torch.autocast(device_type=a.device.type, enabled=False):
        dots = F.normalize(a.float(), dim=1) @ F.normalize(b.float(), dim=1).T
        logits = dots / temperature
    distinct = exclusion_id[:, None] != exclusion_id[None, :]
    eye = torch.eye(len(a), device=a.device, dtype=torch.bool)

    def loss(score, assay):
        neg = distinct & (assay[:, None] == assay[None, :])
        valid = neg.any(1)
        valid_scores = score.masked_fill(~(neg | eye), -torch.inf)
        term = valid_scores.logsumexp(1) - score.diagonal()
        return (term * valid).sum() / valid.sum().clamp_min(1)

    return 0.5 * (loss(logits, assay_b) + loss(logits.T, assay_a))
