"""Alignment directly on observed pathway tokens without a QC projection."""
import torch
from torch.nn import functional as F


def _center(states, support, assay):
    """Remove pathway/assay offsets within each branch for the loss only."""
    _, inverse = torch.unique(assay, return_inverse=True)
    which = F.one_hot(inverse).float().T
    masked = states.float().masked_fill(~support[..., None], 0)
    sums = which @ masked.flatten(1)
    n = which @ support.float()
    valid = support & (n[inverse] >= 2)
    mu = sums.reshape(-1, *states.shape[1:]) / n.clamp_min(1)[..., None]
    z = (masked - mu[inverse]).masked_fill(~valid[..., None], 0)
    return F.normalize(z, dim=2, eps=1e-5), valid


def token_invariance(a, b, observed_a, observed_b, exclusion, assay_a, assay_b,
                     temperature=0.14):
    """Average token cosine over pairwise intersections of supported positions.

    Exclude other sources from inappropriate assay strata and remove overlaps
    below two positions. Alignment statistics never enter inference.
    """
    with torch.autocast(device_type=a.device.type, enabled=False):
        x, m = _center(a, observed_a, assay_a)
        y, n = _center(b, observed_b, assay_b)
        count = m.float() @ n.float().T
        score = (x.flatten(1) @ y.flatten(1).T) / count.clamp_min(1)
        score = score / temperature
        eligible = count >= 2
        distinct = exclusion[:, None] != exclusion[None, :]
        eye = torch.eye(len(a), device=a.device, dtype=torch.bool)

        def direction(z, matches, assay):
            neg = distinct & matches & (assay[:, None] == assay[None, :])
            use = matches.diagonal() & neg.any(1)
            terms = z.masked_fill(~(neg | eye), -torch.inf).logsumexp(1) - z.diagonal()
            return (terms * use).sum() / use.sum().clamp_min(1)

        return 0.5 * (direction(score, eligible, assay_b) + direction(score.T, eligible.T, assay_a))
