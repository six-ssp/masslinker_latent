"""Add within-study clean/masked specimen discrimination to the metabolic latent.

Uses the existing sampler's distinct-source microbatches as separate negative
pools. No disease labels, extra projection head, or input-to-latent bypass.
"""
import math

import torch
from torch.nn import functional as F

from .member_packed_objective_v3 import packed_loss


def view_discrimination(clean, masked, sizes, temperature=.1):
    if (clean.ndim != 3 or clean.shape != masked.shape
            or clean.device != masked.device or not sizes
            or any(type(n) is not int or n < 2 for n in sizes)
            or sum(sizes) != len(clean)):
        raise ValueError('Aligned token latents and distinct-source microbatches required')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    a = F.normalize(clean.float().mean(1), dim=-1)
    b = F.normalize(masked.float().mean(1), dim=-1)
    if not bool(torch.stack([torch.isfinite(a).all(), torch.isfinite(b).all()]).all()):
        raise FloatingPointError('Nonfinite mean latent')
    losses = []
    offset = 0
    for n in sizes:
        sl = slice(offset, offset+n)
        logits = a[sl] @ b[sl].T / temperature
        identity = torch.arange(n, device=clean.device)
        loss = .5*(F.cross_entropy(logits, identity)
                   + F.cross_entropy(logits.T, identity))/math.log(n)
        losses.append(loss)
        offset += n
    return torch.stack(losses).mean()


def packed_view_loss(model, batches, device, *, view_weight, temperature=.1):
    if view_weight not in (0., 1.):
        raise ValueError('Predeclared control/candidate weight 0 or 1 required')
    captured = []

    def forward(*args):
        output = model(*args)
        captured.append(output[1])
        return output

    terms = packed_loss(forward, batches, device)
    if len(captured) != 1:
        raise RuntimeError('Expected one packed clean/masked encoder call')
    sizes = [len(batch[0]) for batch in batches]
    n = sum(sizes)
    latent = captured[0]
    if len(latent) != 2*n:
        raise ValueError('Packed encoder view ordering changed')
    contrastive = view_discrimination(latent[:n], latent[n:], sizes, temperature)
    terms['view_nce'] = contrastive
    if view_weight:
        terms['loss'] = terms['loss'] + contrastive
    return terms
