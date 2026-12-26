"""Preserve within-assay profile similarities in the final named pathway states."""

import torch
from torch.nn import functional as F

from ..batches import Objective
from .objective import member_step
from .profiles import scale_profiles


def geometry_loss(reference, states, strata, exclusion):
    """Mean dissimilarity of off-diagonal cosine patterns within each stratum.

    Each row is one masked or augmented view. Group by study, polarity and
    view type. Drop self-pairs and related pairs. A stratum needs at least
    four distinct exclusion groups and a nonconstant reference. Average the
    stratum losses in proportion to their eligible pair counts. Centering
    here is for training diagnostics and gradients only, never inference.
    """
    n = len(reference)
    if (not n or reference.ndim != 2 or states.ndim != 3
            or states.shape[:2] != (n, 256)
            or not reference.is_floating_point() or not states.is_floating_point()
            or any(x.dtype != torch.long or x.shape != (n,) for x in (strata, exclusion))):
        raise ValueError("expected profiles, named pathway states and two ID vectors")
    with torch.autocast(device_type=states.device.type, enabled=False):
        same = strata[:, None] == strata[None, :]
        related = exclusion[:, None] == exclusion[None, :]
        distinct = (same.float() @ (same & related).sum(1).float().reciprocal()).round()
        pairs = same & ~related & (distinct[:, None] >= 4)
        # Per-row grouping avoids using an assay ID to size a tensor.
        means = F.normalize(same.float(), p=1, dim=1)
        counts = pairs.sum(1).float()
        totals = same.float() @ counts

        def pattern(x):
            x = x.float().flatten(1)
            x = x - x[same.long().argmax(1)]
            z = F.normalize(x - means @ x, dim=1, eps=1e-5)
            sim = (z @ z.T).masked_fill(~pairs, 0)
            center = (same.float() @ sim.sum(1)) / totals.clamp_min(1)
            return (sim - center[:, None]).masked_fill(~pairs, 0)

        a, b = pattern(reference.detach()), pattern(states)

        def pool(x):
            return same.float() @ x.sum(1)

        energy = pool(a.square())
        denominator = (energy.clamp_min(1e-8) * pool(b.square()).clamp_min(1e-8)).sqrt()
        per_group = 1 - (pool(a * b) / denominator).clamp(-1, 1)
        weights = counts * (energy > 1e-8)
        return (per_group * weights).sum() / weights.sum().clamp_min(1)


def geometry_step(model, bank, u, v, representatives, seed, objective=Objective()):
    """Add within-view geometry to the unchanged paired invariance objective.

    The temporary hook observes the one forward pass from member_step. The
    reference sees exactly the same globally hidden windows as the encoder.
    No extra trainable projection, unmasked teacher or clinical label is used.
    """
    captured = []

    def observe(module, args, output):
        values, measured, _, hidden = args
        with torch.no_grad():
            visible = module.encoder.members.visible(measured, hidden)
            x = scale_profiles(values, visible).flatten(1)
        captured.append((x, output[1]))

    with model.register_forward_hook(observe):
        base, metrics = member_step(model, bank, u, v, representatives, seed, objective)
    (x, states), = captured
    index = torch.cat((u, v))
    branch = torch.cat((torch.zeros_like(u), torch.ones_like(v)))
    strata = 2 * bank["assay"][index] + branch
    related = bank["excl"][index]
    loss = geometry_loss(x, states, strata.to(states.device), related.to(states.device))
    total = base + objective.inv * loss
    metrics.update(geometry=loss.detach(), total=total.detach(), original=base.detach())
    return total, metrics
