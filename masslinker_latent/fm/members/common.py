"""Transfer within-assay curve similarity on intersections of measured windows."""

import torch
from torch.nn import functional as F

from ..batches import Objective
from .objective import member_step


@torch.no_grad()
def common_reference(values, visible):
    """Return mean channel correlation and joint counts for each pair.

    All moments, including both means, depend only on the intersection.
    Floor the population standard deviations as in scale_profiles. A flat
    channel contributes zero and the denominator remains five. The counts
    are for eligibility only. Zero is a valid observed value.
    """
    if (values.ndim != 3 or values.shape[2] != 5 or not values.is_floating_point()
            or visible.shape != values.shape[:2] or visible.dtype != torch.bool):
        raise ValueError("expected five measurements and boolean support")
    x = values.double().masked_fill(~visible[..., None], 0).permute(2, 0, 1)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite visible measurement")
    keep = visible.double()
    count = keep @ keep.T
    n = count.clamp_min(1)
    sums = x @ keep.T
    squares = x.square() @ keep.T - sums.square() / n
    products = x @ x.transpose(1, 2) - sums * sums.transpose(1, 2) / n
    floor = x.new_tensor([.025, .01, .01, .01, .01])[:, None, None]
    scale = torch.maximum(squares, n * floor.square())
    corr = products / (scale * scale.transpose(1, 2)).sqrt()
    return corr.clamp(-1, 1).mean(0).float(), count.long()


def common_loss(values, visible, states, strata, exclusion):
    """Match pair patterns among unrelated views in the same assay and branch.

    Require eight joint measurements per pair. Center the student on active
    members of its own stratum. Require four distinct contributing groups.
    Weight stratum correlations by the number of eligible pairs, skipping
    constant targets. No pairwise information is needed for inference.
    """
    n = len(values)
    if (not n or states.ndim != 3 or states.shape[:2] != (n, 256)
            or not states.is_floating_point()
            or any(t.dtype != torch.long or t.shape != (n,) for t in (strata, exclusion))):
        raise ValueError("expected named states and two group vectors")
    with torch.autocast(device_type=states.device.type, enabled=False):
        target, count = common_reference(values, visible)
        same = strata[:, None] == strata[None, :]
        related = exclusion[:, None] == exclusion[None, :]
        pairs = same & ~related & (count >= 8)
        active = pairs.any(1)
        members = same & active[None, :]
        repeats = (members & related).sum(1).clamp_min(1).float()
        groups = (members.float() @ repeats.reciprocal()).round()
        pairs = pairs & (groups[:, None] >= 4)
        weights = pairs.sum(1).float()
        blocks = same.float()
        totals = (blocks @ weights).clamp_min(1)

        x = states.float().flatten(1)
        x = x - x[members.long().argmax(1)]
        z = F.normalize(x - F.normalize(members.float(), p=1, dim=1) @ x, dim=1, eps=1e-5)

        def pool(matrix):
            return blocks @ matrix.sum(1)

        def center(matrix):
            mean = pool(matrix.masked_fill(~pairs, 0)) / totals
            return (matrix - mean[:, None]).masked_fill(~pairs, 0)

        a, b = center(target), center(z @ z.T)
        energy = pool(a.square())
        norm = (energy.clamp_min(1e-8) * pool(b.square()).clamp_min(1e-8)).sqrt()
        loss = 1 - (pool(a * b) / norm).clamp(-1, 1)
        weights = weights * (energy > 1e-8)
        return (loss * weights).sum() / weights.sum().clamp_min(1)


def common_step(model, bank, u, v, representatives, seed, objective=Objective()):
    """Use the exact post-mask measurements of member_step in one forward pass."""
    captured = []

    def observe(module, args, output):
        values, measured, _, hidden = args
        visible = module.encoder.members.visible(measured, hidden)
        captured.append((values, visible, output[1]))

    with model.register_forward_hook(observe):
        base, metrics = member_step(model, bank, u, v, representatives, seed, objective)
    (values, visible, states), = captured
    index = torch.cat((u, v))
    branch = torch.cat((torch.zeros_like(u), torch.ones_like(v)))
    strata = 2 * bank["assay"][index] + branch
    related = bank["excl"][index]
    loss = common_loss(values, visible, states, strata.to(states.device), related.to(states.device))
    total = base + objective.inv * loss
    metrics.update(geometry=loss.detach(), total=total.detach(), original=base.detach())
    return total, metrics
