"""Apply epoch-level weights only to a second pass over matched measurements."""
import torch

from ..flow.observations import hidden_endpoints, observation_error
from .differences import common_masks, difference_error, pair_indices
from .geometry import geometry_step
from .pair_weights import weighted_pair_loss
from .profiles import scale_profiles


def balanced_step(model, head, bank, u, v, representatives, seed, weights):
    """Reproduce the delta arm, multiplying the auxiliary term per pair.

    Weights are from paired_epoch_weights for this exact order and seed.
    Keep the original, unweighted paired_step for validation and selection.
    """
    if not model.training or not head.training:
        raise ValueError("training only")
    if weights.shape != bank["train"].shape or weights.device.type != "cpu":
        raise ValueError("expected epoch weights in bank order")
    pairs = pair_indices(bank, u, True, seed + 12345)
    pairs, common, keep = common_masks(bank["measured"], pairs, seed + 39121)
    rows = pairs.flatten()
    if torch.count_nonzero(weights[u]) != len(rows) or not (weights[rows] > 0).all():
        raise ValueError("weights do not match the active pairs")
    core, stats = geometry_step(model, bank, u, v, representatives, seed)
    if not len(rows):
        aux = sum(p.flatten()[0] * 0 for p in head.parameters())
        point = diff = retained = zero = power = windows = scale = aux.detach()
    else:
        device = core.device
        common = common.repeat_interleave(2, dim=0).to(device)
        keep = keep.repeat_interleave(2, dim=0).to(device)
        pole = (bank["assay"][rows] % 2).to(device)
        x = bank["values"][rows].to(device)
        scale = weights[rows].mean()
        with torch.no_grad():
            target, active = hidden_endpoints(x, common, keep)
            observed = scale_profiles(x, keep)[..., :2]
        hidden = model.encoder(x.masked_fill(~keep[..., None], 0), keep, pole)
        condition = head.condition(hidden, pole)
        pred = head(torch.zeros_like(target), x.new_zeros(len(x)), condition)
        aux = weighted_pair_loss(pred, target, active, weights[rows].to(device))
        with torch.no_grad():
            readback = head(torch.zeros_like(target), x.new_ones(len(x)), condition)
            point = observation_error(pred, target, active)
            diff = difference_error(pred, target, active)
            retained = difference_error(readback, observed, keep)
            zero = observation_error(torch.zeros_like(pred), target, active)
            power = difference_error(torch.zeros_like(pred), target, active)
            windows = active.sum()
    total = core + .10 * aux
    stats.update(core=core.detach(), total=total.detach(), auxiliary=aux.detach(),
                 moved=0, eligible=len(rows), windows=windows, auxiliary_zero=zero,
                 recovery=point, difference=diff, retention=retained, power=power,
                 mean_pair_weight=scale)
    return total, stats
