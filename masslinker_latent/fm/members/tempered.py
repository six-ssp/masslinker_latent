"""Training-only, study-balanced reconstruction on a fixed masked epoch."""
import torch

from ..batches import Objective
from ..objectives import shared_mask
from .direct import direct_step


def _targets(graph, bank, rows, representatives, seed, objective):
    hidden = shared_mask(bank["x"][rows, :, 8], representatives,
                         generator=torch.Generator().manual_seed(seed),
                         probability=objective.mask)
    valid = bank["eligible"][rows]
    # Visibility of a member depends on its incident pathways only.
    device = graph.paths.device
    return valid & ~graph.visible(valid.to(device), hidden.to(device)).to(valid.device)


def epoch_weights(graph, bank, batches, representatives, first_seed, objective=Objective()):
    """Replay the training masks before fitting, without looking at target values.

    Batch i must use first_seed + i. Recompute for each epoch, including on
    restart. The CPU bank uses twice the study ID plus polarity as assay code.
    Return weights in bank order, with exact zeros for inactive and held-out rows.
    """
    train = bank["train"]
    if train.dtype != torch.bool or train.ndim != 1 or not train.any():
        raise ValueError("training split required")
    if bank["assay"].shape != train.shape or bank["assay"].dtype != torch.long:
        raise ValueError("integer study-polarity codes required")
    counts = torch.zeros_like(train, dtype=torch.long)
    seen = torch.zeros_like(train)
    for i, (u, v) in enumerate(batches):
        if (u.ndim != 1 or u.shape != v.shape or not len(u)
                or u.dtype != torch.long or v.dtype != torch.long):
            raise ValueError("paired index vectors required")
        for rows in (u, v):
            if rows.min() < 0 or rows.max() >= len(train) or not train[rows].all():
                raise ValueError("only training rows are permitted")
        if seen[u].any() or len(u.unique()) != len(u):
            raise ValueError("repeated anchor")
        seen[u] = True
        counts[u] = _targets(graph, bank, u, representatives, first_seed + i, objective).sum(1)
    if not torch.equal(seen, train) or not counts.any():
        raise ValueError("incomplete epoch or no eligible hidden windows")
    active = counts > 0
    _, group, sizes = torch.unique(bank["assay"][active] // 2, return_inverse=True,
                                   return_counts=True)
    w = sizes[group].double().rsqrt()
    weights = torch.zeros_like(train, dtype=torch.float64)
    weights[active] = w / w.mean()
    return weights, counts


def tempered_step(model, decoder, bank, u, v, representatives, seed, weights, counts,
                  objective=Objective()):
    """Adjust only the reconstruction gradient, preserving the original step.

    Use the original number of contributing spectra as the denominator. Dividing
    by the batch weight sum would cancel the effect on single-study batches.
    Validation must use direct_step, with no weighting or fitted study IDs.
    """
    if not model.training or not decoder.training:
        raise ValueError("use direct_step for validation")
    shape = bank["train"].shape
    if (weights.shape != shape or not weights.is_floating_point() or weights.requires_grad
            or counts.shape != shape or counts.dtype != torch.long):
        raise ValueError("expected fixed weights and counts in bank order")
    predictions = []

    def capture(_module, _inputs, output):
        predictions.append(output)

    handle = decoder.register_forward_hook(capture)
    try:
        loss, metrics = direct_step(model, decoder, bank, u, v, representatives, seed, objective)
    finally:
        handle.remove()
    pred, = predictions
    removed = _targets(decoder.members, bank, u, representatives, seed, objective)
    mass = removed.sum(1)
    w = weights[u]
    if (not torch.equal(mass, counts[u]) or not torch.isfinite(w).all()
            or (w < 0).any() or not torch.equal(w > 0, mass > 0)):
        raise ValueError("weights do not match the active masked epoch")
    error = (pred.float() - bank["target"][u].to(pred.device).float()).square().mean(-1)
    per_row = (error * removed.to(pred.device)).sum(1) / mass.to(pred.device).clamp_min(1)
    correction = ((w.to(per_row) - 1) * per_row).sum() / metrics["active"].to(pred.device).clamp_min(1)
    total = loss + correction
    return total, {**metrics, "total": total.detach(),
                   "deviation": metrics["deviation"] + correction.detach(),
                   "unweighted": metrics["deviation"]}
