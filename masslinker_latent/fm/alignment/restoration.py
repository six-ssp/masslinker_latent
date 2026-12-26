"""Matched training with a second reconstruction target on the augmented view."""
from dataclasses import replace

import torch

from .train import token_step
from ..batches import Objective
from ..objectives import dev_mim


def restoration_step(model, bank, u, v, representatives, seed, objective=Objective()):
    """Keep the agreement and physiology terms, and split reconstruction 50/50.

    The anchor is the usual masked spectrum u. The other input is an upstream
    perturbation of v, which can be a different assay from the same source.
    Its target must be the intact v. A missing measurement in the intact
    spectrum never serves as supervision. The validation objective remains
    the original three terms, with the new term reported separately.
    """
    predictions = []

    # Collect the output of the same forward pass, keeping the original
    # eligibility, split checks, paired rows and masks in token_step.
    def collect(_model, _inputs, outputs):
        predictions.append(outputs[0])

    joint = replace(objective, inv=2 * objective.inv, phys=2 * objective.phys)
    handle = model.register_forward_hook(collect)
    try:
        loss, metrics = token_step(
            model, bank, u, v, representatives, seed,
            joint if model.training else objective,
        )
    finally:
        handle.remove()

    pred, = predictions
    second = pred[len(u):]
    target = bank["z"][v].to(second.device)
    weights = target[..., 8]
    if (weights < 0).any() or not torch.isfinite(target).all():
        raise ValueError("invalid restoration targets")
    if ((weights > 0) & (bank["x"][v, :, 8].to(second.device) <= 0)).any():
        raise ValueError("an absent original measurement cannot become a target")
    restore = dev_mim(second, target[..., :8], weights)
    if model.training:
        # 0.5 * (anchor + 2 * other terms + restoration)
        loss = 0.5 * (loss + restore)

    metrics["total"] = loss.detach()
    metrics["restoration"] = restore.detach()
    return loss, metrics
