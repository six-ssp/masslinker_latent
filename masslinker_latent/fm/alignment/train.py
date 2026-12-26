"""Reproduce the token-aligned CPU experiment from an audited, local bank.

Use check_split before the first batch. Keep the optimizer state between the
initial epoch and its nine-epoch continuation. No clinical inputs are used.
"""
import math

import torch

from . import token_invariance
from ..batches import Objective, check_split, paired_batches
from ..model import Pretraining
from ..objectives import dev_mim, physiology, shared_mask


class TokenPretraining(Pretraining):
    """Keep the initialization and checkpoint layout of the QC control."""

    def forward(self, x, coverage, polarity, mask):
        states, qc = self.encoder.encode(x, coverage, polarity, mask)
        attrs = torch.cat([head(qc[:, i]) for i, head in enumerate(self.heads.values())], -1)
        return self.deviation(states), states, attrs


def learning_rate(epoch, step, steps):
    """One initial epoch, followed by a separate warm restart over nine epochs."""
    if not 1 <= epoch <= 10 or not 0 <= step < steps:
        raise ValueError("use a one-based epoch in 1..10 and a zero-based step")
    if epoch == 1:
        p = step / steps
        peak, warmup = 0.0004, min(1., .06 + p / .06)
    else:
        p = (epoch - 2 + step / steps) / 9
        peak, warmup = 0.0002, min(1., .2 + p / .04)
    return peak * warmup * (.10 + .90 * (1 + math.cos(math.pi * p)) / 2)


def token_step(model, bank, u, v, representatives, seed, objective=Objective()):
    """Compute all three losses, masking supported aliases together on side A."""
    n = len(u)
    if n == 0 or u.shape != (n,) or v.shape != (n,):
        raise ValueError("expected two nonempty index vectors of equal size")
    for idx in (u, v):
        if idx.dtype != torch.long or idx.min() < 0 or idx.max() >= len(bank["train"]):
            raise ValueError("invalid bank index")
        if not (bank["train"][idx] == model.training).all():
            raise ValueError("wrong training or validation partition")
    for name in ("source", "excl"):
        if not torch.equal(bank[name][u], bank[name][v]):
            raise ValueError(f"positive pair crosses {name} groups")
    if not torch.equal(bank["assay"][u] // 2, bank["assay"][v] // 2):
        raise ValueError("positive pair crossed a study boundary")

    device = next(model.parameters()).device
    mask = shared_mask(
        bank["x"][u, :, 8], representatives,
        generator=torch.Generator().manual_seed(seed), probability=objective.mask,
    )
    hide = torch.cat((mask, torch.zeros_like(mask))).to(device)
    x = torch.cat((bank["x"][u], bank["aug"][v])).to(device)
    coverage = torch.cat((bank["c"][u], bank["c2"][v])).to(device)
    a, b = bank["assay"][u].to(device), bank["assay"][v].to(device)
    z, y = bank["z"][u].to(device), bank["y"][u].to(device)

    pred, h, attr = model(x, coverage, torch.cat((a, b)) % 2, hide)
    weights = hide[:n] * z[..., 8]
    mse = dev_mim(pred[:n], z[..., :8], weights)
    inv = token_invariance(
        h[:n], h[n:], (x[:n, :, 8] > 0) & ~hide[:n], x[n:, :, 8] > 0,
        bank["excl"][u].to(device), a, b,
    )
    terms = physiology(attr[:n], y[:, :3], y[:, 3:])
    aux = terms.sum() / (y[:, 3:].sum(0) > 0).sum().clamp_min(1)
    loss = mse + objective.inv * inv + objective.phys * aux
    return loss, {
        "total": loss.detach(), "deviation": mse.detach(), "invariance": inv.detach(),
        "zero": dev_mim(torch.zeros_like(pred[:n]), z[..., :8], weights),
        "physiology": aux.detach(), "cross": (a != b).float().mean(),
        "masked_targets": (weights > 0).float().mean(),
    }


def run_epoch(model, bank, representatives, epoch, *, optimizer=None, seed=20261226, batch=64):
    """Train when given an optimizer. Validation always repeats the same pairs and mask."""
    if not 1 <= epoch <= 10 or batch < 1:
        raise ValueError("invalid epoch or batch size")
    # Run the full split/alias audit once per call, before any parameter changes.
    check_split(bank, representatives)
    training = optimizer is not None
    model.train(training)
    parts = list(paired_batches(bank, training, epoch, batch, seed))
    totals = {}
    count = 0
    with torch.set_grad_enabled(training):
        for j, (u, v) in enumerate(parts):
            if training:
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(epoch, j, len(parts))
            draw = seed + 100000 * (epoch if training else 0) + j
            loss, metrics = token_step(model, bank, u, v, representatives, draw)
            if not all(torch.isfinite(t) for t in metrics.values()):
                raise FloatingPointError("nonfinite token training metric")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
            count += len(u)
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.) + len(u) * float(value)
    return {"n": count, **{key: value / count for key, value in totals.items()}}
