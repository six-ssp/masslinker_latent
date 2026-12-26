"""Direct, training-only prediction of held-out member deviations."""
import torch

from ..alignment import token_invariance
from ..batches import Objective
from ..objectives import dev_mim, physiology, shared_mask


def direct_step(model, decoder, bank, u, v, representatives, seed, objective=Objective()):
    """Replace the pathway summary target with one loss per removed window.

    The caller supplies aligned [spectrum, window, 2] deviations and a boolean
    eligibility matrix. Compute references within each partition and assay
    excluding the entire source group. Fit channel scales on training only.
    Neither references nor targets enter the encoder or the mask sampler.
    The unmasked partner contributes to invariance only.
    """
    n = len(u)
    if not n or u.shape != (n,) or v.shape != (n,):
        raise ValueError("two equally sized index vectors required")
    graph = model.encoder.members
    if decoder.members is not graph or model.training != decoder.training:
        raise ValueError("decoder must share the active encoder graph and mode")
    for idx in (u, v):
        if idx.dtype != torch.long or idx.min() < 0 or idx.max() >= len(bank["train"]):
            raise ValueError("invalid member batch index")
        if not (bank["train"][idx] == model.training).all():
            raise ValueError("wrong partition")
    a, b = bank["assay"][u], bank["assay"][v]
    if not torch.equal(a // 2, b // 2) or any(
        not torch.equal(bank[k][u], bank[k][v]) for k in ("source", "excl")
    ):
        raise ValueError("unmatched pair")
    measured, partner = bank["measured"][u], bank["keep"][v]
    if (partner & ~bank["measured"][v]).any():
        raise ValueError("augmentation cannot introduce an observation")
    shape = (len(bank["train"]), graph.n_windows)
    target, eligible = bank["target"], bank["eligible"]
    if (target.shape != (*shape, 2) or not target.is_floating_point()
            or eligible.shape != shape or eligible.dtype != torch.bool
            or target.requires_grad):
        raise ValueError("incorrect or differentiable supervision")
    truth, valid = target[u], eligible[u]
    if (valid & ~measured).any() or not torch.isfinite(truth).all() or truth[~valid].any():
        raise ValueError("invalid target or nonzero fill")

    mask = shared_mask(bank["x"][u, :, 8], representatives,
                       generator=torch.Generator().manual_seed(seed),
                       probability=objective.mask)
    removed = valid & ~graph.visible(measured.to(graph.paths.device),
                                     mask.to(graph.paths.device)).to(valid.device)
    device = next(model.parameters()).device
    x = bank["values"][torch.cat((u, v))].to(device)
    support = torch.cat((measured, partner)).to(device)
    hidden = torch.cat((mask, torch.zeros_like(mask))).to(device)
    a, b = a.to(device), b.to(device)
    _, h, observed, attrs = model(x, support, torch.cat((a, b)) % 2, hidden)
    pred = decoder(h[:n])
    weights, truth = removed.to(device, dtype=torch.float32), truth.to(device)
    mse = dev_mim(pred, truth, weights)
    inv = token_invariance(h[:n], h[n:], observed[:n], observed[n:],
                           bank["excl"][u].to(device), a, b)
    y = bank["y"][u].to(device)
    terms = physiology(attrs[:n], y[:, :3], y[:, 3:])
    aux = terms.sum() / (y[:, 3:].sum(0) > 0).sum().clamp_min(1)
    loss = mse + objective.inv * inv + objective.phys * aux
    return loss, {
        "total": loss.detach(), "deviation": mse.detach(), "invariance": inv.detach(),
        "zero": dev_mim(torch.zeros_like(pred), truth, weights),
        "physiology": aux.detach(), "cross": (a != b).float().mean(),
        "masked_targets": weights.mean(), "active": removed.any(1).sum(),
    }
