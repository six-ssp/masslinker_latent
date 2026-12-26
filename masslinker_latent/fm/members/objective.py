"""Pretraining on per-member observations. No clinical readout here."""
import torch
from torch import nn

from ..alignment import token_invariance
from ..batches import Objective
from ..objectives import dev_mim, physiology, shared_mask
from .encoder import MemberFM


class MemberPretraining(nn.Module):
    def __init__(self, hsa, membership, width=128, layers=4):
        super().__init__()
        self.encoder = MemberFM(hsa, membership, width, layers)
        self.deviation = nn.Linear(width, 8)
        self.heads = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
            for k in ("age", "sex", "gender")
        })

    def forward(self, values, measured, polarity, mask):
        h, qc, observed = self.encoder.encode(values, measured, polarity, mask)
        attrs = torch.cat([head(qc[:, i]) for i, head in enumerate(self.heads.values())], -1)
        return self.deviation(h), h, observed, attrs


def member_step(model, bank, u, v, representatives, seed, objective=Objective()):
    """A is masked globally, B uses only the windows retained by its augmentation.

    Inputs are packed in exactly the same row order as the validated bank.
    Only the old support column defines the common target mask. No local
    contrast or study statistic enters the forward pass.
    """
    n = len(u)
    if not n or u.shape != (n,) or v.shape != (n,):
        raise ValueError("two equally sized index vectors required")
    for idx in (u, v):
        if idx.dtype != torch.long or idx.min() < 0 or idx.max() >= len(bank["train"]):
            raise ValueError("invalid member batch index")
        if not (bank["train"][idx] == model.training).all():
            raise ValueError("wrong partition")
    for key in ("source", "excl"):
        if not torch.equal(bank[key][u], bank[key][v]):
            raise ValueError("unmatched pair")
    a, b = bank["assay"][u], bank["assay"][v]
    if not torch.equal(a // 2, b // 2):
        raise ValueError("different studies")
    visible = bank["keep"][v]
    if (visible & ~bank["measured"][v]).any():
        raise ValueError("augmentation cannot introduce an observation")
    mask = shared_mask(bank["x"][u, :, 8], representatives,
                       generator=torch.Generator().manual_seed(seed),
                       probability=objective.mask)
    device = next(model.parameters()).device
    x = bank["values"][torch.cat((u, v))].to(device)
    measured = torch.cat((bank["measured"][u], visible)).to(device)
    hide = torch.cat((mask, torch.zeros_like(mask))).to(device)
    a, b = a.to(device), b.to(device)
    pred, states, observed, attrs = model(x, measured, torch.cat((a, b)) % 2, hide)
    z, y = bank["z"][u].to(device), bank["y"][u].to(device)
    weights = hide[:n] * z[..., 8]
    mse = dev_mim(pred[:n], z[..., :8], weights)
    inv = token_invariance(states[:n], states[n:], observed[:n], observed[n:],
                           bank["excl"][u].to(device), a, b)
    terms = physiology(attrs[:n], y[:, :3], y[:, 3:])
    aux = terms.sum() / (y[:, 3:].sum(0) > 0).sum().clamp_min(1)
    loss = mse + objective.inv * inv + objective.phys * aux
    return loss, {
        "total": loss.detach(), "deviation": mse.detach(), "invariance": inv.detach(),
        "zero": dev_mim(torch.zeros_like(pred[:n]), z[..., :8], weights),
        "physiology": aux.detach(), "cross": (a != b).float().mean(),
        "masked_targets": (weights > 0).float().mean(),
    }
