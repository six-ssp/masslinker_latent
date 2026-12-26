"""Pathway Transformer with two per-window fitted curve measurements."""
import torch
from torch import nn
from torch.nn import functional as F

from . import PathwayMembers
from ..model import Block


def within_spectrum(values, keep):
    """Population z-scores over visible positive-area windows, per channel.

    The inputs already contain the signed log area and log RMS of the fitted
    curves. Never infer support from a numeric zero or use another spectrum.
    """
    if (values.ndim != 3 or values.shape[-1] != 2 or keep.shape != values.shape[:2]
            or keep.dtype != torch.bool or not values.is_floating_point()):
        raise ValueError("expected two channels and an explicit boolean mask")
    bad = ~keep[..., None]
    x = values.double().masked_fill(bad, 0)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite visible measurement")
    count = keep.sum(dim=1, keepdim=True).clamp_min(1)[..., None]
    centered = (x - x.sum(dim=1, keepdim=True) / count).masked_fill(bad, 0)
    variance = centered.square().sum(dim=1, keepdim=True) / count
    scale = variance.masked_fill(variance == 0, 1).sqrt()
    return (centered / scale).to(values.dtype)


class MemberFM(nn.Module):
    """Return [batch, 256, width] in the given hsa order.

    Each pathway receives its member slots in dictionary order. Four
    pathway-routed experts modulate the channels of a shared projection.
    Masking removes a member everywhere *before* scaling. The local pathway
    contrasts used as pretraining targets are never fed to this encoder.
    """

    def __init__(self, hsa, membership, width=128, layers=4):
        super().__init__()
        if width < 16 or width % 4 or layers < 1:
            raise ValueError("invalid Transformer width or depth")
        self.members = PathwayMembers(hsa, membership)
        self.width, self.layers = width, layers
        self.hsa = self.members.hsa
        self.register_buffer("sizes", membership.detach().cpu().sum(1), persistent=False)
        self.project = nn.Linear(self.members.slots * 2, width, bias=False)
        nn.init.normal_(self.project.weight, std=0.125)
        self.router = nn.Parameter(torch.randn(256, 4) * 0.25)
        self.experts = nn.Parameter(torch.randn(4, width) * 0.1)
        self.path = nn.Parameter(torch.randn(256, width) * 0.08)
        self.state = nn.Linear(3, width, bias=False)
        self.pole = nn.Embedding(2, width)
        nn.init.normal_(self.pole.weight, std=0.05)
        self.qc = nn.Parameter(torch.randn(4, width) * 0.10)
        self.quality = nn.Linear(3, width)
        self.blocks = nn.ModuleList(Block(width, 4) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def encode(self, values, measured, polarity, mask=None):
        if polarity.shape != (len(values),) or polarity.dtype != torch.long:
            raise ValueError("expected a long polarity ID per spectrum")
        if ((polarity < 0) | (polarity > 1)).any():
            raise ValueError("polarity IDs must be zero or one")
        if mask is None:
            mask = measured.new_zeros((len(values), 256))
        keep = self.members.visible(measured, mask)
        normalized = within_spectrum(values, keep)
        packed, flags = self.members(normalized, keep)
        observed = flags.any(-1)
        coverage = flags.sum(-1).to(values.dtype) / self.sizes
        state = torch.stack((coverage, observed, mask), dim=-1)
        gains = 1 + self.router.softmax(-1) @ self.experts
        signal = self.project(packed.flatten(2)) * gains
        tokens = self.path + self.state(state) + signal
        qc = self.qc + self.quality(state.mean(dim=1))[:, None]
        z = torch.cat((tokens, qc), dim=1) + self.pole(polarity)[:, None]
        keys = F.pad(observed, (0, 4), value=True)
        for block in self.blocks:
            z = block(z, keys)
        z = self.norm(z)
        return z[:, :256], z[:, 256:], observed

    def forward(self, values, measured, polarity, mask=None):
        return self.encode(values, measured, polarity, mask)[0]

    def memory(self, values, measured, polarity):
        h, _, observed = self.encode(values, measured, polarity)
        return h, observed
