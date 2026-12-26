"""Encode per-window binned curve profiles as 256 named pathway states."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .encoder import MemberFM


def scale_profiles(values, keep):
    """Scale the five channels returned by alignment.windows.profiles.

    Normalize using only the visible windows of the same acquisition. Use a
    floor for near-constant fractions and narrow time distributions. A zero
    observed value must not be mistaken for a missing measurement.
    """
    if (values.ndim != 3 or values.shape[-1] != 5 or keep.shape != values.shape[:2]
            or keep.dtype != torch.bool or not values.is_floating_point()):
        raise ValueError("expected five binned measurements and boolean support")
    missing = ~keep.unsqueeze(-1)
    x = values.double().masked_fill(missing, 0)
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite visible profile")
    count = keep.sum(dim=1, keepdim=True).clamp_min(1).unsqueeze(-1)
    centered = (x - x.sum(dim=1, keepdim=True) / count).masked_fill(missing, 0)
    variance = centered.square().sum(dim=1, keepdim=True) / count
    floor = x.new_tensor([0.025, 0.01, 0.01, 0.01, 0.01])
    scale = torch.maximum(variance, floor.square()).sqrt()
    return (centered / scale).clamp(-5, 5).to(values.dtype)


class ProfileFM(MemberFM):
    """Five measured values per member. Keep the shared four-block backbone.

    Project the complete ordered member layout in each pathway. Match the
    two-channel initialization variance under equal channel variance, leaving
    the other CPU initialization draws unchanged. The explicit state addition
    stays disabled, while the key mask and global QC still encode support.
    """

    def __init__(self, hsa, membership, width=128, layers=4):
        super().__init__(hsa, membership, width, layers)
        with torch.random.fork_rng(devices=[]):
            self.project = nn.Linear(self.members.slots * 5, width, bias=False)
            nn.init.normal_(self.project.weight, std=0.125 * math.sqrt(2 / 5))
        self.state.weight.requires_grad_(False).zero_()

    def encode(self, values, measured, polarity, mask=None):
        if (polarity.shape != (len(values),) or polarity.dtype != torch.long
                or ((polarity < 0) | (polarity > 1)).any()):
            raise ValueError("one binary polarity code per spectrum required")
        if mask is None:
            mask = measured.new_zeros((len(values), 256))
        keep = self.members.visible(measured, mask)
        packed, flags = self.members(scale_profiles(values, keep), keep)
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


class ProfilePretraining(nn.Module):
    """Use with members.objective.member_step and the original pathway targets."""

    def __init__(self, hsa, membership, width=128, layers=4):
        super().__init__()
        self.encoder = ProfileFM(hsa, membership, width, layers)
        self.deviation = nn.Linear(width, 8)
        self.heads = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
            for k in ("age", "sex", "gender")
        })

    def forward(self, values, measured, polarity, mask):
        h, qc, observed = self.encoder.encode(values, measured, polarity, mask)
        attrs = torch.cat([head(qc[:, i]) for i, head in enumerate(self.heads.values())], -1)
        return self.deviation(h), h, observed, attrs
