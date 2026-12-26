"""Add local nonmember contrasts to visible pathway states before attention."""

import torch
from torch import nn
from torch.nn import functional as F

from .neighborhood import LocalContrasts
from .profiles import ProfileFM, ProfilePretraining, scale_profiles


class LocalProfileFM(ProfileFM):
    """Preserve the five-channel encoder at initialization.

    The local context comes exclusively from the current spectrum, after
    dropping the union of all hidden pathway windows. No pre-mask feature
    bank or batch reference enters the encoder. The projection starts at
    zero so its effect can be tested against an identical initial model.
    """

    def __init__(self, hsa, membership, bounds, width=128, layers=4):
        super().__init__(hsa, membership, width, layers)
        self.local = LocalContrasts(membership, bounds)
        with torch.random.fork_rng(devices=[]):
            self.contrast = nn.Linear(8, width, bias=False)
            nn.init.zeros_(self.contrast.weight)

    def encode(self, values, measured, polarity, mask=None):
        if (polarity.shape != (len(values),) or polarity.dtype != torch.long
                or ((polarity < 0) | (polarity > 1)).any()):
            raise ValueError("one binary polarity code per spectrum required")
        if mask is None:
            mask = measured.new_zeros((len(values), 256))
        keep = self.members.visible(measured, mask)
        local = self.local(values, keep)
        packed, flags = self.members(scale_profiles(values, keep), keep)
        observed = flags.any(-1)
        coverage = flags.sum(-1).to(values.dtype) / self.sizes
        state = torch.stack((coverage, observed, mask), dim=-1)
        gains = 1 + self.router.softmax(-1) @ self.experts
        signal = self.project(packed.flatten(2)) * gains
        tokens = self.path + self.state(state) + signal + self.contrast(local)
        qc = self.qc + self.quality(state.mean(dim=1))[:, None]
        z = torch.cat((tokens, qc), dim=1) + self.pole(polarity)[:, None]
        keys = F.pad(observed, (0, 4), value=True)
        for block in self.blocks:
            z = block(z, keys)
        z = self.norm(z)
        return z[:, :256], z[:, 256:], observed


class LocalProfilePretraining(ProfilePretraining):
    """Retain the same reconstruction and three independent physiology heads."""

    def __init__(self, hsa, membership, bounds, width=128, layers=4):
        nn.Module.__init__(self)
        self.encoder = LocalProfileFM(hsa, membership, bounds, width, layers)
        self.deviation = nn.Linear(width, 8)
        self.heads = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
            for k in ("age", "sex", "gender")
        })
