"""A fixed readout representation that retains area and retention-time positions."""

import math

import torch
from torch import nn

from ..members.profiles import ProfileFM, scale_profiles


def branch_scale(windows: int, width: int) -> float:
    """Count original independent coordinates, before copying shared members."""
    if type(windows) is not int or type(width) is not int or min(windows, width) <= 0:
        raise ValueError("positive window count and model width required")
    return math.sqrt((2 * windows) / (256 * width))


class RetainedProfiles(nn.Module):
    """Keep two measured channels and frozen model states in the same hsa rows.

    There is one joint representation and one downstream readout. The weight
    depends only on dictionary dimensions, not on labels or a reference batch.
    It does not force equal norms for sparse and dense spectra.
    """

    def __init__(self, encoder: ProfileFM):
        super().__init__()
        if not isinstance(encoder, ProfileFM):
            raise TypeError("expected a five-channel member encoder")
        self.encoder = encoder
        self.scale = branch_scale(encoder.members.n_windows, encoder.width)

    @torch.no_grad()
    def forward(self, values, measured, polarity, mask=None, *, compact=False):
        net = self.encoder
        if net.training or any(p.requires_grad for p in net.parameters()):
            raise ValueError("a frozen encoder in evaluation mode is required")
        keep = net.members.visible(measured, mask)
        two = scale_profiles(values, keep)[..., :2]
        learned = net(values, measured, polarity, mask) * self.scale
        if compact:
            # Equivalent for an inner-product readout. Do not apply a
            # pathway-specific nonlinear operation to this flattened vector.
            return torch.cat((two.flatten(1), learned.flatten(1)), dim=-1)
        slots, _ = net.members(two, keep)
        return torch.cat((slots.flatten(2), learned), dim=-1)
