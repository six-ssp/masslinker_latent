"""Inspect the two groups of measured channels before pathway mixing."""
from typing import NamedTuple

import torch
from torch import Tensor, nn


class ProjectionParts(NamedTuple):
    mixed: Tensor
    core: Tensor
    auxiliary: Tensor
    concatenated: Tensor
    half_each: Tensor


@torch.inference_mode()
def projection_parts(project: nn.Linear, packed: Tensor) -> ProjectionParts:
    """Freeze the member layout and change only which columns contribute.

    Input is the output of ProfileFM.members on normalized measurements with
    missing values already masked and shared members scaled by their degree.
    The first two channels are log area and normalized time centroid. All
    five variants preserve the 256 named rows. The concatenated diagnostic
    doubles the width. The last variant fixes a half split before evaluation.
    """
    if (packed.ndim != 4 or packed.shape[1] != 256 or packed.shape[-1] != 5
            or not packed.numel() or not packed.is_floating_point()
            or not torch.isfinite(packed).all()):
        raise ValueError("expected finite [batch, 256, slots, 5] member data")
    if (not isinstance(project, nn.Linear) or project.bias is not None
            or project.in_features != packed.size(2) * 5
            or project.out_features < 2 or project.out_features % 2
            or project.weight.device != packed.device or project.weight.dtype != packed.dtype):
        raise ValueError("expected matching bias-free projection with even width")
    first = packed.clone()
    first[..., 2:] = 0
    rest = packed.clone()
    rest[..., :2] = 0
    mixed = project(packed.flatten(2))
    core = project(first.flatten(2))
    auxiliary = project(rest.flatten(2))
    if not all(torch.isfinite(t).all() for t in (mixed, core, auxiliary)):
        raise ValueError("projection output is nonfinite")
    half = project.out_features // 2
    return ProjectionParts(
        mixed, core, auxiliary, torch.cat((core, auxiliary), dim=-1),
        torch.cat((core[..., :half], auxiliary[..., half:]), dim=-1),
    )
