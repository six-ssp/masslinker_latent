"""Training-only window supervision on unlabelled, matched acquisitions."""
from dataclasses import replace

import torch
from torch import nn

from . import PathwayMembers
from ..alignment.train import token_step
from ..batches import Objective
from ..objectives import dev_mim


class WindowDecoder(nn.Module):
    """Predict two quantities per window using its incident pathways only.

    Members are averaged over the graph, so a window is supervised once
    even if it participates in multiple pathways. The 24 channels are
    internal to this disposable head. Inference retains the whole encoder.
    """

    def __init__(self, members: PathwayMembers, width=128, channels=24):
        super().__init__()
        self.members = members
        self.project = nn.Linear(width, channels, bias=False)
        self.filter = nn.Parameter(torch.empty(members.n_windows, channels, 2))
        nn.init.normal_(self.filter, std=0.02)
        self.bias = nn.Parameter(torch.zeros(members.n_windows, 2))

    def forward(self, h):
        if h.ndim != 3 or h.shape[1:] != (256, self.project.in_features):
            raise ValueError("expected each named pathway in encoder order")
        z = self.project(h)
        graph = self.members
        pooled = z.new_zeros((len(z), graph.n_windows, z.shape[-1]))
        pooled.index_add_(1, graph.windows, z.index_select(1, graph.paths))
        pooled = pooled / graph.degree.to(z.dtype)[None, :, None]
        return torch.einsum("bwc,wcd->bwd", pooled, self.filter) + self.bias


def native_step(model, head, bank, u, v, representatives, seed, target, eligible,
                objective=Objective()):
    """Combine anchor masking and restoration from the augmented partner v.

    Each target is a deviation from other sources in the same assay.
    Targets must be in bank order and use training-only scales.
    The caller must bind them to the exact same training split and window
    order before fitting. For validation, use token_step without this head.
    """
    if not model.training or not head.training:
        raise ValueError("native supervision is only available during training")
    if model.encoder.hsa != head.members.hsa:
        raise ValueError("pathway order mismatch")
    n = len(u)
    expected = (int(bank["train"].sum()), head.members.n_windows)
    if (eligible.dtype != torch.bool or eligible.shape != expected
            or target.shape != (*expected, 2) or not target.is_floating_point()):
        raise ValueError("incorrect target shape or type")
    if not bank["train"][:expected[0]].all():
        raise ValueError("targets require a contiguous training prefix")
    if v.shape != (n,) or not n or v.min() < 0 or v.max() >= expected[0]:
        raise ValueError("invalid partner indices")
    valid = eligible[v]
    active = valid.any(1)
    if not active.any():
        prior, metrics = token_step(model, bank, u, v, representatives, seed, objective)
        metrics.update(native=prior.detach().new_zeros(()), fraction=prior.detach().new_zeros(()))
        return prior, metrics
    truth = target[v][active]
    mask = valid[active]
    if not torch.isfinite(truth).all() or truth[~mask].any():
        raise ValueError("invalid training target or nonzero fill")
    fraction = float(active.sum()) / n
    factor = 1 + fraction
    joint = replace(objective, inv=objective.inv * factor, phys=objective.phys * factor)
    states = []

    def collect(_module, _args, output):
        states.append(output[1][n:])

    handle = model.register_forward_hook(collect)
    try:
        prior, metrics = token_step(model, bank, u, v, representatives, seed, joint)
    finally:
        handle.remove()
    h, = states
    pred = head(h[active.to(h.device)])
    native = dev_mim(pred, truth.to(pred.device), mask.to(pred.device, dtype=torch.float32))
    total = (prior + fraction * native) / factor
    metrics.update(total=total.detach(), native=native.detach(),
                   fraction=prior.detach().new_tensor(fraction))
    return total, metrics
