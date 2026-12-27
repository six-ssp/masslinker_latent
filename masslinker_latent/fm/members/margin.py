"""Stop rewarding already separated source pairs in the polarity objective."""
import math

import torch

from .direction import direction_step


def margin_loss(states, margin):
    """Penalize cosines below the fixed positive training margin.

    Divide by the *entire* batch, including satisfied pairs. Use the same
    four-spectrum order and near-zero convention as direction_loss. Return
    the unmodified cosine diagnostics separately for cross-run comparisons.
    """
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not (
            math.isfinite(margin) and 0 < margin <= 1):
        raise ValueError("expected fixed margin in (0, 1]")
    if (states.ndim != 4 or states.shape[1:3] != (4, 256) or not states.numel()
            or not states.is_floating_point() or not torch.isfinite(states).all()):
        raise ValueError("expected finite [pairs, 4, 256, width] states")
    if states.dtype in (torch.bfloat16, torch.float16):
        states = states.float()
    a, b, c, d = states.flatten(2).unbind(1)
    u, v = a - b, c - d
    r, s = u.norm(dim=1), v.norm(dim=1)
    valid = (r > 1e-6) & (s > 1e-6)
    cosine = (u * v).sum(1) / (r.clamp_min(1e-6) * s.clamp_min(1e-6))
    cosine = cosine.masked_fill(~valid, 0).clamp(-1, 1)
    loss = (margin - cosine).relu().mean()
    with torch.no_grad():
        stats = dict(hinge=loss.detach(), active=(cosine < margin).to(states.dtype).mean(),
                     negative_mass=(-cosine).relu().mean(), cosine=cosine.mean())
    return loss, stats


def margin_step(encoder, bank, quads, margin):
    """Reuse the exact common-mask forward and the original accuracy checks."""
    captured = []

    def capture(module, args, states):
        captured.append(states)

    with encoder.register_forward_hook(capture):
        _, stats = direction_step(encoder, bank, quads)
    states, = captured
    loss, extra = margin_loss(states.unflatten(0, (len(quads), 4)), margin)
    if not torch.allclose(1 - extra.pop("cosine"), stats["direction"]):
        raise RuntimeError("cosine diagnostics disagree with paired forward")
    return loss, {**stats, **extra}
