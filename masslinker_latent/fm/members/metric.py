"""Keep the distribution of measured differences across named pathways."""
import torch

from .direction import direction_step


def pathway_distance_loss(reference, projected):
    """Mean cosine distance between two *vectors of per-pathway lengths*.

    Each consecutive row pair is A and B in one assay, on identical support.
    The reference must already use the degree-corrected packed member layout.
    Reference gradients are stopped. Sides with no reference change or a
    collapsed projection contribute loss one, zero gradient, and a count.
    No pairing or normalization across a batch is used at inference.
    """
    n = len(reference) if reference.ndim else 0
    if (n == 0 or n % 2 or reference.device != projected.device
            or any(x.ndim != 3 or x.shape[:2] != (n, 256) or not x.size(2)
                   or not x.is_floating_point() or not torch.isfinite(x).all()
                   for x in (reference, projected))):
        raise ValueError("expected two finite [2*pairs, 256, channels] tensors")

    def lengths(x):
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        return (x[0::2] - x[1::2]).norm(dim=-1)

    a, b = lengths(reference.detach()), lengths(projected)
    r, s = a.norm(dim=1), b.norm(dim=1)
    valid = (r > 1e-6) & (s > 1e-6)
    cosine = ((a / r.clamp_min(1e-6)[:, None]) *
              (b / s.clamp_min(1e-6)[:, None])).sum(1)
    per_side = 1 - cosine.masked_fill(~valid, 0).clamp(0, 1)
    return per_side.mean(), per_side.detach(), (~valid).sum()


def metric_step(encoder, bank, quads):
    """Probe the existing projection on common windows in each polarity.

    direction_step validates training membership and constructs A+,B+,A-,B-.
    Its final-layer assignment accuracy is logged only. Only the projected
    five-channel signals and their pathway gains receive the extra gradient.
    """
    captured = []

    def capture(module, args, output):
        packed = args[0].unflatten(-1, (-1, 5))
        target = packed[..., :2].detach().flatten(2)
        captured.append((target, output))

    with encoder.project.register_forward_hook(capture):
        _, stats = direction_step(encoder, bank, quads)
    (target, linear), = captured
    gains = 1 + encoder.router.softmax(-1) @ encoder.experts
    loss, errors, zero = pathway_distance_loss(target, linear * gains)
    return loss, dict(stats, metric=loss.detach(), positive_error=errors[0::2].mean(),
                      negative_error=errors[1::2].mean(), metric_zero=zero)
