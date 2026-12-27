"""Preserve signed, within-pathway differences across the two polarities."""
import torch

from .direction import direction_step


def pathway_angle_loss(reference, states):
    """Compare local signed cosines in [pairs, 4, 256, channels].

    Order is A+, B+, A-, B-. The target uses the first two packed channels
    after support intersection, standardization and degree correction. Each
    pathway is weighted by the product of its two target difference lengths,
    normalized within a pair. Neither the eligibility nor the weights depend
    on the predictions. A pair with no target overlap contributes zero to
    the full-batch average. Report unsupported pairs and collapsed estimates.
    """
    if (reference.shape[:3] != states.shape[:3] or reference.device != states.device
            or any(x.ndim != 4 or x.shape[1:3] != (4, 256) or not x.numel()
                   or not x.is_floating_point() or not torch.isfinite(x).all()
                   for x in (reference, states))):
        raise ValueError("expected finite [pairs, 4, 256, channels] on one device")

    def signed_cosine(x):
        if x.dtype in (torch.bfloat16, torch.float16):
            x = x.float()
        delta = x[:, ::2] - x[:, 1::2]
        lengths = delta.norm(dim=-1)
        valid = (lengths > 1e-6).all(dim=1)
        unit = delta / lengths.clamp_min(1e-6).unsqueeze(-1)
        cosine = (unit[:, 0] * unit[:, 1]).sum(dim=-1).clamp(-1, 1)
        return cosine.masked_fill(~valid, 0), lengths, valid

    with torch.no_grad():
        target, lengths, keep = signed_cosine(reference.detach())
        mass = lengths.prod(dim=1).masked_fill(~keep, 0)
        total = mass.sum(dim=1, keepdim=True)
        if not torch.isfinite(total).all():
            raise ValueError("target length product overflow")
        weights = mass / total.masked_fill(total == 0, 1)
    pred, _, valid = signed_cosine(states)
    error = pred - target
    loss = (weights * error.square()).sum(dim=1).mean()
    with torch.no_grad():
        stats = dict(angle=loss.detach(), angle_mae=(weights * error.abs()).sum(1).mean(),
                     angle_zero=(total == 0).sum(), angle_paths=keep.sum(),
                     angle_collapsed=(keep & ~valid).sum())
    return loss, stats


def angle_step(encoder, bank, quads):
    """One training-only forward, no changes to single-acquisition inference."""
    target, hidden = [], []

    def inputs(module, args):
        full = args[0].detach().unflatten(-1, (-1, 5))
        target.append(full[..., :2].flatten(2))

    def outputs(module, args, result):
        hidden.append(result)

    with encoder.project.register_forward_pre_hook(inputs), encoder.register_forward_hook(outputs):
        _, diagnostics = direction_step(encoder, bank, quads)
    x, = target
    z, = hidden
    shape = (len(quads), 4)
    loss, info = pathway_angle_loss(x.unflatten(0, shape), z.unflatten(0, shape))
    return loss, {**diagnostics, **info}
