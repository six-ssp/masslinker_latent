"""Factor the pair-matching cosine into pathway weights and signed angles."""
import torch


@torch.no_grad()
def angle_exchange(reference, states):
    """Diagnostic only. Return [pairs, 4] scores and missing angular weight.

    Inputs are [pairs, 4, 256, channels] ordered A+, B+, A-, B-. Widths
    may differ. Output columns: reference, states, reference lengths with
    state angles, state lengths with reference angles. A pathway with a
    zero difference on either side has no angle. Its contribution is zero,
    and the weight it would have received is reported, never redistributed.
    Neither the score nor the exchange is a single-spectrum estimator.
    """
    if (reference.shape[:3] != states.shape[:3] or reference.device != states.device
            or any(x.ndim != 4 or x.shape[1:3] != (4, 256) or not x.numel()
                   or not x.is_floating_point() or not torch.isfinite(x).all()
                   for x in (reference, states))):
        raise ValueError("expected [pairs, 4, 256, channels] on one device")

    def decompose(x):
        d = x[:, ::2].double() - x[:, 1::2].double()
        length = d.norm(dim=-1)
        norm = length.norm(dim=-1, keepdim=True)
        if not torch.isfinite(norm).all():
            raise ValueError("nonfinite difference or length")
        weights = (length / norm.masked_fill(norm == 0, 1.)).prod(1)
        unit = d / length.masked_fill(length == 0, 1.).unsqueeze(-1)
        angles = (unit[:, 0] * unit[:, 1]).sum(-1).clamp(-1, 1)
        return weights, angles, (length == 0).any(1)

    a, b = decompose(reference), decompose(states)
    scores, missing = [], []
    for (weights, _, _), (_, cosines, absent) in ((a, a), (b, b), (a, b), (b, a)):
        scores.append((weights * cosines).sum(1))
        missing.append((weights * absent).sum(1))
    return torch.stack(scores, 1), torch.stack(missing, 1)
