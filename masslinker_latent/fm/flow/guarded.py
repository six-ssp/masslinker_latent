"""Conditional flow on frozen named pathways, with observed-input protection."""
import torch
from torch.nn import functional as F

from .conditional import ConditionalFlow, couple_noise


def coverage_of(encoder, measured):
    """Fraction of pathway members measured in this acquisition, before routing."""
    members = encoder.members
    keep = members.visible(measured, None)
    counts = encoder.sizes.new_zeros((len(keep), 256))
    counts.index_add_(1, members.paths, keep.index_select(1, members.windows).long())
    return counts.float() / encoder.sizes


class GuardedFlow(ConditionalFlow):
    """Predict offsets in the coordinate system of a single frozen encoder.

    Same-polarity updates shrink with pathway coverage. The opposite polarity
    is a separate target domain and does not have this identity constraint.
    The field sees only source-side observations, domain codes and the
    interpolated displacement during training.
    """

    def condition_on(self, anchor, coverage, pole, target_pole):
        if (anchor.ndim != 3 or anchor.shape[1:] != (256, self.local.in_features)
                or coverage.shape != anchor.shape[:2] or not len(anchor)
                or not anchor.is_floating_point() or not coverage.is_floating_point()
                or any(x.shape != (len(anchor),) or x.dtype != torch.long
                       for x in (pole, target_pole))):
            raise ValueError("expected named states, pathway coverage and two polarity vectors")
        if not (torch.isfinite(anchor).all() & ((coverage >= 0) & (coverage <= 1)).all()
                & ((pole >= 0) & (pole <= 1) & (target_pole >= 0) & (target_pole <= 1)).all()):
            raise ValueError("invalid state, coverage or polarity")
        observed = (coverage > 0).to(anchor.dtype)
        condition = self.condition(anchor, observed, coverage, pole, target_pole)
        gain = 1 - coverage * (pole == target_pole)[:, None]
        return condition, gain.unsqueeze(-1)

    @torch.no_grad()
    def restore(self, anchor, coverage, pole, target_pole=None, steps=4):
        """Four deterministic Euler steps by default, with exactly zero initial offset."""
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        other = pole if target_pole is None else target_pole
        condition, gain = self.condition_on(anchor, coverage, pole, other)
        offset = torch.zeros_like(anchor)
        for j in range(steps):
            t = anchor.new_full((len(anchor),), j / steps)
            offset = offset + gain * self(offset, t, condition) / steps
        result = anchor + offset
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite flow result")
        return result


def guarded_loss(model, anchor, target, original, coverage, original_coverage,
                 assay, target_pole, noise, time, *, optimal=True):
    """Use aligned targets. OT permutes noise only within assay and target pole.

    Gate both endpoints of the training path. The velocity predicted by the
    network is ungated, and the Euler update multiplies it by the same gain
    as the target. Completely observed, same-polarity rows receive no update.
    A separate zero-offset evaluation penalizes moving the original input.
    Supply only the training partition, with source identity checked upstream.
    """
    if (not (anchor.shape == target.shape == original.shape == noise.shape)
            or assay.shape != (len(anchor),) or assay.dtype != torch.long
            or time.shape != (len(anchor),) or not time.is_floating_point()
            or any(t.requires_grad for t in (anchor, original, target, noise, time,
                                              coverage, original_coverage))):
        raise ValueError("expected frozen source, target and flow inputs")
    if not (((time >= 0) & (time <= 1)).all() & (assay >= 0).all()
            & torch.isfinite(target).all() & torch.isfinite(noise).all()):
        raise ValueError("invalid endpoint, assay, time or noise")
    pole = assay % 2
    cond, gain = model.condition_on(anchor, coverage, pole, target_pole)
    fixed, keep = model.condition_on(original, original_coverage, pole, pole)
    delta = target - anchor
    if optimal:
        noise = couple_noise(noise, delta * gain, 2 * assay + target_pole)
    at = gain * torch.lerp(noise, delta, time[:, None, None])
    pred = gain * model(at, time, cond)
    fit = F.mse_loss(pred, gain * (delta - noise))
    static = keep * model(torch.zeros_like(original), time, fixed)
    identity = static.square().mean()
    return fit + identity, {"fit": fit.detach(), "identity": identity.detach()}


@torch.inference_mode()
def restore_spectrum(flow, encoder, values, measured, polarity):
    """No targets, cohort information or other samples are required."""
    if encoder.training or flow.training:
        raise ValueError("expected encoder and flow in evaluation mode")
    z = encoder(values, measured, polarity)
    return flow.restore(z, coverage_of(encoder, measured), polarity)
