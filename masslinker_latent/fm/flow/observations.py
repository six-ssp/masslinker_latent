"""Conditional training targets on observed, deliberately withheld measurements."""
import torch
from torch import nn

from .masked import masked_noise_order
from ..members.geometry import geometry_step


def hidden_endpoints(values, measured, keep):
    """Use the final visible windows as the only location and scale reference.

    Return normalized log area and retention-time center, with a separate
    scoring mask. An absent measurement never supplies a target. Each window
    is counted once regardless of how many pathways contain it.
    """
    if (values.ndim != 3 or values.shape[-1] != 5 or not values.is_floating_point()
            or measured.shape != values.shape[:2] or keep.shape != measured.shape
            or keep.dtype != torch.bool or measured.dtype != torch.bool):
        raise ValueError("expected five measurements and two Boolean window masks")
    if (keep & ~measured).any():
        raise ValueError("a visible window was never measured")
    x = values[..., :2].double().masked_fill(~measured[..., None], 0)
    if not x.isfinite().all():
        raise ValueError("nonfinite measured value")
    count = keep.sum(1, keepdim=True)
    denom = count.clamp_min(1)[..., None]
    mu = x.masked_fill(~keep[..., None], 0).sum(1, keepdim=True) / denom
    delta = x - mu
    visible = delta.masked_fill(~keep[..., None], 0)
    var = visible.square().sum(1, keepdim=True) / denom
    sd = torch.maximum(var, x.new_tensor([.025**2, .01**2])).sqrt()
    active = measured & ~keep & (count >= 8)
    return (delta / sd).clamp(-5, 5).masked_fill(~active[..., None], 0).to(values.dtype), active


class ObservationHead(nn.Module):
    """A training-only pointwise field. It cannot mix different hidden targets."""

    def __init__(self, membership, width=128, hidden=24):
        super().__init__()
        if (membership.ndim != 2 or membership.shape[0] != 256 or not membership.shape[1]
                or membership.dtype != torch.bool or not membership.any(0).all()
                or not membership.any(1).all()):
            raise ValueError("expected 256 pathways, with no empty paths or orphan windows")
        # One row per window. Only read states for its actual pathway memberships.
        incidence = membership.T.float()
        self.register_buffer("read", incidence / incidence.sum(1, keepdim=True), persistent=False)
        self.window = nn.Parameter(torch.randn(len(incidence), hidden) * .02)
        self.context = nn.Linear(width, hidden, bias=False)
        self.pole = nn.Embedding(2, hidden)
        self.clock = nn.Linear(2, hidden, bias=False)
        self.point = nn.Linear(2, hidden, bias=False)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.normal_(self.out[-1].weight, std=.01)
        nn.init.zeros_(self.out[-1].bias)

    def condition(self, states, polarity):
        return self.read @ self.context(states) + self.window + self.pole(polarity)[:, None]

    def forward(self, position, time, condition):
        clock = self.clock(torch.stack((time, time.square()), dim=-1))
        return self.out(condition + self.point(position) + clock[:, None])

    @torch.no_grad()
    def estimate(self, condition, *, mode, steps=4):
        """Zero start diagnostic only. Never overwrite recorded or absent values."""
        if mode not in ("regression", "iid", "ot") or type(steps) is not int or steps < 1:
            raise ValueError("invalid mode or step count")
        x = condition.new_zeros((*condition.shape[:2], 2))
        n = 1 if mode == "regression" else steps
        for k in range(n):
            x = x + self(x, x.new_full((len(x),), k / n), condition) / n
        return x


def observation_error(prediction, target, active):
    """Equal weight per eligible spectrum, then per withheld window and channel."""
    delta = (prediction - target).masked_fill(~active[..., None], 0)
    cells = active.sum(1)
    per_row = delta.square().mean(-1).sum(1) / cells.clamp_min(1)
    return per_row.sum() / cells.gt(0).sum().clamp_min(1)


def observation_loss(head, condition, target, active, strata, *, mode, seed):
    """Pair noise within groups. The condition and endpoint never change rows."""
    if mode not in ("regression", "iid", "ot"):
        raise ValueError("unknown auxiliary objective")
    if mode == "regression":
        start = torch.zeros_like(target)
        time = target.new_zeros(len(target))
    else:
        rng = torch.Generator(device=target.device).manual_seed(seed)
        start = torch.randn(target.shape, dtype=target.dtype, device=target.device, generator=rng)
        time = torch.rand(len(start), device=start.device, dtype=target.dtype, generator=rng)
    order = (masked_noise_order(start, target, active, strata) if mode == "ot"
             else torch.arange(len(target), device=target.device))
    start = start[order].masked_fill(~active[..., None], 0)
    end = target.masked_fill(~active[..., None], 0)
    position = torch.lerp(start, end, time[:, None, None])
    pred = head(position, time, condition)
    return observation_error(pred, end - start, active), order


def observation_step(model, head, bank, u, v, representatives, seed, *, mode, weight=.10):
    """Add a single auxiliary head to the existing geometry training procedure.

    The first view uses globally hidden members. The second uses the measured
    values of its own acquisition before simulated deletion. Cross-polarity
    matches supply the existing invariance term only. The encoder never sees
    the auxiliary target, interpolated position, noise, study or assay ID.
    """
    outputs = []

    def capture(module, args, result):
        values, observed, polarity, mask = args
        with torch.no_grad():
            keep = module.encoder.members.visible(observed, mask)
        outputs.append((values, keep, polarity, result[1]))

    with model.register_forward_hook(capture):
        core, metrics = geometry_step(model, bank, u, v, representatives, seed)
    (values, keep, polarity, states), = outputs
    rows = torch.cat((u, v))
    device = states.device
    measured = bank["measured"][rows].to(device)
    target, active = hidden_endpoints(values, measured, keep)
    side = torch.arange(len(rows), device=device).ge(len(u)).long()
    strata = 2 * bank["assay"][rows].to(device).long() + side
    condition = head.condition(states, polarity)
    aux, order = observation_loss(head, condition, target, active, strata, mode=mode,
                                  seed=seed + 172903)
    total = core + weight * aux
    ids = torch.arange(len(rows), device=device)
    metrics.update(core=core.detach(), total=total.detach(), auxiliary=aux.detach(),
                   moved=order.ne(ids).sum(), eligible=active.any(1).sum(),
                   windows=active.sum(), auxiliary_zero=observation_error(
                       torch.zeros_like(target), target, active).detach())
    if not model.training:
        with torch.no_grad():
            # Only swap within assay and deletion type, never within an exclusion group.
            exclusion = bank["excl"][rows].to(device)
            different = (strata[:, None] == strata) & (exclusion[:, None] != exclusion)
            distance = (ids[None, :] - ids[:, None]).remainder(len(ids))
            alternate = distance.masked_fill(~different, len(ids)).argmin(1)
            paired = active & different.any(1, keepdim=True)
            est = head.estimate(condition, mode=mode)
            # The field is pointwise and starts at zero for all rows, so this
            # is exactly equivalent to integrating with the other condition.
            metrics.update(recovery=observation_error(est, target, active),
                           paired_rows=paired.any(1).sum(),
                           matched=observation_error(est, target, paired),
                           mismatched=observation_error(est[alternate], target, paired))
    return total, metrics
