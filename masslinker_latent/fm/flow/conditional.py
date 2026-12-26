"""Mini-batch conditional flow matching on paired pathway states."""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def couple_noise(noise: torch.Tensor, displacement: torch.Tensor, strata: torch.Tensor):
    """Minimum-cost permutation of noise within strata. Never re-pair data.

    Solving the equal-mass discrete transport problem requires SciPy only
    during training. Row/column norm terms cancel in the optimal assignment.
    """
    from scipy.optimize import linear_sum_assignment

    if noise.shape != displacement.shape or strata.shape != (len(noise),):
        raise ValueError("noise and displacement must have matching batches")
    order = torch.arange(len(noise), device=noise.device)
    for key in strata.unique():
        ids = torch.where(strata == key)[0]
        if len(ids) < 2:
            continue
        x = displacement[ids].flatten(1).float()
        y = noise[ids].flatten(1).float()
        r, c = linear_sum_assignment((-x @ y.T).cpu().numpy())
        order[ids[r]] = ids[c]
    return noise[order]


class ConditionalFlow(nn.Module):
    """A shared velocity field conditioned on a single frozen spectrum."""
    def __init__(self, width=128, hidden=48):
        super().__init__()
        self.row = nn.Parameter(torch.randn(256, hidden) * .01)
        self.summary = nn.Linear(width, hidden)
        self.geometry = nn.Linear(2, hidden)
        self.local = nn.Linear(width, hidden)
        self.mode = nn.Embedding(4, hidden)
        self.velocity = nn.Sequential(
            nn.Linear(width + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, width),
        )
        nn.init.zeros_(self.velocity[-1].weight)
        nn.init.zeros_(self.velocity[-1].bias)

    def condition(self, anchor, support, coverage, source_pole, target_pole):
        quality = torch.stack((support, coverage), -1)
        return (
            self.local(anchor) + self.geometry(quality) + self.row
            + self.summary(anchor.mean(1))[:, None, :]
            + self.mode(2 * source_pole + target_pole)[:, None, :]
        )

    def forward(self, offset, t, condition):
        times = t.reshape(-1, 1, 1).expand(*offset.shape[:2], 1)
        z = self.velocity[0](torch.cat((offset, times), -1)) + condition
        return self.velocity[1:](z)

    @torch.no_grad()
    def restore(self, anchor, support, coverage, source_pole, target_pole=None, steps=4):
        """Deterministic zero-noise trajectory. This is not a posterior mean."""
        if steps < 1:
            raise ValueError("steps must be positive")
        target = source_pole if target_pole is None else target_pole
        condition = self.condition(anchor, support, coverage, source_pole, target)
        offset = torch.zeros_like(anchor)
        for j in range(steps):
            t = anchor.new_full((len(anchor),), j / steps)
            offset = offset + self(offset, t, condition) / steps
        return anchor + offset


def velocity_loss(model, anchor, target, support, coverage, assay, target_pole,
                  noise, time, *, optimal=True):
    """Train with immutable same-source endpoints and independent assay strata."""
    delta = target - anchor
    if optimal:
        noise = couple_noise(noise, delta, 2 * assay + target_pole)
    u = torch.lerp(noise, delta, time[:, None, None])
    cond = model.condition(anchor, support, coverage, assay % 2, target_pole)
    pred = model(u, time, cond)
    return F.mse_loss(pred, delta - noise)
