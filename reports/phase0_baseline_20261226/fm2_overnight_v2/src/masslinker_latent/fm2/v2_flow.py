"""Conditional rectified flow between 256-D projected views of a specimen.

The target is available to the velocity loss during training. At integration
the field receives only the source, time and protocol transition. Centering
and donor permutations are applied after integration, solely for scoring.
"""
from collections import defaultdict
import math

import numpy as np
import torch
from torch import nn


class Flow(nn.Module):
    """Forward and reverse transport share a conditional velocity field."""

    def __init__(self, d=128):
        super().__init__()
        self.x = nn.Linear(256, d)
        self.kind = nn.Embedding(3, d)
        self.time = nn.Linear(4, d, bias=False)
        self.velocity = nn.Sequential(
            nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 256)
        )

    def forward(self, z, t, kind):
        phase = torch.cat((t, 1-t, torch.sin(math.pi*t), torch.cos(math.pi*t)), dim=1)
        return self.velocity(self.x(z) + self.time(phase) + self.kind(kind)).float()

    def loss(self, u, v, kind, valid):
        """1 = positive to negative, 2 = metabolome to lipidome, 0 = filler.

        Stop gradients on the regression target so the encoder cannot directly
        reduce the loss by shrinking its target displacement. Gradients through
        the interpolated state still train the encoder. No dynamic-size gathers.
        """
        t = torch.rand((u.shape[0], 1), device=u.device)
        delta = v.float() - u.float()
        pred = self(u.float() + t*delta, t, kind)
        err = (pred - delta.detach()).square().mean(1)
        active = valid & (kind != 0)
        return err.masked_fill(~active, 0.).sum() / active.sum().clamp_min(1)

    @torch.no_grad()
    def trajectory(self, source, kind, reverse=False, steps=8):
        """Explicit Euler, with time-reversed field -v(z, 1-t, c) going back."""
        if steps < 1 or kind not in (1, 2):
            raise ValueError('invalid transport')
        z = source.float()
        path = [z]
        task = torch.full((len(source),), kind, dtype=torch.long, device=z.device)
        dt = (-1. if reverse else 1.) / steps
        for j in range(steps):
            t = torch.full_like(z[:, :1], float(reverse) + j*dt)
            z = z + dt*self(z, t, task)
            path.append(z)
        return torch.stack(path)


def _wrong(ids):
    """A fixed bijection on the paired subset, excluding repeated individuals."""
    rng = np.random.default_rng(261227)
    rows = np.arange(len(ids))
    for _ in range(1024):
        idx = rng.permutation(rows)
        if np.all(ids[idx] != ids):
            return idx
    raise ValueError('no valid within-protocol donor control')


def _scores(path, target, wrong):
    # The field is deterministic and sample independent. Permuting its output
    # is exactly transport of the wrong source with the target order unchanged.
    truth = target - target.mean(0)
    null = np.square(truth).sum()
    if not np.isfinite(null) or null <= 0 or not np.isfinite(path).all():
        raise ValueError('nonfinite transport or degenerate targets')

    def unit(x):
        return x / np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))

    out = []
    for j, pred in enumerate(path):
        centered = pred - pred.mean(0)
        sim = unit(centered) @ unit(truth).T
        row = {'step': j, 't': j/(len(path)-1)}
        for suffix, ix in (('', slice(None)), ('_wrong', wrong)):
            s = sim[ix]
            correct = np.diag(s)[:, None]
            rank = 1 + (s > correct).sum(1) + .5*((s == correct).sum(1)-1)
            row['mrr'+suffix] = float((1./rank).mean())
            row['r2'+suffix] = float(1 - np.square(pred[ix]-target).sum()/null)
            row['centered_r2'+suffix] = float(1 - np.square(centered[ix]-truth).sum()/null)
        out.append(row)
    return out


def _direction(flow, pool, proj, groups, kind, reverse):
    rows = []
    for pairs in groups:
        left, right = pairs.T
        if len(np.unique(pool.group[left])) != 1 or len(np.unique(pool.group[right])) != 1:
            raise ValueError('mixed target or source protocol')
        if not np.array_equal(pool.study[left], pool.study[right]):
            raise ValueError('cross-study transport')
        if not np.array_equal(pool.person[left], pool.person[right]):
            raise ValueError('unpaired specimens')
        if reverse:
            left, right = right, left
        a = proj.index_select(0, torch.as_tensor(left, device=proj.device))
        b = proj.index_select(0, torch.as_tensor(right, device=proj.device))
        path = flow.trajectory(a, kind, reverse=reverse).cpu().numpy().astype('d')
        scores = _scores(path, b.float().cpu().numpy().astype('d'), _wrong(pool.person[left]))
        rows.append(dict(n=len(left), trajectory=scores))
    if not rows:
        return None
    n = sum(g['n'] for g in rows)
    result = []
    for j, point in enumerate(rows[0]['trajectory']):
        result.append({k: val if k in ('step', 't') else
                       sum(g['trajectory'][j][k]*g['n'] for g in rows)/n
                       for k, val in point.items()})
    return dict(n=n, groups=rows, trajectory=result)


@torch.no_grad()
def evaluate(flow, pool, proj):
    """Return only aggregate trajectories. Average within-study scores by pair count.

    MRR is directional. Its two directions at t=0 reproduce the projection
    retrieval baseline. A missing type of pair yields JSON null, never a proxy.
    """
    if proj.shape != (pool.n, 256):
        raise ValueError('one 256-dimensional projected vector per injection required')
    by_protocol = defaultdict(list)
    for a, b in pool.assay:
        by_protocol[pool.group[a], pool.group[b]].append((a, b))
    assay = [np.asarray(p, dtype=np.int64) for p in by_protocol.values()]
    return dict(
        pos_to_neg=_direction(flow, pool, proj, pool.retrieval, 1, False),
        neg_to_pos=_direction(flow, pool, proj, pool.retrieval, 1, True),
        metab_to_lipid=_direction(flow, pool, proj, assay, 2, False),
        lipid_to_metab=_direction(flow, pool, proj, assay, 2, True),
    )
