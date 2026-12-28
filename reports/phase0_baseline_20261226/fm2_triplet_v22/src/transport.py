"""T6. Frozen positional projections, conditional rectified flow, no readout labels.

Only training pairs enter the optimizer. Every direction is integrated from its
own source. Validation centering is independent per study, polarity and assay.
Intervals are conditional on the fixed retrieval galleries and group centers.
"""
import hashlib
import json
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2.v2_flow import _wrong


SEED, EPOCHS, DIM, STEPS, BATCH = 261227, 40, 2048, 8, 128
DIRECTIONS = ('pos_to_neg', 'neg_to_pos', 'both')
METRICS = ('mrr', 'r2', 'centered_r2', 'mrr_wrong', 'r2_wrong', 'centered_r2_wrong')


class Velocity(nn.Module):
    """Time and direction modulate a low-rank velocity in all 512 x 4 positions."""

    def __init__(self, width=256):
        super().__init__()
        self.embed = nn.Linear(DIM, width)
        self.condition = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 2*width+1))
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(width, DIM))

    def forward(self, z, t, direction):
        cond = torch.cat((t, 1-t, torch.sin(math.pi*t), torch.cos(math.pi*t), direction), 1)
        params = self.condition(cond)
        gain, shift = params[:, 1:].chunk(2, 1)
        h = self.embed(z*math.sqrt(DIM))
        return params[:, :1]*z + self.out((1+gain)*h+shift)/math.sqrt(DIM)


def _standardize(pool, projected):
    if projected.shape != (pool.n, DIM) or not torch.isfinite(projected).all():
        raise ValueError('expected finite frozen 512 x 4 projections')
    # Keep distinct protocol means even if only a subset has a paired counterpart.
    x = projected.detach().double()
    out = torch.empty_like(x, dtype=torch.float32)
    for site in np.unique(pool.group):
        rows = np.flatnonzero(pool.group == site)
        if len(np.unique(pool.pol[rows])) != 1 or len(np.unique(pool.study[rows])) != 1:
            raise ValueError('mixed protocol')
        z = x[rows]
        out[rows] = F.normalize(z-z.mean(0), dim=1).float()
    return out


def _blocks(pool, training):
    groups = []
    for pairs in pool.retrieval:
        i, j = pairs.T
        if (len(np.unique(pool.study[pairs])) != 1 or np.any(pool.pol[i] != 1)
                or np.any(pool.pol[j] != 0) or np.any(pool.person[i] != pool.person[j])
                or any(len(np.unique(pool.group[k])) != 1 for k in (i, j))):
            raise ValueError('invalid positive/negative registry')
        if training and len(np.unique(pool.person[i])) < 2:
            continue
        if not training and any(len(np.unique(k)) != len(k) for k in (i, j)):
            raise ValueError('ambiguous retrieval gallery')
        groups.append(pairs)
    if not groups:
        raise ValueError('no informative within-protocol pairs')
    return groups


def _integrate(model, src, sign):
    """The target is deliberately absent from the Euler solver."""
    x = src
    path = [src]
    c = torch.full_like(x[:, :1], sign)
    for k in range(STEPS):
        x = x + model(x, torch.full_like(c, k/STEPS), c)/STEPS
        path.append(x)
    return torch.stack(path)


def _rank(sim):
    correct = sim.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
    rank = 1 + (sim > correct).sum(-1) + .5*((sim == correct).sum(-1).double()-1)
    return rank.reciprocal()


def _paired_mrr(a, b):
    def centered(x):
        return F.normalize(x-x.mean(0), dim=1)
    sim = centered(a.double()) @ centered(b.double()).T
    return _rank(sim), _rank(sim.T)


def _values(path, target, wrong):
    """Per-query contributions at each time. Final columns carry the R² null."""
    x, y = path.double(), target.double()
    xc = x-x.mean(1, keepdim=True)
    yc = y-y.mean(0)
    null = yc.square().sum(-1).expand(len(path), -1)
    sim = F.normalize(x, dim=2) @ F.normalize(y, dim=1).T
    values = []
    # A bijection simply reorders independent forward solves, leaving the same
    # target gallery and hence the same centering and normalization constants.
    for ix in (slice(None), wrong):
        values.extend((_rank(sim[:, ix]), null-(x[:, ix]-y).square().sum(-1),
                       null-(xc[:, ix]-yc).square().sum(-1)))
    return torch.stack([*values, null], -1).cpu().numpy()


def _means(x):
    # x = [..., 7] sums divided by query count. Compute ratios separately
    # in each study and direction, then average by registered pair count.
    result = x[..., :6].copy()
    if not np.isfinite(x).all() or (x[..., 6] <= 0).any():
        raise ValueError('nonfinite or zero target variance')
    result[..., [1, 2, 4, 5]] /= x[..., 6:7]
    return np.concatenate([result, result.mean(-2, keepdims=True)], axis=-2)


def _weights(people, rng):
    """Fixed-gallery paired bootstrap. Keep the two directions of each donor together."""
    _, inverse = np.unique(people, return_inverse=True)
    n = inverse.max()+1
    counts = rng.multinomial(n, np.full(n, 1/n), size=5000)[:, inverse]
    return np.vstack([np.ones(len(people)), counts]) / np.r_[len(people), counts.sum(1)][:, None]


def _endpoint(values, raw, weights):
    # [pair, time, direction, column] with identical weights for time 0, time 1,
    # forward and reverse, matched and permuted donors.
    subset = values[:, [0, -1]]
    compact = (weights @ subset.reshape(len(subset), -1)).reshape(-1, *subset.shape[1:])
    rr = weights @ raw
    return _means(compact), np.column_stack((rr, rr.mean(1)))


def _flat(row):
    return {d: dict(zip(METRICS, vals.tolist())) for d, vals in zip(DIRECTIONS, row)}


def _summary(ends, raw):
    def table(x):
        ci = np.quantile(x[1:], [.025, .975], axis=0)
        result = {}
        for i, d in enumerate(DIRECTIONS):
            result[d] = {}
            for k, metric in enumerate(METRICS[:x.shape[-1]]):
                result[d][metric] = float(x[0, i, k])
                result[d][metric+'_ci'] = ci[:, i, k].tolist()
        return result

    a, b = ends[:, 0], ends[:, 1]
    result = {d: float(raw[0, i]) for i, d in enumerate(DIRECTIONS)}
    for i, d in enumerate(DIRECTIONS):
        result[d+'_ci'] = np.quantile(raw[1:, i], [.025, .975]).tolist()
    return dict(raw_mrr=result, baseline=table(a), final=table(b), delta=table(b-a),
                vs_wrong=table(b[:, :, :3]-b[:, :, 3:]),
                vs_raw_mrr=table((b[:, :, 0]-raw)[..., None]))


@torch.no_grad()
def _validate(model, val, codes, original, intervals):
    model.eval()
    count, trajectory, sites = 0, 0., []
    endpoint, raw = 0., 0.
    rng = np.random.default_rng(SEED+73)
    for pairs in _blocks(val, training=False):
        i, j = pairs.T
        a, b = codes[i], codes[j]
        wrong = _wrong(val.person[i])
        forward = _values(_integrate(model, a, 1.), b, wrong)
        reverse = _values(_integrate(model, b, -1.), a, wrong)
        values = np.stack((forward, reverse), axis=2).transpose(1, 0, 2, 3)
        n = len(i)
        count += n
        trajectory += n*_means(values.mean(0))
        if intervals:
            initial = torch.stack(_paired_mrr(original[i], original[j]), 1).cpu().numpy()
            ends, rr = _endpoint(values, initial, _weights(val.person[i], rng))
            sites.append(dict(n=n, **_summary(ends, rr)))
            endpoint += n*ends
            raw += n*rr
    trace = [dict(t=j/STEPS, **_flat(row)) for j, row in enumerate(trajectory/count)]
    if not intervals:
        return trace, {}
    return trace, dict(n=count, sites=sites, **_summary(endpoint/count, raw/count))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _line(out, record):
    print(json.dumps(record, sort_keys=True, allow_nan=False), file=out, flush=True)


@torch.inference_mode(False)
@torch.enable_grad()
def run(train, val, train_proj, val_proj, out):
    """Caller owns the device lock and supplies a new empty private directory."""
    if any(out.iterdir()):
        raise FileExistsError('T6 output is not empty')
    device = train_proj.device
    if val_proj.device != device:
        raise ValueError('mixed projection devices')
    x, z = _standardize(train, train_proj), _standardize(val, val_proj)
    pairs = np.concatenate(_blocks(train, training=True))
    left, right = pairs.T
    a, b = x[left], x[right]
    if not (a.norm(dim=1).min() > .99 and b.norm(dim=1).min() > .99):
        raise ValueError('degenerate training projections')
    # Every eligible pair contributes once in each direction per epoch.
    source, target = torch.cat([a, b]), torch.cat([b, a])
    c = torch.ones_like(a[:, :1])
    cond = torch.cat([c, -c])
    rng = torch.Generator(device=device).manual_seed(SEED)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        net = Velocity().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0005, weight_decay=.01)
    n = 0
    step_log = out/'steps.jsonl'
    epoch_log = out/'epochs.jsonl'
    with step_log.open('x') as f, epoch_log.open('x') as g:
        for ep in range(1, EPOCHS+1):
            net.train()
            rate = .0005*(.55+.45*math.cos(math.pi*(ep-1)/(EPOCHS-1)))
            opt.param_groups[0]['lr'] = rate
            losses = []
            order = torch.randperm(len(source), device=device, generator=rng)
            for batch in order.split(BATCH):
                t = torch.rand((len(batch), 1), device=device, generator=rng)
                delta = target[batch] - source[batch]
                opt.zero_grad(set_to_none=True)
                pred = net(source[batch]+t*delta, t, cond[batch])
                loss = (pred-delta).square().sum(1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                losses.append(loss.detach())
            values = torch.stack(losses).tolist()
            units = [len(batch) for batch in order.split(BATCH)]
            for j, (size, value) in enumerate(zip(units, values), 1):
                n += 1
                _line(f, dict(epoch=ep, step=n, batch=j, lr=rate, n=size, loss=value))
            trace, summary = _validate(net, val, z, val_proj, intervals=ep == EPOCHS)
            _line(g, dict(epoch=ep, loss=float(np.average(values, weights=units)), trajectory=trace))
    weights = out/'final.pt'
    torch.save(net.state_dict(), weights)
    weights.chmod(0o400)
    summary.update(seed=SEED, epochs=EPOCHS, steps=n, train_pairs=len(pairs), dim=DIM,
                   solver_steps=STEPS, batch=BATCH, trajectory=trace, resamples=5000,
                   weights_sha=_sha(weights), steps_sha=_sha(step_log), epochs_sha=_sha(epoch_log))
    with (out/'summary.json').open('x') as f:
        _line(f, summary)
    return summary
