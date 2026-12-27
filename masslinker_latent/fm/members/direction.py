"""Align two source differences across ion polarities in the named FM states."""
from collections import Counter, defaultdict

import numpy as np
import torch


def direction_batches(bank, epoch, steps, *, seed=20261227, strict=False):
    """Return shuffled [A+, B+, A-, B-] indices from training rows only.

    Remove *all* sources in ambiguous exclusion blocks before deciding which
    have both polarities. A source supplies at most one acquisition per side
    per epoch. Sampling order and replicate choice have separate RNG streams.
    """
    if epoch < 1 or steps < 1:
        raise ValueError("positive epoch and steps required")
    train = bank["train"]
    if train.ndim != 1 or train.dtype != torch.bool or train.device.type != "cpu":
        raise ValueError("expected CPU training mask")
    ids = train.nonzero().flatten().numpy()
    for key in ("source", "assay", "excl"):
        x = bank[key]
        if x.shape != train.shape or x.device.type != "cpu" or x.dtype != torch.long:
            raise ValueError("expected CPU integer keys in bank order")
    measured = bank["measured"]
    if (measured.ndim != 2 or measured.size(0) != len(train)
            or measured.dtype != torch.bool or measured.device.type != "cpu"):
        raise ValueError("expected CPU window mask")
    observed = measured.numpy()
    owners, sites = {}, {}
    members = defaultdict(lambda: ([], []))
    for i, src, block, assay in zip(ids, *(bank[k].numpy()[ids] for k in
                                          ("source", "excl", "assay")), strict=True):
        site = int(assay // 2)
        if (site < 0 or owners.setdefault(src, block) != block
                or sites.setdefault(block, site) != site):
            raise ValueError("inconsistent study or exclusion group")
        members[src][assay % 2].append(i)
    counts = Counter(owners.values())
    pool = defaultdict(list)
    for src, (neg, pos) in sorted(members.items()):
        if counts[owners[src]] != 1 or not neg or not pos:
            continue
        if strict and (len(pos) != 1 or len(neg) != 1):
            continue
        pool[sites[owners[src]]].append((pos, neg))

    quads = []
    for site, subjects in sorted(pool.items()):
        if len(subjects) < 2:
            continue
        rng = np.random.default_rng([seed, epoch, site, 0])
        pairs = rng.permutation(len(subjects))[:len(subjects) // 2 * 2].reshape(-1, 2)
        rng = np.random.default_rng([seed, epoch, site, 1])
        selected = np.asarray([[v[0] if len(v) == 1 else v[rng.integers(len(v))]
                                for v in sides] for sides in subjects], dtype=np.int64)
        idx = selected[pairs].transpose(0, 2, 1).reshape(-1, 4)
        a, b, c, d = idx.T
        pos = (observed[a] & observed[b]).sum(1)
        neg = (observed[c] & observed[d]).sum(1)
        quads.append(idx[(pos >= 8) & (neg >= 8)])
    if not quads or sum(map(len, quads)) < steps:
        raise ValueError("not enough eligible two-source pairs to cover the epoch")
    indices = np.concatenate(quads)
    np.random.default_rng([seed, epoch, 2]).shuffle(indices)
    return tuple(torch.from_numpy(batch) for batch in np.array_split(indices, steps))


def direction_loss(states):
    """Mean 1 - cosine on [pairs, 4, 256, width] final-layer states.

    Common shifts on one side cancel. Treat zero differences as ties, with no
    gradient for that pair. Report norms independently of assignment accuracy.
    """
    if (states.ndim != 4 or states.shape[1:3] != (4, 256)
            or not states.is_floating_point() or not states.numel()):
        raise ValueError("expected nonempty pairs of four named pathway states")
    if states.dtype in (torch.bfloat16, torch.float16):
        states = states.float()
    if not torch.isfinite(states).all():
        raise ValueError("nonfinite pathway states")
    a, b, c, d = states.flatten(2).unbind(1)
    p, n = a - b, c - d
    r = p.norm(dim=1)
    s = n.norm(dim=1)
    valid = (r > 1e-6) & (s > 1e-6)
    similarity = (p * n).sum(1) / (r.clamp_min(1e-6) * s.clamp_min(1e-6))
    similarity = similarity.masked_fill(~valid, 0).clamp(-1, 1)
    loss = 1 - similarity.mean()
    with torch.no_grad():
        ties = similarity.abs() <= 1e-10
        credit = (similarity > 1e-10).to(states.dtype) + .5 * ties
        info = dict(direction=loss.detach(), quads=len(states), pos_norm=r.mean(),
                    neg_norm=s.mean(), accuracy=credit.mean(), ties=ties.sum(),
                    degenerate=(~valid).sum())
    return loss, info


def direction_step(encoder, bank, quads):
    """Use identical support within each polarity before any normalization.

    The two supports may be completely disjoint across polarities. Neither
    source IDs nor other metadata are passed to the encoder.
    """
    if not encoder.training:
        raise ValueError("training only")
    if (quads.ndim != 2 or quads.shape[1] != 4 or quads.dtype != torch.long
            or quads.device.type != "cpu" or not len(quads)
            or quads.min() < 0 or quads.max() >= len(bank["train"])
            or quads.unique().numel() != quads.numel() or not bank["train"][quads].all()):
        raise ValueError("expected distinct training indices")
    src, group, assay = (bank[k][quads] for k in ("source", "excl", "assay"))
    if (not torch.equal(src[:, :2], src[:, 2:])
            or not torch.equal(group[:, :2], group[:, 2:])
            or group[:, :2].unique().numel() != 2 * len(quads)
            or src[:, :2].unique().numel() != 2 * len(quads)
            or (assay < 0).any() or (assay // 2 != assay[:, :1] // 2).any()
            or (assay % 2 != torch.tensor([1, 1, 0, 0])).any()):
        raise ValueError("invalid source, exclusion block, study or polarity")
    mask = bank["measured"][quads]
    common = mask[:, ::2] & mask[:, 1::2]
    if (common.sum(-1) < 8).any():
        raise ValueError("insufficient within-polarity common support")
    keep = common.flatten(0, 1).repeat_interleave(2, dim=0)
    values = bank["values"][quads.flatten()].masked_fill(~keep[..., None], 0)
    device = next(encoder.parameters()).device
    h = encoder(values.to(device), keep.to(device), (assay.flatten() % 2).to(device))
    loss, info = direction_loss(h.unflatten(0, (len(quads), 4)))
    info.update(no_cross=(~(common[:, 0] & common[:, 1]).any(1)).sum(),
                positive_windows=common[:, 0].sum(), negative_windows=common[:, 1].sum())
    return loss, info
