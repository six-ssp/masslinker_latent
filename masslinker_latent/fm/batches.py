"""Grouping, masking and training for a frozen set of source spectra.

No disease labels, study names, clinical test files or patient identifiers are
needed here. Integer assay IDs encode two polarities per study, with positive
polarity in the odd positions. A source is an audited specimen group.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from .objectives import dev_mim, invariance, physiology, shared_mask


@dataclass(frozen=True)
class Objective:
    inv: float = 0.15
    phys: float = 0.06
    mask: float = 0.25


def check_split(bank, representatives):
    """Reject overlap, misaligned rows and inconsistent alias definitions."""
    n = len(bank["train"])
    for k, shape in {
        "x": (n, 256, 9), "aug": (n, 256, 9), "c": (n, 256), "c2": (n, 256),
        "z": (n, 256, 9), "y": (n, 6), "train": (n,), "assay": (n,),
        "source": (n,), "excl": (n,),
    }.items():
        if tuple(bank[k].shape) != shape:
            raise ValueError(f"unexpected shape for {k}")
    train = bank["train"]
    if train.dtype != torch.bool or train.all() or not train.any():
        raise ValueError("provide disjoint nonempty training and validation partitions")
    if representatives.shape != (256,) or representatives.dtype != torch.long:
        raise ValueError("expected 256 alias indices")
    if representatives.min() < 0 or representatives.max() >= 256:
        raise ValueError("representative out of range")
    if not torch.equal(representatives[representatives], representatives):
        raise ValueError("representatives must refer to themselves")
    for key in ("assay", "source", "excl"):
        ids = bank[key] // 2 if key == "assay" else bank[key]
        if set(ids[train].tolist()).intersection(ids[~train].tolist()):
            raise ValueError(f"overlapping {key} groups")
    for start in range(0, n, 512):
        for key in ("x", "aug", "c", "c2"):
            z = bank[key][start:start + 512]
            if not torch.isfinite(z).all() or not torch.equal(z, z[:, representatives]):
                raise ValueError(f"invalid input or inconsistent membership in {key}")


def paired_batches(bank, training, epoch, batch, seed=20261226):
    """Shuffle within assay blocks and select one same-source view per anchor."""
    rng = np.random.default_rng([seed, epoch if training else 0, int(training)])
    ids = np.flatnonzero(bank["train"].numpy() == training)
    assay = bank["assay"].numpy()
    source = bank["source"].numpy()
    x = ids[np.lexsort((rng.random(len(ids)), assay[ids]))]
    x = np.roll(x, int(rng.integers(batch)))
    mate = np.arange(len(source))
    u = ids[np.argsort(source[ids], kind="stable")]
    starts = np.r_[0, np.where(np.diff(source[u]))[0] + 1]
    ends = np.r_[starts[1:], len(u)]
    for start, end in zip(starts[ends - starts >= 2], ends[ends - starts >= 2]):
        rows = u[start:end]
        if np.ptp(assay[rows]) == 0:
            continue
        for k in rows:
            if rng.random() < 0.35:
                mate[k] = rng.choice(rows[assay[rows] != assay[k]])
    if not np.array_equal(assay[x] // 2, assay[mate[x]] // 2):
        raise ValueError("positive pair crossed a study boundary")
    parts = np.array_split(x, math.ceil(len(x) / batch))
    for j in rng.permutation(len(parts)):
        yield torch.from_numpy(parts[j]), torch.from_numpy(mate[parts[j]])


def pretrain_step(model, bank, u, v, representatives, seed, objective=Objective()):
    """One forward pass for paired reconstruction, invariance and attribute losses.

    bank stays on CPU. Send just the selected rows to the model device.
    z contains scaled, leave-source-out deviations and one eligible weight.
    y contains three standardized attributes followed by three weights.
    """
    if not torch.equal(bank["source"][u], bank["source"][v]):
        raise ValueError("positive pair must share an audited source")
    if not torch.equal(bank["train"][u], bank["train"][v]):
        raise ValueError("pair crosses a data partition")
    if model.training and not bank["train"][u].all():
        raise ValueError("validation data cannot be used for training")
    n = len(u)
    device = next(model.parameters()).device
    mask = shared_mask(
        bank["x"][u, :, 8], representatives,
        generator=torch.Generator().manual_seed(seed), probability=objective.mask,
    )
    z, y = bank["z"][u].to(device), bank["y"][u].to(device)
    x = torch.cat((bank["x"][u], bank["aug"][v])).to(device)
    coverage = torch.cat((bank["c"][u], bank["c2"][v])).to(device)
    a, b = bank["assay"][u].to(device), bank["assay"][v].to(device)
    hide = torch.cat([mask, torch.zeros_like(mask)]).to(device)
    pred, rep, attr = model(x, coverage, torch.cat((a, b)) % 2, hide)
    weight = hide[:n] * z[..., 8]
    mse = dev_mim(pred[:n], z[..., :8], weight)
    inv = invariance(rep[:n], rep[n:], bank["excl"][u].to(device), a, b)
    terms = physiology(attr[:n], y[:, :3], y[:, 3:])
    aux = terms.sum() / (y[:, 3:].sum(0) > 0).sum().clamp_min(1)
    loss = mse + objective.inv * inv + objective.phys * aux
    return loss, {
        "deviation": mse.detach(), "invariance": inv.detach(), "physiology": aux.detach(),
        "zero": dev_mim(torch.zeros_like(pred[:n]), z[..., :8], weight),
        "active_attributes": (y[:, 3:].sum(0) > 0), "per_attribute": terms.detach(),
        "cross_polarity": (a != b).float().mean(),
    }
