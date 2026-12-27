"""Fixed, unlabelled physical checks. Inputs are prepared validation spectra only."""
from contextlib import nullcontext
from functools import lru_cache

import numpy as np
import torch

from .dual import Dual
from .unlabelled import BATCH, SEED


def _amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()


@torch.no_grad()
def embed(model, pool):
    """Return unmasked [injection, token, channel] tensors and the contrastive projections."""
    model.eval()
    latents, projections = [], []
    with _amp(pool.log.device):
        for start in range(0, pool.n, BATCH):
            ix = slice(start, start+BATCH)
            z = model(pool.log[ix], pool.sign[ix])
            latents.append(z)
            projections.append(model.project(z))
    return torch.cat(latents), torch.cat(projections)


@lru_cache(maxsize=2)
def _draws(counts):
    # Reuse the same 5000 stratified, paired resamples across every epoch and family.
    rng = np.random.default_rng(SEED+73)
    return np.concatenate([rng.multinomial(n, np.full(n, 1/n), size=5000)
                           for n in counts], axis=1).astype(np.float64)


def _interval(numer, denom, study, person):
    """Cluster whole subjects within study. The validation centering is held fixed."""
    keys, inverse = np.unique(np.column_stack((study, person)), axis=0, return_inverse=True)
    counts = tuple(np.unique(keys[:, 0], return_counts=True)[1])
    mass = np.stack([np.bincount(inverse.reshape(-1), weights=x) for x in (numer, denom)], axis=1)
    top, bottom = (_draws(counts) @ mass).T
    take = bottom > 0
    return np.quantile(top[take]/bottom[take], [.025, .975]).tolist() if take.any() else None


def _norm(a):
    return torch.nn.functional.normalize(a, dim=1, eps=1.e-12)


def _rr(a, b):
    """Study-centered bidirectional ranks, including the original midpoint tie rule."""
    sim = _norm(a-a.mean(0)) @ _norm(b-b.mean(0)).T

    def one(s):
        correct = s.diag()[:, None]
        return 1/(1+(s > correct).sum(1)+.5*((s == correct).sum(1).double()-1))
    return (one(sim)+one(sim.T))*.5


def _geometry(z, proj, pool):
    result, cosines, ids = {}, [], []
    x = z.flatten(1).float()
    # Shannon effective rank of the centered covariance. Compute the small N x N Gram.
    centered = x-x.mean(0)
    lamb = torch.linalg.eigvalsh(centered @ centered.T).clamp_min_(0)
    p = lamb/lamb.sum().clamp_min(1.e-24)
    erank = torch.where(lamb.sum() > 0, (-torch.special.xlogy(p, p).sum()).exp(), 0.)
    del centered
    for name, features in [('full', x), ('head', proj)]:
        rr, parts = [], {}
        for j, pairs in enumerate(pool.retrieval):
            if any(len(np.unique(i)) != len(pairs) for i in pairs.T):
                raise ValueError('non-unique retrieval endpoint')
            # Frozen val strata have unique sizes. Synthetic groups receive neutral names.
            suffix = {94: '12058', 215: '2319'}.get(len(pairs), f'group{j}')
            a, b = [features.index_select(0, torch.as_tensor(ix, device=x.device)).double()
                    for ix in pairs.T]
            rr.append(_rr(a, b))
            parts['mrr_'+name+'_'+suffix] = rr[-1].mean()
            if name == 'full':
                left, right = pairs.T
                if not (np.array_equal(pool.person[left], pool.person[right]) and
                        len(np.unique(pool.study[pairs])) == 1):
                    raise ValueError('mismatched pair identities or studies')
                cos = _norm(a) @ _norm(b).T
                keep = pool.person[left, None] != pool.person[right][None, :]
                if not keep.any(1).all():
                    raise ValueError('no independent negative')
                mask = torch.as_tensor(keep, device=x.device)
                other = ((cos+cos.T)*mask).sum(1)/(2*mask.sum(1))
                cosines.append(torch.stack((cos.diag(), other), 1))
                ids.append(left)
        parts['mrr_'+name] = torch.cat(rr).mean()
        result.update(zip(parts, torch.stack(list(parts.values())).tolist()))
    pos, neg = torch.cat(cosines).cpu().numpy().T
    rows = np.concatenate(ids)
    result.update(effective_rank=float(erank), donor_cos=float(pos.mean()), other_cos=float(neg.mean()),
                  donor_study_ratio=float(pos.mean()/neg.mean()) if abs(neg.mean()) > 1.e-12 else None,
                  donor_gap=float((pos-neg).mean()),
                  donor_gap_ci=_interval(pos-neg, np.ones_like(pos), pool.study[rows], pool.person[rows]))
    return result


def _terms(dev, prediction, mismatch, mask):
    """Per-injection masked MSE and zero-deviation null, as for the legacy fine grid."""
    weight = mask.unsqueeze(2)
    den = mask.sum(1).clamp_min(1)*2
    return torch.stack([(e.square()*weight).sum((1, 2))/den
                        for e in (prediction-dev, mismatch-dev, dev)], 1)


def _r2(terms):
    actual, mismatch, null = terms.mean(0)
    if null <= 0:
        return None, None
    return float(1-actual/null), float(1-mismatch/null)


def _centered_checks(pool, prediction, mismatch, mask):
    """Remove the intercept for each stratum, masked visible cell and feature.

    Targets are the fixed group deviations from Pool.prepare, calculated over
    all visible observations. A singleton masked prediction thus falls back to
    zero deviation for both arms. Report an additional >=5-support analysis.
    """
    y = pool.dev
    blocks = [_terms(y, prediction, mismatch, mask)]
    support = torch.zeros_like(mask, dtype=torch.int32)
    for group in pool.groups:
        rows = torch.as_tensor(group, device=mask.device)
        observed = mask[rows]
        n = observed.sum(0, dtype=torch.int32)
        support[rows] = n
        for arm in (prediction, mismatch):
            x = arm[rows]
            mu = (x*observed[:, :, None]).sum(0)/n[:, None].clamp_min(1)
            arm[rows] = x-mu
    robust = mask & (support >= 5)
    low = torch.arange(mask.size(1), device=mask.device) < 1300
    blocks.extend(_terms(y, prediction, mismatch, m) for m in (mask, mask & low, mask & ~low, robust))
    raw, main, low, high, strong = torch.stack(blocks).cpu().numpy().astype(np.float64)
    n, single, n5 = torch.stack([m.sum() for m in (mask, mask & (support == 1), robust)]).tolist()
    if not n or main[:, 2].sum() <= 0:
        raise ValueError('no eligible masked validation variance')
    true, wrong = _r2(main)
    by_site = [_r2(main[pool.study == s]) for s in np.unique(pool.study)]
    out = dict(r2_true=true, r2_mismatch=wrong, r2_gap=true-wrong,
               r2_by_study=[v[0] for v in by_site], r2_mismatch_by_study=[v[1] for v in by_site],
               masked_cells=n, singleton_cells=single, support5_fraction=n5/n,
               r2_gap_ci=_interval(main[:, 1]-main[:, 0], main[:, 2], pool.study, pool.person))
    for name, block in [('raw', raw), ('low', low), ('high', high), ('support5', strong)]:
        out['r2_'+name], out['r2_'+name+'_mismatch'] = _r2(block)
    return out


@torch.no_grad()
def evaluate(model, pool, *, return_proj=False):
    """Use identical 1bef034 masks and mismatch donors even for 512-token models."""
    model.eval()
    device = pool.log.device
    rng = torch.Generator(device=device).manual_seed(SEED+61)
    zs, ps, legacy = [], [], []
    pred, mis = torch.empty_like(pool.dev), torch.empty_like(pool.dev)
    mask = torch.empty_like(pool.log, dtype=torch.bool)
    for start in range(0, pool.n, BATCH):
        rows = slice(start, start+BATCH)
        x, pol = pool.log[rows], pool.sign[rows]
        hide, paths = Dual.masks(model, pol, rng)
        mask[rows] = hide & (x > 0)
        inputs = torch.cat((x, x.masked_fill(hide, 0), pool.log[pool.swap[rows]].masked_fill(hide, 0)))
        with _amp(device):
            z, real, wrong = model(inputs, pol.repeat(3)).chunk(3)
            zs.append(z.contiguous().clone())
            ps.append(model.project(z))
            if hasattr(model, 'decode'):
                pred[rows], mis[rows] = model.decode(real)[0], model.decode(wrong)[0]
            else:
                args = (pool.dev[rows], x > 0, pol, hide, paths)
                err = model.errors(real, *args)
                control = model.errors(wrong, *args)
                legacy.append(torch.stack([err[:, 0], control[:, 0], err[:, 1]], 1))
                pred[rows] = model.reconstruct(real[:, 256:]).reshape(-1, 8192, 2)
                mis[rows] = model.reconstruct(wrong[:, 256:]).reshape(-1, 8192, 2)
    z, proj = torch.cat(zs), torch.cat(ps)
    del zs, ps
    result = _geometry(z, proj, pool)
    del z
    result.update(_centered_checks(pool, pred, mis, mask))
    if legacy:
        result['r2_legacy'], result['r2_legacy_mismatch'] = _r2(torch.cat(legacy).double().cpu().numpy())
    return (result, proj) if return_proj else result
