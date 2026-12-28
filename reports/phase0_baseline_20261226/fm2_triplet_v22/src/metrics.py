"""Label-free physical evaluation with the original fixed validation masks.

The 0.5 Da decoder has no training objective in this matrix. The coarse heads
receive supervision only in the band-MIM arms. Retain the remaining random
decoder scores as controls, never as model selection or reconstruction claims.
"""
import torch

from reports.phase0_baseline_20261226.fm2_overnight_v2.src.masslinker_latent.fm2 import (
    dual, v2_metrics as old,
)


def _targets(model, x, pol, hide):
    """Aggregate unmasked two-column targets and occupancy, separately by polarity.

    An entity must be fully hidden, including members without a measured peak.
    The high-mass subset uses the same prediction and full-entity visibility
    rule, with only observed members at m/z >= 650 contributing to its target.
    """
    cols = dual.columns(x)
    high = torch.arange(8192, device=x.device) >= 1300
    both = torch.cat((cols, cols*high[None, :, None]), 2)
    bands = both.reshape(len(x), 256, 32, 6).sum(2)
    complete_band = hide.view(len(x), 256, 32).all(2)
    cells = both.index_select(1, model.bins)
    revealed = ~hide.index_select(1, model.bins)
    paths = model.edges[pol] @ torch.cat((cells, revealed.unsqueeze(2).float()), 2)
    complete = torch.cat((paths[:, :, 6] == 0, complete_band), 1)
    stats = torch.cat((paths[:, :, :6], bands), 1).reshape(len(x), 512, 2, 3).transpose(1, 2)
    count = stats[..., 2]
    return stats[..., :2]/count.clamp_min(1).unsqueeze(-1), count > 0, complete


def _coarse_scores(groups, target, present, complete, pred, wrong):
    """Center targets on all measured entities, predictions on eligible masks.

    The true and mismatched arms share each target's mask and occupancy. Both
    arms use the same sample-weighted convention as the fine-grid diagnostic.
    """
    valid = present & complete[:, None]
    # [N, mass subset, token, arm, intensity column]
    both = torch.stack((pred, wrong), 2)[:, None]
    errors = torch.empty((*target.shape[:-1], 2, 2), device=target.device)
    dev = torch.empty_like(target)
    for group in groups:
        rows = torch.as_tensor(group, device=target.device)
        obs, masked = present[rows], valid[rows]
        y = target[rows]
        ref = (y*obs[..., None]).sum(0)/obs.sum(0).clamp_min(1)[..., None]
        dev[rows] = y-ref
        z = both[rows]
        mu = (z*masked[..., None, None]).sum(0)/masked.sum(0).clamp_min(1)[..., None, None]
        errors[rows] = z-mu
    names, parts, counts = [], [], []
    for index, suffix in enumerate(('', '_high')):
        for kind, sl in [('path', slice(256)), ('band', slice(256, 512))]:
            mask = valid[:, index, sl]
            arms = errors[:, index, sl]
            names.append(kind+suffix)
            counts.append(mask.sum())
            parts.append(old._terms(dev[:, index, sl], arms[..., 0, :], arms[..., 1, :], mask))
    result = {}
    for name, block, count in zip(names, torch.stack(parts).double().cpu().numpy(),
                                  torch.stack(counts).tolist()):
        result['r2_'+name], result['r2_'+name+'_mismatch'] = old._r2(block)
        result['n_'+name] = count
    return result


@torch.no_grad()
def evaluate(model, pool, return_proj=False):
    """Reuse one three-view forward for geometry, fine grid and both coarse scales."""
    model.eval()
    device = pool.log.device
    rng = torch.Generator(device=device).manual_seed(old.SEED+61)
    zs, ps, targets = [], [], []
    fine, control = torch.empty_like(pool.dev), torch.empty_like(pool.dev)
    pred = pool.dev.new_empty((pool.n, 512, 2))
    wrong = torch.empty_like(pred)
    mask = torch.empty_like(pool.log, dtype=torch.bool)
    for start in range(0, pool.n, old.BATCH):
        rows = slice(start, start+old.BATCH)
        x, pol = pool.log[rows], pool.sign[rows]
        hide, _ = dual.Dual.masks(model, pol, rng)
        mask[rows] = hide & (x > 0)
        targets.append(_targets(model, x, pol, hide))
        inputs = torch.cat((x, x.masked_fill(hide, 0), pool.log[pool.swap[rows]].masked_fill(hide, 0)))
        with old._amp(device):
            z, real, mis = model(inputs, pol.repeat(3)).chunk(3)
            zs.append(z.clone())
            ps.append(model.project(z))
            fine[rows], control[rows] = model.decode(real)[0], model.decode(mis)[0]
            pred[rows], wrong[rows] = model.coarse(real), model.coarse(mis)
    z, proj = torch.cat(zs), torch.cat(ps)
    del zs, ps
    result = old._geometry(z, proj, pool)
    del z
    result.update(old._centered_checks(pool, fine, control, mask))
    result.update(_coarse_scores(pool.groups, *(torch.cat(part) for part in zip(*targets)), pred, wrong))
    return (result, proj) if return_proj else result
