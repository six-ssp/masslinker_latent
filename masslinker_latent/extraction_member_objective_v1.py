"""Clean/difference/retention for explicitly typed extraction inputs.

The objective weights match the completed unmasked candidate. Metadata never
bypasses the latent; pairs must already be checked by the dataset adapter.
"""
import torch


def packed_retention_loss(model, batches, device, teacher, *, retention_weight,
                          masked_weight):
    if retention_weight != 1. or masked_weight != 0.:
        raise ValueError('Fixed retention1 and unmasked0 objective required')
    if not batches or model.config.moe or model.gate is not None:
        raise ValueError('Nonempty batches and uniform experts required')
    count = len(batches)
    offset = 0
    permutations, weights, difference_weights, joints = [], [], [], []
    for values, valid, poles, extraction, coverage, known, visible, perm in batches:
        n = len(values)
        if n < 1 or valid.device.type != 'cpu' or perm.device.type != 'cpu':
            raise ValueError('Nonempty CPU sampling masks and permutations required')
        if valid.dtype != torch.bool or valid.shape != values.shape[:2] or not valid.any(1).all():
            raise ValueError('Every sample needs supported targets')
        if perm.dtype != torch.long or sorted(perm.tolist()) != list(range(n)):
            raise ValueError('Within-microbatch permutation required')
        joint = valid & valid[perm]
        supported = joint.any(1)
        weights.append(torch.full((n,), 1 / (count * n)))
        difference_weights.append(supported.float() / (count * max(1, int(supported.sum()))))
        permutations.append(perm + offset)
        joints.append(joint)
        offset += n
    target = torch.cat([b[0] for b in batches]).to(device)
    valid = torch.cat([b[1] for b in batches]).to(device)
    poles = torch.cat([b[2] for b in batches]).to(device)
    permutation = torch.cat(permutations).to(device)
    weights = torch.cat(weights).to(device)
    dw = torch.cat(difference_weights).to(device)
    joint = torch.cat(joints).to(device)
    extraction = torch.cat([b[3] for b in batches]).to(device)
    coverage = torch.cat([b[4] for b in batches]).to(device)
    known = torch.cat([b[5] for b in batches]).to(device)
    if not torch.equal(extraction, extraction[permutation]):
        raise ValueError('Difference pairs cannot mix extraction definitions')
    # Masks are still drawn by the trainer to preserve paired RNG/exposure.
    # No masked prediction is computed or represented by a fabricated zero metric.
    prediction, latent, diag = model(target, valid, poles, extraction, coverage, known)
    clean = prediction.float().masked_fill(~valid[..., None], 0)
    safe_target = target.masked_fill(~valid[..., None], 0).float()
    if not torch.stack([torch.isfinite(x).all() for x in (clean, safe_target, diag['balance'])]).all():
        raise FloatingPointError('Supported targets or predictions are nonfinite')
    denom = valid.sum(1) * target.shape[-1]
    clean_mse = (((clean - safe_target).square().sum((1, 2)) / denom) * weights).sum()
    delta_prediction = (clean - clean[permutation]).masked_fill(~joint[..., None], 0)
    delta_target = (safe_target - safe_target[permutation]).masked_fill(~joint[..., None], 0)
    difference = (((delta_prediction - delta_target).square().sum((1, 2)) /
                   (joint.sum(1).clamp_min(1) * target.shape[-1])) * dw).sum()
    fixed_target = teacher.target(target, valid, poles, extraction)
    flat = latent.flatten(1).float()
    if flat.shape != fixed_target.shape:
        raise ValueError('Full latent target shape required')
    error = ((flat - fixed_target).square().sum(1) / teacher.feature_width * weights).sum()
    baseline = (fixed_target.square().sum(1) / teacher.feature_width * weights).sum()
    if not torch.isfinite(torch.stack([error, baseline])).all():
        raise FloatingPointError('Nonfinite direct latent target')
    return dict(loss=clean_mse + .25 * difference + .01 * diag['balance'] + error,
                clean_mse=clean_mse, difference_mse=difference, routing_balance=diag['balance'],
                difference_supported_fraction=(joint.float().mean(1) * weights).sum(),
                retention_mse=error, retention_zero_baseline=baseline)
