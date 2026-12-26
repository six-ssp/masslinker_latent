"""Same equal-microbatch objective with one packed reduction and fewer CUDA syncs."""
import torch


def packed_loss(model,batches,device):
    if not batches:raise ValueError('Nonempty microbatches required')
    count=len(batches);offset=0;permutations=[];weights=[];difference_weights=[];joints=[]
    for values,valid,poles,visible,perm in batches:
        n=len(values)
        if n<1 or valid.device.type!='cpu' or perm.device.type!='cpu':
            raise ValueError('CPU sampling masks and permutations required')
        if valid.dtype!=torch.bool or valid.shape!=values.shape[:2] or not valid.any(1).all():
            raise ValueError('Every sample needs supported targets')
        if perm.dtype!=torch.long or sorted(perm.tolist())!=list(range(n)):
            raise ValueError('Within-microbatch permutation required')
        joint=valid & valid[perm];supported=joint.any(1)
        weights.append(torch.full((n,),1/(count*n)))
        difference_weights.append(supported.float()/(count*max(1,int(supported.sum()))))
        permutations.append(perm+offset);joints.append(joint);offset+=n
    target=torch.cat([b[0] for b in batches]).to(device)
    valid=torch.cat([b[1] for b in batches]).to(device)
    visible=torch.cat([b[3] for b in batches]).to(device)
    poles=torch.cat([b[2] for b in batches]).to(device)
    permutation=torch.cat(permutations).to(device)
    weights=torch.cat(weights).to(device);dw=torch.cat(difference_weights).to(device)
    joint=torch.cat(joints).to(device);n=len(target)
    prediction,_,diag=model(torch.cat([target,target]),torch.cat([valid,visible]),torch.cat([poles,poles]))
    clean,masked=prediction[:n].float(),prediction[n:].float()
    safe_clean=clean.masked_fill(~valid[...,None],0)
    safe_masked=masked.masked_fill(~valid[...,None],0)
    safe_target=target.masked_fill(~valid[...,None],0).float()
    checks=torch.stack([torch.isfinite(x).all() for x in (safe_clean,safe_masked,safe_target,diag['balance'])])
    if not bool(checks.all()):raise FloatingPointError('Supported targets or predictions are nonfinite')
    denom=valid.sum(1)*target.shape[-1]
    clean_mse=(((safe_clean-safe_target).square().sum((1,2))/denom)*weights).sum()
    masked_mse=(((safe_masked-safe_target).square().sum((1,2))/denom)*weights).sum()
    delta_prediction=(safe_clean-safe_clean[permutation]).masked_fill(~joint[...,None],0)
    delta_target=(safe_target-safe_target[permutation]).masked_fill(~joint[...,None],0)
    difference=(((delta_prediction-delta_target).square().sum((1,2))/(joint.sum(1).clamp_min(1)*target.shape[-1]))*dw).sum()
    balance=diag['balance']
    return dict(loss=clean_mse+masked_mse+.25*difference+.01*balance,clean_mse=clean_mse,
        masked_mse=masked_mse,difference_mse=difference,routing_balance=balance,
        difference_supported_fraction=(joint.float().mean(1)*weights).sum())
