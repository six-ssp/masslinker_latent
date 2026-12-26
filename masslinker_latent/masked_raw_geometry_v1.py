"""Unlabeled within-assay geometry retention using mutually observed signal values.

Research hypothesis, not a claim of biological ground truth: distances may still
contain batch or nuisance variation. Neither unobserved zero fill nor labels are
used to construct pair targets. Study/polarity/route strata are enforced upstream.
"""
import torch
from torch.nn import functional as F


def common_observation_distances(values, observed, source_ids, minimum_features=64):
    x=values.float().flatten(1);m=observed.bool().flatten(1)
    if x.shape!=m.shape or source_ids.shape!=(len(x),):raise ValueError('Aligned numeric values, observed mask and sources required')
    x=x.masked_fill(~m,0)
    if not torch.isfinite(x).all():raise ValueError('Nonfinite observed value')
    # Bound influence in fixed training-normalized units; this is not imputation.
    x=x.clamp(-10,10);mf=m.float();overlap=mf@mf.T
    partial=x.square()@mf.T
    distance=(partial+partial.T-2*(x@x.T)).clamp_min(0)/overlap.clamp_min(1)
    eligible=(overlap>=minimum_features)&(source_ids[:,None]!=source_ids[None,:])
    eligible=eligible&torch.ones_like(eligible).triu(1)
    return distance,eligible


def raw_geometry(batch, source_ids):
    if batch[9].any() and not batch[9].all():raise ValueError('One extraction/QC route per geometry batch required')
    if batch[9].all():values,mask=batch[6],batch[7]
    else:values,mask=batch[0],batch[1][...,None].expand_as(batch[0])
    return common_observation_distances(values,mask,source_ids)


def euclidean(z):
    x=z.flatten(1).float();norm=x.square().sum(1)
    return (norm[:,None]+norm[None,:]-2*x@x.T).clamp_min(0)/x.shape[1]


def relative_geometry_loss(z,target,eligible):
    if not eligible.any():return z.sum()*0
    predicted=euclidean(z)[eligible];truth=target.detach()[eligible]
    if not (truth>1e-8).any():return z.sum()*0
    # Relative pair geometry is scale-free; anchor term separately preserves scale.
    target_scale=truth.median().clamp_min(1e-6)
    predicted_scale=predicted.detach().median().clamp_min(1e-6)
    return F.smooth_l1_loss(torch.log1p(predicted/predicted_scale),torch.log1p(truth/target_scale))


def masked_view(batch, probability=.15):
    if not 0<=probability<1:raise ValueError('Mask probability in [0,1) required')
    valid=torch.where(batch[9][:,None],batch[7].any(-1),batch[1])
    if not valid.any(1).all():raise ValueError('Every row needs visible signal')
    visible=valid&(torch.rand(valid.shape,device=valid.device)>=probability)
    empty=~visible.any(1)
    if empty.any():
        ids=empty.nonzero().flatten();visible[ids,valid[ids].float().argmax(1)]=True
    result=list(batch);result[1]=batch[1]&visible;result[7]=batch[7]&visible[...,None]
    # All aliases/thresholds of one window are hidden together. Coverage-known
    # fields remain assay facts; model value paths receive the masked support.
    return tuple(result)


def objective(model, teacher, batch, source_ids, arm='raw_geometry'):
    with torch.no_grad():reference=teacher.encode_batch(batch).float()
    target,eligible=raw_geometry(batch,source_ids)
    if arm=='parent_geometry':target=euclidean(reference)
    elif arm!='raw_geometry':raise ValueError('Unknown declared arm')
    z=model.encode_batch(batch).float();masked=model.encode_batch(masked_view(batch)).float()
    scale=reference.detach().flatten(1).std(0,unbiased=False).clamp_min(.1).reshape(1,*reference.shape[1:])
    geometry=relative_geometry_loss(z,target,eligible)
    anchor=((z-reference)/scale).square().mean()
    consistency=((masked-z.detach())/scale).square().mean()
    loss=geometry+.05*anchor+.1*consistency
    return loss,dict(geometry=geometry.detach(),anchor=anchor.detach(),consistency=consistency.detach(),eligible_pairs=int(eligible.sum()))
