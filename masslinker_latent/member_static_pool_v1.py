"""Candidate pathway sketch with sample-independent denominators.

No change to the active/pinned model. This helper first serves a frozen-input
diagnostic; using it in training requires a separately declared experiment.
"""
import torch


def pool_fixed_scale(values,visible,membership,member_codes):
    if values.ndim!=3 or values.shape[1:]!=(membership.shape[1],2):
        raise ValueError('Expected batch x members x two descriptors')
    if visible.shape!=values.shape[:2] or visible.dtype!=torch.bool:
        raise ValueError('Aligned Boolean visibility required')
    clean=values.masked_fill(~visible[...,None],0)
    if not torch.isfinite(clean).all():raise ValueError('Finite visible values required')
    observed=visible.to(values.dtype);count=observed@membership.T
    if not (count.sum(1)>0).all():raise ValueError('At least one mapped visible member required')
    size=membership.sum(1)
    if not (size>0).all():raise ValueError('Nonempty pathways required')
    mean=torch.einsum('pw,bwf->bpf',membership,clean)/size[None,:,None]
    bound=torch.cat([clean[...,None]*member_codes[None,:,None,:],observed[:,:,None,None]*member_codes[None,:,None,:]],dim=2)
    coded=torch.einsum('pw,bwk->bpk',membership,bound.flatten(2))/size.sqrt()[None,:,None]
    return torch.cat([mean,coded],-1),count/size
