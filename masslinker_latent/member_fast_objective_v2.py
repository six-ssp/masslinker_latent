"""Reconstruction and differences only on supported, comparable targets."""
import torch
from .vectorized_masked_mse import masked_pathway_mse_vectorized as masked_pathway_mse


def loss_terms(clean,masked,target,permutation,balance,valid,difference_valid):
    if difference_valid.shape!=valid.shape or difference_valid.dtype!=torch.bool or bool((difference_valid & ~valid).any()):
        raise ValueError('Comparable differences must be supported targets')
    clean_mse=masked_pathway_mse(clean,target,valid)
    masked_mse=masked_pathway_mse(masked,target,valid)
    if bool(difference_valid.any()):
        difference=masked_pathway_mse(clean-clean[permutation],target-target[permutation],difference_valid)
    else:
        difference=clean[valid].sum()*0
    return dict(loss=clean_mse+masked_mse+.25*difference+.01*balance,clean_mse=clean_mse,
        masked_mse=masked_mse,difference_mse=difference,routing_balance=balance,
        difference_supported_fraction=difference_valid.float().mean())
