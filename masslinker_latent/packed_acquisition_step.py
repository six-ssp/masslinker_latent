"""Pack independent clean/masked views without changing source sampling weights.

Only the uniform-expert model is supported: a routed MoE balance loss depends
on batch composition. Numerical GEMM roundoff can differ from microbatching.
"""
import torch
from .acquisition_pathway_objective import loss_terms


def packed_loss_terms(model, batches, device):
    if model.config.moe:
        raise ValueError('Packed step requires uniform experts; MoE balance is batch-dependent')
    if not batches:
        raise ValueError('At least one microbatch is required')
    # Each batch: clean tuple, masked tuple, permutation, valid, difference_valid.
    # CPU preparation preserves original draw/view RNG ordering and membership.
    inputs = [view for batch in batches for view in batch[:2]]
    joined = tuple(torch.cat([view[k] for view in inputs], dim=0).to(device) for k in range(3))
    prediction, _, diagnostic = model(*joined)
    totals = {}; offset = 0
    for clean, masked, permutation, valid, difference_valid in batches:
        n = len(clean[0]); clean_prediction = prediction[offset:offset+n]
        masked_prediction = prediction[offset+n:offset+2*n]
        terms = loss_terms(clean_prediction, masked_prediction, joined[0][offset:offset+n],
                           permutation.to(device), diagnostic['balance'], valid.to(device), difference_valid.to(device))
        for key, value in terms.items():
            totals[key] = totals.get(key, 0) + value / len(batches)
        offset += 2*n
    return totals
