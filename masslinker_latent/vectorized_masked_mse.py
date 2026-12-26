"""Opt-in vectorized candidate; not imported by the active trainer.

Preserves mean squared error over each sample's supported entries, followed by
the supported-sample weighted mean. Reduction order can change floating-point
roundoff; this is not a bitwise-compatible checkpoint implementation.
"""
import torch


def masked_pathway_mse_vectorized(prediction, target, valid, sample_weights=None):
    """Match masked_pathway_mse semantics without a Python loop over samples.

Invalid positions are replaced BEFORE arithmetic, so NaN/Inf there cannot
contribute values or gradients. Empty samples have no numerator or denominator
contribution. All-empty batches and nonpositive total supported weight fail.
On the valid path, value checks require a single host Boolean conversion.
"""
    if (prediction.ndim != 3 or prediction.shape != target.shape
            or valid.shape != prediction.shape[:2] or valid.dtype != torch.bool):
        raise ValueError('B x P x D predictions with a Boolean B x P target mask required')
    support = valid.any(1)
    weights = torch.ones(len(valid), device=prediction.device) if sample_weights is None else sample_weights
    if weights.shape != support.shape:
        raise ValueError('Finite nonnegative sample weights with positive supported mass required')
    # mask before float conversion/subtraction/squaring, not after an operation
    # involving NaN: 0 * NaN in a backward expression would still be NaN.
    expanded = valid[..., None]
    clean_prediction = prediction.masked_fill(~expanded, 0)
    clean_target = target.masked_fill(~expanded, 0)
    effective_weights = weights.masked_fill(~support, 0)
    weight_mass = effective_weights.sum()
    checks = torch.stack((support.any(), torch.isfinite(weights).all(),
                          (weights >= 0).all(), weight_mass > 0,
                          torch.isfinite(clean_prediction).all() & torch.isfinite(clean_target).all()))
    if not bool(checks.all()):
        flags = checks.detach().cpu().tolist()
        if not flags[0]:
            raise ValueError('No supported reconstruction targets in batch')
        if not all(flags[1:4]):
            raise ValueError('Finite nonnegative sample weights with positive supported mass required')
        raise ValueError('Supported predictions and targets must be finite')
    squared = (clean_prediction.float() - clean_target.float()).square()
    counts = valid.sum(1).clamp_min(1) * prediction.shape[-1]
    per_sample = squared.sum(dim=(1, 2)) / counts
    return (per_sample * effective_weights).sum() / weight_mass


def loss_terms_vectorized(clean, masked, target, permutation, balance, valid, difference_valid):
    """Same three-term objective and equal microbatch use as the active trainer."""
    if (difference_valid.shape != valid.shape or difference_valid.dtype != torch.bool
            or bool((difference_valid & ~valid).any())):
        raise ValueError('Comparable differences must be supported targets')
    clean_mse = masked_pathway_mse_vectorized(clean, target, valid)
    masked_mse = masked_pathway_mse_vectorized(masked, target, valid)
    if bool(difference_valid.any()):
        difference = masked_pathway_mse_vectorized(clean - clean[permutation],
            target - target[permutation], difference_valid)
    else:
        difference = clean[valid].sum() * 0
    return dict(loss=clean_mse + masked_mse + .25 * difference + .01 * balance,
                clean_mse=clean_mse, masked_mse=masked_mse, difference_mse=difference,
                routing_balance=balance, difference_supported_fraction=difference_valid.float().mean())
