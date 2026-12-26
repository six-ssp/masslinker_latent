"""Independent residual replay from saved coefficients; no fitting or updates."""
import math

import torch


@torch.no_grad()
def replay_block(X, Y, mask, row_weight, coef, penalty):
    """Recompute masked ridge residuals through sample-space prediction errors.

    Numeric inputs are float64 on one device. X[N,D] ends in an all-one
    unpenalized bias; Y/mask[N,T], row_weight[N], coef[D,T]. Every output uses
    alpha=w*mask/sum(w*mask), independently. No training/validation rows are
    selected internally: the caller must bind the fixed training manifest.

    Returns residual_slopes[D-1,T], residual_bias[T], masked_mean[D-1,T],
    mass[T], rhs_norm[T], relative_residual[T], unsupported[T]. Unsupported
    outputs have NaN residuals/means/norms and zero mass. They may have NaN
    coefficients, isolated before multiplication. Hidden Y may be NaN.
    The residual is b-A*coef, and its relative norm uses ||b|| (one if b=0).
    This is a floating-point replay, not a rounding-error certificate.
    """
    inputs = (X, Y, mask, row_weight, coef)
    if not all(isinstance(v, torch.Tensor) for v in inputs):
        raise TypeError('All array inputs must be torch tensors')
    if (X.ndim != 2 or not X.shape[0] or not X.shape[1] or Y.ndim != 2
            or Y.shape[0] != len(X) or not Y.shape[1] or mask.shape != Y.shape
            or row_weight.shape != (len(X),) or coef.shape != (X.shape[1], Y.shape[1])):
        raise ValueError('Expected aligned X[N,D], Y/mask[N,T], weights[N], coef[D,T]')
    if any(v.dtype != torch.float64 for v in (X, Y, row_weight, coef)) or mask.dtype != torch.bool:
        raise TypeError('Numeric inputs must be float64 and mask boolean')
    if any(v.device != X.device for v in inputs):
        raise ValueError('All inputs must share one device')
    if (not isinstance(penalty, (int, float)) or isinstance(penalty, bool)
            or not math.isfinite(penalty) or penalty <= 0):
        raise ValueError('Finite positive penalty required')
    if (not torch.isfinite(X).all() or not (X[:, -1] == 1).all()
            or not torch.isfinite(row_weight).all() or (row_weight < 0).any()):
        raise ValueError('Finite features, all-one final bias and nonnegative finite weights required')
    target = torch.where(mask, Y, torch.zeros_like(Y))
    if not torch.isfinite(target).all():
        raise ValueError('Observed targets must be finite')
    weighted = row_weight[:, None] * mask.to(X.dtype)
    mass = weighted.sum(0)
    if not torch.isfinite(mass).all():
        raise ValueError('Finite observed masses required')
    unsupported = mass == 0
    alpha = weighted / torch.where(unsupported, torch.ones_like(mass), mass)
    clean_coef = torch.where(unsupported[None], torch.zeros_like(coef), coef)
    if not torch.isfinite(clean_coef).all():
        raise ValueError('Supported coefficients must be finite')
    prediction = X @ clean_coef
    observed_prediction = torch.where(mask, prediction, torch.zeros_like(prediction))
    residual = X.T @ (alpha * (target - observed_prediction))
    residual[:-1] -= penalty * clean_coef[:-1]
    rhs = X.T @ (alpha * target)
    mean = X[:, :-1].T @ alpha
    if not all(torch.isfinite(v).all() for v in (residual, rhs, mean)):
        raise ValueError('Nonfinite replay arithmetic')
    rhs_norm = torch.linalg.vector_norm(rhs, dim=0)
    relative = torch.linalg.vector_norm(residual, dim=0) / torch.where(rhs_norm == 0, torch.ones_like(rhs_norm), rhs_norm)
    residual[:, unsupported] = float('nan')
    mean[:, unsupported] = float('nan')
    rhs_norm[unsupported] = float('nan')
    relative[unsupported] = float('nan')
    return dict(residual_slopes=residual[:-1], residual_bias=residual[-1],
                masked_mean=mean, mass=mass, rhs_norm=rhs_norm,
                relative_residual=relative, unsupported=unsupported)
