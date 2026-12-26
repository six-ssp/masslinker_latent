"""Independent masked ridge systems, without forming feature Gram matrices.

The caller supplies *training* arrays only and any desired source/sample
weights. No validation selection, feature normalization or model fitting beyond
these linear systems occurs here. Each output has its own observed-row mass.
"""
import math

import torch


@torch.no_grad()
def fit_masked_ridge_cg(X, Y, mask, row_weight, *, penalty=1e-3,
                        tol=1e-6, max_iter=200):
    """Return coefficients and per-output convergence diagnostics.

    Minimize sum_i w_i m_ij (X_i beta_j-Y_ij)^2 / mass_j
    + penalty * ||beta_j[:-1]||^2, where mass_j=sum_i w_i m_ij.
    X's final column must be one (the unpenalized intercept). Floating inputs
    must be float64 tensors on one device. Hidden Y entries may be nonfinite.
    Unsupported columns have NaN coefficients/residual and are NOT converged.
    ``relative_residual`` is independently recomputed ||A beta-b|| / ||b||;
    for a zero right-hand side its denominator is one. No Gram matrix is made.
    """
    if not all(isinstance(t, torch.Tensor) for t in (X, Y, mask, row_weight)):
        raise TypeError('Inputs must be torch tensors')
    if (X.ndim != 2 or Y.ndim != 2 or not X.shape[0] or not X.shape[1]
            or not Y.shape[1] or Y.shape[0] != X.shape[0]
            or mask.shape != Y.shape or row_weight.shape != (X.shape[0],)):
        raise ValueError('Expected nonempty X[N,D], Y/mask[N,T], row_weight[N]')
    if any(t.dtype != torch.float64 for t in (X, Y, row_weight)) or mask.dtype != torch.bool:
        raise TypeError('X, Y and weights must be float64; mask must be bool')
    if any(t.device != X.device for t in (Y, mask, row_weight)):
        raise ValueError('All inputs must share one device')
    if (not isinstance(penalty, (float, int)) or isinstance(penalty, bool)
            or not math.isfinite(penalty) or penalty <= 0
            or not isinstance(tol, (float, int)) or isinstance(tol, bool)
            or not math.isfinite(tol) or tol <= 0
            or type(max_iter) is not int or max_iter < 1):
        raise ValueError('Positive finite penalty/tol and positive integer max_iter required')
    if (not torch.isfinite(X).all() or not torch.isfinite(row_weight).all()
            or (row_weight < 0).any() or not (X[:, -1] == 1).all()):
        raise ValueError('Finite features, nonnegative finite weights, and final all-one bias required')
    # Sanitize BEFORE products: multiplying a masked NaN by zero is not safe.
    clean_y = torch.where(mask, Y, torch.zeros_like(Y))
    if not torch.isfinite(clean_y).all():
        raise ValueError('Observed targets must be finite')
    weighted = mask.to(X.dtype) * row_weight[:, None]
    mass = weighted.sum(0)
    if not torch.isfinite(mass).all():
        raise ValueError('Nonfinite observed mass')
    unsupported = mass == 0
    weighted = weighted / torch.where(unsupported, torch.ones_like(mass), mass)
    regularizer = X.new_full((X.shape[1], 1), float(penalty))
    regularizer[-1] = 0

    def operator(v):
        return X.T @ (weighted * (X @ v)) + regularizer * v

    rhs = X.T @ (weighted * clean_y)
    diagonal = X.square().T @ weighted + regularizer
    if not torch.isfinite(rhs).all() or not torch.isfinite(diagonal).all():
        raise ValueError('Nonfinite normal equations')
    # Unsupported systems are inert and reported separately; their bias
    # diagonal is zero, so use one solely to keep inactive arithmetic safe.
    diagonal = torch.where(unsupported[None], torch.ones_like(diagonal), diagonal)
    coef = torch.zeros_like(rhs)
    residual = rhs.clone()
    norm_b = torch.linalg.vector_norm(rhs, dim=0)
    denominator = torch.where(norm_b == 0, torch.ones_like(norm_b), norm_b)
    active = (~unsupported) & (norm_b > 0)
    z = residual / diagonal
    direction = torch.where(active[None], z, torch.zeros_like(z))
    rz = (residual * z).sum(0)
    iterations = torch.zeros(Y.shape[1], dtype=torch.int64, device=X.device)
    breakdown = torch.zeros_like(active)
    for _ in range(max_iter):
        if not active.any():
            break
        applied = operator(direction)
        curvature = (direction * applied).sum(0)
        valid = active & torch.isfinite(curvature) & (curvature > 0) & torch.isfinite(rz) & (rz > 0)
        breakdown |= active & ~valid
        active = valid
        alpha = torch.where(active, rz / torch.where(active, curvature, torch.ones_like(curvature)), 0)
        coef += direction * alpha
        residual -= applied * alpha
        iterations += active.to(torch.int64)
        relative = torch.linalg.vector_norm(residual, dim=0) / denominator
        # Verify candidate convergence with the original normal equations,
        # not just the recursively accumulated residual.
        candidate = active & (relative <= tol)
        if candidate.any():
            exact = rhs - operator(coef)
            residual = torch.where(candidate[None], exact, residual)
            relative = torch.linalg.vector_norm(residual, dim=0) / denominator
        next_active = active & (relative > tol)
        z = residual / diagonal
        next_rz = (residual * z).sum(0)
        beta = torch.where(next_active, next_rz / torch.where(active, rz, torch.ones_like(rz)), 0)
        # An exact-residual replacement starts a new conjugate-gradient
        # direction for that column, avoiding a stale recurrence.
        beta = torch.where(candidate, torch.zeros_like(beta), beta)
        direction = torch.where(next_active[None], z + direction * beta, torch.zeros_like(z))
        active, rz = next_active, next_rz
    relative = torch.linalg.vector_norm(rhs - operator(coef), dim=0) / denominator
    converged = (~unsupported) & (~breakdown) & torch.isfinite(relative) & (relative <= tol)
    coef[:, unsupported] = float('nan')
    relative[unsupported] = float('nan')
    return dict(coef=coef, relative_residual=relative, iterations=iterations,
                converged=converged, mass=mass, unsupported=unsupported)
