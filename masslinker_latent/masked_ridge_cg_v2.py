"""Masked ridge PCG with a reusable common-Gram Cholesky preconditioner.

The common Gram is ONLY a preconditioner: every output keeps its own masked,
mass-normalized normal equation. No validation data or labels are accepted.
"""
import math

import torch


def _features(X, row_weight, penalty):
    if not isinstance(X, torch.Tensor) or not isinstance(row_weight, torch.Tensor):
        raise TypeError('Features and weights must be torch tensors')
    if X.ndim != 2 or not X.shape[0] or not X.shape[1] or row_weight.shape != (X.shape[0],):
        raise ValueError('Expected nonempty X[N,D] and row_weight[N]')
    if X.dtype != torch.float64 or row_weight.dtype != torch.float64:
        raise TypeError('Features and weights must be float64')
    if X.device != row_weight.device:
        raise ValueError('Features and weights must share one device')
    if (not isinstance(penalty, (int, float)) or isinstance(penalty, bool)
            or not math.isfinite(penalty) or penalty <= 0):
        raise ValueError('Finite positive penalty required')
    if (not torch.isfinite(X).all() or not torch.isfinite(row_weight).all()
            or (row_weight < 0).any() or not (X[:, -1] == 1).all()):
        raise ValueError('Finite features, nonnegative finite weights, final all-one bias required')


@torch.no_grad()
def prepare_preconditioner(X, row_weight, penalty=1e-3):
    """Return lower L where LL.T=X.T diag(w/sum(w)) X+penalty*P.

    P's final diagonal is zero (unpenalized bias). Positive total weight and
    positive penalty guarantee positive definiteness in exact arithmetic.
    Row chunks avoid materializing a second full weighted feature matrix.
    The caller may reuse this tensor across output blocks of the same X.
    No jitter or modification to the requested penalty is performed.
    """
    _features(X, row_weight, penalty)
    mass = row_weight.sum()
    if not torch.isfinite(mass) or mass <= 0:
        raise ValueError('Finite positive total training weight required')
    gram = X.new_zeros((X.shape[1], X.shape[1]))
    for start in range(0, len(X), 4096):
        block = X[start:start+4096]
        weights = row_weight[start:start+4096] / mass
        gram.addmm_(block.T, weights[:, None] * block)
    gram.diagonal()[:-1].add_(penalty)
    # Symmetrize accumulation roundoff explicitly before factorization.
    gram = (gram + gram.T) * .5
    if not torch.isfinite(gram).all():
        raise ValueError('Nonfinite common Gram')
    factor, info = torch.linalg.cholesky_ex(gram, check_errors=False)
    if info != 0 or not torch.isfinite(factor).all():
        raise ValueError('Common Gram Cholesky failed; no automatic jitter')
    return factor


@torch.no_grad()
def fit_masked_ridge_cg(X, Y, mask, row_weight, *, preconditioner=None,
                        initial_coef=None, penalty=1e-3, tol=1e-6, max_iter=200):
    """Solve each masked weighted ridge system with fixed PCG.

    Objective for output j: sum_i w_i m_ij (X_i beta_j-Y_ij)^2 / mass_j
    + penalty*||beta_j[:-1]||^2. A supplied preconditioner must be a finite
    lower-triangular positive-diagonal Cholesky factor; it never replaces A_j.
    None selects per-output Jacobi. Warm starts recompute exact residuals and
    restart directions, without inheriting an old solver's conjugate history.
    All numeric tensors must be float64 on one device. Hidden Y and unsupported
    initial-coefficient columns may contain NaN. Unsupported output coef and
    residual are NaN, iterations zero, converged False, and unsupported True.
    Relative residual is ||A_j beta_j-b_j||/||b_j||, denominator one if b_j=0.
    """
    _features(X, row_weight, penalty)
    if not isinstance(Y, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise TypeError('Targets and mask must be torch tensors')
    if (Y.ndim != 2 or Y.shape[0] != len(X) or not Y.shape[1]
            or mask.shape != Y.shape):
        raise ValueError('Expected Y/mask[N,T] with nonempty output dimension')
    if Y.dtype != torch.float64 or mask.dtype != torch.bool:
        raise TypeError('Targets must be float64 and mask bool')
    if Y.device != X.device or mask.device != X.device:
        raise ValueError('All tensors must share one device')
    if (not isinstance(tol, (int, float)) or isinstance(tol, bool)
            or not math.isfinite(tol) or tol <= 0
            or type(max_iter) is not int or max_iter < 1):
        raise ValueError('Finite positive tolerance and positive integer iteration budget required')
    if preconditioner is not None:
        if (not isinstance(preconditioner, torch.Tensor)
                or preconditioner.shape != (X.shape[1], X.shape[1])
                or preconditioner.dtype != X.dtype or preconditioner.device != X.device):
            raise ValueError('Compatible float64 Cholesky factor required')
        if (not torch.isfinite(preconditioner).all()
                or (preconditioner.diagonal() <= 0).any()
                or not torch.equal(preconditioner, torch.tril(preconditioner))):
            raise ValueError('Finite lower-triangular positive-diagonal factor required')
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
    if not torch.isfinite(rhs).all():
        raise ValueError('Nonfinite normal equations')
    if preconditioner is None:
        diagonal = X.square().T @ weighted + regularizer
        diagonal = torch.where(unsupported[None], torch.ones_like(diagonal), diagonal)
        if not torch.isfinite(diagonal).all() or (diagonal <= 0).any():
            raise ValueError('Invalid Jacobi diagonal')

        def inverse(r):
            return r / diagonal
    else:
        def inverse(r):
            return torch.cholesky_solve(r, preconditioner, upper=False)

    if initial_coef is None:
        coef = torch.zeros_like(rhs)
    else:
        if (not isinstance(initial_coef, torch.Tensor) or initial_coef.shape != rhs.shape
                or initial_coef.dtype != X.dtype or initial_coef.device != X.device):
            raise ValueError('Compatible float64 initial coefficients required')
        coef = torch.where(unsupported[None], torch.zeros_like(rhs), initial_coef)
        if not torch.isfinite(coef).all():
            raise ValueError('Supported initial coefficients must be finite')
    residual = rhs - operator(coef)
    norm_b = torch.linalg.vector_norm(rhs, dim=0)
    denominator = torch.where(norm_b == 0, torch.ones_like(norm_b), norm_b)
    relative = torch.linalg.vector_norm(residual, dim=0) / denominator
    active = (~unsupported) & (relative > tol)
    z = inverse(residual)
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
        candidate = active & (relative <= tol)
        if candidate.any():
            exact = rhs - operator(coef)
            residual = torch.where(candidate[None], exact, residual)
            relative = torch.linalg.vector_norm(residual, dim=0) / denominator
        next_active = active & (relative > tol)
        z = inverse(residual)
        next_rz = (residual * z).sum(0)
        beta = torch.where(next_active, next_rz / torch.where(active, rz, torch.ones_like(rz)), 0)
        beta = torch.where(candidate, torch.zeros_like(beta), beta)
        direction = torch.where(next_active[None], z + direction * beta, torch.zeros_like(z))
        active, rz = next_active, next_rz
    relative = torch.linalg.vector_norm(rhs - operator(coef), dim=0) / denominator
    converged = (~unsupported) & (~breakdown) & torch.isfinite(relative) & (relative <= tol)
    coef[:, unsupported] = float('nan')
    relative[unsupported] = float('nan')
    return dict(coef=coef, relative_residual=relative, iterations=iterations,
                converged=converged, mass=mass, unsupported=unsupported)
