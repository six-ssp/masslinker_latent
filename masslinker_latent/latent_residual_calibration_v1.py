"""Train-only affine correction of frozen latent target coordinates.

This changes the geometry of an existing representation, not its information
content. Inputs here are latent vectors, never raw measurements or labels.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


def fit_correction(chunks, width, targets, *, ridge=1.0, scale_floor=1e-3,
                   within_weight=1.0, progress=lambda *a, **k: None):
    """chunks() replays (latent, target-minus-projected-latent, weight, group).

    Weights must sum to one over TRAIN. Fit global centered residuals plus
    within-group centered residuals, with ridge on standardized coefficients.
    Validation arrays are deliberately not an argument. Group keys are fixed
    study/polarity identifiers; intercept is the weighted residual mean.
    """
    if ridge <= 0 or scale_floor <= 0 or within_weight < 0:
        raise ValueError('Positive ridge/floor and nonnegative within weight required')
    mass = 0.; mz = np.zeros(width); md = np.zeros(targets)
    zz = np.zeros(width); groups = {}; records = 0
    for z, d, w, keys in chunks():
        z, d, w = np.asarray(z, float), np.asarray(d, float), np.asarray(w, float)
        if (z.shape != (len(w), width) or d.shape != (len(w), targets)
                or len(keys) != len(w) or (w <= 0).any()
                or not all(np.isfinite(x).all() for x in (z, d, w))):
            raise ValueError('Aligned finite training arrays and positive weights required')
        mass += w.sum(); mz += w @ z; md += w @ d; zz += w @ (z*z)
        for key in set(keys):
            take = np.array([k == key for k in keys]); v = w[take]
            old = groups.setdefault(key, [0., np.zeros(width), np.zeros(targets)])
            old[0] += v.sum(); old[1] += v @ z[take]; old[2] += v @ d[take]
        records += len(w)
    if abs(mass-1) > 1e-10 or not records:
        raise ValueError('Training weights must sum to one')
    scale = np.sqrt(np.maximum(zz-mz*mz, scale_floor**2))
    group_means = {k: (v[1]/v[0], v[2]/v[0]) for k, v in groups.items()}
    gram = np.zeros((width, width)); cross = np.zeros((width, targets))
    seen = 0
    for z, d, w, keys in chunks():
        z, d, w = np.asarray(z, float), np.asarray(d, float), np.asarray(w, float)
        x = (z-mz)/scale; y = d-md
        gram += x.T @ (w[:, None]*x); cross += x.T @ (w[:, None]*y)
        if within_weight:
            gx = np.stack([group_means[k][0] for k in keys])
            gy = np.stack([group_means[k][1] for k in keys])
            x = (z-gx)/scale; y = d-gy; v = within_weight*w[:, None]
            gram += x.T @ (v*x); cross += x.T @ (v*y)
        seen += len(w); progress('accumulating_train_normal_equations', records=seen, total=records)
    gram.flat[::width+1] += ridge
    progress('solving_train_ridge', records=records, coefficients=width*targets)
    factor = cho_factor(gram, lower=True, check_finite=True)
    coef = cho_solve(factor, cross, check_finite=True)
    relative_error = np.linalg.norm(gram @ coef-cross)/max(np.linalg.norm(cross), 1e-30)
    if not np.isfinite(coef).all() or relative_error > 1e-8:
        raise FloatingPointError('Normal equation solve failed numerical verification')
    return dict(mean=mz, scale=scale, intercept=md, coefficient=coef,
                ridge=np.array(ridge), within_weight=np.array(within_weight),
                solve_relative_error=np.array(relative_error), train_records=np.array(records))


def correction(z, fitted):
    return ((np.asarray(z, float)-fitted['mean'])/fitted['scale']) @ fitted['coefficient'] + fitted['intercept']
