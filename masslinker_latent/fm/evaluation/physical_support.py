"""Eligibility for unwhitened, two-channel physical pathway contrasts."""

import numpy as np

from .physical import PhysicalFeatures, _nearest


def physical_support(model, values, measured):
    """Return Boolean [B,256] support in the dictionary's original row order.

    A pathway needs at least one measured member with an eligible, measured
    nonmember neighbor. Even an exactly zero contrast can be supported. Apply
    this after any input intervention, as centroid changes can move neighbors.
    The mask is for P_A_256 only, before any orthogonal mixing of rows.
    """
    x, keep = np.asarray(values), np.asarray(measured)
    if (not isinstance(model, PhysicalFeatures)
            or x.ndim != 3 or x.shape[1] != len(model.order) or x.shape[2] not in (2, 5)
            or x.dtype not in (np.float32, np.float64)
            or keep.shape != x.shape[:2] or keep.dtype != np.bool_):
        raise ValueError("expected a physical dictionary, floating profiles and Boolean support")
    out = np.zeros((len(x), 256), dtype=bool)
    for i, mask in enumerate(keep):
        visible = mask[model.order]
        active = np.flatnonzero(visible)
        obs = x[i, model.order[active], :2]
        if (not np.isfinite(obs).all() or (obs[:, 0] < 0).any()
                or (obs[:, 1] < 0).any() or (obs[:, 1] > 1).any()):
            raise ValueError("invalid observed log area or normalized centroid")
        if len(active) < 2:
            continue
        coords = np.column_stack((model._log_mz[active], obs[:, 1].astype(np.float64) / .14))
        idx, dist = _nearest(coords)
        near = active[idx]
        eligible = (dist < 2.5) & (model._cluster[near] != model._cluster[active, None])
        edges = visible[model._windows]
        row = np.searchsorted(active, model._windows[edges])
        path = model._paths[edges]
        allowed = eligible[row] & ~model._graph[near[row], path[:, None]]
        # The first six eligible neighbors all have strictly positive kernels.
        # The cap therefore cannot change whether a member has any support.
        out[i, path[allowed.any(axis=1)]] = True
    return out
