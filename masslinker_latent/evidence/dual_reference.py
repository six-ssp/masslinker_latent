"""A conservative agreement check across rosters and two occlusion references."""
import numpy as np


def stable_effects(zero, mean):
    """Return signs shared by both references and five training rosters.

    Use two [5, queries, 256] arrays of original minus perturbed score,
    in identical query, roster and schema order. Callers must verify those
    joins and OOF provenance first. A zero here means no consistent evidence.
    This diagnostic cannot clear a refusal or establish clinical relevance.
    """
    x, y = np.asarray(zero), np.asarray(mean)
    if (x.ndim != 3 or x.shape != y.shape or x.shape[0] != 5
            or x.shape[-1] != 256 or not x.size or x.dtype.kind != "f"
            or y.dtype.kind != "f" or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("expected two finite floating [5, queries, 256] arrays")
    pos = np.ones(x.shape[1:], dtype=bool)
    neg = pos.copy()
    for effects in (x, y):
        # Stable sort uses the schema position as the tie breaker.
        ids = np.argsort(-np.abs(effects), axis=-1, kind="stable")[..., :5]
        top = np.zeros_like(effects, dtype=bool)
        np.put_along_axis(top, ids, True, axis=-1)
        pos &= (top & (effects > 1e-10)).all(axis=0)
        neg &= (top & (effects < -1e-10)).all(axis=0)
    return pos.astype(np.int8) - neg.astype(np.int8)
