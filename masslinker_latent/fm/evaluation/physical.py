"""Single-spectrum physical contrasts using only log area and retention centroid."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from ..members.neighborhood import _clusters
from ..members.profiles import scale_profiles


def _inverse_root(layout):
    """Symmetric inverse square root on the numerical range, zero on the null space."""
    gram = layout @ layout.T
    eigenvalues, basis = np.linalg.eigh(gram)
    cutoff = len(gram) * np.finfo(gram.dtype).eps * eigenvalues[-1]
    if eigenvalues[0] < -cutoff:
        raise ArithmeticError("invalid dictionary Gram matrix")
    live = eigenvalues > cutoff
    q = basis[:, live]
    root = (q / np.sqrt(eigenvalues[live])) @ q.T
    return (root + root.T) * .5, int(live.sum())


def _nearest(coords):
    """Cap before exclusions. Ties follow physical bounds, including at rank 33."""
    n = len(coords)
    d, idx = cKDTree(coords).query(coords, k=min(n, 34), distance_upper_bound=2.5)
    order = np.lexsort((idx, d), axis=1)[:, :33]
    near = np.take_along_axis(idx, order, axis=1)
    dist = np.take_along_axis(d, order, axis=1)
    if n > 33:
        # A tree query can return an arbitrary subset of equal-distance points.
        tied = np.flatnonzero(np.isfinite(d[:, 33]) & (d[:, 32] == d[:, 33]))
        for j in tied:
            all_dist = np.linalg.norm(coords - coords[j], axis=1)
            chosen = np.argsort(all_dist, kind="stable")[:33]
            near[j], dist[j] = chosen, all_dist[chosen]
    return np.minimum(near, n - 1), dist


class PhysicalFeatures:
    """Frozen CPU transforms in the supplied pathway and window order.

    Input profiles contain (log area, normalized time centroid) or the five
    original channels. Only the first two enter any calculation. The Boolean
    mask is authoritative, including for legitimate zero-valued measurements.

    W_A uses the existing single-spectrum normalization. P_A_256 uses unscaled
    values for local contrast. Its absent rows are zero. P_A_ortho mixes these
    rows with a dictionary-only symmetric operator. It decorrelates the nominal
    layout, not the empirical spectra. A mixed coordinate does not imply a
    measured member of its namesake pathway.
    """

    def __init__(self, membership, bounds):
        graph = np.asarray(membership)
        if (graph.ndim != 2 or graph.dtype != np.bool_ or graph.shape[0] != 256
                or not graph.any(1).all() or not graph.any(0).all()):
            raise ValueError("expected [256, W] membership without empty rows or unused windows")
        bounds = np.asarray(bounds, dtype=np.float64)
        width = graph.shape[1]
        if (bounds.shape != (width, 2) or not np.isfinite(bounds).all()
                or (bounds[:, 0] <= 0).any() or (bounds[:, 0] >= bounds[:, 1]).any()
                or len(np.unique(bounds, axis=0)) != width):
            raise ValueError("expected distinct positive window intervals")
        # A canonical physical order makes neighbor ties independent of row numbers.
        self.order = np.lexsort((bounds[:, 1], bounds[:, 0]))
        bounds = bounds[self.order]
        self._cluster = _clusters(bounds)
        self._log_mz = np.log(bounds.mean(axis=1)) / .28
        self._graph = graph[:, self.order].T.copy()
        self._windows, self._paths = np.nonzero(self._graph)
        self._degree_factor = 1. / np.sqrt(self._graph.sum(axis=1))
        # Nominal averaging coefficients for a fully supported dictionary.
        layout = self._graph.T * self._degree_factor / graph.sum(axis=1, keepdims=True)
        self.inverse_root, self.rank = _inverse_root(layout)

    @classmethod
    def from_schema(cls, schema):
        """Use public dictionary geometry only. No reference samples are needed."""
        groups = schema["pathway_groups"]
        if (len(groups) != 256 or len(schema["pathways"]) != 256
                or len(set(schema["pathways"])) != 256):
            raise ValueError("expected 256 distinct named pathways")
        bounds = [item["window"] for item in schema["groups"]]
        graph = np.zeros((256, len(bounds)), dtype=bool)
        for i, ids in enumerate(groups):
            if (not all(type(j) is int and 0 <= j < len(bounds) for j in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError("invalid or repeated pathway member")
            graph[i, ids] = True
        return cls(graph, bounds)

    def _one(self, values, measured):
        result = np.zeros((256, 2), dtype=np.float64)
        active = np.flatnonzero(measured)
        if len(active) < 2:
            return result
        coords = np.column_stack((self._log_mz[active], values[active, 1] / .14))
        idx, dist = _nearest(coords)
        near = active[idx]
        eligible = (dist < 2.5) & (self._cluster[near] != self._cluster[active, None])
        edges = measured[self._windows]
        left, path = self._windows[edges], self._paths[edges]
        pos = np.searchsorted(active, left)
        ok = eligible[pos] & ~self._graph[near[pos], path[:, None]]
        edge, col = np.nonzero(ok & (ok.cumsum(1) <= 6))
        if not len(edge):
            return result
        row = pos[edge]
        kernel = np.exp(-.5 * dist[row, col] ** 2)
        mass = np.bincount(edge, kernel, minlength=len(left))
        trust = np.minimum(mass / 2., 1.)
        # Normalize trust before applying degree attenuation so that a single
        # member appearing in many pathways cannot cancel its own penalty.
        total = np.bincount(path, trust, minlength=256)
        member = left[edge]
        weight = (kernel / mass[edge]) * trust[edge] * self._degree_factor[member]
        delta = values[member] - values[near[row, col]]
        contrasts = np.tanh(delta / np.array([2., .14]))
        for k in range(2):
            result[:, k] = np.bincount(path[edge], weight * contrasts[:, k], minlength=256)
        return result / np.where(total > 0, total, 1.)[:, None]

    def __call__(self, values, measured):
        """Return arrays [B,W,2], [B,256,2], [B,256,2] in the input precision."""
        x, keep = np.asarray(values), np.asarray(measured)
        if (x.ndim != 3 or x.shape[1] != len(self.order) or x.shape[2] not in (2, 5)
                or x.dtype not in (np.float32, np.float64)
                or keep.shape != x.shape[:2] or keep.dtype != np.bool_):
            raise ValueError("expected float32/64 profiles and a matching Boolean mask")
        # Keep the legacy five-column reduction layout for bitwise agreement.
        clean = np.zeros((*keep.shape, 5), dtype=x.dtype)
        clean[..., :2] = np.where(keep[..., None], x[..., :2], 0.)
        if (not np.isfinite(clean).all() or (clean[..., 0] < 0).any()
                or (clean[..., 1] < 0).any() or (clean[..., 1] > 1).any()):
            raise ValueError("invalid observed log area or normalized centroid")
        direct = scale_profiles(torch.from_numpy(clean), torch.from_numpy(keep.copy()))
        local = np.zeros((len(x), 256, 2), dtype=np.float64)
        for i in range(len(x)):
            local[i] = self._one(clean[i, self.order, :2].astype(np.float64), keep[i, self.order])
        transformed = self.inverse_root @ local
        return {
            "W_A": direct[..., :2].contiguous().numpy(),
            "P_A_256": local.astype(x.dtype, copy=False),
            "P_A_ortho": transformed.astype(x.dtype, copy=False),
        }
