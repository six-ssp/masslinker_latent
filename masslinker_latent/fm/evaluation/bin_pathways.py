"""Positive-mode mass neighborhoods of named pathways, without compound identification."""

import numpy as np

from .untargeted import BIN_WIDTH, N_BINS, MAX_MZ


PROTON_MASS = 1.0072764665789


def fixed_permutation(seed):
    """Map dictionary bins to different observed bins in the same 10 Da block.

    Each consecutive group of 20 bins and the final 12-bin group receive a
    nonzero cyclic shift. No spectra or coverage frequencies inform the shifts.
    """
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("expected a nonnegative integer seed")
    rng = np.random.default_rng(int(seed))
    order = np.arange(N_BINS)
    for start in range(0, N_BINS, 20):
        block = order[start:start + 20]
        block[:] = np.roll(block, int(rng.integers(1, len(block))))
    return order


class BinPathways:
    """Pool observed 0.5 Da bins matched by positive-mode window midpoints.

    Dictionary windows are candidate mass neighborhoods. A bin may contain
    unrelated ions. The output does not establish identity, abundance of a
    specific compound or pathway activity.
    """

    def __init__(self, pathways, membership, window_bins):
        self.pathways = tuple(pathways)
        if len(self.pathways) != 256 or len(set(self.pathways)) != 256:
            raise ValueError("expected 256 distinct pathway names")
        graph, bins = np.asarray(membership), np.asarray(window_bins)
        if (graph.shape != (256, N_BINS) or graph.dtype != np.bool_
                or not graph.any(axis=1).all()):
            raise ValueError("expected a Boolean pathway by bin graph with no empty pathways")
        if (bins.ndim != 1 or bins.dtype.kind not in "iu" or (bins < 0).any()
                or (bins >= N_BINS).any()):
            raise ValueError("expected one valid integer bin for each window")
        self.membership = graph.copy()
        self.window_bins = bins.copy()
        self.degree = graph.sum(axis=0)
        for item in (self.membership, self.window_bins, self.degree):
            item.flags.writeable = False
        # Consecutive edges within a pathway are sorted by dictionary bin.
        self._bins = np.nonzero(graph)[1]
        self._starts = np.r_[0, graph.sum(axis=1).cumsum()[:-1]]
        self._weights = 1. / np.sqrt(self.degree[self._bins])

    @classmethod
    def from_schema(cls, schema):
        """Keep exactly one vote per distinct bin in each supplied pathway."""
        members = schema["pathway_groups"]
        if len(members) != 256:
            raise ValueError("expected 256 pathway membership lists")
        bounds = np.asarray([g["window"] for g in schema["groups"]])
        # The published schema represents its decimal endpoints as JSON strings.
        if bounds.dtype.kind == "U":
            bounds = bounds.astype(np.float64)
        if (bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.dtype.kind not in "fiu"
                or not np.isfinite(bounds).all() or (bounds[:, 0] < 0).any()
                or (bounds[:, 1] <= bounds[:, 0]).any()):
            raise ValueError("invalid neutral mass window bounds")
        mz = (bounds.astype(np.float64) * .5).sum(axis=1) + PROTON_MASS
        if (mz >= MAX_MZ).any():
            raise ValueError("protonated midpoint outside the half-open bin range")
        bins = np.floor(mz / BIN_WIDTH).astype(np.intp)
        graph = np.zeros((256, N_BINS), dtype=bool)
        for path, group in enumerate(members):
            for w in group:
                if type(w) is not int or not 0 <= w < len(bins):
                    raise ValueError("invalid window index")
                graph[path, bins[w]] = True
        return cls(schema["pathways"], graph, bins)

    def __call__(self, features, observed, permutation=None):
        """Return contrasts [N,256,4] and support [N,256] for individual spectra.

        The optional permutation maps each dictionary bin to an observed bin.
        Edge weights use the original dictionary degree. A measured zero contributes
        its full weight to the denominator. Unobserved bins
        contribute neither values nor weight.
        """
        x, valid = np.asarray(features), np.asarray(observed)
        if (x.ndim != 3 or x.shape[1:] != (N_BINS, 4) or x.dtype.kind != "f"
                or valid.dtype != np.bool_ or valid.shape != x.shape[:2]):
            raise ValueError("expected floating [N,8192,4] features and a Boolean [N,8192] mask")
        index = self._bins
        if permutation is not None:
            order = np.asarray(permutation)
            if (order.shape != (N_BINS,) or order.dtype.kind not in "iu"
                    or not np.array_equal(np.sort(order), np.arange(N_BINS))):
                raise ValueError("expected a bijection of the dictionary bins")
            index = order[index]
        out = np.zeros((len(x), 256, 4), dtype=x.dtype)
        support = np.zeros(out.shape[:-1], dtype=bool)
        for start in range(0, len(x), 32):
            sl = slice(start, start + 32)
            if np.any(valid[sl] & ~np.isfinite(x[sl]).all(axis=2)):
                raise ValueError("nonfinite observed feature")
            use = valid[sl][:, index]
            weight = use * self._weights
            den = np.add.reduceat(weight, self._starts, axis=1)
            values = np.where(use[..., None], x[sl][:, index], 0.)
            num = np.add.reduceat(values * weight[..., None], self._starts, axis=1)
            support[sl] = den > 0
            np.divide(num, den[..., None], where=support[sl, :, None], out=out[sl])
        return out, support
