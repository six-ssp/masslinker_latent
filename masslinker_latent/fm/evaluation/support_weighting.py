"""Per-spectrum scaling of named pathway rows by their overlap and usable support."""

import numpy as np


class SupportWeighting:
    """Compare unweighted, dictionary-only and spectrum-specific pathway scales.

    Membership is Boolean in [pathway, window] order. Within the dictionary,
    divide each window by its number of pathways before normalizing each row.
    The squared cosine matrix S measures pairwise redundancy. Other rows affect
    a pathway's scale only through their support, never through their values.
    """

    def __init__(self, membership):
        graph = np.asarray(membership)
        if (graph.dtype != np.bool_ or graph.ndim != 2 or graph.shape[0] != 256
                or not graph.any(axis=1).all() or not graph.any(axis=0).all()):
            raise ValueError("expected Boolean [256, W] membership with no empty rows or columns")
        a = graph / graph.sum(axis=0)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        self.kernel = np.square(np.clip(a @ a.T, 0., 1.))
        np.fill_diagonal(self.kernel, 1.)
        self.degree = self.kernel.sum(axis=1)
        self._other = self.kernel.copy()
        np.fill_diagonal(self._other, 0.)
        for matrix in (self.kernel, self.degree, self._other):
            matrix.flags.writeable = False

    @classmethod
    def from_schema(cls, schema):
        """Preserve the dictionary's pathway and window order."""
        groups = schema["pathway_groups"]
        paths = schema["pathways"]
        if len(groups) != 256 or len(paths) != 256 or len(set(paths)) != 256:
            raise ValueError("expected 256 distinct pathways with their member lists")
        graph = np.zeros((256, len(schema["groups"])), dtype=bool)
        for p, members in enumerate(groups):
            if (not all(type(i) is int and 0 <= i < graph.shape[1] for i in members)
                    or len(set(members)) != len(members)):
                raise ValueError("invalid or repeated member in a pathway")
            graph[p, members] = True
        return cls(graph)

    def scales(self, q):
        """Return sqrt(q / (1 + (S - I) q)) independently for every spectrum."""
        q = np.asarray(q)
        if (q.ndim != 2 or q.shape[1] != 256 or q.dtype.kind != "f"
                or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any()):
            raise ValueError("expected finite floating support [N, 256] in [0, 1]")
        # Use the same reduction for a single spectrum and a batch.
        total = 1. + np.einsum("ij,bj->bi", self._other, q, optimize=False)
        return np.sqrt(q / total).astype(q.dtype, copy=False)

    def __call__(self, x):
        """Map [N, 256, 9] to three [N, 256, 8] arrays in the input precision.

        Columns 0 through 7 contain local measurement contrasts. Column 8 is
        the effective support. A supported row can legitimately have zero
        contrast. A row without support must have all eight contrasts zero.
        """
        x = np.asarray(x)
        if (x.ndim != 3 or x.shape[1:] != (256, 9) or x.dtype.kind != "f"
                or not np.isfinite(x).all()):
            raise ValueError("expected finite floating pathway descriptors [N, 256, 9]")
        values, q = x[..., :8], x[..., 8]
        if values[q == 0].any():
            raise ValueError("unsupported pathways must have zero contrasts")
        adaptive = self.scales(q)
        return {
            "flat": values.copy(),
            "degree": (values / np.sqrt(self.degree[:, None])).astype(x.dtype, copy=False),
            "adaptive": values * adaptive[..., None],
        }
