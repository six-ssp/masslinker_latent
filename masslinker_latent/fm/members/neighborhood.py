"""Local nonmember contrasts from a single spectrum's visible five-value profiles."""
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn


def _clusters(bounds):
    """Connected components of strictly intersecting windows, including transitive overlap."""
    labels = np.arange(len(bounds))
    for i, (lo, hi) in enumerate(bounds):
        for j in np.flatnonzero((bounds[:i, 0] < hi) & (bounds[:i, 1] > lo)):
            labels[labels == labels[i]] = labels[j]
    return labels


def _cpu_one(x, kept, graph, log_mz, cluster, windows, paths):
    # Ascending global window order is the canonical order of the measurement packet.
    w = np.flatnonzero(kept)
    result = np.zeros((256, 8), dtype=np.float64)
    if len(w) < 2:
        return result
    loc = np.column_stack((log_mz[w], x[w, 1] / .14))
    d, near = cKDTree(loc).query(loc, k=min(len(w), 33), distance_upper_bound=2.5)
    near = w[np.minimum(near, len(w) - 1)]
    order = np.lexsort((near, d), axis=1)
    near = np.take_along_axis(near, order, axis=1)
    d = np.take_along_axis(d, order, axis=1)
    # Sparse incidence in (window, path) order. The cap of 33 precedes all exclusions.
    use = kept[windows]
    left, path = windows[use], paths[use]
    pos = np.searchsorted(w, left)
    valid = np.isfinite(d) & (cluster[near] != cluster[w, None])
    allowed = valid[pos] & ~graph[near[pos], path[:, None]]
    edge, col = np.nonzero(allowed & (allowed.cumsum(1) <= 6))
    if not len(edge):
        return result
    i = pos[edge]
    kernel = np.exp(-.5 * d[i, col] ** 2)
    mass = np.bincount(edge, kernel, minlength=len(left))
    trust = np.minimum(mass / 2., 1.)
    total = np.bincount(path, trust, minlength=256)
    weights = kernel / mass[edge] * trust[edge]
    delta = x[left[edge]] - x[near[i, col]]
    a = np.tanh(delta[:, 0] / 2.)
    columns = (np.sign(delta[:, 0]), a, np.tanh(delta[:, 2] / .12), delta[:, 3],
               delta[:, 4], np.sign(delta[:, 2]), np.sign(delta[:, 3]), a * np.abs(a))
    p = path[edge]
    for k, value in enumerate(columns):
        result[:, k] = np.bincount(p, weights * value, minlength=256)
    return result / np.maximum(total[:, None], 1.e-12)


class LocalContrasts(nn.Module):
    """Compute the first eight pathway_view channels, without fitting or learning.

    Inputs are unstandardized profiles [B,W,5] and the FINAL visible mask [B,W].
    W is 1828 in the project dictionary. Call PathwayMembers.visible first to
    remove every copy of a hidden window. Each row is processed independently.
    The module has no trainable parameters. Move it with .to(device) and keep
    its static mass coordinates in float64.

    The CPU path follows the original scipy cKDTree query in ascending window
    order. Exact ties at the 33-nearest boundary are implementation dependent
    there. The torch path breaks such ties by global window number. Both use
    distance followed by window number to order the retained candidates.
    Computation uses double precision, but rounding earlier five-value caches
    can already have altered signs, rank ties or neighbors. No original curve
    parameters or pre-mask neighborhoods are reconstructed.
    """

    def __init__(self, membership, bounds):
        super().__init__()
        if (not isinstance(membership, torch.Tensor) or membership.dtype != torch.bool
                or membership.ndim != 2 or membership.shape[0] != 256
                or not membership.shape[1] or not membership.any(1).all()):
            raise ValueError("expected a boolean [256, windows] graph with nonempty pathways")
        if isinstance(bounds, torch.Tensor):
            bounds = bounds.detach().cpu().double().numpy()
        bounds = np.asarray(bounds, dtype=np.float64)
        if (bounds.shape != (membership.shape[1], 2) or not np.isfinite(bounds).all()
                or (bounds[:, 0] <= 0).any() or (bounds[:, 0] >= bounds[:, 1]).any()):
            raise ValueError("expected finite positive [windows, 2] lower and upper bounds")
        graph = membership.detach().cpu().T.contiguous().clone()
        windows, paths = graph.nonzero(as_tuple=True)
        self.register_buffer("graph", graph, persistent=False)
        self.register_buffer("windows", windows, persistent=False)
        self.register_buffer("paths", paths, persistent=False)
        self.register_buffer("cluster", torch.from_numpy(_clusters(bounds)), persistent=False)
        self.register_buffer("log_mz", torch.from_numpy(np.log(bounds.mean(1)) / .28), persistent=False)

    @classmethod
    def from_schema(cls, schema):
        """Construct from the parsed public assets/schema.json in its hsa row order."""
        bounds = [g["window"] for g in schema["groups"]]
        groups = schema["pathway_groups"]
        if len(groups) != 256 or len(set(schema["pathways"])) != 256 or len(schema["pathways"]) != 256:
            raise ValueError("expected 256 distinct named pathways")
        graph = torch.zeros((256, len(bounds)), dtype=torch.bool)
        for p, indices in enumerate(groups):
            if not all(type(w) is int and 0 <= w < len(bounds) for w in indices):
                raise ValueError("invalid window index")
            graph[p, indices] = True
        return cls(graph, bounds)

    @torch.no_grad()
    def forward(self, values, keep):
        """Return [B,256,8] in the input dtype. No eligible neighbor means eight zeros."""
        if (values.ndim != 3 or values.shape[1:] != (len(self.graph), 5)
                or values.dtype not in (torch.float32, torch.float64)
                or keep.dtype != torch.bool or keep.shape != values.shape[:2]):
            raise ValueError("expected unscaled float32/64 profiles and a boolean keep mask")
        if keep.device != values.device or self.graph.device != values.device:
            raise ValueError("move LocalContrasts, profiles and keep mask to the same device")
        if self.log_mz.dtype != torch.float64:
            raise ValueError("preserve float64 mass coordinates when moving the module")
        if not len(values):
            return values.new_zeros((0, 256, 8))
        x = values.masked_fill(~keep[..., None], 0).double()
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite visible profile")
        if x.device.type == "cpu":
            buffers = (self.graph, self.log_mz, self.cluster, self.windows, self.paths)
            args = [v.numpy() for v in buffers]
            out = np.stack([_cpu_one(row, valid, *args) for row, valid in zip(x.numpy(), keep.numpy())])
            return torch.from_numpy(out).to(values.dtype)
        return self._torch(x, keep).to(values.dtype)

    def _torch(self, x, keep):
        # Pack visible windows only. Bound the pair matrix, and never materialize B×256×W.
        count = int(keep.sum(1).max())
        if count < 2:
            return x.new_zeros((len(x), 256, 8))
        width = keep.shape[1]
        ids = torch.arange(width, device=x.device).expand_as(keep)
        ids = ids.masked_fill(~keep, width).sort(dim=1).values[:, :count]
        block = max(1, min(16, 4_000_000 // (count * count)))
        return torch.cat([self._block(x[i:i + block], keep[i:i + block], ids[i:i + block])
                          for i in range(0, len(x), block)])

    def _block(self, x, keep, ids):
        b, size = ids.shape
        valid = ids < keep.shape[1]
        ids = ids.masked_fill(~valid, 0)
        coords = torch.stack((self.log_mz[ids], x[..., 1].gather(1, ids) / .14), dim=-1)
        # Direct coordinate differences avoid cancellation for close m/z windows.
        d = torch.cdist(coords, coords, compute_mode="donot_use_mm_for_euclid_dist")
        d.masked_fill_(~valid[:, None], torch.inf)
        k = min(size, 33)
        # Stable sort preserves canonical order on ties. Clone to release the full index matrix.
        nearest = d.argsort(dim=-1, stable=True)[..., :k].contiguous()
        dist = d.gather(2, nearest)
        del d
        near = ids.gather(1, nearest.flatten(1)).view(b, size, k)
        # Only active window-to-pathway edges participate.
        batch, edge = keep.index_select(1, self.windows).nonzero(as_tuple=True)
        left, path = self.windows[edge], self.paths[edge]
        row = keep.cumsum(1)[batch, left] - 1
        nbr, dist = near[batch, row], dist[batch, row]
        allowed = ((dist < 2.5) & (self.cluster[nbr] != self.cluster[left, None])
                   & ~self.graph[nbr, path[:, None]])
        order = torch.arange(k, device=x.device).expand_as(allowed).masked_fill(~allowed, k)
        slots, col = order.topk(min(k, 6), dim=1, largest=False, sorted=True)
        kernel = torch.exp(-.5 * dist.gather(1, col).square()).masked_fill(slots == k, 0)
        mass = kernel.sum(1)
        trust = (mass / 2).clamp_max(1.)
        weights = kernel * (trust / mass.clamp_min(1.e-12))[:, None]
        delta = x[batch, left, None] - x[batch[:, None], nbr.gather(1, col)]
        a = (delta[..., 0] / 2).tanh()
        contrasts = torch.stack((delta[..., 0].sign(), a, (delta[..., 2] / .12).tanh(),
                                 delta[..., 3], delta[..., 4], delta[..., 2].sign(),
                                 delta[..., 3].sign(), a * a.abs()), dim=-1)
        per_edge = (contrasts * weights[..., None]).sum(1)
        pos = 256 * batch + path
        out = x.new_zeros((b * 256, 8)).index_add_(0, pos, per_edge)
        total = x.new_zeros(b * 256).index_add_(0, pos, trust)
        return (out / total[:, None].clamp_min(1.e-12)).reshape(b, 256, 8)
