"""Local contrasts from one spectrum after removing all masked member windows.

Inputs are supplied by the caller. There is no reference to subject identifiers,
cohort outcomes, other spectra or a learned feature dictionary here.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erf


def profiles(wcb):
    """Return five measurements per W/C/B row and a positive-area flag.

    The 32 bins are integration intervals on the normalized retention-time
    axis. No pooling over the 256 biological pathways takes place here.
    """
    wcb = np.asarray(wcb, dtype=np.float64)
    if wcb.ndim != 2 or wcb.shape[1] != 60 or not np.isfinite(wcb).all():
        raise ValueError("expected a finite [windows,60] array")
    weight, center, width = np.split(wcb, 3, axis=1)
    if ((width <= 0) & (weight != 0)).any():
        raise ValueError("a nonzero RBF weight needs positive width")
    width = np.where(width > 0, width, 1.)
    edges = np.linspace(0., 1800., 33)
    # Limit the temporary array when extracting thousands of windows.
    area = np.empty((len(wcb), 32), dtype=np.float64)
    for start in range(0, len(wcb), 128):
        sl = slice(start, start + 128)
        u = erf((edges - center[sl, :, None]) / (np.sqrt(2.) * width[sl, :, None]))
        area[sl] = np.einsum("ij,ijk->ik", weight[sl] * width[sl], np.diff(u, axis=2)) * np.sqrt(np.pi / 2)
    positive = np.maximum(area, 0)
    total = positive.sum(1)
    ok = total > 0
    q = positive[ok] / total[ok, None]
    positions = (np.arange(32) + .5) / 32
    rt = q @ positions
    spread = np.sqrt(np.maximum(q @ (positions ** 2) - rt ** 2, 0.))
    share = total[ok] / np.maximum(np.abs(area[ok]).sum(1), total[ok])
    features = np.zeros((len(wcb), 5), dtype=np.float64)
    features[ok] = np.column_stack((np.log1p(total[ok]), rt, spread, q.max(1), share))
    return features, ok


def pathway_view(windows, wcb, membership, mz, cluster, hidden):
    """Recompute a spectrum's [256,9] contrasts and [256] coverage.

    windows contains unique global indices in their original fitted order.
    membership is the boolean [dictionary size,256] window-to-pathway graph.
    mz contains window centers and cluster identifies overlapping windows.
    hidden is a boolean vector in the same hsa order as membership columns.
    """
    w = np.asarray(windows)
    graph, mz, cluster, hidden = map(np.asarray, (membership, mz, cluster, hidden))
    if graph.ndim != 2 or graph.dtype != bool or graph.shape[1] != 256 or not graph.any(0).all():
        raise ValueError("expected a nonempty member set per pathway")
    if hidden.shape != (256,) or hidden.dtype != bool:
        raise ValueError("expected 256 boolean mask entries")
    if mz.shape != (len(graph),) or not np.isfinite(mz).all() or np.any(mz <= 0):
        raise ValueError("expected a positive finite m/z per window")
    if cluster.shape != mz.shape or not np.issubdtype(cluster.dtype, np.integer):
        raise ValueError("expected an integer overlap cluster per window")
    if (w.ndim != 1 or not np.issubdtype(w.dtype, np.integer) or len(np.unique(w)) != len(w)
            or np.any(w < 0) or np.any(w >= len(graph)) or np.shape(wcb) != (len(w), 60)):
        raise ValueError("invalid or repeated window indices or misaligned W/C/B")

    # Removal occurs before neighborhood construction. A hidden member can
    # neither contribute to a different pathway nor serve as its background.
    selected = ~graph[w][:, hidden].any(1)
    values, ok = profiles(np.asarray(wcb)[selected])
    w, values = w[selected][ok], values[ok]
    incidence = graph[w]
    coverage = (incidence.sum(0) / graph.sum(0)).astype(np.float32)
    x = np.zeros((256, 9), dtype=np.float32)
    if len(w) < 2:
        return x, coverage
    where = np.column_stack((np.log(mz[w].astype(np.float64)) / .28, values[:, 1] / .14))
    dist, near = cKDTree(where).query(where, k=min(len(w), 33), distance_upper_bound=2.5)
    near = np.minimum(near, len(w) - 1)
    order = np.lexsort((w[near], dist), axis=1)
    near = np.take_along_axis(near, order, axis=1)
    dist = np.take_along_axis(dist, order, axis=1)
    groups = cluster[w]
    legal = np.isfinite(dist) & (groups[near] != groups[:, None])
    member, path = np.nonzero(incidence)
    allowed = legal[member] & ~incidence[near[member], path[:, None]]
    pair, col = np.nonzero(allowed & (allowed.cumsum(1) <= 6))
    if not len(pair):
        return x, coverage
    left = member[pair]
    right = near[left, col]
    p = path[pair]
    kernel = np.exp(-.5 * dist[left, col] ** 2)
    diff = values[left] - values[right]
    amount = np.tanh(diff[:, 0] / 2)
    contrasts = (
        np.sign(diff[:, 0]), amount, np.tanh(diff[:, 2] / .12), diff[:, 3], diff[:, 4],
        np.sign(diff[:, 2]), np.sign(diff[:, 3]), amount * np.abs(amount),
    )
    mass = np.bincount(pair, kernel, minlength=len(member))
    trust = np.minimum(mass / 2, 1)
    total = np.bincount(path, trust, minlength=256)
    weights = kernel / mass[pair] * trust[pair]
    for k, column in enumerate(contrasts):
        x[:, k] = np.bincount(p, weights * column, minlength=256) / np.maximum(total, 1.e-12)

    def distinct(index):
        pairs = np.unique(np.column_stack((p, groups[index])), axis=0)
        return np.bincount(pairs[:, 0].astype(np.int64), minlength=256)

    support = np.minimum(np.minimum(distinct(left), distinct(right)), total)
    x[:, 8] = support / (support + 3.)
    return x, coverage
