"""Supervised multiple-kernel embedding of corrected MassLinker window curves."""
import numpy as np
from scipy.linalg import eigh
from scipy.stats import rankdata


def window_descriptors(curves):
    """Area, RMS, rank, detection and relative log-RMS, calculated per specimen."""
    x = np.asarray(curves, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != 2 or not np.isfinite(x).all() or (x[..., 1] < 0).any():
        raise ValueError("Expected finite log-area and nonnegative log-RMS")
    features = np.zeros((*x.shape[:2], 5), dtype=np.float32)
    features[..., :2] = x
    for i, intensity in enumerate(x[..., 1]):
        seen = intensity > 0
        if seen.any():
            observed = intensity[seen]
            features[i, seen, 2] = rankdata(observed) / len(observed)
            features[i, seen, 3] = 1
            features[i, seen, 4] = observed - np.median(observed)
    return features


def _fit_descriptors(x, source):
    mean = x[source].astype(np.float64).mean(axis=0)
    sd = x[source].astype(np.float64).std(axis=0)
    # Nearly constant windows should not dominate because of a single detection.
    scale = np.maximum(sd, [0.5, 0.5, 0.12, 0.15, 0.5])
    return ((x - mean) / scale).clip(-6, 6).astype(np.float32)


def _kernel(x, source, held, members):
    a = x[source][:, members].reshape(len(source), -1)
    b = x[held][:, members].reshape(len(held), -1)
    gram = (a @ a.T).astype(np.float64)
    cross = (b @ a.T).astype(np.float64)
    length = max(gram.diagonal().mean(), 1e-8)
    distances = (gram.diagonal()[:, None] + gram.diagonal()[None] - 2 * gram).clip(0)
    nonzero = distances[np.triu_indices(len(source), 1)]
    nonzero = nonzero[nonzero > 1e-7]
    width = np.median(nonzero) if len(nonzero) else 1.0
    external = (np.einsum("ij,ij->i", b, b).astype(float)[:, None] +
                gram.diagonal()[None] - 2 * cross).clip(0)
    return 0.5 * (gram / length + np.exp(-distances / width)), 0.5 * (
        cross / length + np.exp(-external / width))


def _contrasts(labels):
    rng = np.random.default_rng(42)
    counts = np.bincount(labels, minlength=2)
    if len(counts) != 2 or min(counts) < 2:
        raise ValueError("Cross-fitted alignment needs at least two members of each class")
    halves = np.zeros((4, 2, len(labels)))
    for rep in halves:
        for disease in (0, 1):
            groups = np.array_split(rng.permutation(np.flatnonzero(labels == disease)), 2)
            for v, group in zip(rep, groups):
                v[group] = (2*disease-1) / len(group)
    return halves


def _embedding(train_gram, cross):
    means = train_gram.mean(0)
    centered = train_gram - means[:, None] - means[None, :] + means.mean()
    centered_cross = cross - means[None, :] - cross.mean(1, keepdims=True) + means.mean()
    low = max(0, len(centered) - 32)
    values, vectors = eigh(centered, subset_by_index=(low, len(centered)-1))
    keep = values > max(1e-9, values[-1] * 1e-8)
    if not keep.any():
        return np.zeros((len(centered),1)), np.zeros((len(cross),1))
    vectors = vectors[:, keep][:, ::-1]
    scale = np.sqrt(values[keep][::-1])
    return vectors * scale, (centered_cross @ vectors) / scale


def pathway_embedding(x, labels, source, held, pathways):
    """Fit source axes; project held specimens against the frozen source references."""
    source, held = np.asarray(source, int), np.asarray(held, int)
    if set(source) & set(held):
        raise ValueError("Source/held overlap")
    y = np.asarray(labels)[source]
    contrasts = _contrasts(y)
    standardized = _fit_descriptors(x, source)
    base, cross_base = _kernel(standardized, source, held, np.arange(x.shape[1]))
    uniform = np.zeros_like(base)
    uniform_cross = np.zeros_like(cross_base)
    aligned = np.zeros_like(base)
    aligned_cross = np.zeros_like(cross_base)
    strengths = []
    for path in pathways:
        kernel, cross = _kernel(standardized, source, held, np.unique(path))
        # Independent source halves must both support the disease contrast.
        agreement = np.einsum("ri,ij,rj->r", contrasts[:, 0], kernel, contrasts[:, 1])
        means = kernel.mean(0)
        centered = kernel - means[:, None] - means[None, :] + means.mean()
        norm = max(np.linalg.norm(centered) / len(source), 1e-8)
        strength = min(1, max(0, float(agreement.mean()) / norm)) ** 2
        strengths.append(strength)
        uniform += kernel
        uniform_cross += cross
        aligned += strength * kernel
        aligned_cross += strength * cross
    uniform /= len(pathways)
    uniform_cross /= len(pathways)
    total = sum(strengths)
    if total > 0:
        aligned /= total
        aligned_cross /= total
    else:
        aligned, aligned_cross = uniform, uniform_cross
    plain = _embedding(0.30 * base + 0.70 * uniform, 0.30 * cross_base + 0.70 * uniform_cross)
    supervised = _embedding(0.30 * base + 0.14 * uniform + 0.56 * aligned,
                            0.30 * cross_base + 0.14 * uniform_cross + 0.56 * aligned_cross)
    return {"latent":supervised, "uniform":plain}, np.asarray(strengths)
