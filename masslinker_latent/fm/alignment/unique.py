"""A deterministic training-only intervention on pre-existing positive pairs."""
import torch


def unique_opposites(bank):
    """Map a training anchor to its unique opposite polarity, else to itself.

    Only register links when both the original and conservative groups have
    exactly these two records. Independent study, source and exclusion splits
    must already have been checked with check_split. Ambiguous records are
    never used to *add* links. Validation must use its unmodified sampler.
    """
    train = bank["train"]
    if train.dtype != torch.bool or train.ndim != 1 or train.device.type != "cpu":
        raise ValueError("expected a CPU training mask")
    indices = torch.where(train)[0]
    src, exc, assay = (bank[key] for key in ("source", "excl", "assay"))
    for ids in (src, exc, assay):
        if ids.shape != train.shape or ids.dtype != torch.long or ids.device.type != "cpu":
            raise ValueError("expected aligned CPU int64 grouping vectors")
        if (ids < 0).any():
            raise ValueError("negative IDs do not establish pair identity")
    for ids in (src, exc, assay // 2):
        if torch.isin(ids[indices].unique(), ids[~train].unique()).any():
            raise ValueError("overlap across partitions")

    def size(ids):
        _, inverse, counts = torch.unique(ids, return_inverse=True, return_counts=True)
        return counts[inverse]

    ordered = indices[src[indices].argsort(stable=True)]
    a, b = ordered[size(src)[ordered] == 2].reshape(-1, 2).T
    if (assay[a] // 2 != assay[b] // 2).any() or (exc[a] != exc[b]).any():
        raise ValueError("paired source crosses a study or exclusion boundary")
    allowed = (size(exc)[a] == 2) & (assay[a] % 2 != assay[b] % 2)
    result = torch.arange(len(train))
    result[a[allowed]] = b[allowed]
    result[b[allowed]] = a[allowed]
    return result


def training_partners(mapping, u, v):
    """Replace simulated self-pairs only, preserving anchor order and all existing links."""
    mate = mapping[u]
    if ((u != v) & (u != mate) & (v != mate)).any():
        raise ValueError("incompatible pre-existing pair")
    return torch.where(u == v, mate, v)
