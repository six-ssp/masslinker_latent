"""Encode a serum spectrum relative to class-balanced source reference spectra."""
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F


def measurements(raw, curves, bands):
    """Independent window and acquisition descriptors for one corrected W/C/B specimen."""
    area, rms = curves.T
    seen = rms > 0
    w, c, b = np.split(raw, 3, axis=1)
    if not np.isfinite(raw).all() or not np.isfinite(curves).all():
        raise ValueError("Nonfinite W/C/B or curve measurements")
    mass = abs(w.astype(np.float64)) * b
    total = mass.sum(1)
    center = (mass * c).sum(1) / np.maximum(total, 1e-20) / 1800
    width = (mass * b).sum(1) / np.maximum(total, 1e-20) / 1800
    amount = int(seen.sum())
    ranks = np.zeros(len(area))
    quantiles = np.zeros(6)
    if amount:
        ranks[seen] = rankdata(rms[seen]) / amount
        quantiles = np.r_[np.quantile(rms[seen], [.1, .5, .9]),
                          np.quantile(center[seen], [.1, .5, .9])]
    local = np.stack((seen, area/8, rms/8, ranks, center, width), axis=1)
    local[~seen] = 0.
    band_count = np.bincount(bands[seen], minlength=12)
    tech = np.r_[np.log1p(amount), quantiles, np.log1p(band_count),
                 band_count / max(1, amount)]
    return local.astype(np.float32).ravel(), tech.astype(np.float32)


class ReferenceNetwork(nn.Module):
    def __init__(self, window_dim, tech_dim, hidden, dropout, matched):
        super().__init__()
        self.matched = matched
        self.register_buffer("window_mean", torch.zeros(window_dim))
        self.register_buffer("window_scale", torch.ones(window_dim))
        self.register_buffer("window_active", torch.ones(window_dim, dtype=torch.bool))
        self.register_buffer("tech_mean", torch.zeros(tech_dim))
        self.register_buffer("tech_scale", torch.ones(tech_dim))
        self.window = nn.Linear(window_dim, 32)
        self.technical = nn.Sequential(nn.Linear(tech_dim, 16), nn.GELU(), nn.Linear(16, 8))
        self.key = nn.Linear(8, 8)
        self.value = nn.Sequential(nn.Linear(40, hidden), nn.GELU(), nn.Linear(hidden, 32))
        self.residual = nn.Sequential(nn.Linear(32 * 4 + 8, hidden), nn.LayerNorm(hidden),
                                      nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 32))
        self.head = nn.Sequential(nn.Linear(32, 24), nn.GELU(), nn.Dropout(dropout), nn.Linear(24, 1))
        self.skip = nn.Linear(32, 1)

    @torch.no_grad()
    def fit_normalizers(self, windows, tech):
        self.window_mean.copy_(windows.mean(0))
        sd = windows.std(0, unbiased=False)
        self.window_scale.copy_(sd.clamp_min(.08))
        self.window_active.copy_(sd > 1e-6)
        self.tech_mean.copy_(tech.mean(0))
        self.tech_scale.copy_(tech.std(0, unbiased=False).clamp_min(.08))

    def project(self, windows, tech):
        n = self.window_active.sum().clamp_min(1).sqrt()
        x = ((windows - self.window_mean)/self.window_scale).clamp(-5,5) * self.window_active
        t = self.technical(((tech - self.tech_mean)/self.tech_scale).clamp(-5,5))
        h = self.window(x / n)
        return self.key(t), h + self.value(torch.cat((h,t), dim=1)), t

    def reference(self, query_key, keys, values):
        if not self.matched:
            return values.mean(0).expand(len(query_key), -1)
        # Softmax attention with a trainable technical key. No identifier or clock enters the query.
        logits = -torch.square(query_key[:,None,:] - keys[None,:,:]).mean(2)
        return torch.softmax(logits, dim=1) @ values

    def classify(self, query, memory):
        key, value, tech = query
        contexts = []
        for class_blocks in memory:
            parts = [self.reference(key, k, v) for k, v in class_blocks]
            contexts.append(torch.stack(parts).mean(0))
        healthy, case = contexts
        features = torch.cat((value, value-healthy, value-case,
                              (value-healthy).square()-(value-case).square(), tech), dim=1)
        latent = value + self.residual(features)
        return (self.head(latent) + self.skip(latent)).flatten(), latent


def source_partitions(indices, labels, position):
    """Use both classes in each block, preserving order within its class."""
    blocks = []
    for label in (0,1):
        ordered = sorted((i for i in indices if labels[i] == label), key=lambda i: position[i])
        if len(ordered) < 2:
            raise ValueError("Cross-time source references need at least two per class")
        boundary = len(ordered) // 2
        blocks.append((np.array(ordered[:boundary]), np.array(ordered[boundary:])))
    return blocks


def build_memory(model, windows, tech, blocks):
    return [[model.project(windows[ids], tech[ids])[:2] for ids in halves] for halves in blocks]


def fit(windows, tech, source, held, labels, position, matched, hidden, dropout, steps):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = ReferenceNetwork(windows.shape[1], tech.shape[1], hidden, dropout, matched)
    model.fit_normalizers(windows[source], tech[source])
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.04)
    blocks = source_partitions(source, labels, position)
    forecasts = {}
    for iteration in range(1, max(steps) + 1):
        model.train()
        side = iteration % 2
        queries = np.concatenate([rng.choice(group[side], 12, replace=True) for group in blocks])
        support = [[rng.choice(other[1-side], min(16, len(other[1-side])), replace=False)]
                   for other in blocks]
        if np.intersect1d(queries, np.concatenate([s[0] for s in support])).size:
            raise ValueError("A query is present in its support set")
        memory = build_memory(model, windows, tech, support)
        logits, _ = model.classify(model.project(windows[queries], tech[queries]), memory)
        y = torch.as_tensor(labels[queries], dtype=logits.dtype)
        risk = F.binary_cross_entropy_with_logits(logits,y)
        ranking = F.softplus(logits[:12,None]-logits[None,12:]).mean()
        opt.zero_grad()
        (risk + .3 * ranking).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.)
        opt.step()
        if iteration in steps:
            model.eval()
            with torch.inference_mode():
                memory = build_memory(model, windows, tech, blocks)
                # Score training patients against the opposite reference half, never against themselves.
                src = np.empty(len(labels), dtype=np.float64)
                for side in (0,1):
                    ids = np.concatenate([g[side] for g in blocks])
                    other = [[c[1-side]] for c in memory]
                    src[ids] = model.classify(model.project(windows[ids],tech[ids]),other)[0].numpy()
                group_medians = [np.median(src[source[labels[source] == k]]) for k in (0,1)]
                offset = float(np.mean(group_medians))
                spread = float(max(src[source].std(), abs(group_medians[1]-group_medians[0])/2, 1e-7))
                external = model.classify(model.project(windows[held], tech[held]), memory)[0].numpy()
                forecasts[iteration] = (external-offset)/spread
    return forecasts, model, memory, offset, spread, (src[source]-offset)/spread
