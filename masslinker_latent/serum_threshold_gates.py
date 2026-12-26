"""Pathway and signal-reliability pooling for matched, within-specimen threshold measurements."""
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F


def relative_measurements(curves, valid):
    values = np.asarray(curves, np.float32)
    valid = np.asarray(valid, bool)
    if values.shape != (1828, 2) or valid.shape != (1828,):
        raise ValueError("Invalid serum curve cache")
    if not np.isfinite(values).all() or (values[:, 1] < 0).any():
        raise ValueError("Invalid curve measurement")
    seen = valid & (values[:, 1] > 0)
    signals = np.zeros((len(values), 3), dtype=np.float32)
    if seen.any():
        detected = values[seen]
        quantiles = np.quantile(detected, [.25, .50, .75], axis=0)
        normalized = (detected - quantiles[1]) / np.maximum(.5, quantiles[2] - quantiles[0])
        percentile = (rankdata(detected[:, 1], method="average") - .5) / len(detected)
        signals[seen] = np.column_stack([2 * percentile - 1, normalized[:, 1], normalized[:, 0]]).clip(-5, 5)
    return signals, seen


def pathway_states(high, low, membership):
    hi, seen_hi = high
    ordered = low is not None
    lo, seen_lo = low if ordered else high
    masks = [seen_hi & seen_lo, seen_hi & ~seen_lo, ~seen_hi & seen_lo, ~(seen_hi | seen_lo)]
    size = np.asarray(membership.sum(axis=1)).ravel()
    counts = np.asarray(membership @ np.column_stack(masks).astype(np.float32))
    if not np.allclose(counts.sum(1), size):
        raise ValueError("Threshold states do not partition pathways")
    support = counts / size[:, None]
    features = np.zeros((len(size), 3, 7), np.float32)
    # The fourth state (neither) has an explicit support channel and no measured intensity.
    central = [(hi + lo) * .5, hi, lo]
    for k, mask in enumerate(masks[:3]):
        agreement = np.abs(hi - lo)[:, :2] if k == 0 else np.zeros((len(hi), 2), np.float32)
        measured = np.column_stack([central[k], agreement])
        numerator = membership @ (measured * mask[:, None])
        features[:, k, :5] = numerator / np.maximum(counts[:, k:k+1], 1)
        features[:, k, 5] = support[:, k]
        features[:, k, 6] = np.log1p(counts[:, k])
    return features, support, np.count_nonzero(masks, axis=1)


class ThresholdGate(nn.Module):
    def __init__(self, pathways=256, width=12):
        super().__init__()
        self.state_id = nn.Parameter(torch.zeros(3, width))
        self.values = nn.Linear(7, width)
        self.reliability = nn.Linear(width, 1)
        self.support = nn.Linear(4, width)
        self.absent = nn.Parameter(torch.zeros(width))
        self.importance = nn.Linear(width, 3)
        self.path_id = nn.Parameter(torch.zeros(pathways, 3))
        self.path_values = nn.Linear(width, width)
        self.signature = nn.Linear(width, 2)
        self.position = nn.Linear(pathways * 2, 32)
        self.pools = nn.Linear(width * 3, 32)
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 16), nn.GELU(),
                                  nn.Dropout(.25), nn.Linear(16, 1))
        self.register_buffer("offset", torch.zeros(()))
        self.register_buffer("spread", torch.ones(()))

    def forward(self, features, support):
        states = torch.tanh(self.values(features) + self.state_id)
        present = support[..., :3] > 0
        quality = self.reliability(states).squeeze(-1).masked_fill(~present, -1e4)
        weights = quality.softmax(-1) * present
        paths = (states * weights.unsqueeze(-1)).sum(-2) + self.support(support)
        paths = paths + (~present.any(-1)).unsqueeze(-1) * self.absent
        paths = F.gelu(paths)
        keys = self.importance(paths) + self.path_id
        pooled = keys.softmax(1).transpose(1, 2) @ self.path_values(paths)
        marked_paths = F.dropout(self.signature(paths), .20, self.training)
        latent = self.position(marked_paths.flatten(1)) + self.pools(pooled.flatten(1))
        return self.head(F.gelu(latent)).squeeze(-1), latent

    @torch.inference_mode()
    def fit_margin(self, data, labels):
        self.eval()
        v = self(*data)[0]
        a, b = (v[labels == k].median() for k in (0, 1))
        self.offset.copy_((a+b)/2)
        self.spread.copy_(torch.maximum(v.std(unbiased=False), (a-b).abs()/2).clamp_min(1e-5))

    @torch.inference_mode()
    def score(self, data):
        self.eval()
        return (self(*data)[0] - self.offset) / self.spread


def slice_data(data, idx):
    return tuple(t[idx] for t in data)


def fit_gate(source, alternate, labels, predict, epochs):
    torch.manual_seed(42)
    model = ThresholdGate(pathways=source[0].shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.04)
    classes = [(labels == i).nonzero().flatten() for i in (0, 1)]
    per_class = min(16, max(4, (len(labels)+1)//2))
    batches = (len(labels) + 2*per_class - 1) // (2*per_class)
    scores, history = {}, []
    for epoch in range(1, max(epochs)+1):
        model.train()
        weighted_loss = 0.
        for step in range(batches):
            idx = torch.cat([c[torch.randint(len(c), (per_class,))] for c in classes])
            y = .04 + .92 * labels[idx].float()
            logits, latent = model(*slice_data(source, idx))
            other, z = model(*slice_data(alternate[(epoch+step) % len(alternate)], idx))
            bce = F.binary_cross_entropy_with_logits(logits, y)
            rank = F.softplus(logits[:per_class,None] - logits[None,per_class:]).mean()
            auxiliary = F.binary_cross_entropy_with_logits(other, y)
            matching = 1-F.cosine_similarity(latent, z).mean()
            loss = bce + .25*rank + .25*auxiliary + .10*matching
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            weighted_loss += loss.item()
        history.append(weighted_loss/batches)
        if epoch in epochs:
            model.fit_margin(source, labels)
            scores[epoch] = model.score(predict).numpy().copy()
    return model, scores, history
