"""Single-specimen MassLinker descriptors and a masked denoising blood encoder."""
import numpy as np
import torch
from torch import nn


def descriptors(curves, membership):
    """Retain abundance, curve shape and measurement support separately."""
    x = np.asarray(curves, dtype=np.float32).reshape(-1, 1828, 2)
    area, rms = x[..., 0], x[..., 1]
    if not np.isfinite(x).all() or (rms < 0).any():
        raise ValueError("Invalid area or RMS")
    seen = rms > 0
    def pool(values):
        return (membership @ np.ascontiguousarray(values.T, dtype=np.float32)).T
    counts = pool(seen)
    safe = np.maximum(counts, 1)
    fractions = counts / np.asarray(membership.sum(axis=1)).ravel().clip(1)
    # Flatten only per specimen. No operation uses the other test patients.
    summaries = []
    for values, mask in zip(rms, seen):
        quantiles = np.quantile(values[mask], [.1,.25,.5,.75,.9]) if mask.any() else np.zeros(5)
        summaries.append([np.log1p(mask.sum()), *quantiles])
    summaries = np.asarray(summaries, dtype=np.float32)
    relative = np.where(seen, rms - summaries[:,3,None], 0)
    # Both shape terms are defined directly from the fitted curve, even for negative area.
    return np.column_stack((fractions, pool(rms)/safe, pool(area)/safe, pool(relative)/safe,
                           pool(np.abs(area)-rms)/safe, summaries)).astype(np.float32)


class SerumEncoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Linear(128, 32))
        self.decoder = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, width))

    def forward(self, x):
        latent = self.encoder(x)
        return latent, self.decoder(latent)
