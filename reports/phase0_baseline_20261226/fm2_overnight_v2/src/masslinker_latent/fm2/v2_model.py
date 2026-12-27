"""Compact FM2 ablations. Study and assay groups only enter the masked loss."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .dual import Dual, columns


def sym_augment(log_area):
    """Symmetric, smooth log-gains, weak dropouts and occasional calibration drift."""
    x = log_area
    grid = torch.arange(x.shape[1], device=x.device).float()[None, :] * .5
    slope, phase, shift = torch.rand(3, len(x), 1, device=x.device).unbind()
    tilt = (slope - .5) * (grid / 500 - 1) + .18 * torch.sin(grid / 170 + phase * math.tau)
    seen = x > 0
    weak = x <= x.sum(1, keepdim=True) / seen.sum(1, keepdim=True).clamp_min(1)
    drop = weak & (torch.rand_like(x) < .08)
    out = (x + tilt + .05 * torch.randn_like(x)).clamp_min(1.e-6) * (seen & ~drop)
    # Shift the complete spectrum one cell in either direction (2.5% each).
    # Pad with zeros to prevent wraparound between the two mass extremes.
    pad = F.pad(out, (1, 1))
    return torch.where(shift < .025, pad[:, :-2],
                       torch.where(shift > .975, pad[:, 2:], out))


class Block(nn.Module):
    def __init__(self, d, drop_path):
        super().__init__()
        if d % 32 or not 0 <= drop_path < 1:
            raise ValueError('expected 32-dimensional heads and valid drop path')
        self.heads = d // 32
        self.drop_path = drop_path
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Sequential(nn.Linear(d, d), nn.Dropout(.15))
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d),
                                nn.GELU(approximate='tanh'), nn.Dropout(.15),
                                nn.Linear(4 * d, d), nn.Dropout(.15))

    def branch(self, x):
        if not self.training or not self.drop_path:
            return x
        keep = torch.rand(len(x), 1, 1, device=x.device) >= self.drop_path
        return x * keep / (1 - self.drop_path)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, 32).permute(2, 0, 3, 1, 4)
        u = F.scaled_dot_product_attention(q, k, v, dropout_p=.1 if self.training else 0.)
        x = x + self.branch(self.proj(u.transpose(1, 2).reshape(b, n, d)))
        return x + self.branch(self.ff(x))


def decoder(d, out):
    return nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))


def centered_loss(pred, target, valid, same):
    """Demean each residual using only masked observations of that same feature.

    Only rows with a within-group comparison contribute to the centered term.
    Singletons still receive the weak absolute anchor. All reductions use FP32.
    """
    with torch.autocast(pred.device.type, enabled=False):
        residual = (pred.float() - target.float()) * valid.unsqueeze(-1)
        count = same @ valid.float()
        mean = (same @ residual.flatten(1)).view_as(residual) / count.clamp_min(1).unsqueeze(-1)
        paired = valid & (count > 1)
        def mse(v, mask):
            e = v.square().mean(-1) * mask
            return (e.sum(1) / mask.sum(1).clamp_min(1)).mean()
        return mse(residual - mean, paired) + .05 * mse(residual, valid)


class Model(Dual):
    """256 named pathways and 128 or 256 contiguous mass bands."""

    def __init__(self, graphs, d=128, depth=4, fine=False, fix_mim=True,
                 gamma=.1, drop_path=.1):
        super().__init__(graphs, d=d, depth=0)
        self.d = d
        self.fix_mim = fix_mim
        self.band_size = 32 if fine else 64
        self.n_bands = 8192 // self.band_size
        self.n_tokens = 256 + self.n_bands
        if fine:
            self.pos = nn.Parameter(torch.randn(1, self.n_tokens, d) * .025)
            self.band = nn.Linear(48 * 4, d)
            self.skip = nn.Linear(32 * 3, d, bias=False)
        self.layers = nn.Sequential(*(Block(d, drop_path) for _ in range(depth)))
        self.gamma = nn.Parameter(torch.full((d,), float(gamma)))
        self.retrieve = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 256),
                                      nn.GELU(), nn.Linear(256, 256))
        if fix_mim:
            self.reconstruct = decoder(d, self.band_size * 2)
            self.path_reconstruct = decoder(d, 2)
            self.subbands = nn.ModuleList(decoder(d, self.band_size // size * 2)
                                          for size in (8, 16))
        elif fine:
            self.reconstruct = nn.Linear(d, self.band_size * 2)

    def masks(self, sign, generator=None):
        if not self.fix_mim:
            return super().masks(sign, generator)
        def uniform(k):
            return torch.rand(len(sign), k, device=sign.device, generator=generator)
        use_bands = uniform(1) < .5
        bands = uniform(self.n_bands).argsort(1).argsort(1) < round(.15 * self.n_bands)
        paths = (uniform(256) < .15).gather(1, self.siblings[sign]) & ~use_bands
        hide = (bands & use_bands).repeat_interleave(self.band_size, 1)
        # Remove each cell in *both* streams, including cells of overlapping pathways.
        hide[:, self.bins] |= (paths[:, None].float() @ self.edges[sign]).squeeze(1) > 0
        return hide, paths

    def forward(self, log_area, sign):
        x = columns(log_area)
        p = x.index_select(1, self.bins)
        e = self.edges[sign]
        h = self.path_proj(p) + self.mass_id
        w = torch.sigmoid(self.gate(h)) * p[:, :, 2:]
        pool = (e @ (h * w)) / (e @ w).clamp_min(.01)
        cover = (e @ p[:, :, 2:]) / self.degree[sign]
        path = self.path_out(pool) + self.path_cover(cover)
        t = x.reshape(-1, self.band_size, 3)
        raw = t.transpose(1, 2).contiguous()
        trunk = torch.cat([conv(raw) for conv in self.kernels], dim=1)
        band = self.band(F.avg_pool1d(trunk + self.stem(trunk), 4).flatten(1))
        band = band + self.skip(t.flatten(1)) + self.band_cover(t[:, :, 2].mean(1, keepdim=True))
        local = self.input_norm(torch.cat((path, band.view(len(x), self.n_bands, self.d)), 1))
        h = local + self.pos + .05 * self.polarity(self.sign(sign))[:, None]
        return local + self.gamma * self.end(self.layers(h))

    def project(self, z):
        return self.retrieve(torch.cat((z.mean(1), z.amax(1)), 1)).float()

    def decode(self, z):
        return (self.reconstruct(z[:, 256:]).reshape(-1, 8192, 2).float(),
                self.path_reconstruct(z[:, :256]).float())

    def loss(self, z, x, dev, sign, group, hide, paths):
        """Original deviation loss in A1/A2, centered multiscale loss otherwise."""
        seen = x[:, :, 2] > 0
        if not self.fix_mim:
            return self.errors(z, dev, seen, sign, hide, paths)[:, 0].mean()
        same = (group[:, None] == group).float()
        valid = seen & hide
        pred, path_pred = self.decode(z)
        loss = .6 * centered_loss(pred, x[:, :, :2], valid, same)
        # At each resolution average only measured, masked fine cells.
        hidden = x[:, :, :2] * valid.unsqueeze(-1)
        for size, head in zip((8, 16), self.subbands):
            count = valid.reshape(len(z), -1, size).sum(2)
            totals = hidden.reshape(len(z), -1, size, 2).sum(2)
            target = totals / count.clamp_min(1).unsqueeze(-1)
            est = head(z[:, 256:]).reshape(len(z), -1, 2)
            loss = loss + .1 * centered_loss(est, target, count > 0, same)
        e = self.edges[sign]
        count = e @ valid.index_select(1, self.bins).float().unsqueeze(-1)
        mean = (e @ hidden.index_select(1, self.bins)) / count.clamp_min(1)
        return loss + .2 * centered_loss(path_pred, mean, paths & (count.squeeze(2) > 0), same)
