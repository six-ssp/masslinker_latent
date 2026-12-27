"""MassLinker FM2. 256 named pathway positions followed by 128 physical bands."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SCHEMA_SHA = '469d76f65d776c767d75e9f1a6993e1273806aa5a0b1f8fab7124068f0becc4a'


def dictionary(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SCHEMA_SHA:
        raise ValueError('schema digest')
    s = json.loads(raw)
    mz = np.asarray([g['window'] for g in s['groups']], np.float64).mean(1)
    names = s['pathways']
    if len(set(names)) != 256 or not all(x.startswith('hsa') for x in names):
        raise ValueError('pathway identities')
    graphs = np.zeros((2, 256, 8192), bool)
    for sign in (0, 1):
        bins = np.floor((mz + (2*sign - 1)*1.0072764665789)*2).astype(int)
        if bins.min() < 0 or bins.max() >= 8192:
            raise ValueError('m/z range')
        for j, members in enumerate(s['pathway_groups']):
            graphs[sign, j, bins[members]] = True
    if list(graphs.any(1).sum(1)) != [887, 854]:
        raise ValueError('incompatible polarity maps')
    return graphs, names


def columns(log_area):
    """Per-spectrum mean and local neighbours exclude all invisible cells, including masks."""
    v = (log_area > 0).float()
    n = v.sum(1, keepdim=True).clamp_min(1)
    delta = (log_area - log_area.sum(1, keepdim=True)/n)*v
    sd = (delta.square().sum(1, keepdim=True)/n).clamp_min(.025**2).sqrt()
    t = torch.stack((log_area, v), 1)
    other = F.avg_pool1d(t, 21, stride=1, padding=10)*21-t
    local = torch.tanh(.5*(log_area - other[:, 0]/other[:, 1].clamp_min(1)))
    return torch.stack(((delta/sd).clamp(-5, 5), local*v*(other[:, 1] > .5), v), 2)


def augment(x):
    """Operate on log1p areas before either column is computed."""
    b = len(x)
    grid = torch.arange(8192, device=x.device).float()[None, :]*.5
    a, slope, phase, amp = torch.rand(4, b, 1, device=x.device).unbind()
    keep = torch.where(a < .25, (grid >= 60) & (grid < 600),
                       torch.where(a < .50, (grid >= 400) & (grid < 1100), grid >= 0))
    # If the instrument saw nothing in the chosen interval, keep its native support.
    keep = keep | (((x > 0) & keep).sum(1, keepdim=True) < 32)
    tilt = (slope-.5)*(grid/500-1) + .18*torch.sin(grid/170+phase*math.tau)
    tilt = tilt-(a > .5)*(grid-650).relu()/250*(.3+amp)
    # Randomly remove 15% of the visible peaks below the mean log area.
    mean = x.sum(1, keepdim=True)/(x > 0).sum(1, keepdim=True).clamp_min(1)
    weak_drop = (x <= mean) & (torch.rand_like(x) < .15)
    return ((x+tilt+.06*torch.randn_like(x)).clamp_min(1.e-6)
            * (x > 0) * keep * ~weak_drop)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, d*3)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d*12),
                                nn.GELU(approximate='tanh'), nn.Linear(d*12, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(z.transpose(1, 2).reshape(b, n, d))
        return x + self.ff(x)


class Dual(nn.Module):
    def __init__(self, graphs, d=256, depth=6, heads=8):
        super().__init__()
        if graphs.shape != (2, 256, 8192) or not graphs.any(2).all():
            raise ValueError('graph shape or empty pathway')
        pos = np.flatnonzero(graphs.any((0, 1)))
        edges = graphs[:, :, pos]
        self.register_buffer('bins', torch.tensor(pos, dtype=torch.long))
        self.register_buffer('edges', torch.from_numpy(edges.astype('f')))
        twins = [np.unique(e, axis=0, return_inverse=True)[1].reshape(-1) for e in edges]
        self.register_buffer('siblings', torch.tensor(np.stack(twins), dtype=torch.long))
        self.register_buffer('degree', self.edges.sum(2, keepdim=True))
        self.path_proj = nn.Sequential(nn.Linear(3, 64), nn.GELU(), nn.Linear(64, 64))
        self.mass_id = nn.Parameter(torch.randn(1, len(pos), 64)*.02)
        self.gate = nn.Linear(64, 1)
        self.path_out = nn.Linear(64, d)
        self.path_cover = nn.Linear(1, d)
        # Each 64-cell block is an independent convolutional input. No wrap-around.
        self.kernels = nn.ModuleList(nn.Conv1d(3, 16, k, stride=2, padding=k//2) for k in (3, 7, 15))
        self.stem = nn.Sequential(nn.GELU(), nn.Conv1d(48, 48, 3, padding=1), nn.GELU())
        self.band = nn.Linear(48*8, d)
        self.skip = nn.Linear(64*3, d, bias=False)
        self.band_cover = nn.Linear(1, d)
        self.pos = nn.Parameter(torch.randn(1, 384, d)*.025)
        self.sign = nn.Embedding(2, 2)
        self.polarity = nn.Linear(2, d)
        self.layers = nn.Sequential(*(Block(d, heads) for _ in range(depth)))
        self.end = nn.LayerNorm(d)
        self.input_norm = nn.LayerNorm(d)
        self.reconstruct = nn.Linear(d, 128)
        self.path_reconstruct = nn.Linear(d, 2)
        self.retrieve = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 16))

    def masks(self, sign, generator=None):
        def uniform(n):
            return torch.rand(len(sign), n, device=sign.device, generator=generator)
        bands = uniform(128).argsort(1).argsort(1) < 32
        paths = (uniform(256) < .25).gather(1, self.siblings[sign])
        hide = bands.repeat_interleave(64, 1)
        covered = (paths[:, None].float() @ self.edges[sign]).squeeze(1) > 0
        hide[:, self.bins] |= covered
        return hide, paths

    def forward(self, log_area, sign):
        x = columns(log_area)
        p = x.index_select(1, self.bins)
        e = self.edges[sign]
        h = self.path_proj(p)+self.mass_id
        w = torch.sigmoid(self.gate(h))*p[:, :, 2:]
        pool = (e @ (h*w))/(e @ w).clamp_min(.01)
        cover = (e @ p[:, :, 2:])/self.degree[sign]
        path = self.path_out(pool)+self.path_cover(cover)
        t = x.reshape(-1, 64, 3)
        band = t.transpose(1, 2).contiguous()
        trunk = torch.cat([conv(band) for conv in self.kernels], dim=1)
        band = self.band(F.avg_pool1d(trunk+self.stem(trunk), 4).flatten(1))
        band = band+self.skip(t.flatten(1))+self.band_cover(t[:, :, 2].mean(1, keepdim=True))
        local = self.input_norm(torch.cat((path, band.view(len(x), 128, -1)), dim=1))
        h = local + self.pos + .05*self.polarity(self.sign(sign))[:, None]
        return local + self.end(self.layers(h))

    def project(self, z):
        return self.retrieve(z).flatten(1).float()

    def errors(self, z, dev, visible, sign, hide, paths):
        pred = self.reconstruct(z[:, 256:]).reshape(-1, 8192, 2).float()
        pred_p = self.path_reconstruct(z[:, :256]).float()
        e = self.edges[sign]
        present = visible.index_select(1, self.bins).float()
        count = (e @ present.unsqueeze(2)).squeeze(2)
        path_dev = (e @ (dev.index_select(1, self.bins)*present[:, :, None]))/count.clamp_min(1)[:, :, None]
        terms = []
        for y, target, mask in ((pred, dev, hide & visible), (pred_p, path_dev, paths & (count > 0))):
            weights = mask.unsqueeze(2)
            den = 2*mask.sum(1).clamp_min(1)
            terms.append(torch.stack([((v.square()*weights).sum((1, 2))/den)
                                      for v in (y-target, target)], dim=1))
        return .8*terms[0]+.2*terms[1]
