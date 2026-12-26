"""Pathway-only latent candidate; core queries and experts are learned.

No cancer labels or handpicked pathway identifiers enter this model. Pooling
and alias-consistent corruption occur before this module. The decoder sees
only latent tokens, never the original pathways or query attention weights.
"""
from dataclasses import dataclass, asdict
import math
import torch
from torch import nn


@dataclass
class PathwayDiscoveryConfig:
    pathways: int = 256
    features: int = 66
    dim: int = 256
    heads: int = 8
    latent_tokens: int = 32
    queries: int = 8
    experts: int = 4
    top_k: int = 2
    moe: bool = True


class CrossBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.qnorm = nn.LayerNorm(dim)
        self.knorm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.)
        self.ff = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4*dim), nn.GELU(), nn.Linear(4*dim, dim))

    def forward(self, q, kv, padding=None):
        v = self.knorm(kv)
        q = q + self.attention(self.qnorm(q), v, v, key_padding_mask=padding, need_weights=False)[0]
        return q + self.ff(q)


class DiscoveredPathwayModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or PathwayDiscoveryConfig()
        c = self.config
        if c.dim % c.heads or not 1 <= c.top_k <= c.experts:
            raise ValueError('Invalid attention or routing dimensions')
        self.input = nn.Sequential(nn.Linear(c.features + 1, c.dim), nn.GELU(), nn.LayerNorm(c.dim))
        self.path_id = nn.Parameter(torch.randn(c.pathways, c.dim) * .02)
        self.polarity = nn.Embedding(2, c.dim)
        self.selectors = nn.Parameter(torch.randn(c.queries, c.dim) * .02)
        self.selector_norm = nn.LayerNorm(c.dim)
        self.core_read = CrossBlock(c.dim, c.heads)
        self.path_read = CrossBlock(c.dim, c.heads)
        self.gate = nn.Linear(c.dim, c.experts) if c.moe else None
        # Same number and size of experts in the control; uniform averaging
        # replaces learned sparse routing. Report the gate parameter difference.
        self.experts = nn.ModuleList([nn.Sequential(nn.LayerNorm(c.dim), nn.Linear(c.dim, 2*c.dim),
            nn.GELU(), nn.Linear(2*c.dim, c.dim)) for _ in range(c.experts)])
        self.latent_queries = nn.Parameter(torch.randn(c.latent_tokens, c.dim) * .02)
        self.compress = CrossBlock(c.dim, c.heads)
        self.latent_block = CrossBlock(c.dim, c.heads)
        self.decoder_queries = nn.Parameter(torch.randn(c.pathways, c.dim) * .02)
        self.decode_block = CrossBlock(c.dim, c.heads)
        self.output = nn.Sequential(nn.LayerNorm(c.dim), nn.Linear(c.dim, c.features))

    def encode(self, x, coverage, polarity, ablate=None):
        c = self.config
        if x.shape[1:] != (c.pathways, c.features) or coverage.shape != x.shape[:2]:
            raise ValueError('Expected pathway features and observed member fractions')
        available = coverage > 0
        if ablate is not None:
            available = available & ~ablate[None]
        if not available.any(1).all():
            raise ValueError('At least one observed pathway per sample required')
        # Missing or ablated features must not influence any query or expert.
        clean = x.masked_fill(~available[..., None], 0)
        fraction = coverage.masked_fill(~available, 0)
        path = self.input(torch.cat([clean, fraction[..., None]], -1))
        path = path + self.path_id + self.polarity(polarity)[:, None]
        scores = torch.einsum('kd,bpd->bkp', self.selectors, self.selector_norm(path))/math.sqrt(c.dim)
        weights = scores.masked_fill(~available[:, None], float('-inf')).softmax(-1)
        core = torch.einsum('bkp,bpd->bkd', weights, path) + self.selectors
        core = self.core_read(core, path, ~available)
        if self.gate is not None:
            probabilities = self.gate(core).softmax(-1)
            values, indices = probabilities.topk(c.top_k, -1)
            routing = torch.zeros_like(probabilities).scatter(-1, indices, values/values.sum(-1, keepdim=True))
            loads = (routing > 0).float().mean((0, 1))/c.top_k
            balance = c.experts*(probabilities.mean((0, 1))*loads.detach()).sum()
        else:
            routing = core.new_full((*core.shape[:2], c.experts), 1/c.experts)
            probabilities = routing
            balance = core.new_zeros(())
        # Dense evaluation of four small experts is deliberate in the pilot;
        # routing is top-k, but this is not a claimed sparse compute speedup.
        expert_values = torch.stack([e(core) for e in self.experts], -2)
        core = core + (expert_values*routing[..., None]).sum(-2)
        path = self.path_read(path, core)
        context = torch.cat([path, core], 1)
        padding = torch.cat([~available, torch.zeros(core.shape[:2], dtype=torch.bool, device=x.device)], 1)
        z = self.compress(self.latent_queries[None].expand(len(x), -1, -1), context, padding)
        z = self.latent_block(z, z)
        return z, dict(query_weights=weights, routing=routing, gate_probabilities=probabilities,
                       balance=balance)

    def decode(self, latent):
        return self.output(self.decode_block(self.decoder_queries[None].expand(len(latent), -1, -1), latent))

    def forward(self, x, coverage, polarity, ablate=None):
        z, diagnostics = self.encode(x, coverage, polarity, ablate)
        return self.decode(z), z, diagnostics

    def export_config(self):
        return asdict(self.config)
