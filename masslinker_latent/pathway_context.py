"""Preserve local coordinates and add learned pathway context inside the latent.

With the real schema, 7312 local coordinates and 256 context coordinates fit in
the existing 32x256 budget. Reconstruction of hidden windows reads only the
exported context coordinates; visible coordinates pass through exactly.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import CrossBlock
from .pathway_residual import PathwayResidualConfig, PathwayResidualEncoder


@dataclass
class PathwayContextConfig(PathwayResidualConfig):
    context_tokens: int = 4

    def __post_init__(self):
        super().__post_init__()
        if self.context_tokens < 1:
            raise ValueError('Positive context token count required')


class PathwayContextEncoder(PathwayResidualEncoder):
    def __init__(self, schema, config=None, component_active=None, component_scale=None):
        super().__init__(schema, config or PathwayContextConfig(), component_active, component_scale)
        c = self.config
        self.local_width = self.n_signals * c.components
        self.context_width = c.context_tokens * c.dim
        if self.local_width + self.context_width > c.latent_tokens * c.latent_width:
            raise ValueError('Local coordinates plus context exceed latent budget')
        # Neither the residual correction nor a hidden-window input token is
        # used by this encoder: only observed windows enter the pathway means.
        del self.correction
        del self.mask_token
        self.context_queries = nn.Parameter(torch.randn(c.context_tokens, c.dim) * .02)
        self.context_pool = CrossBlock(c.dim, c.heads, c.dropout)
        self.context_norm = nn.LayerNorm(c.dim)
        self.decode_queries = nn.Parameter(torch.randn(self.n_signals, c.dim) * .02)
        self.decode_attention = CrossBlock(c.dim, c.heads, c.dropout)
        self.decode_head = nn.Linear(c.dim, c.components)

    def decode(self, latents, valid, polarity, masked):
        c = self.config
        if latents.shape != (len(valid), c.latent_tokens, c.latent_width):
            raise ValueError('Invalid exported latent shape')
        if valid.shape != (len(latents), self.n_signals) or valid.dtype != torch.bool:
            raise ValueError('Invalid observation mask')
        if masked.shape != valid.shape or masked.dtype != torch.bool or polarity.shape != (len(valid),):
            raise ValueError('Invalid hidden mask or polarity')
        flat = latents.flatten(1)
        local = flat[:, :self.local_width].reshape(len(flat), self.n_signals, c.components)
        context = flat[:, self.local_width:self.local_width+self.context_width].reshape(len(flat), c.context_tokens, c.dim)
        query = self.decode_queries[None] + self.polarity(polarity)[:, None]
        prediction = self.decode_head(self.decode_attention(query, context)) * self.component_scale
        reconstruction = torch.where(masked[..., None], prediction, local)
        return reconstruction.masked_fill(~valid[..., None] | ~self.component_active[None], 0)

    def forward(self, x, valid, polarity, masked=None):
        c = self.config
        if x.ndim != 3 or x.shape[1:] != (self.n_signals, c.components):
            raise ValueError('Expected schema-ordered local window components')
        if valid.shape != x.shape[:2] or valid.dtype != torch.bool or polarity.shape != (len(x),):
            raise ValueError('Invalid observation mask or polarity shape')
        if masked is None:
            masked = torch.zeros_like(valid)
        if masked.shape != valid.shape or masked.dtype != torch.bool:
            raise ValueError('Invalid hidden-window mask')
        observed = valid & ~masked
        clean = x.masked_fill(~observed[..., None] | ~self.component_active[None], 0)
        local = self.input_net(clean / self.component_scale)
        local = local + self.signal_id + self.polarity(polarity)[:, None]
        b, w, d = local.shape
        p = len(self.membership)
        membership = self.membership.to(local.dtype)
        visible = local * observed[..., None]
        sums = (visible.transpose(1, 2).reshape(b*d, w) @ membership.T).reshape(b, d, p).transpose(1, 2)
        count = observed.to(local.dtype) @ membership.T
        pathways = sums / count.clamp_min(1)[..., None] + self.pathway_id
        available = count > 0
        allowed = torch.cat([available, ~available.any(-1, keepdim=True)], dim=1)
        for block in self.pathway_blocks:
            memory = torch.cat([pathways, self.null_path.expand(b, 1, d)], dim=1)
            pathways = block(pathways, memory, allowed)
        memory = torch.cat([pathways, self.null_path.expand(b, 1, d)], dim=1)
        query = self.context_queries[None].expand(b, -1, -1)
        context = self.context_norm(self.context_pool(query, memory, allowed))
        flat = torch.cat([clean.flatten(1), context.flatten(1)], dim=1)
        latents = F.pad(flat, (0, c.latent_tokens*c.latent_width-flat.shape[1])).reshape(b, c.latent_tokens, c.latent_width)
        return dict(latents=latents, pooled=latents.mean(1), context=context,
                    reconstruction=self.decode(latents, valid, polarity, masked), pathways=pathways)
