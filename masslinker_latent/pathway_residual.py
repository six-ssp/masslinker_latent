"""Pathway-context corrections around a fixed local metabolic representation.

The zero-initialized correction preserves the local encoder at initialization.
Only visible windows enter pathway aggregation; reconstruction is the unpacked
latent itself, without a separate input bypass around the latent.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .model import CrossBlock


@dataclass
class PathwayResidualConfig:
    components: int = 4
    dim: int = 64
    heads: int = 4
    pathway_layers: int = 2
    dropout: float = .1
    latent_tokens: int = 32
    latent_width: int = 256

    def __post_init__(self):
        if min(self.components, self.dim, self.heads, self.latent_tokens, self.latent_width) < 1:
            raise ValueError('Positive dimensions required')
        if self.dim % self.heads or self.pathway_layers < 0 or not 0 <= self.dropout < 1:
            raise ValueError('Invalid attention configuration')


class PathwayResidualEncoder(nn.Module):
    def __init__(self, schema, config=None, component_active=None, component_scale=None):
        super().__init__()
        self.config = config or PathwayResidualConfig()
        c = self.config
        self.schema_id = schema['schema_id']
        self.n_signals = len(schema['groups'])
        members = schema['pathway_groups']
        if not members or len(members) != len(schema['pathways']):
            raise ValueError('Aligned nonempty pathways required')
        if self.n_signals * c.components > c.latent_tokens * c.latent_width:
            raise ValueError('Window features exceed latent budget')
        membership = torch.zeros(len(members), self.n_signals)
        for i, indices in enumerate(members):
            if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= self.n_signals:
                raise ValueError('Invalid or duplicated pathway membership')
            membership[i, indices] = 1
        if (membership.sum(0) == 0).any():
            raise ValueError('Every signal must have a pathway mapping')
        self.register_buffer('membership', membership)
        shape = (self.n_signals, c.components)
        active = torch.ones(shape, dtype=torch.bool) if component_active is None else torch.as_tensor(component_active, dtype=torch.bool).clone()
        scale = torch.ones(shape) if component_scale is None else torch.as_tensor(component_scale, dtype=torch.float32).clone()
        if active.shape != shape or scale.shape != shape or not torch.isfinite(scale).all() or (scale < 1).any():
            raise ValueError('Matching component masks and non-amplifying scales >= 1 required')
        self.register_buffer('component_active', active)
        self.register_buffer('component_scale', scale)
        d = c.dim
        self.signal_id = nn.Parameter(torch.randn(self.n_signals, d) * .02)
        self.pathway_id = nn.Parameter(torch.randn(len(members), d) * .02)
        self.mask_token = nn.Parameter(torch.randn(d) * .02)
        self.null_path = nn.Parameter(torch.randn(1, d) * .02)
        self.polarity = nn.Embedding(2, d)
        self.input_net = nn.Sequential(nn.Linear(c.components, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.pathway_blocks = nn.ModuleList([CrossBlock(d, c.heads, c.dropout) for _ in range(c.pathway_layers)])
        self.correction = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, c.components))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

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
        # Remove hidden/invalid values before scaling, projection or pooling.
        clean = x.masked_fill(~observed[..., None] | ~self.component_active[None], 0)
        local = self.input_net(clean / self.component_scale)
        local = torch.where(observed[..., None], local, self.mask_token)
        local = local + self.signal_id + self.polarity(polarity)[:, None]
        b, w, d = local.shape
        p = len(self.membership)
        membership = self.membership.to(local.dtype)
        visible = local * observed[..., None]
        # Explicit 2-D products avoid optional batched-matmul backend surprises.
        sums = (visible.transpose(1, 2).reshape(b*d, w) @ membership.T).reshape(b, d, p).transpose(1, 2)
        count = observed.to(local.dtype) @ membership.T
        pathways = sums / count.clamp_min(1)[..., None] + self.pathway_id
        available = count > 0
        allowed = torch.cat([available, ~available.any(-1, keepdim=True)], dim=1)
        for block in self.pathway_blocks:
            memory = torch.cat([pathways, self.null_path.expand(b, 1, d)], dim=1)
            pathways = block(pathways, memory, allowed)
        context = (pathways.transpose(1, 2).reshape(b*d, p) @ membership).reshape(b, d, w).transpose(1, 2)
        context = context / membership.sum(0)[None, :, None]
        residual = self.correction(torch.cat([local, context], dim=-1)) * self.component_scale
        prediction = (clean + residual).masked_fill(~valid[..., None] | ~self.component_active[None], 0)
        flat = prediction.flatten(1)
        latents = F.pad(flat, (0, c.latent_tokens*c.latent_width - flat.shape[1])).reshape(b, c.latent_tokens, c.latent_width)
        return dict(latents=latents, pooled=latents.mean(1), reconstruction=prediction, pathways=pathways)

    def architecture(self):
        return asdict(self.config)


def residual_reconstruction_loss(prediction, target, valid, masked, active, scale, visible_weight=1.):
    if visible_weight < 0:
        raise ValueError('Visible preservation weight must be nonnegative')
    hidden = (valid & masked)[..., None] & active[None]
    visible = (valid & ~masked)[..., None] & active[None]
    if not hidden.any():
        raise ValueError('At least one active masked target required')
    delta = (prediction.float() - target.float()) / scale
    masked_mse = delta[hidden].square().mean()
    visible_mse = delta[visible].square().mean() if visible.any() else prediction.sum() * 0.
    return dict(loss=masked_mse + visible_weight * visible_mse, masked_mse=masked_mse,
                visible_mse=visible_mse, masked_zero_mse=(target.float()/scale)[hidden].square().mean())
