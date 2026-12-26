"""Equal-capacity pathway-context variants for identity and objective controls."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .pathway_context import PathwayContextConfig, PathwayContextEncoder


@dataclass
class ContextVariantConfig(PathwayContextConfig):
    identity_binding: bool = False
    full_context_reconstruction: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.identity_binding, bool) or not isinstance(self.full_context_reconstruction, bool):
            raise ValueError('Context variant switches must be booleans')


class ContextVariantEncoder(PathwayContextEncoder):
    def __init__(self, schema, config=None, component_active=None, component_scale=None):
        super().__init__(schema, config or ContextVariantConfig(), component_active, component_scale)

    def _decode_parts(self, latents, valid, polarity):
        c = self.config
        if latents.shape != (len(valid), c.latent_tokens, c.latent_width):
            raise ValueError('Invalid exported latent shape')
        if valid.shape != (len(latents), self.n_signals) or valid.dtype != torch.bool or polarity.shape != (len(valid),):
            raise ValueError('Invalid observation mask or polarity')
        flat = latents.flatten(1)
        local = flat[:, :self.local_width].reshape(len(flat), self.n_signals, c.components)
        context = flat[:, self.local_width:self.local_width+self.context_width].reshape(len(flat), c.context_tokens, c.dim)
        query = self.decode_queries[None] + self.polarity(polarity)[:, None]
        prediction = self.decode_head(self.decode_attention(query, context)) * self.component_scale
        return local, prediction

    def _combine(self, local, prediction, valid, masked):
        if masked.shape != valid.shape or masked.dtype != torch.bool:
            raise ValueError('Invalid hidden mask')
        result = prediction if self.config.full_context_reconstruction else torch.where(masked[..., None], prediction, local)
        return result.masked_fill(~valid[..., None] | ~self.component_active[None], 0)

    def decode(self, latents, valid, polarity, masked):
        local, prediction = self._decode_parts(latents, valid, polarity)
        return self._combine(local, prediction, valid, masked)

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
        if c.identity_binding:
            local = self.input_net[0](clean / self.component_scale) + self.signal_id + self.polarity(polarity)[:, None]
            for layer in list(self.input_net)[1:]:
                local = layer(local)
        else:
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
        local, prediction = self._decode_parts(latents, valid, polarity)
        return dict(latents=latents, pooled=latents.mean(1), context=context, pathways=pathways,
                    reconstruction=self._combine(local, prediction, valid, masked),
                    context_reconstruction=prediction.masked_fill(~valid[..., None] | ~self.component_active[None], 0))
