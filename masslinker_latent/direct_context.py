"""A linear compact representation of schema-ordered local window features.

The learned 256 coordinates are evaluated separately from the retained local
coordinates. Packed tokens provide format compatibility, not biological pathways.
"""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class DirectContextConfig:
    components: int = 4
    dim: int = 64
    context_tokens: int = 4
    latent_tokens: int = 32
    latent_width: int = 256

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in asdict(self).values()):
            raise ValueError('Positive integer dimensions required')


class DirectContextEncoder(nn.Module):
    def __init__(self, schema, config=None, component_active=None, component_scale=None):
        super().__init__()
        self.config = config or DirectContextConfig()
        c = self.config
        self.schema_id = schema['schema_id']
        self.n_signals = len(schema['groups'])
        if self.n_signals < 1:
            raise ValueError('Nonempty signal schema required')
        self.local_width = self.n_signals*c.components
        self.context_width = c.context_tokens*c.dim
        if self.local_width+self.context_width > c.latent_tokens*c.latent_width:
            raise ValueError('Local and compact coordinates exceed packed latent budget')
        shape = (self.n_signals,c.components)
        active = torch.ones(shape,dtype=torch.bool) if component_active is None else torch.as_tensor(component_active,dtype=torch.bool).clone()
        scale = torch.ones(shape) if component_scale is None else torch.as_tensor(component_scale,dtype=torch.float32).clone()
        if active.shape != shape or scale.shape != shape or not active.any() or not torch.isfinite(scale).all() or (scale < 1).any():
            raise ValueError('Matching active components and finite scales >= 1 required')
        self.register_buffer('component_active',active)
        self.register_buffer('component_scale',scale)
        self.encode_projection = nn.Linear(self.local_width,self.context_width)
        self.decode_head = nn.Linear(self.context_width,self.local_width)

    def architecture(self):
        return asdict(self.config)

    def decode(self,latents,valid,polarity,masked):
        c = self.config
        if latents.shape != (len(valid),c.latent_tokens,c.latent_width):
            raise ValueError('Invalid exported latent shape')
        if valid.shape != (len(latents),self.n_signals) or valid.dtype != torch.bool:
            raise ValueError('Invalid observation mask')
        if masked.shape != valid.shape or masked.dtype != torch.bool or polarity.shape != (len(valid),):
            raise ValueError('Invalid hidden mask or polarity')
        compact = latents.flatten(1)[:,self.local_width:self.local_width+self.context_width]
        prediction = self.decode_head(compact).reshape(len(valid),self.n_signals,c.components)*self.component_scale
        return prediction.masked_fill(~valid[...,None] | ~self.component_active[None],0)

    def forward(self,x,valid,polarity,masked=None):
        c = self.config
        if x.ndim != 3 or x.shape[1:] != (self.n_signals,c.components):
            raise ValueError('Expected schema-ordered local window components')
        if valid.shape != x.shape[:2] or valid.dtype != torch.bool or polarity.shape != (len(x),):
            raise ValueError('Invalid observation mask or polarity shape')
        masked = torch.zeros_like(valid) if masked is None else masked
        if masked.shape != valid.shape or masked.dtype != torch.bool:
            raise ValueError('Invalid hidden-window mask')
        observed = valid & ~masked
        clean = x.masked_fill(~observed[...,None] | ~self.component_active[None],0)
        compact = self.encode_projection((clean/self.component_scale).flatten(1))
        context = compact.reshape(len(x),c.context_tokens,c.dim)
        flat = torch.cat([clean.flatten(1),compact],dim=1)
        latents = F.pad(flat,(0,c.latent_tokens*c.latent_width-flat.shape[1])).reshape(len(x),c.latent_tokens,c.latent_width)
        prediction = self.decode(latents,valid,polarity,masked)
        return dict(latents=latents,pooled=latents.mean(1),context=context,
                    reconstruction=prediction,context_reconstruction=prediction)
