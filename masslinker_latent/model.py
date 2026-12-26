from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    dim: int = 256
    heads: int = 8
    latent_tokens: int = 32
    pathway_layers: int = 2
    latent_layers: int = 2
    dropout: float = 0.1

    def __post_init__(self):
        if self.dim < 1 or self.heads < 1 or self.dim % self.heads:
            raise ValueError("dim must be positive and divisible by heads")
        if self.latent_tokens < 1 or min(self.pathway_layers, self.latent_layers) < 0:
            raise ValueError("Invalid token/layer count")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class CrossBlock(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qnorm, self.knorm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.q, self.k, self.v, self.out = [nn.Linear(dim, dim) for _ in range(4)]
        self.ffnorm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4*dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, query, memory, allowed=None):
        b, n, d = query.shape
        key = self.knorm(memory)
        q = self.q(self.qnorm(query)).view(b, n, self.heads, d//self.heads).transpose(1, 2)
        k = self.k(key).view(b, -1, self.heads, d//self.heads).transpose(1, 2)
        v = self.v(key).view(b, -1, self.heads, d//self.heads).transpose(1, 2)
        # SDPA bool mask: True means this key MAY participate (opposite to key_padding_mask).
        mask = allowed[:, None, None, :] if allowed is not None else None
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                             dropout_p=self.dropout if self.training else 0.0)
        out = attn.transpose(1, 2).reshape(b, n, d)
        query = query + self.drop(self.out(out))
        return query + self.drop(self.ff(self.ffnorm(query)))


class PathwayLatentModel(nn.Module):
    """Signals -> pathway-local attention -> global latent bottleneck.

    Reconstruction sees ONLY latent tokens and signal identities, never unmasked
    token values via a decoder skip connection. Equal-window aliases have already
    been collapsed by preparation, so a mask cannot be bypassed by another pathway.
    """
    def __init__(self, schema, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.schema_id = schema["schema_id"]
        self.n_signals = len(schema["groups"])
        self.feature_dim = 3*schema["n_components"]
        p, d = len(schema["pathways"]), c.dim
        max_members = max(map(len, schema["pathway_groups"]))
        indices = torch.zeros(p, max_members, dtype=torch.long)
        present = torch.zeros(p, max_members, dtype=torch.bool)
        for i, members in enumerate(schema["pathway_groups"]):
            indices[i, :len(members)] = torch.tensor(members)
            present[i, :len(members)] = True
        self.register_buffer("pathway_indices", indices)
        self.register_buffer("pathway_present", present)
        self.signal_id = nn.Parameter(torch.randn(self.n_signals, d)*.02)
        self.pathway_query = nn.Parameter(torch.randn(p, d)*.02)
        self.latent_query = nn.Parameter(torch.randn(c.latent_tokens, d)*.02)
        self.null_token = nn.Parameter(torch.randn(1, d)*.02)
        self.mask_token = nn.Parameter(torch.randn(1, d)*.02)
        self.polarity = nn.Embedding(2, d)
        self.input_net = nn.Sequential(nn.Linear(self.feature_dim, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.local = CrossBlock(d, c.heads, c.dropout)
        self.pathway_blocks = nn.ModuleList([CrossBlock(d, c.heads, c.dropout) for _ in range(c.pathway_layers)])
        self.latent_cross = CrossBlock(d, c.heads, c.dropout)
        self.latent_blocks = nn.ModuleList([CrossBlock(d, c.heads, c.dropout) for _ in range(c.latent_layers)])
        self.norm = nn.LayerNorm(d)
        self.reconstruction_cross = CrossBlock(d, c.heads, c.dropout)
        self.reconstruction_head = nn.Linear(d, self.feature_dim)

    def encode_pathways(self, x, valid, polarity, masked=None):
        if x.ndim != 3 or x.shape[1:] != (self.n_signals, self.feature_dim):
            raise ValueError(f"Expected [B,{self.n_signals},{self.feature_dim}], got {tuple(x.shape)}")
        b, _, d = x.shape[0], self.n_signals, self.config.dim
        if masked is None:
            masked = torch.zeros_like(valid)
        # Remove hidden values before any operation, including feature normalization.
        hidden = masked | ~valid
        h = self.input_net(x.masked_fill(hidden[..., None], 0))
        h = torch.where(hidden[..., None], self.mask_token, h)
        h = h + self.signal_id + self.polarity(polarity)[:, None, :]
        local = h[:, self.pathway_indices]  # B,P,L,D; no 5194x5194 attention
        allow = valid[:, self.pathway_indices] & self.pathway_present[None]
        p, length = self.pathway_indices.shape
        local = local.reshape(b*p, length, d)
        allow = allow.reshape(b*p, length)
        null = self.null_token.expand(b*p, 1, d)
        local = torch.cat([local, null], dim=1)
        allow = torch.cat([allow, ~allow.any(-1, keepdim=True)], dim=1)
        query = self.pathway_query[None].expand(b, -1, -1).reshape(b*p, 1, d)
        hpath = self.local(query, local, allow).reshape(b, p, d)
        for layer in self.pathway_blocks:
            hpath = layer(hpath, hpath)
        return hpath

    def encode_pathway_latents(self, hpath):
        b = hpath.shape[0]
        z = self.latent_query[None].expand(b, -1, -1)
        z = self.latent_cross(z, hpath)
        for layer in self.latent_blocks:
            z = layer(z, z)
        return self.norm(z)

    def encode(self, x, valid, polarity, masked=None):
        return self.encode_pathway_latents(self.encode_pathways(x, valid, polarity, masked))

    def forward(self, x, valid, polarity, masked=None, reconstruct=True):
        z = self.encode(x, valid, polarity, masked)
        result = {"latents": z, "pooled": z.mean(dim=1)}
        if reconstruct:
            query = self.signal_id[None].expand(x.shape[0], -1, -1)
            result["reconstruction"] = self.reconstruction_head(self.reconstruction_cross(query, z))
        return result

    def architecture(self):
        return asdict(self.config)


def sample_mask(valid, ratio, generator=None):
    if not 0 < ratio < 1:
        raise ValueError("mask_ratio must be between 0 and 1")
    n = valid.sum(-1)
    if (n < 2).any():
        raise ValueError("Masked pretraining needs >=2 observed signals per sample")
    k = (n.float()*ratio).round().long().clamp(min=1)
    k = torch.minimum(k, n-1)
    noise = torch.rand(valid.shape, device=valid.device, generator=generator).masked_fill(~valid, 2)
    rank = noise.argsort(dim=-1).argsort(dim=-1)
    return (rank < k[:, None]) & valid


def masked_loss(pred, target, mask):
    selected_pred, selected_target = pred[mask].float(), target[mask].float()
    if not selected_target.numel():
        raise ValueError("No masked targets")
    loss = F.smooth_l1_loss(selected_pred, selected_target)
    with torch.no_grad():
        mse = F.mse_loss(selected_pred, selected_target)
        mean_baseline = selected_target.square().mean()
    return loss, mse, mean_baseline, selected_target.numel()
