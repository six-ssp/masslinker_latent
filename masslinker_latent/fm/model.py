"""Single-spectrum model. Training metadata never enters the encoder."""
import re
from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3, bias=False)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GELU(),
            nn.Linear(width * 2, width),
        )

    def forward(self, z, keys):
        n, t, d = z.shape
        q, k, v = self.qkv(self.pre(z)).view(
            n, t, 3, self.heads, d // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keys[:, None, None, :])
        z = z + self.out(a.transpose(1, 2).reshape(n, t, d))
        return z + self.ff(z)


class MassLinkerFM(nn.Module):
    """Return [batch, 256, width] in the fixed hsa order, with no target batch fit.

    x contains 8 within-spectrum contrasts and 1 support value. Coverage is
    fraction of fitted members, not a claim about the instrument's scan range.
    Polarity 0 is negative and 1 is positive. Only the 4 QC tokens and
    unmasked, supported pathways can be keys. Missing rows may receive context.
    """

    def __init__(self, hsa: Sequence[str], width: int = 128, layers: int = 4):
        super().__init__()
        if len(hsa) != 256 or len(set(hsa)) != 256 or not all(
            re.fullmatch(r"hsa[0-9]{5}", code) for code in hsa
        ):
            raise ValueError("expected 256 unique ordered hsa IDs")
        if width < 16 or width % 4 or layers < 1:
            raise ValueError("width must be a multiple of four >=16, layers >=1")
        self.hsa = tuple(hsa)
        self.width = width
        self.layers = layers
        # The router depends on the hsa identity only. The effective projection
        # is formed once per forward and shared by all samples in the batch.
        self.router = nn.Parameter(torch.randn(256, 4) * 0.25)
        self.experts = nn.Parameter(torch.randn(4, 8, width) / 4.0)
        self.shared = nn.Linear(8, width, bias=False)
        self.path = nn.Parameter(torch.randn(256, width) * 0.08)
        self.state = nn.Linear(4, width, bias=False)
        self.pole = nn.Embedding(2, width)
        nn.init.normal_(self.pole.weight, std=0.05)
        self.qc = nn.Parameter(torch.randn(4, width) * 0.10)
        self.quality = nn.Linear(4, width)
        self.blocks = nn.ModuleList(Block(width, 4) for _ in range(layers))
        self.norm = nn.LayerNorm(width)

    def get_extra_state(self):
        return self.hsa

    def set_extra_state(self, state):
        if tuple(state) != self.hsa:
            raise ValueError("checkpoint pathway order differs from the input dictionary")

    def encode(self, x, coverage, polarity, mask=None):
        if x.ndim != 3 or x.shape[1:] != (256, 9) or coverage.shape != x.shape[:2]:
            raise ValueError("expected [N,256,9] and [N,256]")
        if polarity.shape != (len(x),) or polarity.dtype != torch.long:
            raise ValueError("expected one long polarity ID per spectrum")
        if mask is None:
            mask = torch.zeros_like(coverage, dtype=torch.bool)
        if mask.shape != coverage.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean [N,256]")
        s = x[..., 8].masked_fill(mask, 0)
        observed = s > 0
        value = x[..., :8].masked_fill(~observed[..., None], 0)
        state = torch.stack((s, coverage.masked_fill(mask, 0), observed, mask), dim=-1)
        weights = (self.router.softmax(-1) @ self.experts.flatten(1)).view(256, 8, -1)
        signal = self.shared(value) + torch.einsum("bpi,pid->bpd", value, weights)
        tokens = self.path + self.state(state) + signal
        qc = self.qc + self.quality(state.mean(dim=1))[:, None]
        z = torch.cat([tokens, qc], dim=1) + self.pole(polarity)[:, None]
        keys = F.pad(observed, (0, 4), value=True)
        for block in self.blocks:
            z = block(z, keys)
        z = self.norm(z)
        return z[:, :256], z[:, 256:]

    def forward(self, x, coverage, polarity, mask=None):
        return self.encode(x, coverage, polarity, mask)[0]

    def memory(self, x, coverage, polarity):
        """Interface for a future reader. Keep the observed flag alongside K/V."""
        return self(x, coverage, polarity), x[..., 8] > 0


class Pretraining(nn.Module):
    """Auxiliary heads are dropped when exporting the encoder."""
    def __init__(self, hsa: Sequence[str], width: int = 128, layers: int = 4):
        super().__init__()
        self.encoder = MassLinkerFM(hsa, width, layers)
        self.deviation = nn.Linear(width, 8)
        self.project = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 64))
        self.heads = nn.ModuleDict({
            k: nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, 1))
            for k in ("age", "sex", "gender")
        })

    def forward(self, x, coverage, polarity, mask):
        h, qc = self.encoder.encode(x, coverage, polarity, mask)
        attrs = torch.cat([head(qc[:, i]) for i, head in enumerate(self.heads.values())], -1)
        return self.deviation(h), self.project(qc[:, 3]), attrs
