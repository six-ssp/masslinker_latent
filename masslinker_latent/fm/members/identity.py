"""An identity-initialized residual on the explicit 256 physical pathway rows."""

import torch
from torch import nn


class IdentityFM(nn.Module):
    """Refine one spectrum's [256, 2] physical input without filling absent rows.

    The input row order must match the fixed pathway dictionary used throughout
    training and inference. Pass explicit, Boolean support for local contrasts.
    Two measured contrasts can both be zero, so magnitude cannot define support.
    """

    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(()))
        self.project = nn.Linear(2, 32, bias=False)
        self.position = nn.Parameter(torch.empty(256, 32))
        nn.init.normal_(self.position, std=.05)
        self.block = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=128, dropout=0.,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.output = nn.Linear(32, 2)

    def forward(self, x, support, *, return_delta=False):
        """Return x + gamma * f(x), optionally with the actual additive delta.

        f is bounded coordinatewise by tanh. Only gamma starts at zero, so
        its gradient can be nonzero on the very first optimization step.
        """
        if (not isinstance(x, torch.Tensor) or not isinstance(support, torch.Tensor)
                or x.ndim != 3 or x.shape[1:] != (256, 2) or not x.is_floating_point()
                or support.dtype != torch.bool or support.shape != x.shape[:2]
                or x.device != support.device or x.device != self.gamma.device):
            raise ValueError("expected floating [B,256,2] and Boolean [B,256] on the model device")
        if not (torch.isfinite(x) & (support[..., None] | (x == 0))).all():
            raise ValueError("expected finite inputs and exact zeros for unsupported pathways")
        if not len(x):
            return (x, torch.zeros_like(x)) if return_delta else x

        missing = ~support
        clean = x.masked_fill(missing[..., None], 0.)
        h = self.project(clean.to(self.position.dtype)) + self.position
        h = h.masked_fill(missing[..., None], 0.)
        # Give empty spectra one finite key. All their output rows remain
        # masked, so this key contributes neither evidence nor a gradient.
        padding = missing.clone()
        padding[:, 0] &= support.any(dim=1)
        h = self.block(h, src_key_padding_mask=padding)
        residual = self.output(h).tanh().masked_fill(missing[..., None], 0.)
        delta = (self.gamma * residual).to(x.dtype)
        y = clean + delta
        return (y, delta) if return_delta else y
