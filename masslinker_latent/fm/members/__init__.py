"""A fixed, reversible layout of window channels within 256 named pathways."""
import hashlib
import re
from typing import Sequence

import torch
from torch import nn


class PathwayMembers(nn.Module):
    """Scatter windows to their pathways without amplifying shared measurements.

    The returned values retain all member positions. This is an input layout,
    not a trained encoder. A True flag means usable evidence under the caller's
    declared observation rule. Unobserved values never become supervised zeros.
    """

    def __init__(self, hsa: Sequence[str], membership: torch.Tensor):
        super().__init__()
        self.hsa = tuple(hsa)
        if (len(self.hsa) != 256 or len(set(self.hsa)) != 256
                or not all(isinstance(k, str) and re.fullmatch(r"hsa[0-9]{5}", k) for k in self.hsa)):
            raise ValueError("expected 256 distinct hsa identifiers in schema order")
        if (membership.dtype != torch.bool or membership.ndim != 2
                or membership.shape[0] != 256 or membership.shape[1] == 0):
            raise ValueError("expected a boolean [256, windows] incidence matrix")
        if not membership.any(0).all() or not membership.any(1).all():
            raise ValueError("every pathway and window must have at least one edge")
        membership = membership.detach().cpu()
        self.dictionary_digest = hashlib.sha256(membership.contiguous().numpy().tobytes()).hexdigest()
        degree = membership.sum(0)
        self.n_windows = len(degree)
        self.slots = int(membership.sum(1).max())
        path, window = membership.nonzero(as_tuple=True)
        rank = membership.long().cumsum(1)[path, window] - 1
        pos = path * self.slots + rank
        self.register_buffer("positions", pos, persistent=False)
        self.register_buffer("windows", window, persistent=False)
        self.register_buffer("degree", degree, persistent=False)
        self.register_buffer("paths", path, persistent=False)

    def get_extra_state(self):
        return self.hsa, self.dictionary_digest

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("checkpoint membership or row order does not match")

    def visible(self, supported, hidden):
        """Remove a masked member everywhere, including in unmasked aliases."""
        if (supported.dtype != torch.bool or supported.ndim != 2
                or supported.shape[1] != self.n_windows):
            raise ValueError("expected boolean [batch, windows] support")
        if hidden is None:
            return supported
        if hidden.dtype != torch.bool or hidden.shape != (len(supported), 256):
            raise ValueError("expected boolean [batch, 256] pathway mask")
        counts = self.degree.new_zeros(supported.shape)
        counts.index_add_(1, self.windows, hidden[:, self.paths].long())
        return supported & (counts == 0)

    def forward(self, values, supported, hidden=None):
        """Return [batch,256,slots,channels] plus the separate member mask.

        Scaling by 1/sqrt(degree) preserves inner products of the observed
        window vectors. Index ordering is by window id inside each pathway.
        """
        keep = self.visible(supported, hidden)
        if (not values.is_floating_point() or values.ndim != 3
                or values.shape[:2] != keep.shape or not values.shape[2]):
            raise ValueError("expected floating point [batch, windows, channels]")
        x = values.masked_fill(~keep.unsqueeze(-1), 0)
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite supported measurement")
        n, _, width = x.shape
        shape = (n, 256 * self.slots)
        out = x.new_zeros((*shape, width))
        flags = keep.new_zeros(shape)
        weight = self.degree.to(dtype=x.dtype).rsqrt()
        edges = (x * weight[None, :, None]).index_select(1, self.windows)
        out.index_copy_(1, self.positions, edges)
        flags.index_copy_(1, self.positions, keep.index_select(1, self.windows))
        return out.reshape(n, 256, self.slots, width), flags.reshape(n, 256, self.slots)

    def adjoint(self, features):
        """Transpose the scatter. On an unmodified output recover the kept values."""
        if (features.ndim != 4 or features.shape[1:3] != (256, self.slots)
                or not features.is_floating_point()):
            raise ValueError("wrong pathway layout")
        edges = features.flatten(1, 2).index_select(1, self.positions)
        signal = features.new_zeros((len(features), self.n_windows, features.shape[-1]))
        signal.index_add_(1, self.windows, edges)
        return signal * self.degree.to(dtype=signal.dtype).rsqrt()[None, :, None]
