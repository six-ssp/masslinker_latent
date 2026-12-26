"""Frozen SciBERT queries read metabolic latents; signal encoder stays text-free.

This auxiliary head is independent of the pinned production trainer. Call with
masked token IDs only. Cached hidden states must also originate from masked IDs.
The frozen MLM projection remains differentiable with respect to its inputs.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


def mask_tokens(ids, attention, special, mask_id, ratio=.3, generator=None):
    if not 0 < ratio <= 1:
        raise ValueError('Mask ratio must be in (0, 1]')
    eligible = attention.bool() & ~special.bool()
    counts = eligible.sum(-1)
    k = (counts.float()*ratio).round().long().clamp_min(1).minimum(counts)
    noise = torch.rand(ids.shape, device=ids.device, generator=generator).masked_fill(~eligible, 2)
    selected = eligible & (noise.argsort(-1).argsort(-1) < k[:, None])
    return ids.masked_fill(selected, mask_id), ids.masked_fill(~selected, -100)


class SciBertLatentReader(nn.Module):
    def __init__(self, language_model, latent_dim=256, heads=8):
        super().__init__()
        self.language_model = language_model.requires_grad_(False).eval()
        width = language_model.config.hidden_size
        self.query = nn.Linear(width, latent_dim)
        self.latent_norm = nn.LayerNorm(latent_dim)
        self.cross = nn.MultiheadAttention(latent_dim, heads, dropout=0., batch_first=True)
        # Initial behavior exactly matches frozen text-only SciBERT.
        self.output = nn.Linear(latent_dim, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def train(self, mode=True):
        super().train(mode)
        self.language_model.eval()
        return self

    @torch.no_grad()
    def encode_text(self, masked_ids, attention):
        return self.language_model.bert(input_ids=masked_ids, attention_mask=attention,
                                        return_dict=True).last_hidden_state

    def forward(self, latents, labels, *, masked_ids=None, attention=None,
                hidden=None, use_signal=True):
        if hidden is None:
            if masked_ids is None or attention is None:
                raise ValueError('Masked IDs and attention required')
            hidden = self.encode_text(masked_ids, attention)
        hidden = hidden.detach()
        chosen = labels != -100
        if chosen.shape != hidden.shape[:2] or not chosen.any():
            raise ValueError('At least one valid masked target required')
        if latents.ndim != 3 or latents.shape[0] != len(hidden) or not torch.isfinite(latents).all():
            raise ValueError('Finite batch x tokens x dim metabolic latent required')
        if use_signal:
            values = self.latent_norm(latents)
            read = self.cross(self.query(hidden), values, values, need_weights=False)[0]
            hidden = hidden + self.output(read)
        logits = self.language_model.cls(hidden[chosen]).float()
        loss = F.cross_entropy(logits, labels[chosen])
        return dict(loss=loss, correct=(logits.argmax(-1) == labels[chosen]).sum(),
                    tokens=chosen.sum(), logits=logits)


def joint_loss(signal_loss, text_loss, weight=.1):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('Finite nonnegative text weight required')
    return signal_loss + weight*text_loss
