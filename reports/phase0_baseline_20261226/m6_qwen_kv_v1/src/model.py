"""Trainable double cross-attention and last-12-layer LoRA. No T2 forward pass."""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from masslinker_latent.llm import lora_fit
from .base import check


class Zone(nn.Module):
    """Slots only attend to their own ordered 256-token input region."""
    def __init__(self, dim):
        super().__init__()
        self.pos = nn.Parameter(.03 * torch.randn(1, 256, dim))
        self.queries = nn.Parameter(.03 * torch.randn(1, 16, dim))
        self.qnorm = nn.LayerNorm(dim)
        self.knorm = nn.LayerNorm(dim)
        self.resample = nn.MultiheadAttention(dim, num_heads=4, batch_first=True)

    def forward(self, x):
        kv = self.knorm(x + self.pos)
        q = self.qnorm(self.queries).expand(len(x), -1, -1)
        cross, _ = self.resample(q, kv, kv, need_weights=False)
        return cross + self.queries


class MetabolicKVProjector(nn.Module):
    """32 ordered embeddings, consumed before text by all Qwen layers."""
    def __init__(self, hidden=4096):
        super().__init__()
        self.pathways, self.bands = Zone(128), Zone(128)
        self.norm = nn.LayerNorm(128)
        self.residual = nn.Linear(128, hidden, bias=False)
        self.mlp = nn.Sequential(nn.Linear(128,256), nn.GELU(), nn.Linear(256,hidden))
        self.alpha = nn.Parameter(torch.full((hidden,), .1))
        # Match the scale of language embeddings without mixing the two zones.
        self.scale = .025

    def forward(self, z, empty=None):
        check(z.ndim == 3 and z.shape[1:] == (512,128), 'ordered token shape')
        a, b = z.detach().float().split(256, dim=1)
        x = self.norm(torch.cat([self.pathways(a), self.bands(b)], dim=1))
        prefix = self.scale * (self.residual(x) + self.alpha * self.mlp(x))
        if empty is not None:
            check(empty.shape == (len(z),) and empty.dtype == torch.bool, 'empty mask')
            prefix = prefix.masked_fill(empty[:,None,None], 0.)
        return prefix


class DropLoRA(lora_fit._Residual):
    def forward(self, x):
        y = F.dropout(x, p=.05, training=self.training)
        low = F.linear(F.linear(y, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + 2. * low


def install(model, seed):
    model.requires_grad_(False).eval()
    rng = torch.Generator(device='cpu').manual_seed(seed)
    layers = model.model.layers
    check(len(layers) == 36 and model.lm_head.in_features == 4096, 'Qwen3-8B required')
    params, handles = {}, []
    for i in range(24,36):
        attn = layers[i].self_attn
        for name in ('q_proj','v_proj'):
            mod = DropLoRA(getattr(attn,name), rng).train()
            setattr(attn,name,mod)
            handles.append((attn,name,mod))
            params[f'{i}.{name}.a'] = mod.a
            params[f'{i}.{name}.b'] = mod.b
    check(sum(w.numel() for w in params.values()) == 2555904, 'LoRA rank mismatch')
    return handles, params


def toggle_checkpoint(model, active):
    for layer in model.model.layers[:24]:
        if active:
            original = layer.forward
            layer._m6_forward = original
            layer.forward = lambda *args, _call=original, **kw: checkpoint(
                _call, *args, use_reentrant=False, preserve_rng_state=False, **kw)
        elif hasattr(layer,'_m6_forward'):
            layer.forward = layer._m6_forward
            del layer._m6_forward


class FreshBase:
    """Return the exact original q/v weights before the next fold."""
    def __init__(self, model):
        self.model = model.requires_grad_(False).eval()
        self.clean = [(layer.self_attn, key, getattr(layer.self_attn,key),
                       getattr(layer.self_attn,key).weight.detach().cpu().clone())
                      for layer in model.model.layers[24:] for key in ('q_proj','v_proj')]

    @torch.no_grad()
    def restore(self):
        toggle_checkpoint(self.model, False)
        for attn,key,base,w in self.clean:
            setattr(attn,key,base)
            base.weight.copy_(w)
            check(torch.equal(base.weight.cpu(),w), 'reset')
        self.model._m4_adapted = False
        return self.model.requires_grad_(False).eval()


def completion_loss(model, prefix, examples, first_weight, denominator):
    """Only answer positions. Chunk the 151936-way vocabulary projection."""
    pairs = [(p,c) for _,p,c in examples]
    ids, _, target = lora_fit._batch(pairs, prefix.device)
    embedded = model.model.embed_tokens(ids)
    x = torch.cat([prefix.to(embedded.dtype),embedded], dim=1)
    h = model.model(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state
    parts, weights = [], []
    for i,(p,c) in enumerate(pairs):
        start = prefix.shape[1] + len(p) - 1
        parts.append(h[i,start:start+len(c)])
        weights.extend([first_weight]+[1.]*(len(c)-1))
    selected = torch.cat(parts)
    weights = torch.tensor(weights, device=x.device)
    leaf = selected.detach().requires_grad_()
    total = torch.zeros((),device=x.device)
    for start in range(0,len(target),256):
        s = slice(start,start+256)
        losses = F.cross_entropy(model.lm_head(leaf[s]).float(),target[s],reduction='none')
        value = (losses*weights[s]).sum()
        total += value.detach()
        (value / denominator).backward()
    selected.backward(leaf.grad)
    return total
