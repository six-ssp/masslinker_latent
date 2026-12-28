"""Eight ordered soft tokens and the only trainable Qwen projections."""
import math

import torch
from torch import nn
import torch.nn.functional as F

from reports.phase0_baseline_20261226.m6_qwen_kv_v1.src.base import check

CLASSES = (31289, 25869)
SEED = 20261228


class TinyProjector(nn.Module):
    """Shared two-layer MLP. Keep the order and scale of all eight slots explicit."""
    def __init__(self, rms, hidden=4096):
        super().__init__()
        check(math.isfinite(rms) and rms > 0, 'embedding reference')
        self.register_buffer('reference', torch.tensor(rms, dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(128, 112), nn.GELU(), nn.Linear(112, hidden))
        check(sum(p.numel() for p in self.parameters()) < 500_000, 'projector budget')

    def forward(self, slots, absent):
        check(slots.shape[1:] == (8, 128) and absent.dtype == torch.bool
              and absent.shape == (len(slots),), 'misaligned batch')
        h = self.net(slots.detach().float())
        scale = torch.rsqrt(h.square().mean(dim=-1, keepdim=True).clamp_min(1e-12))
        return (self.reference * h * scale).masked_fill(absent[:, None, None], 0.)


@torch.no_grad()
def embedding_rms(w):
    # Accumulate in chunks to avoid materializing a 2.5 GB FP32 matrix.
    squares = torch.stack([part.float().square().sum() for part in w.split(2048)])
    return (squares.double().sum() / w.numel()).sqrt().item()


class Adapter(nn.Module):
    def __init__(self, base, rng):
        super().__init__()
        self.base = base.requires_grad_(False)
        a = torch.empty(8, base.in_features, device='cpu')
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=rng)
        self.a = nn.Parameter(a.to(base.weight.device))
        self.b = nn.Parameter(a.new_zeros(base.out_features, 8).to(base.weight.device))

    def forward(self, x):
        y = F.dropout(x, p=.10, training=self.training)
        low = F.linear(F.linear(y, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + 2. * low

    @torch.no_grad()
    def merge(self):
        weight = self.base.weight
        weight.copy_(torch.addmm(weight.float(), self.b, self.a, alpha=2.))
        return self.base


def install(model):
    layers = model.model.layers
    check(len(layers) == 36 and model.lm_head.in_features == 4096, 'Qwen3-8B')
    model.eval().requires_grad_(False)
    rng = torch.Generator(device='cpu').manual_seed(SEED)
    params, handles = {}, []
    for i in range(len(layers)-8, len(layers)):
        attn = layers[i].self_attn
        for name in ('q_proj', 'v_proj'):
            mod = Adapter(getattr(attn, name), rng)
            setattr(attn, name, mod)
            handles.append((attn, name, mod))
            params[f'{i}.{name}.a'] = mod.a
            params[f'{i}.{name}.b'] = mod.b
    check(sum(p.numel() for p in params.values()) == 851968, 'LoRA count')
    return handles, params


def phase(handles, active):
    for _, _, module in handles:
        module.train(active)
        module.a.requires_grad_(active)
        module.b.requires_grad_(active)


def words(tok):
    prompt = [dict(role='system', content='Return one word only.'),
              dict(role='user', content='MS1. Choose elevated or baseline.')]
    for word, index in zip((' elevated', ' baseline'), CLASSES, strict=True):
        check(tok.encode(word, add_special_tokens=False) == [index], 'binary token')
    return list(tok.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True,
                                        enable_thinking=False))


def binary(model, prefix, tokens):
    ids = tokens.unsqueeze(0).expand(prefix.shape[0], -1)
    txt = model.model.embed_tokens(ids)
    x = torch.cat([prefix.to(txt.dtype), txt], dim=1)
    last = model.model(inputs_embeds=x, use_cache=False, return_dict=True).last_hidden_state[:, -1]
    head = model.lm_head.weight[list(CLASSES)].float()
    # These two logits have exactly the same softmax denominator.
    return last.float(), F.linear(last.float(), head)


def pad(rows, size):
    check(0 < len(rows) <= size, 'empty or oversized batch')
    return list(rows) + [rows[-1]] * (size - len(rows))

