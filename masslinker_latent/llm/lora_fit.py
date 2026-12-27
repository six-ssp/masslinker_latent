"""One fresh, single-device Qwen3 LoRA per held-out task.

The caller supplies real source-fold token pairs and optional synthetic pairs. Prompt tokens
condition the decoder but never enter the cross-entropy targets. No tokenizer,
model download, outcome, generation or evaluation is needed here.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import torch
from torch import nn
import torch.nn.functional as F


RANK, ALPHA, LAST = 16, 32, 12
MICRO, ACCUM, CHUNK = 4, 2, 256
PEAK_LR, SEED, SAVE_EVERY = 3e-4, 20261227, 8


class _Residual(nn.Module):
    def __init__(self, base, rng):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError("a fresh unquantized projection is required")
        self.base = base
        # Initialize on CPU with a private generator, keeping FP32 master weights.
        a = torch.empty(RANK, base.in_features, dtype=torch.float32, device="cpu")
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=rng)
        self.a = nn.Parameter(a.to(base.weight.device))
        self.b = nn.Parameter(a.new_zeros((base.out_features, RANK)).to(base.weight.device))

    def forward(self, x):
        low = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return self.base(x) + (ALPHA / RANK) * low

    @torch.no_grad()
    def merge(self):
        w = self.base.weight
        w.copy_(torch.addmm(w.float(), self.b, self.a, alpha=ALPHA / RANK))
        return self.base


def _install(model, seed):
    layers = model.model.layers
    if len(layers) < LAST or getattr(model, "_m4_adapted", False):
        raise ValueError("load a clean base before each fold")
    if len({p.device for p in model.parameters()}) != 1:
        raise ValueError("expected a single device")
    model.requires_grad_(False).eval()  # no dropout, including on resumed runs
    model._m4_adapted = True
    rng = torch.Generator(device="cpu").manual_seed(seed)
    adapters, params = [], {}
    for i in range(len(layers) - LAST, len(layers)):
        attn = layers[i].self_attn
        for name in ("q_proj", "v_proj"):
            mod = _Residual(getattr(attn, name), rng)
            setattr(attn, name, mod)
            adapters.append((attn, name, mod))
            params[f"{i}.{name}.a"] = mod.a
            params[f"{i}.{name}.b"] = mod.b
    return adapters, params


def _batch(pairs, device):
    # Causal self-attention: right padding cannot affect earlier tokens. No
    # padding query goes to the LM head. This keeps the fast SDPA causal path.
    width = max(len(p) + len(c) for p, c in pairs)
    ids, positions, labels = [], [], []
    for i, (p, c) in enumerate(pairs):
        ids.append(p + c + [0] * (width - len(p) - len(c)))
        start = i * width + len(p) - 1
        positions.extend(range(start, start + len(c)))
        labels.extend(c)
    return tuple(torch.tensor(x, dtype=torch.long, device=device) for x in (ids, positions, labels))


def _backward(model, pairs, denominator, device):
    ids, indices, target = _batch(pairs, device)
    hidden = model.model(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state
    selected = hidden.flatten(0, 1).index_select(0, indices)
    # Backpropagate vocabulary chunks independently into the *selected* hidden
    # states, then propagate their combined gradient through the decoder once.
    leaf = selected.detach().requires_grad_()
    total = leaf.new_zeros((), dtype=torch.float32)
    for start in range(0, len(target), CHUNK):
        sl = slice(start, start + CHUNK)
        loss = F.cross_entropy(model.lm_head(leaf[sl]).float(), target[sl], reduction="sum")
        total += loss.detach()
        (loss / denominator).backward()
    selected.backward(leaf.grad)
    return total


def _rate(step, steps):
    warm = max(1, math.ceil(steps * .08))
    if step <= warm:
        return PEAK_LR * step / warm
    angle = math.pi * (step - warm) / (steps - warm)
    return PEAK_LR * (.55 + .45 * math.cos(angle))


def _save(path, state):
    # Atomic replacement protects the previous optimizer step after interruption.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _signature(model, examples, fold):
    if type(fold) is not int or not examples:
        raise ValueError("missing fold or source examples")
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps([fold, str(model.lm_head.weight.dtype), len(model.model.layers),
                              model.lm_head.in_features, model.lm_head.out_features]).encode())
    for p, c in examples:
        for seq in (p, c):
            if (not isinstance(seq, list) or not seq or
                    any(type(t) is not int or t < 0 or t >= model.lm_head.out_features for t in seq)):
                raise ValueError("invalid token sequence")
        digest.update(json.dumps([p, c], separators=(",", ":")).encode())
    return digest.hexdigest()


@torch.enable_grad()
def fit(model, examples, fold, out, log, *, epochs=1):
    """Fit with a deterministic shuffle per epoch, then return the frozen, merged model.

    Supply a fresh pinned base and a distinct local directory per fold.
    Checkpoint data stay private. The caller must check the base digest and the
    source-only split before invoking this function, including when resuming.
    """
    if torch.is_inference_mode_enabled():
        raise ValueError("fit requires a model loaded outside inference_mode")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("expected a positive epoch count")
    fingerprint = _signature(model, examples, fold)
    fingerprint = hashlib.sha256(f"{fingerprint}:{epochs}".encode()).hexdigest()
    path = Path(out) / "lora_resume.pt"
    width = MICRO * ACCUM
    per_epoch = math.ceil(len(examples) / width)
    steps = epochs * per_epoch
    seed = SEED + fold
    rng = random.Random(seed)
    groups = []
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        groups.extend(order[i:i+width] for i in range(0, len(order), width))
    device = model.lm_head.weight.device
    adapters, params = _install(model, seed)
    optimizer = torch.optim.AdamW(params.values(), lr=PEAK_LR, weight_decay=.01, foreach=False)
    start, tokens, loss_sum = 0, 0, 0.
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["signature"] != fingerprint or set(state["params"]) != set(params)
                or not 0 <= state["step"] <= steps):
            raise ValueError("checkpoint belongs to a different fit")
        with torch.no_grad():
            for key, param in params.items():
                param.copy_(state["params"][key])
        optimizer.load_state_dict(state["optimizer"])
        start, tokens, loss_sum = state["step"], state["tokens"], state["loss_sum"]
        del state
    log("lora_start", fold=fold, examples=len(examples), steps=steps, resume_step=start,
        params=sum(p.numel() for p in params.values()), seed=seed, rank=RANK, alpha=ALPHA,
        layers=LAST, microbatch=MICRO, accumulation=ACCUM, peak_lr=PEAK_LR)
    for step in range(start + 1, steps + 1):
        group = [examples[i] for i in groups[step - 1]]
        denominator = sum(len(c) for _, c in group)
        rate = _rate(step, steps)
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        loss = torch.zeros((), device=device)
        for j in range(0, len(group), MICRO):
            loss += _backward(model, group[j:j+MICRO], denominator, device)
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 1., error_if_nonfinite=True)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite SFT loss")
        optimizer.step()
        tokens += denominator
        loss_sum += value
        if step % SAVE_EVERY == 0 or step % per_epoch == 0:
            _save(path, dict(signature=fingerprint, params={k: p.detach().cpu() for k, p in params.items()},
                             optimizer=optimizer.state_dict(), tokens=tokens, loss_sum=loss_sum, step=step))
        log("lora_step", fold=fold, step=step, steps=steps, epoch=math.ceil(step / per_epoch),
            lr=rate, grad_norm=norm.item(),
            completion_tokens=denominator, loss=value / denominator)
    optimizer.zero_grad(set_to_none=True)
    for attn, name, mod in adapters:
        setattr(attn, name, mod.merge())
    log("lora_merged", fold=fold, steps=steps, completion_tokens=tokens, mean_nll=loss_sum/tokens)
    return model.requires_grad_(False).eval()
