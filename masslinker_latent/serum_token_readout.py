"""Learned token pooling and nonlinear cancer readout for frozen single-serum Transformer tokens."""
import torch
from torch import nn
from torch.nn import functional as F


class SerumTokenReadout(nn.Module):
    def __init__(self, tokens=32, width=256, inner=32, queries=4):
        super().__init__()
        self.register_buffer("center", torch.zeros(tokens, width))
        self.register_buffer("scale", torch.ones(tokens, width))
        self.register_buffer("offset", torch.zeros(()))
        self.register_buffer("spread", torch.ones(()))
        self.value = nn.Linear(width, inner)
        self.key = nn.Sequential(nn.Linear(width, inner), nn.Tanh(), nn.Linear(inner, queries, bias=False))
        self.position_bias = nn.Parameter(torch.zeros(tokens, queries))
        self.mix = nn.Sequential(nn.Linear(inner * queries, inner), nn.GELU(), nn.Dropout(.25))
        self.global_skip = nn.Linear(width, inner)
        self.decision = nn.Sequential(nn.LayerNorm(inner), nn.Linear(inner, 16), nn.GELU(),
                                      nn.Dropout(.20), nn.Linear(16, 1))

    @torch.no_grad()
    def fit_normalizer(self, source):
        self.center.copy_(source.mean(0))
        std = source.std(0, unbiased=False)
        self.scale.copy_(std.clamp_min(max(.1 * std.median().item(), 1e-5)))

    def forward(self, raw_tokens):
        x = ((raw_tokens - self.center) / self.scale).clamp(-6, 6)
        if self.training:
            # Matching channels across tokens receive the same mild perturbation.
            x = x + .08 * torch.randn_like(x[:, :1])
        logits = self.key(x) + self.position_bias
        if self.training:
            mask = torch.rand(x.shape[:2], device=x.device) < .18
            # Retain an anchor if every token happened to be dropped.
            mask[:, 0] &= ~mask.all(dim=1)
            logits = logits.masked_fill(mask.unsqueeze(-1), -1e4)
        keys = logits.softmax(dim=1)
        pooled = keys.transpose(1, 2) @ F.gelu(self.value(x))
        hidden = self.mix(pooled.flatten(1)) + self.global_skip(x.mean(1))
        return self.decision(hidden).squeeze(-1)

    @torch.no_grad()
    def fit_margin(self, source, y):
        self.eval()
        logits = self(source)
        a, b = (logits[y == k].quantile(.5) for k in (0, 1))
        self.offset.copy_((a + b) / 2)
        self.spread.copy_(torch.maximum(logits.std(unbiased=False), (a-b).abs()/2).clamp_min(1e-5))

    @torch.inference_mode()
    def score(self, tokens):
        self.eval()
        return (self(tokens) - self.offset) / self.spread


def fit_readout(source, targets, predict, epochs, seed=42):
    """Fit one seed, return source-calibrated scores at requested optimization epochs."""
    if (source.ndim != 3 or source.shape[1:] != (32, 256) or predict.shape[1:] != source.shape[1:]
            or set(targets.tolist()) != {0,1} or len(source) != len(targets)):
        raise ValueError("Invalid source tokens or labels")
    torch.manual_seed(seed)
    model = SerumTokenReadout()
    model.fit_normalizer(source)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.05)
    classes = [(targets == k).nonzero().flatten() for k in (0, 1)]
    per_class = min(24, max(4, (len(targets)+1)//2))
    batches = (len(targets) + 2*per_class - 1) // (2*per_class)
    scores, history = {}, []
    for epoch in range(1, max(epochs)+1):
        model.train()
        total = 0.
        for _ in range(batches):
            ids = torch.cat([group[torch.randint(len(group), (per_class,))] for group in classes])
            logits = model(source[ids])
            expected = .04 + .92 * targets[ids].float()
            classification = F.binary_cross_entropy_with_logits(logits, expected)
            normal, case = logits[:per_class], logits[per_class:]
            rank = F.softplus(normal[:,None] - case[None,:]).mean()
            loss = classification + .35 * rank
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
            total += loss.item()
        history.append(total/batches)
        if epoch in epochs:
            model.fit_margin(source, targets)
            scores[epoch] = model.score(predict).numpy().copy()
    return model, scores, history
