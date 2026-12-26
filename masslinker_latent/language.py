"""Explicitly paired metadata, train-only vocabulary, and masked language queries.

No pretrained language model or external tokenizer is downloaded. Labels and IDs
are never rendered automatically. Field/value review remains the caller's job.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .model import CrossBlock, PathwayLatentModel
from .schema import fingerprint, read_csv


PAD, UNK, MASK, CLS = 0, 1, 2, 3
SPECIALS = ["[PAD]", "[UNK]", "[MASK]", "[CLS]"]
TOKEN_PATTERN = r"[\u3400-\u9fff]|[a-zA-Z]+(?:[-'][a-zA-Z]+)*|\d+(?:\.\d+)?|[^\w\s]"
FORBIDDEN_FIELD = re.compile(
    r"label|diagnos|disease|cancer|case|control|outcome|phenotype|status|group|"
    r"patient|subject|sample.?id|study|batch|file|path|病例|对照|诊断|疾病|分组|编号", re.I)


def tokenize(text):
    return re.findall(TOKEN_PATTERN, text.lower())


class Vocabulary:
    def __init__(self, tokens):
        if tokens[:4] != SPECIALS or len(set(tokens)) != len(tokens):
            raise ValueError("Invalid vocabulary")
        self.tokens = list(tokens)
        self.ids = {t: i for i, t in enumerate(tokens)}

    @classmethod
    def fit(cls, texts, max_vocab=8192, min_frequency=1):
        if max_vocab < 5 or min_frequency < 1:
            raise ValueError("Invalid vocabulary limits")
        counts = Counter(t for text in texts for t in tokenize(text))
        words = sorted((t for t, n in counts.items() if n >= min_frequency),
                       key=lambda t: (-counts[t], t))[:max_vocab-4]
        if not words:
            raise ValueError("No training text vocabulary")
        return cls(SPECIALS + words)

    def encode(self, text, max_length):
        ids = [CLS] + [self.ids.get(t, UNK) for t in tokenize(text)[:max_length-1]]
        return torch.tensor(ids + [PAD]*(max_length-len(ids)), dtype=torch.long)


def load_metadata(path, info, fields):
    if not fields or len(set(fields)) != len(fields):
        raise ValueError("Select unique, reviewed text_fields explicitly")
    if any(FORBIDDEN_FIELD.search(f) for f in fields):
        raise ValueError("text_fields contain a label, identity, study, batch or outcome field")
    records = info["records"]
    # Only train/val are consumed. Test text does not fit the vocabulary or affect
    # run identity. A change to an actually used description invalidates resume.
    used = {r["sample_id"] for r in records if r["split"] in {"train", "val"}}
    if len(used) != sum(r["split"] in {"train", "val"} for r in records):
        raise ValueError("Prepared sample IDs must be unique")
    subjects = {}
    for r in records:
        key = (r["study_id"], r["subject_id"])
        if not all(key):
            raise ValueError("Reviewed study_id and subject_id required")
        if key in subjects and subjects[key] != r["split"]:
            raise ValueError("Source occurs in multiple splits")
        subjects[key] = r["split"]
    texts, seen = {}, set()
    for row in read_csv(path):
        if "sample_id" not in row or any(f not in row for f in fields):
            raise ValueError("Metadata CSV must contain sample_id and every selected field")
        sid = row["sample_id"].strip()
        if not sid or sid in seen:
            raise ValueError("Empty or duplicate metadata sample_id")
        seen.add(sid)
        if sid not in used:
            continue
        # Values only: field names must not become trivially predictable targets.
        values = [row[f].strip() for f in fields if row[f] and row[f].strip().lower()
                  not in {"na", "n/a", "nan", "none", "unknown"}]
        texts[sid] = " ; ".join(values)
    missing = used - texts.keys()
    if missing:
        raise ValueError(f"Metadata rows missing for {len(missing)} train/val records; use an explicit empty row if unavailable")
    audit = {"fields": fields, "paired_records": len(texts),
             "empty_text_records": sum(not t for t in texts.values()),
             "unique_nonempty_texts": len({t for t in texts.values() if t}),
             "text_id": fingerprint({"fields": fields, "texts": texts}),
             "warning": "Field-name checks cannot detect labels or IDs inside free text; review values before training."}
    return texts, audit


class PairedDataset(Dataset):
    def __init__(self, signals, texts, vocab, max_length):
        self.signals = signals
        self.ids = [vocab.encode(texts[r["sample_id"]], max_length) for r in signals.records]
        total = sum(int((x != PAD).sum())-1 for x in self.ids)
        self.audit = {"records": len(self.ids), "tokens": total,
                      "unknown_tokens": sum(int((x == UNK).sum()) for x in self.ids),
                      "maskable_tokens": sum(int((x >= 4).sum()) for x in self.ids),
                      "truncated_records": sum(len(tokenize(texts[r["sample_id"]])) > max_length-1
                                               for r in signals.records)}
        if not self.audit["maskable_tokens"]:
            raise ValueError("Split has no known text targets; inspect coverage and train-only vocabulary")

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, i):
        return {**self.signals[i], "input_ids": self.ids[i]}


def mask_text(ids, ratio, generator=None):
    if not 0 < ratio <= 1:
        raise ValueError("text_mask_ratio must be in (0, 1]")
    eligible = ids >= 4  # Never learn to guess PAD/UNK/CLS/MASK.
    counts = eligible.sum(-1)
    k = (counts.float()*ratio).round().long().clamp(min=1).minimum(counts)
    noise = torch.rand(ids.shape, device=ids.device, generator=generator).masked_fill(~eligible, 2)
    rank = noise.argsort(-1).argsort(-1)
    selected = eligible & (rank < k[:, None])
    labels = ids.masked_fill(~selected, -100)
    # All selected positions are replaced before embedding (no unchanged targets).
    return ids.masked_fill(selected, MASK), labels


@dataclass
class LanguageConfig:
    max_length: int = 128
    layers: int = 2
    mask_ratio: float = .3
    loss_weight: float = 1.
    max_vocab: int = 8192
    min_frequency: int = 1

    def __post_init__(self):
        if self.max_length < 2 or self.layers < 1 or not 0 < self.mask_ratio <= 1:
            raise ValueError("Invalid language length/layers/mask ratio")
        if not math.isfinite(self.loss_weight) or self.loss_weight < 0:
            raise ValueError("language loss_weight must be finite and nonnegative")


class MaskedLanguageModel(nn.Module):
    """Language Q reads pathway/latent K,V; original signal-only route is retained."""
    def __init__(self, schema, model_config, language_config, vocab_size):
        super().__init__()
        self.backbone = PathwayLatentModel(schema, model_config)
        self.language_config = language_config
        c, t = model_config, language_config
        self.word = nn.Embedding(vocab_size, c.dim, padding_idx=PAD)
        self.position = nn.Embedding(t.max_length, c.dim)
        self.text_blocks = nn.ModuleList([CrossBlock(c.dim, c.heads, c.dropout) for _ in range(t.layers)])
        self.language_cross = CrossBlock(c.dim, c.heads, c.dropout)
        self.fusion = CrossBlock(c.dim, c.heads, c.dropout)
        self.readout = CrossBlock(c.dim, c.heads, c.dropout)
        self.text_norm = nn.LayerNorm(c.dim)
        self.mlm_head = nn.Linear(c.dim, vocab_size)

    def forward(self, x, valid, polarity, input_ids, signal_mask=None):
        if input_ids.ndim != 2 or input_ids.shape[1] > self.language_config.max_length:
            raise ValueError("Invalid text shape")
        if not (input_ids[:, 0] == CLS).all():
            raise ValueError("Text must begin with CLS, including empty text")
        paths = self.backbone.encode_pathways(x, valid, polarity, signal_mask)
        z = self.backbone.encode_pathway_latents(paths)
        q = self.word(input_ids) + self.position(torch.arange(input_ids.shape[1], device=x.device))[None]
        allowed = input_ids != PAD
        for block in self.text_blocks:
            q = block(q, q, allowed)
        # Text is Q; metabolic pathways and signal-only latents supply K,V.
        grounded = self.language_cross(q, torch.cat([paths, z], dim=1))
        fused = self.text_norm(self.fusion(z, grounded, allowed))
        logits = self.mlm_head(self.readout(q, fused))
        query = self.backbone.signal_id[None].expand(len(x), -1, -1)
        recon = self.backbone.reconstruction_head(self.backbone.reconstruction_cross(query, z))
        return {"latents": z, "pooled": z.mean(1), "conditioned_latents": fused,
                "text_logits": logits, "reconstruction": recon}


def language_loss(logits, labels):
    chosen = labels != -100
    count = int(chosen.sum())
    if not count:
        return logits.sum()*0, 0, 0
    loss = F.cross_entropy(logits[chosen].float(), labels[chosen])
    correct = int((logits[chosen].argmax(-1) == labels[chosen]).sum())
    return loss, correct, count
