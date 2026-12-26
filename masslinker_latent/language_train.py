"""Optional joint signal reconstruction + masked metadata training.

Epoch-boundary resume is exact with num_workers=0. Saved encoder-only checkpoints
are compatible with the existing signal-only probe/export/inference commands.
"""
import json
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .data import EncodedDataset, fit_normalizer
from .language import (LanguageConfig, MaskedLanguageModel, PairedDataset, Vocabulary,
                       language_loss, load_metadata, mask_text)
from .model import ModelConfig, masked_loss, sample_mask
from .schema import save_json
from .train import (device_and_amp, load_checkpoint, load_info, make_loader,
                    move_batch, seed_everything)


def batch_losses(model, batch, cfg, signal_rng=None, text_rng=None):
    smask = sample_mask(batch["valid"], cfg.get("mask_ratio", .3), signal_rng)
    ids, targets = mask_text(batch["input_ids"], model.language_config.mask_ratio, text_rng)
    out = model(batch["x"], batch["valid"], batch["polarity"], ids, smask)
    signal_loss, mse, baseline, nvalues = masked_loss(out["reconstruction"], batch["x"], smask)
    text_loss, correct, ntokens = language_loss(out["text_logits"], targets)
    loss = signal_loss + model.language_config.loss_weight*text_loss
    totals = np.array([signal_loss.item()*nvalues, mse.item()*nvalues,
                       baseline.item()*nvalues, nvalues, text_loss.item()*ntokens,
                       correct, ntokens], dtype=np.float64)
    return loss, totals


def summarize(totals, weight):
    a, mse, base, n, ce, correct, tokens = totals
    if not n or not tokens:
        raise ValueError("Evaluation needs signal targets and known masked text targets")
    return {"signal_loss": a/n, "signal_mse": mse/n,
            "signal_train_mean_baseline_mse": base/n,
            "signal_relative_mse": mse/base if base > 1e-12 else None,
            "mlm_loss": ce/tokens, "mlm_accuracy": correct/tokens,
            "masked_text_tokens": int(tokens), "signal_values": int(n),
            "joint_loss": a/n + weight*ce/tokens}


@torch.no_grad()
def validate_language(model, loader, cfg, device, amp):
    model.eval()
    # Fixed validation masks across epochs and runs, independent of training seed.
    seed = cfg.get("validation_seed", 10000)
    signal_rng = torch.Generator(device=device).manual_seed(seed)
    text_rng = torch.Generator(device=device).manual_seed(seed+1)
    totals = np.zeros(7)
    for raw in loader:
        with amp():
            _, t = batch_losses(model, move_batch(raw, device), cfg, signal_rng, text_rng)
        totals += t
    return summarize(totals, model.language_config.loss_weight)


def train_language(root, metadata, config, output, init=None, resume=None):
    cfg = dict(config)
    if init and resume:
        raise ValueError("Use init or resume, not both")
    for key, default in (("epochs", 0), ("batch_size", 0), ("grad_accum", 1)):
        if not isinstance(cfg.get(key, default), int) or cfg.get(key, default) < 1:
            raise ValueError(f"{key} must be a positive integer")
    if "max_updates" in cfg:
        raise ValueError("Language training uses epochs; max_updates is not supported")
    if cfg.get("metadata_reviewed") is not True:
        raise ValueError("Review metadata values for labels/IDs, then set metadata_reviewed=true")
    tcfg = LanguageConfig(**cfg.get("language", {}))
    outdir = Path(output)
    if not resume and outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError("Use a new output directory or resume the existing run")
    if resume and Path(resume).resolve() != (outdir/"last.pt").resolve():
        raise ValueError("Resume must use this output directory's last.pt")
    info = load_info(root)
    texts, text_audit = load_metadata(metadata, info, cfg.get("text_fields", []))
    seed = cfg.get("seed", 42)
    seed_everything(seed)
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    device, amp, scaler, precision = device_and_amp(cfg)
    ckpt = load_checkpoint(resume or init) if (resume or init) else None
    if ckpt and (ckpt["dataset_id"] != info["dataset_id"] or ckpt["schema_id"] != info["schema"]["schema_id"]):
        raise ValueError("Checkpoint dataset/schema mismatch; implicit cross-dataset transfer is disabled")
    if init and ckpt.get("stage") != "pretrain":
        raise ValueError("init requires a signal-only pretrain checkpoint")
    if resume and (ckpt.get("stage") != "masked_language" or ckpt["train_config"] != cfg
                   or ckpt["text_id"] != text_audit["text_id"]):
        raise ValueError("Resume requires identical configuration and paired text")
    norm = ckpt["normalizer"] if ckpt else fit_normalizer(root, info)
    mc = ModelConfig(**(ckpt["model_config"] if ckpt else cfg.get("model", {})))
    if ckpt and "model" in cfg and ModelConfig(**cfg["model"]) != mc:
        raise ValueError("Configured model differs from checkpoint architecture")
    train_texts = [texts[r["sample_id"]] for r in info["records"] if r["split"] == "train"]
    vocab = Vocabulary(ckpt["vocabulary"]) if resume else Vocabulary.fit(
        train_texts, tcfg.max_vocab, tcfg.min_frequency)
    datasets = {s: PairedDataset(EncodedDataset(root, info, s, norm), texts, vocab, tcfg.max_length)
                for s in ("train", "val")}
    model = MaskedLanguageModel(info["schema"], mc, tcfg, len(vocab.tokens)).to(device)
    if resume:
        model.load_state_dict(ckpt["model"])
    elif init:
        model.backbone.load_state_dict(ckpt["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 3e-4),
                                  weight_decay=cfg.get("weight_decay", .01))
    shuffle_rng = torch.Generator().manual_seed(seed)
    start, best, updates = 0, math.inf, 0
    if resume:
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start, best, updates = ckpt["epoch"]+1, ckpt["best_score"], ckpt["updates"]
        random.setstate(ckpt["rng"]["python"])
        np.random.set_state(ckpt["rng"]["numpy"])
        torch.set_rng_state(ckpt["rng"]["torch"])
        shuffle_rng.set_state(ckpt["rng"]["shuffle"])
        if device.type == "cuda" and ckpt["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all(ckpt["rng"]["cuda"])
    loaders = {s: make_loader(ds, cfg, s == "train", shuffle_rng if s == "train" else None)
               for s, ds in datasets.items()}
    outdir.mkdir(parents=True, exist_ok=True)
    run = {"stage": "masked_language", "config": cfg, "dataset_id": info["dataset_id"],
           "model": asdict(mc), "language": asdict(tcfg), "text_audit": text_audit,
           "coverage": {s: ds.audit for s, ds in datasets.items()}, "vocab_size": len(vocab.tokens),
           "device": str(device), "precision": precision, "torch": str(torch.__version__),
           "parameters": sum(p.numel() for p in model.parameters()),
           "initialization": ckpt.get("initialization") if resume else (str(init) if init else None),
           "selection": "minimum fixed-mask validation joint_loss; compare only within same text/vocab/weights"}
    save_json(outdir/"run.json", run)
    save_json(outdir/"vocabulary.json", {"tokens": vocab.tokens, "fit_split": "train"})
    history = json.loads((outdir/"history.json").read_text()) if resume else []
    # last.pt is authoritative after interruption; discard any uncommitted log row.
    history = [r for r in history if r["epoch"] < start]
    accum = cfg.get("grad_accum", 1)
    for epoch in range(start, cfg["epochs"]):
        model.train()
        warmup = cfg.get("warmup_epochs", 1)
        factor = ((epoch+1)/max(warmup, 1) if epoch < warmup else
                  .1+.45*(1+math.cos(math.pi*(epoch-warmup)/max(1, cfg["epochs"]-warmup-1))))
        for group in optimizer.param_groups:
            group["lr"] = cfg.get("lr", 3e-4)*factor
        totals = np.zeros(7)
        optimizer.zero_grad(set_to_none=True)
        for step, raw in enumerate(loaders["train"]):
            batch = move_batch(raw, device)
            with amp():
                loss, t = batch_losses(model, batch, cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite joint loss")
            window = min(accum, len(loaders["train"])-(step//accum)*accum)
            scaler.scale(loss/window).backward()
            totals += t
            if (step+1) % accum == 0 or step+1 == len(loaders["train"]):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.), error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
        metrics = validate_language(model, loaders["val"], cfg, device, amp)
        if not math.isfinite(metrics["joint_loss"]):
            raise FloatingPointError("Non-finite validation loss")
        improved = metrics["joint_loss"] < best
        best = min(best, metrics["joint_loss"])
        row = {"epoch": epoch, "updates": updates, "train": summarize(totals, tcfg.loss_weight), "val": metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        payload = {"format_version": 1, "stage": "masked_language", "model": model.state_dict(),
                   "model_config": asdict(mc), "language_config": asdict(tcfg), "vocabulary": vocab.tokens,
                   "normalizer": norm, "schema": info["schema"], "schema_id": info["schema"]["schema_id"],
                   "dataset_id": info["dataset_id"], "text_id": text_audit["text_id"], "train_config": cfg,
                   "initialization": run["initialization"], "epoch": epoch, "updates": updates,
                   "best_score": best, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                   "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                           "torch": torch.get_rng_state(), "shuffle": shuffle_rng.get_state(),
                           "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}}
        if improved:
            atomic_torch_save(payload, outdir/"best.pt")
            # Strictly signal-only parameters; probe cannot read paired metadata.
            encoder = {k: payload[k] for k in ("format_version", "model_config", "normalizer", "schema",
                       "schema_id", "dataset_id", "train_config", "epoch", "best_score")}
            encoder.update(stage="pretrain", model=model.backbone.state_dict(), head=None, classes={},
                           majority_class=None, export_only=True,
                           origin={"stage": "masked_language", "text_id": text_audit["text_id"]})
            atomic_torch_save(encoder, outdir/"best.encoder.pt")
        save_json(outdir/"history.json", history)
        atomic_torch_save(payload, outdir/"last.pt")
    return outdir/"best.pt"


def atomic_torch_save(payload, path):
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
