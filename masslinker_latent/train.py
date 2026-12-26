import contextlib
import csv
import json
import math
import os
import random
import signal
import time
import functools
import fcntl
import shlex
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader

from .data import EncodedDataset, fit_normalizer
from .model import ModelConfig, PathwayLatentModel, masked_loss, sample_mask
from .schema import fingerprint, save_json, write_csv
from .consistency import StudyPolarityBatchSampler, projector, vicreg_loss
from .sample_teacher import SampleTeacherTargets, GroupedTeacherHead, teacher_loss


class TrainingInterrupted(RuntimeError):
    """An operator stop was saved at an optimizer boundary; never auto-restart."""


_stop_signal = None


def protected_training(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        global _stop_signal
        output = Path(kwargs['output'] if 'output' in kwargs else args[2])
        output.mkdir(parents=True, exist_ok=True)
        lock = (output/".training.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise RuntimeError("Another training process owns this output directory") from None
        previous_stop, _stop_signal = _stop_signal, None
        previous = {}
        def request_stop(number, frame):
            global _stop_signal
            _stop_signal = number
        try:
            for number in (signal.SIGTERM, signal.SIGINT):
                previous[number] = signal.signal(number, request_stop)
            return function(*args, **kwargs)
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
            _stop_signal = previous_stop
            lock.close()
    return wrapped


def atomic_checkpoint(saved, destination, keep_previous=False):
    """Publish only fsynced files; an interrupted write leaves the old file valid."""
    destination = Path(destination)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(saved, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if keep_previous and destination.exists():
            backup = destination.with_name(destination.name + ".previous")
            link = backup.with_name(backup.name + ".tmp")
            link.unlink(missing_ok=True)
            os.link(destination, link)
            os.replace(link, backup)
        os.replace(temporary, destination)
        descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_info(root):
    info = json.loads((Path(root)/"dataset.json").read_text(encoding="utf-8"))
    payload = {k:v for k,v in info.items() if k != "dataset_id"}
    if fingerprint(payload) != info["dataset_id"]:
        raise ValueError("dataset.json was modified; prepare a new dataset")
    return info


def load_checkpoint(path):
    # Load only checkpoints you created/trust. torch checkpoints use pickle.
    return torch.load(path, map_location="cpu", weights_only=False)


def device_and_amp(config):
    requested = config.get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    precision = config.get("precision", "bf16")
    if precision not in {"bf16", "fp16", "fp32"}:
        raise ValueError("precision must be bf16, fp16 or fp32")
    if device.type != "cuda":
        precision = "fp32"
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("BF16 unavailable; using FP32", flush=True)
        precision = "fp32"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    def amp():
        return torch.autocast(device_type="cuda", dtype=dtype) if precision != "fp32" else contextlib.nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
    return device, amp, scaler, precision


def make_classes(info):
    names = sorted({r["label"] for r in info["records"] if r["split"] == "train" and r["label"]})
    if len(names) < 2:
        raise ValueError("Classification needs >=2 reviewed training labels")
    unknown = {r["label"] for r in info["records"] if r["label"]} - set(names)
    if unknown:
        raise ValueError(f"Labels absent from training: {sorted(unknown)}. Review cohort/split design.")
    return {name:i for i,name in enumerate(names)}


def epoch_extension(config, checkpoint, stage):
    """Explicitly extend a completed epoch budget without resetting optimizer/RNG.

    Ordinary resumes still require identical configs. Only the epoch count and
    the explicit extend_epochs_from marker may change on the initial extension.
    """
    previous = checkpoint['train_config']
    if config == previous:
        return checkpoint.get('epoch_extension')
    source_epochs = config.get('extend_epochs_from')
    comparable = dict(config)
    comparable.pop('extend_epochs_from', None)
    comparable['epochs'] = previous.get('epochs')
    if (stage != 'pretrain' or checkpoint['stage'] != stage
            or source_epochs != previous.get('epochs')
            or not isinstance(config.get('epochs'), int)
            or config['epochs'] <= source_epochs
            or checkpoint.get('epoch') != source_epochs-1
            or checkpoint.get('progress') or previous.get('max_updates')
            or config.get('max_updates') or comparable != previous
            or checkpoint.get('epoch_extension')):
        raise ValueError('Resume requires the same config, or an explicit epoch-only extension of a completed pretrain run')
    rates = [group['lr'] for group in checkpoint['optimizer']['param_groups']]
    if not rates or any(rate != rates[0] or rate <= 0 for rate in rates):
        raise ValueError('Epoch extension requires one positive shared learning rate')
    return dict(start_epoch=source_epochs, total_epochs=config['epochs'],
                start_lr=rates[0], final_lr=rates[0]*.1,
                source_updates=checkpoint['global_updates'],
                schedule='cosine from retained optimizer lr, without warmup restart')


def make_loader(dataset, config, shuffle=False, generator=None):
    workers = config.get("num_workers", 0)
    grouping = config.get('batch_grouping')
    if grouping not in (None, 'study_polarity'):
        raise ValueError('batch_grouping must be study_polarity or omitted')
    if shuffle and grouping == 'study_polarity':
        return DataLoader(dataset, batch_sampler=StudyPolarityBatchSampler(
            dataset.records, config.get('batch_size', 8), generator), num_workers=workers,
            pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0, generator=generator)
    return DataLoader(dataset, batch_size=config.get("batch_size", 8), shuffle=shuffle,
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, generator=generator,
                      drop_last=False)


def move_batch(batch, device):
    return {k:v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}


def class_metrics(truth, predicted, nclasses):
    return {"accuracy": float(accuracy_score(truth, predicted)),
            "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
            "macro_f1": float(f1_score(truth, predicted, labels=list(range(nclasses)), average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(truth, predicted, labels=list(range(nclasses))).tolist(),
            "samples": len(truth)}


def pretraining_loss(prediction, target, mask, valid, visible_weight=0.):
    """Reconstruct only through the latent bottleneck; optionally preserve visible inputs.

    Masked and visible terms are means over their own valid targets. Neither
    missing signals nor hidden input values can bypass the encoder bottleneck.
    """
    if (not isinstance(visible_weight, (int, float)) or not math.isfinite(visible_weight)
            or not 0 <= visible_weight < 1):
        raise ValueError('visible_reconstruction_weight must be finite in [0, 1)')
    if mask.shape != valid.shape or mask.dtype != torch.bool or valid.dtype != torch.bool or (mask & ~valid).any():
        raise ValueError('Reconstruction masks must select valid signals')
    masked, mse, baseline, count = masked_loss(prediction, target, mask)
    visible, visible_mse, visible_baseline, visible_count = masked_loss(prediction, target, valid & ~mask)
    loss = masked if not visible_weight else (1-visible_weight)*masked + visible_weight*visible
    return loss, dict(masked_loss=masked.detach(), masked_mse=mse, masked_baseline=baseline,
                      masked_count=count, visible_loss=visible.detach(), visible_mse=visible_mse,
                      visible_baseline=visible_baseline, visible_count=visible_count)


@torch.no_grad()
def validate(model, head, loader, device, amp, stage, mask_ratio, seed, criterion=None,
             visible_reconstruction_weight=0., sample_targets=None, sample_head=None):
    model.eval()
    if head is not None:
        head.eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    totals = np.zeros(4, dtype=np.float64)
    visible_totals = np.zeros(4, dtype=np.float64)
    teacher_totals = np.zeros(3, dtype=np.float64)
    if sample_head is not None:
        sample_head.eval()
    truth, predicted, ids, probabilities = [], [], [], []
    for raw in loader:
        if _stop_signal:
            raise TrainingInterrupted(f"Signal {_stop_signal}; stopped without automatic restart")
        b = move_batch(raw, device)
        with amp():
            if stage == "pretrain":
                mask = sample_mask(b["valid"], mask_ratio, generator)
                out = model(b["x"], b["valid"], b["polarity"], mask)
                _, parts = pretraining_loss(out["reconstruction"], b["x"], mask, b['valid'],
                                             visible_reconstruction_weight)
                count, visible_count = parts['masked_count'], parts['visible_count']
                totals += [parts['masked_loss'].item()*count, parts['masked_mse'].item()*count,
                           parts['masked_baseline'].item()*count, count]
                visible_totals += [parts['visible_loss'].item()*visible_count, parts['visible_mse'].item()*visible_count,
                                  parts['visible_baseline'].item()*visible_count, visible_count]
                if sample_targets is not None:
                    aux, details = teacher_loss(sample_head, out['pooled'], sample_targets, raw['sample_id'])
                    teacher_totals += np.array([aux.item(), details['mean_baseline'].item(), 1.])*details['samples']
            else:
                z = model(b["x"], b["valid"], b["polarity"], reconstruct=False)["pooled"]
                logits = head(z)
                loss = criterion(logits.float(), b["label"]) if criterion else nn.functional.cross_entropy(logits.float(), b["label"])
                totals[0] += loss.item()*len(z)
                totals[3] += len(z)
                truth.extend(b["label"].cpu().tolist())
                predicted.extend(logits.argmax(-1).cpu().tolist())
                ids.extend(raw["sample_id"])
                probabilities.extend(logits.float().softmax(-1).cpu().tolist())
    if not totals[3]:
        raise ValueError("Empty evaluation")
    if stage == "pretrain":
        masked_average, visible_average = totals[0]/totals[3], visible_totals[0]/visible_totals[3]
        metrics = {"loss": (1-visible_reconstruction_weight)*masked_average+visible_reconstruction_weight*visible_average,
                "masked_loss": masked_average, "visible_loss": visible_average,
                "visible_mse": visible_totals[1]/visible_totals[3],
                "visible_mean_baseline_mse": visible_totals[2]/visible_totals[3],
                "visible_relative_mse": visible_totals[1]/max(visible_totals[2], 1e-12),
                "masked_mse": totals[1]/totals[3],
                "train_mean_baseline_mse": totals[2]/totals[3],
                "relative_mse": totals[1]/max(totals[2], 1e-12)}
        if sample_targets is not None:
            metrics['sample_teacher'] = dict(mse=teacher_totals[0]/max(teacher_totals[2],1),
                mean_baseline_mse=teacher_totals[1]/max(teacher_totals[2],1),
                relative_mse=teacher_totals[0]/max(teacher_totals[1],1e-12),samples=int(teacher_totals[2]))
        return metrics, []
    metrics = class_metrics(truth, predicted, head.out_features)
    metrics["loss"] = totals[0]/totals[3]
    return metrics, list(zip(ids, truth, predicted, probabilities))


@protected_training
def train(root, config, output, stage="pretrain", init=None, resume=None, init_transfer=None):
    if stage not in {"pretrain", "probe", "supervised"}:
        raise ValueError("Invalid training stage")
    cfg = dict(config)
    teacher_path = cfg.get('sample_teacher_pack')
    teacher_weight = cfg.get('sample_teacher_weight', 0.)
    if (not isinstance(teacher_weight, (int,float)) or not math.isfinite(teacher_weight)
            or teacher_weight < 0 or (teacher_weight and not teacher_path)):
        raise ValueError('Invalid sample_teacher_weight or missing teacher pack')
    if teacher_path and (stage != 'pretrain' or cfg.get('num_workers',0) != 0
            or cfg.get('max_updates') is not None or cfg.get('two_view_pretraining',False)
            or cfg.get('signal_reconstruction_objective') not in (None,'rbf_control')
            or cfg.get('encoder_variant','window_attention') != 'window_attention'):
        raise ValueError('Sample teacher requires single-view epoch-mode RBF pretraining with num_workers=0')
    two_views = cfg.get('two_view_pretraining', False)
    consistency_weight = cfg.get('view_consistency_weight', 0.)
    if (not isinstance(two_views, bool) or not isinstance(consistency_weight, (int, float))
            or not math.isfinite(consistency_weight) or consistency_weight < 0):
        raise ValueError('Invalid two_view_pretraining or view_consistency_weight')
    if consistency_weight and not two_views:
        raise ValueError('view_consistency_weight requires two_view_pretraining')
    if ((two_views or cfg.get('batch_grouping')) and stage != 'pretrain'):
        raise ValueError('Grouped two-view objectives require pretrain stage')
    if two_views and (cfg.get('batch_grouping') != 'study_polarity'
                      or cfg.get('num_workers', 0) != 0):
        raise ValueError('Two-view pretraining requires study_polarity batches and num_workers=0')
    visible_weight = cfg.get('visible_reconstruction_weight', 0.)
    if (not isinstance(visible_weight, (int, float)) or not math.isfinite(visible_weight)
            or not 0 <= visible_weight < 1):
        raise ValueError('visible_reconstruction_weight must be finite in [0, 1)')
    max_updates = cfg.get("max_updates")
    if max_updates is not None:
        if int(max_updates) < 1:
            raise ValueError("max_updates must be positive when provided")
        max_updates = int(max_updates)
        # 步数预算模式: epoch_steps 为每个伪 epoch 的更新步数(两档相同即同验证频率)
        if int(cfg.get("epoch_steps", 25)) < 1:
            raise ValueError("epoch_steps must be positive")
    elif cfg.get("epochs", 0) < 1 or cfg.get("grad_accum", 1) < 1 or cfg.get("batch_size", 0) < 1:
        raise ValueError("epochs, batch_size and grad_accum must be positive")
    if stage == "probe" and not (init or resume or init_transfer):
        raise ValueError("Linear probe requires a pretrained checkpoint")
    if resume and (init or init_transfer):
        raise ValueError("Use either resume or one init mode")
    if init and init_transfer:
        raise ValueError("Use either init or init-transfer, not both")
    outdir = Path(output)
    if (outdir/"last.pt").exists() and not resume:
        raise FileExistsError("Existing run; use --resume or choose a new output directory")
    outdir.mkdir(parents=True, exist_ok=True)
    info = load_info(root)
    seed = cfg.get("seed", 42)
    seed_everything(seed)
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    device, amp, scaler, precision = device_and_amp(cfg)
    checkpoint = load_checkpoint(resume or init) if (resume or init) else None
    transfer_source = None
    if init_transfer:
        # 跨数据集迁移: 严格校验 schema 与模型结构, 沿用预训练归一化器, 显式记录来源.
        # 普通 --init/--resume 的 dataset_id 一致性检查保持不变.
        checkpoint = load_checkpoint(init_transfer)
        if checkpoint["schema_id"] != info["schema"]["schema_id"]:
            raise ValueError("Transfer init: checkpoint schema mismatch")
        want = ModelConfig(**cfg.get("model", {})).__dict__ if cfg.get("model") else None
        if want is not None and want != ModelConfig(**checkpoint["model_config"]).__dict__:
            raise ValueError("Transfer init: model architecture mismatch")
        transfer_source = {"pretrain_dataset_id": checkpoint.get("dataset_id"),
                           "downstream_dataset_id": info["dataset_id"],
                           "checkpoint": str(init_transfer),
                           "normalizer_origin": "pretrain"}
    if checkpoint:
        if not init_transfer and checkpoint["dataset_id"] != info["dataset_id"]:
            raise ValueError("Checkpoint dataset/splits differ; cross-dataset transfer requires --init-transfer")
        if checkpoint["schema_id"] != info["schema"]["schema_id"]:
            raise ValueError("Checkpoint schema mismatch")
        norm = checkpoint["normalizer"]
        model_config = ModelConfig(**checkpoint["model_config"])
    else:
        norm = fit_normalizer(root, info, cfg.get("window_observation", "parsed"))
        model_config = ModelConfig(**cfg.get("model", {}))
    model = PathwayLatentModel(info["schema"], model_config).to(device)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
    classes = make_classes(info) if stage != "pretrain" else {}
    head = nn.Linear(model_config.dim, len(classes)).to(device) if classes else None
    view_projector = projector(model_config.dim, cfg.get('consistency_projection_dim', 64)).to(device) if two_views else None
    if resume and view_projector is not None:
        if checkpoint.get('view_projector') is None:
            raise ValueError('Two-view resume requires its retained projector')
        view_projector.load_state_dict(checkpoint['view_projector'])
    sample_targets = SampleTeacherTargets(teacher_path, root, info, norm,
        allow_subset=cfg.get('sample_teacher_allow_subset',False)) if teacher_path else None
    if sample_targets is not None and type(model).__name__ != 'PathwayLatentModel':
        raise ValueError('Sample teacher currently requires the canonical window encoder')
    sample_head = GroupedTeacherHead(sample_targets.n_groups, model_config.dim,
        sample_targets.dimension).to(device) if sample_targets is not None else None
    if resume and sample_targets is not None:
        if checkpoint.get('sample_teacher_id') != sample_targets.teacher_id:
            raise ValueError('Resume sample teacher differs')
        sample_head.load_state_dict(checkpoint['sample_teacher_head'])
    if stage == "probe":
        model.requires_grad_(False)
    params = list(head.parameters()) if stage == "probe" else list(model.parameters()) + (list(head.parameters()) if head else [])
    if view_projector is not None:
        params += list(view_projector.parameters())
    if sample_head is not None:
        params += list(sample_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("weight_decay", .01))
    observation = cfg.get("window_observation", checkpoint.get("train_config", {}).get("window_observation", "parsed") if checkpoint else "parsed")
    if observation != "parsed":
        cfg["window_observation"] = observation
    datasets = {s: EncodedDataset(root, info, s, norm, classes, stage != "pretrain", observation) for s in ("train", "val")}
    criterion = None
    majority_class = None
    if classes:
        counts = np.bincount([classes[r["label"]] for r in datasets["train"].records], minlength=len(classes))
        weights = torch.tensor(counts.sum()/np.maximum(counts, 1)/len(classes), dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        majority_class = int(counts.argmax())
    shuffle_rng = torch.Generator().manual_seed(seed)
    start, best = 0, math.inf if stage == "pretrain" else -math.inf
    extension = None
    if cfg.get('extend_epochs_from') is not None and not resume:
        raise ValueError('extend_epochs_from requires an explicit resume checkpoint')
    if resume:
        extension = epoch_extension(cfg, checkpoint, stage)
        if checkpoint["stage"] != stage or checkpoint["classes"] != classes:
            raise ValueError("Resume requires the same stage, config and class mapping")
        if head:
            head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        # epoch always identifies the last validated, completed epoch. A partial
        # final epoch must never be mistaken for a completed training budget.
        start = checkpoint["epoch"] + 1
        best = checkpoint["best_score"]
        if checkpoint.get("progress") and (max_updates or cfg.get("num_workers", 0)):
            raise ValueError("Within-epoch resume requires epoch mode and num_workers=0")
        random.setstate(checkpoint["rng"]["python"])
        np.random.set_state(checkpoint["rng"]["numpy"])
        torch.set_rng_state(checkpoint["rng"]["torch"])
        shuffle_rng.set_state(checkpoint["rng"]["shuffle"])
        if device.type == "cuda" and checkpoint["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
    history_path = outdir/"history.jsonl"
    histories = []
    if resume:
        if "history" in checkpoint:
            histories = checkpoint["history"]
        elif history_path.exists():
            histories = [json.loads(line) for line in history_path.read_text().splitlines()
                         if line.strip() and json.loads(line)["epoch"] <= start]
        history_tmp = history_path.with_suffix(".jsonl.tmp")
        history_tmp.write_text("".join(json.dumps(row)+"\n" for row in histories), encoding="utf-8")
        history_tmp.replace(history_path)
    loaders = {s:make_loader(datasets[s], cfg, s == "train", shuffle_rng if s == "train" else None) for s in datasets}
    run_info = {"stage": stage, "config": cfg, "effective_model": model.architecture(),
                "dataset_id": info["dataset_id"], "classes": classes, "device": str(device),
                "precision": precision, "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
                "torch": torch.__version__, "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "records": {s:len(datasets[s]) for s in datasets}}
    run_info["checkpoint_protection"] = dict(
        every_updates=cfg.get("checkpoint_every_updates", 100),
        every_seconds=cfg.get("checkpoint_every_seconds", 300),
        within_epoch=not max_updates and cfg.get("num_workers", 0) == 0,
        atomic_fsync=True, previous_copy="last.pt.previous", automatic_restart=False)
    if two_views:
        run_info['two_view_objective'] = dict(
            method='VICReg-style pooled-latent projection, within-study/polarity batches',
            weight=consistency_weight, reconstruction='Mean of two independently masked views',
            projector_parameters=sum(p.numel() for p in view_projector.parameters()),
            projector_exported=False, classification_labels_used=False)
    if sample_targets is not None:
        run_info['sample_teacher_objective'] = dict(teacher_id=sample_targets.teacher_id,
            pack=str(sample_targets.path),weight=teacher_weight,groups=sample_targets.n_groups,
            target_dimensions=sample_targets.dimension,head_exported=False,classification_labels_used=False,
            head_initialization='fresh on init; retained on resume',checkpoint_selection='Unchanged reconstruction masked MSE; experiments should compare fixed last checkpoints')
    if transfer_source:
        run_info["transfer"] = transfer_source
    if extension:
        run_info['epoch_extension'] = extension
    if max_updates:
        run_info["budget"] = {"max_updates": max_updates,
                              "epoch_steps": int(cfg.get("epoch_steps", 25))}
    save_json(outdir/"run.json", run_info)
    save_json(outdir/"resume_config.json", cfg)
    command = [sys.executable, "-m", "masslinker_latent", "train", "--data", str(Path(root).resolve()),
               "--config", str((outdir/"resume_config.json").resolve()), "--output", str(outdir.resolve()),
               "--stage", stage, "--resume", str((outdir/"last.pt").resolve())]
    save_json(outdir/"recovery.json", dict(command=shlex.join(command), cwd=str(Path(__file__).resolve().parents[1]),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"), automatic_restart=False,
        instructions="After an explicit decision to resume, verify the selected GPU is available and retain its CUDA_VISIBLE_DEVICES. Do not restart the full launcher or delete stop markers."))
    print(json.dumps(run_info, ensure_ascii=False), flush=True)
    accum = cfg.get("grad_accum", 1)

    # 步数预算模式的伪 epoch 结构: 每 epoch_steps 次更新为一个 epoch(等验证频率)
    total_epochs = cfg.get("epochs", 0)
    if max_updates:
        epoch_steps = int(cfg.get("epoch_steps", 25))
        total_epochs = max(1, math.ceil(max_updates / epoch_steps))
        if start >= total_epochs and resume:
            raise ValueError("Resume is already past the step budget")
        warmup_u = max(1, int(max_updates * cfg.get("warmup_fraction", .05)))
        run_info["budget"]["warmup_updates"] = warmup_u

    global_updates, samples_seen = 0, 0
    if resume and checkpoint and "global_updates" in checkpoint:
        global_updates, samples_seen = checkpoint["global_updates"], checkpoint["samples_seen"]
    budget_done = False

    def snapshot(epoch, progress=None):
        saved = {"format_version": 2, "stage": stage, "model": model.state_dict(),
                "head": head.state_dict() if head else None, "model_config": model.architecture(),
                "normalizer": norm, "schema_id": info["schema"]["schema_id"], "schema": info["schema"],
                "dataset_id": info["dataset_id"], "train_config": cfg, "classes": classes,
                "majority_class": majority_class, "epoch": epoch if progress is None else epoch-1, "best_score": best,
                "global_updates": global_updates, "samples_seen": samples_seen,
                "epoch_extension": extension,
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "progress": progress,
                "history": histories,
                "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(), "shuffle": shuffle_rng.get_state(),
                        "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}}
        if view_projector is not None:
            saved['view_projector'] = view_projector.state_dict()
        if sample_head is not None:
            saved['sample_teacher_head'] = sample_head.state_dict()
            saved['sample_teacher_id'] = sample_targets.teacher_id
            saved['encoder_variant'] = 'window_attention'
        return saved

    checkpoint_every = int(cfg.get("checkpoint_every_updates", 100))
    checkpoint_seconds = float(cfg.get("checkpoint_every_seconds", 300))
    if checkpoint_every < 1 or checkpoint_seconds <= 0:
        raise ValueError("Checkpoint intervals must be positive")
    last_save = time.monotonic()

    def _cycling_batches():
        # Step-budget cycling retains partial batches; samples_seen counts actual rows.
        while True:
            loader = make_loader(datasets["train"], cfg, True, shuffle_rng)
            for raw in loader:
                yield raw
    cycler = _cycling_batches() if max_updates else None
    for epoch in range(start, total_epochs):
        model.train(stage != "probe")
        if head:
            head.train()
        if view_projector is not None:
            view_projector.train()
        if sample_head is not None:
            sample_head.train()
        if extension:
            elapsed = (epoch-extension['start_epoch'])/max(1, total_epochs-extension['start_epoch']-1)
            learning_rate = extension['final_lr'] + (extension['start_lr']-extension['final_lr'])*.5*(1+math.cos(math.pi*elapsed))
        elif max_updates:
            warmup_u = run_info["budget"]["warmup_updates"]
            if global_updates < warmup_u:
                factor = (global_updates+1)/warmup_u
            else:
                t = (global_updates-warmup_u)/max(1, max_updates-warmup_u)
                factor = .1+.9*.5*(1+math.cos(math.pi*min(t, 1.0)))
        else:
            warmup = cfg.get("warmup_epochs", 3)
            if epoch < warmup:
                factor = (epoch+1)/max(1, warmup)
            else:
                factor = .1+.9*.5*(1+math.cos(math.pi*(epoch-warmup)/max(1, cfg["epochs"]-warmup-1)))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate if extension else cfg.get("lr", 3e-4)*factor
        optimizer.zero_grad(set_to_none=True)
        loss_total, examples = 0., 0
        objective_totals = np.zeros(6, dtype=np.float64)
        teacher_totals = np.zeros(3, dtype=np.float64)
        if max_updates:
            # 本伪 epoch 的批次预算 = 剩余更新步数 × accum, 不超过 epoch_steps × accum
            remaining = min(epoch_steps, max_updates - global_updates)
            n_batches = remaining * accum
            batch_seq = (next(cycler) for _ in range(n_batches))
        else:
            n_batches = len(loaders["train"])
            epoch_shuffle = shuffle_rng.get_state().clone()
            progress = checkpoint.get("progress") if resume and epoch == start else None
            if progress:
                epoch_shuffle = progress["epoch_shuffle"]
                shuffle_rng.set_state(epoch_shuffle)
            batch_seq = iter(loaders["train"])
            next_batch = progress["next_batch"] if progress else 0
            if not 0 <= next_batch <= n_batches or next_batch % accum and next_batch != n_batches:
                raise ValueError("Checkpoint batch cursor is not an optimizer boundary")
            for _ in range(next_batch):
                next(batch_seq)
            if progress:
                loss_total, examples = progress["loss_total"], progress["examples"]
                if two_views:
                    objective_totals = np.array(progress['objective_totals'], dtype=np.float64)
                if sample_targets is not None:
                    teacher_totals = np.array(progress['teacher_totals'], dtype=np.float64)
                # Iterator replay performs no model updates. Restore training RNG
                # afterwards, including any draws made while loading skipped rows.
                random.setstate(checkpoint["rng"]["python"])
                np.random.set_state(checkpoint["rng"]["numpy"])
                torch.set_rng_state(checkpoint["rng"]["torch"])
                shuffle_rng.set_state(checkpoint["rng"]["shuffle"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state_all(checkpoint["rng"]["cuda"])
        first_step = 0 if max_updates else next_batch
        window_samples = 0
        for step, raw in enumerate(batch_seq, start=first_step):
            b = move_batch(raw, device)
            window_samples += len(b['x'])
            with amp():
                if stage == "pretrain":
                    mask = sample_mask(b["valid"], cfg.get("mask_ratio", .3))
                    result = model(b["x"], b["valid"], b["polarity"], mask)
                    loss, _ = pretraining_loss(result["reconstruction"], b["x"], mask, b['valid'], visible_weight)
                    if two_views:
                        second_mask = sample_mask(b['valid'], cfg.get('mask_ratio', .3))
                        second = model(b['x'], b['valid'], b['polarity'], second_mask)
                        second_loss, _ = pretraining_loss(second['reconstruction'], b['x'],
                            second_mask, b['valid'], visible_weight)
                        reconstruction_loss = (loss+second_loss)/2
                        consistency_loss, terms = vicreg_loss(
                            view_projector(result['pooled']), view_projector(second['pooled']))
                        loss = reconstruction_loss+consistency_weight*consistency_loss
                        objective_totals += np.array([reconstruction_loss.item(), consistency_loss.item(),
                            terms['agreement'].item(), terms['variance'].item(), terms['covariance'].item(),
                            float(len(b['x']) >= 2)])*len(b['x'])
                    if sample_targets is not None:
                        aux, details = teacher_loss(sample_head, result['pooled'], sample_targets, raw['sample_id'])
                        loss = loss+teacher_weight*aux
                        teacher_totals += np.array([aux.item(),details['mean_baseline'].item(),1.])*details['samples']
                else:
                    with torch.no_grad() if stage == "probe" else contextlib.nullcontext():
                        z = model(b["x"], b["valid"], b["polarity"], reconstruct=False)["pooled"]
                    loss = criterion(head(z).float(), b["label"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch}, step={step}")
            # Correctly scale the final, potentially incomplete accumulation window.
            window = min(accum, n_batches-(step//accum)*accum)
            scaler.scale(loss/window).backward()
            if (step+1) % accum == 0 or step+1 == n_batches:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, cfg.get("grad_clip", 1.0), error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                global_updates += 1
                samples_seen += window_samples
                window_samples = 0
                if max_updates and global_updates >= max_updates:
                    budget_done = True
            loss_total += loss.item()*len(b["x"])
            examples += len(b["x"])
            boundary = (step+1) % accum == 0 or step+1 == n_batches
            if boundary and not max_updates and cfg.get("num_workers", 0) == 0:
                due = (global_updates == 1 or global_updates % checkpoint_every == 0
                       or step+1 == n_batches or time.monotonic()-last_save >= checkpoint_seconds or _stop_signal)
                if due:
                    progress = dict(next_batch=step+1, epoch_shuffle=epoch_shuffle,
                                    loss_total=loss_total, examples=examples)
                    if two_views:
                        progress['objective_totals'] = objective_totals.tolist()
                    if sample_targets is not None:
                        progress['teacher_totals'] = teacher_totals.tolist()
                    atomic_checkpoint(snapshot(epoch, progress), outdir/"last.pt", keep_previous=True)
                    last_save = time.monotonic()
                    print(json.dumps(dict(checkpoint="last.pt", epoch=epoch+1,
                                          next_batch=step+1, global_updates=global_updates)), flush=True)
            if boundary and _stop_signal:
                raise TrainingInterrupted(f"Signal {_stop_signal}; stopped without automatic restart")
            if (step+1) % cfg.get("log_every", 100) == 0:
                print(f"epoch {epoch+1} step {step+1}/{n_batches} loss {loss_total/examples:.5f}", flush=True)
            if budget_done:
                break
        metrics, _ = validate(model, head, loaders["val"], device, amp, stage,
                              cfg.get("mask_ratio", .3), seed+1000, criterion, visible_weight,
                              sample_targets, sample_head)
        score = metrics["masked_mse"] if stage == "pretrain" else metrics["macro_f1"]
        improved = score < best if stage == "pretrain" else score > best
        if improved:
            best = score
        history = {"epoch": epoch+1, "train_loss": loss_total/examples, "val": metrics,
                   "lr": optimizer.param_groups[0]["lr"],
                   "global_updates": global_updates, "samples_seen": samples_seen}
        if two_views:
            history['two_view'] = dict(zip(('reconstruction_loss', 'consistency_loss', 'agreement',
                'variance_penalty', 'covariance_penalty', 'regularized_record_fraction'),
                (objective_totals/examples).tolist()))
        if sample_targets is not None:
            history['sample_teacher'] = dict(weight=teacher_weight,
                mse=teacher_totals[0]/max(teacher_totals[2],1),
                mean_baseline_mse=teacher_totals[1]/max(teacher_totals[2],1),samples=int(teacher_totals[2]))
        if max_updates:
            history["budget_done"] = budget_done
        if device.type == "cuda":
            history["peak_cuda_gb"] = torch.cuda.max_memory_allocated(device)/1024**3
        histories.append(history)
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(history)+"\n")
        print(json.dumps(history), flush=True)
        saved = snapshot(epoch)
        # Publish best first so a crash never leaves a completed last checkpoint
        # pointing past the only copy of an improved model.
        if improved:
            atomic_checkpoint(saved, outdir/"best.pt")
        atomic_checkpoint(saved, outdir/"last.pt", keep_previous=True)
        last_save = time.monotonic()
        if _stop_signal:
            raise TrainingInterrupted(f"Signal {_stop_signal}; stopped without automatic restart")
        if budget_done:
            break
    return outdir/"best.pt"


def restore(root, checkpoint_path, device="auto"):
    info, ckpt = load_info(root), load_checkpoint(checkpoint_path)
    if info["dataset_id"] != ckpt["dataset_id"]:
        raise ValueError("Dataset mismatch")
    cfg = {**ckpt["train_config"], "device": device}
    dev, amp, _, _ = device_and_amp(cfg)
    model = PathwayLatentModel(info["schema"], ModelConfig(**ckpt["model_config"])).to(dev)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return info, ckpt, cfg, dev, amp, model


def evaluate(root, checkpoint, output, split="test", device="auto"):
    info, ckpt, cfg, dev, amp, model = restore(root, checkpoint, device)
    stage, classes = ckpt["stage"], ckpt["classes"]
    head = nn.Linear(model.config.dim, len(classes)).to(dev) if classes else None
    if head:
        head.load_state_dict(ckpt["head"])
    ds = EncodedDataset(root, info, split, ckpt["normalizer"], classes, bool(classes), cfg.get("window_observation", "parsed"))
    metrics, predictions = validate(model, head, make_loader(ds, cfg), dev, amp, stage,
                                    cfg.get("mask_ratio", .3), cfg.get("seed", 42)+1000,
                                    visible_reconstruction_weight=cfg.get('visible_reconstruction_weight', 0.))
    result = {"split": split, "classes": classes, "metrics": metrics,
              "checkpoint": str(checkpoint), "evaluation_unit": "record, grouped by subject during split"}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if predictions:
        inv = {v:k for k,v in classes.items()}
        rows = [{"sample_id":i, "true_label":inv[t], "predicted_label":inv[p],
                 **{f"probability_{inv[k]}":v for k,v in enumerate(prob)}} for i,t,p,prob in predictions]
        write_csv(out/"predictions.csv", rows)
        majority = [ckpt["majority_class"]]*len(predictions)
        result["training_majority_baseline"] = class_metrics([p[1] for p in predictions], majority, len(classes))
    save_json(out/"metrics.json", result)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


@torch.no_grad()
def export_latents(root, checkpoint, output, split="test", device="auto"):
    from .array_io import open_memmap_array
    info, ckpt, cfg, dev, amp, model = restore(root, checkpoint, device)
    ds = EncodedDataset(root, info, split, ckpt["normalizer"], observation_mode=cfg.get("window_observation", "parsed"))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    zmap = open_memmap_array(out/"latents.npy", mode="w+", dtype="float32",
                                    shape=(len(ds), model.config.latent_tokens, model.config.dim))
    pmap = open_memmap_array(out/"pooled.npy", mode="w+", dtype="float32", shape=(len(ds), model.config.dim))
    offset = 0
    for raw in make_loader(ds, cfg):
        b = move_batch(raw, dev)
        with amp():
            result = model(b["x"], b["valid"], b["polarity"], reconstruct=False)
        n = len(b["x"])
        zmap[offset:offset+n] = result["latents"].float().cpu().numpy()
        pmap[offset:offset+n] = result["pooled"].float().cpu().numpy()
        offset += n
    zmap.flush()
    pmap.flush()
    fields = ["sample_id", "study_id", "subject_id", "polarity", "label", "split"]
    write_csv(out/"samples.csv", [{k:r[k] for k in fields} for r in ds.records], fields)
    save_json(out/"metadata.json", {"schema_id":ckpt["schema_id"], "dataset_id":ckpt["dataset_id"],
                                    "checkpoint":str(checkpoint), "shape":list(zmap.shape),
                                    "text_conditioning":False})
    return {"samples":len(ds), "shape":list(zmap.shape)}
