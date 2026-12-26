"""Fixed-budget supervised adaptation of the direct compact encoder.

Only training-fold inputs enter this API. This is a label-supervised diagnostic,
not another self-supervised pretraining objective. The decoder/local bypass is
absent, and normalization is fitted once on the initial training representations.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import train as native
from .probe_diagnostics import source_key, validate_records

atomic_checkpoint = native.atomic_checkpoint


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def tensor_digest(value):
    value = value.detach().cpu().contiguous()
    h = hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


class CompactClassifier(nn.Module):
    def __init__(self, initial):
        super().__init__()
        weight = initial['encode_projection.weight']
        with torch.random.fork_rng(devices=[]):
            self.projection = nn.Linear(weight.shape[1], weight.shape[0])
            self.head = nn.Linear(weight.shape[0], 1)
        self.projection.load_state_dict({k: initial['encode_projection.' + k] for k in ('weight', 'bias')})
        for k in ('component_active', 'component_scale'):
            self.register_buffer(k, initial[k].clone())
        self.register_buffer('context_mean', torch.zeros(weight.shape[0]))
        self.register_buffer('context_scale', torch.ones(weight.shape[0]))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def context(self, x):
        clean = x.masked_fill(~self.component_active[None], 0)
        return self.projection((clean / self.component_scale).flatten(1))

    def forward(self, x):
        return self.head((self.context(x) - self.context_mean) / self.context_scale).flatten()

    @torch.no_grad()
    def fit_initial_normalizer(self, x):
        context = torch.cat([self.context(v) for v in x.split(32)]).double()
        scale = context.std(0, correction=0)
        scale[scale == 0] = 1
        self.context_mean.copy_(context.mean(0))
        self.context_scale.copy_(scale)


def balanced_schedule(records, classes, updates, batch_size, seed):
    """Draw class, then source, then acquisition; only reviewed training rows."""
    validate_records(records)
    if set(classes.values()) != {0, 1} or any(r['split'] != 'train' for r in records):
        raise ValueError('Binary training-fold records required')
    groups = [{}, {}]
    for i, r in enumerate(records):
        groups[classes[r['label']]].setdefault(source_key(r), []).append(i)
    if not all(groups):
        raise ValueError('Both classes required')
    ordered = [[sorted(g[k], key=lambda i: records[i]['sample_id']) for k in sorted(g)] for g in groups]
    generator = torch.Generator().manual_seed(seed)
    order = torch.empty((updates, batch_size), dtype=torch.long)
    for row in order:
        for j in range(batch_size):
            c = int(torch.randint(2, (), generator=generator))
            source = ordered[c][int(torch.randint(len(ordered[c]), (), generator=generator))]
            row[j] = source[int(torch.randint(len(source), (), generator=generator))]
    return order


def validate_config(config):
    keys = {'seed', 'updates', 'batch_size', 'encoder_lr', 'head_lr', 'weight_decay',
            'grad_clip', 'checkpoint_every', 'device', 'precision'}
    if set(config) != keys or config['device'] != 'cpu' or config['precision'] != 'fp32':
        raise ValueError('Explicit CPU FP32 training configuration required')
    for k in ('updates', 'batch_size', 'checkpoint_every'):
        if type(config[k]) is not int or config[k] < 1:
            raise ValueError('Positive integer training budget required')
    for k in ('encoder_lr', 'head_lr', 'grad_clip'):
        if not np.isfinite(config[k]) or config[k] <= 0:
            raise ValueError('Positive finite optimizer values required')
    if not np.isfinite(config['weight_decay']) or config['weight_decay'] < 0:
        raise ValueError('Nonnegative finite weight decay required')


@native.protected_training
def train(data, config, output, resume=None):
    validate_config(config)
    torch.set_num_threads(1)
    output = Path(output)
    if not resume and (output / 'last.pt').exists():
        raise FileExistsError('Explicit resume required; never overwrite a previous run')
    x, rows, classes, initial = data['x'], data['records'], data['classes'], data['initial']
    if x.dtype != torch.float32 or x.device.type != 'cpu' or not torch.isfinite(x).all():
        raise ValueError('Finite CPU float32 features required')
    if x.shape != (len(rows), *initial['component_active'].shape):
        raise ValueError('Training records and component shapes must match')
    order = balanced_schedule(rows, classes, config['updates'], config['batch_size'], config['seed'])
    model = CompactClassifier(initial)
    model.fit_initial_normalizer(x)
    optimizer = torch.optim.AdamW([
        {'params': model.projection.parameters(), 'lr': config['encoder_lr']},
        {'params': model.head.parameters(), 'lr': config['head_lr']},
    ], weight_decay=config['weight_decay'])
    labels = torch.tensor([classes[r['label']] for r in rows], dtype=torch.float32)
    source_pins = {str(p.resolve()): digest(p) for p in [Path(__file__), Path(native.__file__),
                  Path(__file__).with_name('probe_diagnostics.py')]}
    binding = dict(features_sha256=tensor_digest(x), records=rows, classes=classes,
                   initial_sha256={k: tensor_digest(v) for k, v in initial.items()},
                   provenance=data.get('provenance', {}), config=config, source_pins=source_pins)
    updates, losses = 0, []
    if resume:
        saved = native.load_checkpoint(resume)
        if saved['format'] != 'direct_supervised_v1' or saved['binding'] != binding:
            raise ValueError('Resume requires identical training inputs, initial encoder, configuration and source')
        torch.testing.assert_close(saved['order'], order, rtol=0, atol=0)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        updates, losses = saved['updates'], saved['losses']
        if not 0 <= updates <= config['updates'] or len(losses) != updates:
            raise ValueError('Invalid saved cursor')

    def snapshot():
        return dict(format='direct_supervised_v1', binding=binding, model=model.state_dict(),
                    optimizer=optimizer.state_dict(), updates=updates, losses=losses,
                    order=order, batch_trace_sha256=tensor_digest(order[:updates]),
                    record_counts=torch.bincount(order[:updates].flatten(), minlength=len(rows)),
                    samples_seen=updates * config['batch_size'], automatic_restart=False)

    def save():
        atomic_checkpoint(snapshot(), output / 'last.pt', keep_previous=True)

    if not resume:
        save()
    while updates < config['updates']:
        indices = order[updates]
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x[indices]), labels[indices])
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss; stopped without restart')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        losses.append(float(loss.detach()))
        if updates % config['checkpoint_every'] == 0 or updates == config['updates'] or native._stop_signal:
            save()
        if native._stop_signal:
            raise native.TrainingInterrupted('Saved completed update; no automatic restart')
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):
        raise RuntimeError('Nonfinite fitted parameters')
    return snapshot()


@torch.inference_mode()
def predict(saved, initial, x):
    model = CompactClassifier(initial)
    model.load_state_dict(saved['model'])
    model.eval()
    p = torch.cat([model(v).sigmoid() for v in x.split(32)]).double().numpy()
    return np.column_stack([1-p, p])
