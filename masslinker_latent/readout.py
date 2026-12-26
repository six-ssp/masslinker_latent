"""Frozen-feature single-hidden-layer probes, selected on training sources only."""
from collections import Counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from .probe_diagnostics import aggregate, scores, source_key, validate_records


def fit_path(x, records, classes, *, epochs, weight_decay, hidden=128, seed=123):
    validate_records(records)
    if any(row['split'] != 'train' for row in records):
        raise ValueError('Readout fitting may only use training records')
    x = np.asarray(x)
    milestones = sorted(set(epochs))
    if (x.ndim != 2 or len(x) != len(records) or not np.isfinite(x).all()
            or not milestones or min(milestones) < 1 or hidden < 1 or weight_decay < 0):
        raise ValueError('Invalid features or readout configuration')
    scaler = StandardScaler().fit(x)
    values = torch.from_numpy(scaler.transform(x).astype(np.float32))
    target = torch.tensor([classes[r['label']] for r in records])
    counts = Counter(source_key(row) for row in records)
    weights = torch.tensor([1/counts[source_key(row)] for row in records], dtype=torch.float32)
    weights /= weights.sum()
    # CPU only; the encoder is never constructed or differentiated here.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.GELU(), nn.Dropout(.1),
                             nn.Linear(hidden, len(classes)))
        optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=weight_decay)
        saved = {}
        for epoch in range(1, milestones[-1]+1):
            head.train()
            optimizer.zero_grad(set_to_none=True)
            losses = nn.functional.cross_entropy(head(values), target, reduction='none')
            loss = (losses*weights).sum()
            if not torch.isfinite(loss):
                raise ValueError('Non-finite readout loss')
            loss.backward()
            optimizer.step()
            if epoch in milestones:
                saved[epoch] = {k: v.detach().clone() for k, v in head.state_dict().items()}
    return scaler, saved


@torch.no_grad()
def predict(x, scaler, state):
    values = torch.from_numpy(scaler.transform(x).astype(np.float32))
    hidden, dim = state['0.weight'].shape
    head = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(.1),
                         nn.Linear(hidden, len(state['3.bias'])))
    head.load_state_dict(state)
    return head.eval()(values).softmax(-1).numpy()


def select_single_hidden(x, records, classes, folds, *, epochs=(50, 150, 300),
                         weight_decays=(.001, .1), hidden=128, seed=123):
    grid = {(float(wd), int(epoch)): [] for wd in sorted(set(weight_decays))
            for epoch in sorted(set(epochs))}
    for tr, va in folds:
        train_rows = [records[i] for i in tr]
        val_rows = [records[i] for i in va]
        if set(map(source_key, train_rows)) & set(map(source_key, val_rows)):
            raise ValueError('Source leakage in readout selection')
        for wd in sorted(set(weight_decays)):
            scaler, states = fit_path(x[tr], train_rows, classes, epochs=epochs,
                                     weight_decay=wd, hidden=hidden, seed=seed)
            for epoch, state in states.items():
                sources = aggregate(val_rows, predict(x[va], scaler, state), classes)
                metric = scores([v['truth'] for v in sources.values()],
                                [v['prediction'] for v in sources.values()], len(classes))
                grid[wd, epoch].append(metric['balanced_accuracy'])
    # Fixed tie rule: stronger regularization, then fewer epochs.
    chosen = max(grid, key=lambda k: (np.mean(grid[k]), k[0], -k[1]))
    scaler, states = fit_path(x, records, classes, epochs=[chosen[1]],
                             weight_decay=chosen[0], hidden=hidden, seed=seed)
    return scaler, states[chosen[1]], dict(
        hidden=hidden, activation='GELU', dropout=.1, lr=.003, seed=seed,
        selected_weight_decay=chosen[0], selected_epochs=chosen[1],
        cv=[dict(weight_decay=wd, epochs=epoch, fold_balanced_accuracy=values,
                 mean=float(np.mean(values))) for (wd, epoch), values in sorted(grid.items())],
        selection='training-source grouped CV only; equal total loss weight per source')
