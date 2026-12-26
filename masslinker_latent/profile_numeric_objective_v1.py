"""Training-only centering and numeric reconstruction for component profiles.

Centering is a decoder target transform, never a change to observed input masks.
Technical fractions are not reconstruction answers in this objective.
"""
import numpy as np
import torch
from .profile_components_v1 import INTENSITY_CHANNELS


def fit_subject_center(values, known):
    x = np.asarray(values)
    k = np.asarray(known)
    if x.ndim != 4 or x.shape[-1] != 32 or min(x.shape[:3]) < 1 or k.shape != x.shape or k.dtype != bool:
        raise ValueError('Subject/repeat/window/32 values and Boolean masks required')
    if not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x[k]).all() or (x[k] < 0).any():
        raise ValueError('Known scaled log-profile values must be finite and nonnegative')
    clean = np.where(k, x, 0.).astype(np.float64)
    repeat_counts = k.sum(axis=1)
    subject_means = clean.sum(axis=1) / np.maximum(repeat_counts, 1)
    present = repeat_counts > 0
    subject_counts = present.sum(axis=0)
    center = subject_means.sum(axis=0) / np.maximum(subject_counts, 1)
    fractions = [c for c in range(32) if c not in INTENSITY_CHANNELS]
    center[:, fractions] = 0.
    subject_counts[:, fractions] = 0
    if not np.isfinite(center).all():
        raise FloatingPointError('Nonfinite training center')
    return center.astype(np.float32), subject_counts


def corruption_masks(known, *, generator, fraction=.3):
    if known.ndim != 3 or known.shape[-1] != 32 or known.dtype != torch.bool or not 0 < fraction < 1:
        raise ValueError('B/window/32 Boolean masks and a fraction in (0,1) required')
    observed = known[:, :, 2]
    hidden = torch.zeros_like(observed)
    for i in range(len(known)):
        indices = torch.where(observed[i])[0]
        if len(indices) < 2:
            raise ValueError('Need at least two observed windows to hide and retain evidence')
        count = max(1, min(len(indices) - 1, round(fraction * len(indices))))
        order = torch.randperm(len(indices), generator=generator, device=known.device)
        hidden[i, indices[order[:count]]] = True
    return ~hidden, hidden


def numeric_reconstruction(prediction, values, known, center, target_windows):
    if (values.ndim != 3 or values.shape[-1] != 32 or prediction.shape != values.shape
            or known.shape != values.shape or known.dtype != torch.bool
            or center.shape != values.shape[1:] or target_windows.shape != values.shape[:2]
            or target_windows.dtype != torch.bool):
        raise ValueError('Aligned predictions, values, center and masks required')
    channels = torch.zeros(32, dtype=torch.bool, device=values.device)
    channels[INTENSITY_CHANNELS] = True
    selected = known & target_windows[..., None] & channels
    counts = selected.sum(-1)
    active = counts > 0
    if not active.any(-1).all():
        raise ValueError('Each sample needs at least one supervised numeric window')
    target = (values.masked_fill(~selected, 0.) - center[None]).masked_fill(~selected, 0.)
    predicted = prediction.masked_fill(~selected, 0.)
    if not torch.isfinite(target).all() or not torch.isfinite(predicted).all():
        raise ValueError('Supervised predictions and targets must be finite')
    # Equal sample weight, equal selected-window weight within sample, and
    # equal observed-numeric-component weight within each selected window.
    def aggregate(error):
        per_window = error.square().sum(-1) / counts.clamp_min(1)
        return (per_window.sum(-1) / active.sum(-1)).mean()
    return dict(loss=aggregate(predicted - target), common_center_loss=aggregate(target),
                selected_components=int(selected.sum()), selected_windows=int(active.sum()),
                samples=len(values))
